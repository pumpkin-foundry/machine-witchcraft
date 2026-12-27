"""CLI for RunPod pod management & global kill switch: status, up, down, reap (Inc 2)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import sys
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Any

from agent.pod import (
    HttpxRunPodAPI,
    PodConfig,
    PodManager,
    PodRefusedError,
    ProvisionalImageError,
    RemotePod,
    SSHExec,
    check_watchdog,
    is_managed_pod_name,
)
from agent.pod.manager import provisional_warning
from agent.pod.sshkey import SshPubkeyError, load_ssh_pubkey
from agent.qa.calibrate import default_state_dir

_REPO_ROOT = Path(__file__).resolve().parent
_DEFAULT_POD_CONFIG = _REPO_ROOT / "configs" / "pod.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pod_cli.py",
        description="Manage RunPod ComfyUI pods (status, up, reap kill switch).",
    )
    parser.add_argument("--config", default=str(_DEFAULT_POD_CONFIG))
    parser.add_argument("--state-dir", default=None)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="List RunPod pods and check pending_down warnings")
    p_up = sub.add_parser("up", help="Adopt or create a managed ComfyUI pod")
    p_up.add_argument(
        "--allow-provisional-image",
        action="store_true",
        help="Create a pod from an image_status=provisional_* image (old buggy watchdog!)",
    )

    p_down = sub.add_parser(
        "down", help="Terminate ONE managed pod by id (never protected pods or volumes)"
    )
    p_down.add_argument("--pod", required=True, help="Pod id to terminate")
    p_down.add_argument(
        "--force", action="store_true", help="Also terminate a pod another live session holds"
    )

    p_reap = sub.add_parser(
        "reap",
        help="Global kill switch: dry-run by default; pass --yes to terminate managed pods",
    )
    p_reap.add_argument("--yes", action="store_true", help="Actually terminate (default: dry-run)")
    p_reap.add_argument("--all-managed", action="store_true", help="Ignore session liveness locks")
    p_reap.add_argument(
        "--pod", action="append", default=[], help="Explicit unmanaged pod id to terminate"
    )

    return parser


async def _status_row(mgr: PodManager, cfg: PodConfig, pod: RemotePod) -> dict[str, Any]:
    """One ``pod status`` entry; managed RUNNING pods also report the in-pod watchdog health."""
    row: dict[str, Any] = pod.model_dump(mode="json")
    if is_managed_pod_name(pod.name) and pod.desired_status == "RUNNING":
        if pod.public_ip and pod.ssh_port:
            ssh = SSHExec(
                pod.public_ip, pod.ssh_port, cfg.ssh_key_path, mgr.known_hosts_for(pod.pod_id)
            )
            health = await check_watchdog(ssh)
            row["watchdog"] = {
                "healthy": health.healthy,
                "heartbeat_age_s": health.age_s,
                "key_forbidden": health.key_forbidden,
                "detail": health.detail,
            }
        else:
            row["watchdog"] = {"healthy": False, "detail": "no ssh endpoint to probe"}
    return row


async def _run(args: argparse.Namespace, cfg: PodConfig) -> int:
    api = HttpxRunPodAPI()
    ssh_pubkey = ""
    ssh_pubkey_error: str | None = None
    if args.command == "up":
        try:
            ssh_pubkey = load_ssh_pubkey(cfg.ssh_key_path)
        except SshPubkeyError as exc:
            ssh_pubkey_error = str(exc)
    mgr = PodManager(
        cfg,
        api,
        state_dir=Path(args.state_dir) if args.state_dir else None,
        ssh_pubkey=ssh_pubkey,
        ssh_pubkey_error=ssh_pubkey_error,
    )

    if args.command == "status":
        pods = await mgr.status()
        rows = [await _status_row(mgr, cfg, p) for p in pods]
        print(json.dumps(rows, indent=2, sort_keys=True))
        return 0

    if args.command == "up":
        if args.allow_provisional_image:
            sys.stderr.write(
                f"WARNING: --allow-provisional-image: {provisional_warning(cfg.image_status)}\n"
            )
        try:
            session = await mgr.up(allow_provisional=args.allow_provisional_image)
        except ProvisionalImageError as exc:
            sys.stderr.write(f"pod_cli: {exc}\n")
            return 4
        except SshPubkeyError as exc:
            sys.stderr.write(f"pod_cli: refusing to create a pod (SSH public key problem): {exc}\n")
            return 5
        print(json.dumps(session.model_dump(mode="json"), indent=2, sort_keys=True))
        return 0

    if args.command == "down":
        try:
            await mgr.down_pod(args.pod, force=args.force)
        except PodRefusedError as exc:
            print(json.dumps({"terminated": False, "refused": str(exc)}, indent=2))
            return 3
        print(json.dumps({"terminated": True, "pod_id": args.pod}, indent=2))
        return 0

    if args.command == "reap":
        reaped = await mgr.reap(
            dry_run=not args.yes,
            all_managed=args.all_managed,
            include_unmanaged=args.pod,
        )
        print(
            json.dumps(
                {"dry_run": not args.yes, "targets": reaped},
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    return 2


CLEANUP_DEADLINE_S = 120.0
_CLEANUP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


def describe_pending(state_dir: Path | None) -> str:
    """Human text naming un-confirmed pods (from the pending_down marker) and its path."""
    marker = (state_dir if state_dir is not None else default_state_dir()) / "pending_down"
    try:
        lines = [ln for ln in marker.read_text(encoding="utf-8").splitlines() if ln.strip()]
    except OSError:
        lines = []
    body = "; ".join(ln.split(" ", 1)[0] for ln in lines) or "unknown (see marker)"
    return (
        f"unconfirmed: {body}. Marker: {marker}. "
        "Terminate manually: python pod_cli.py reap --yes --pod <pod_id>"
    )


def run_with_signal_cleanup(
    coro: Coroutine[Any, Any, int],
    *,
    describe_pending: Callable[[], str] = lambda: "",
    cleanup_deadline_s: float = CLEANUP_DEADLINE_S,
) -> int:
    """Run ``coro`` so SIGINT/SIGTERM/SIGHUP trigger cleanup to completion, boundedly.

    The FIRST signal cancels the main task once: ``PodManager.up()``/``down()`` catch that and run
    their termination to completion (``_run_to_completion``) before re-raising. The SECOND is
    ignored (reported on stderr). The THIRD prints the pod ids and marker path and exits 130
    immediately (the ``pending_down`` marker is already on disk). A hard overall deadline
    (``cleanup_deadline_s`` after the first signal) prints the manual instruction and exits 1.
    Exit codes otherwise: 128+signal (130 for SIGINT, 143 SIGTERM, 129 SIGHUP).
    """
    loop = asyncio.new_event_loop()
    task = loop.create_task(coro)
    received: list[int] = []

    def hard_exit(code: int, why: str) -> None:
        sys.stderr.write(f"pod_cli: {why}. {describe_pending()}\n")
        sys.stderr.flush()
        os._exit(code)

    def on_signal(signum: int) -> None:
        received.append(signum)
        if len(received) == 1:
            task.cancel()
            loop.call_later(
                cleanup_deadline_s,
                hard_exit,
                1,
                f"cleanup exceeded {cleanup_deadline_s:.0f}s deadline",
            )
        elif len(received) == 2:
            sys.stderr.write("pod_cli: cleanup in progress; send once more to force exit\n")
        else:
            hard_exit(130, "forced exit before cleanup finished")

    for sig in _CLEANUP_SIGNALS:
        loop.add_signal_handler(sig, on_signal, int(sig))
    try:
        return loop.run_until_complete(task)
    except asyncio.CancelledError:
        return 128 + (received[0] if received else int(signal.SIGINT))
    finally:
        loop.close()


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = PodConfig.model_validate_json(Path(args.config).read_text(encoding="utf-8"))
    return run_with_signal_cleanup(
        _run(args, cfg),
        describe_pending=lambda: describe_pending(Path(args.state_dir) if args.state_dir else None),
    )


if __name__ == "__main__":
    raise SystemExit(main())
