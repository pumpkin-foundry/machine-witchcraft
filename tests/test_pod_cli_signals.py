"""Real-subprocess SIGINT/SIGTERM tests: cleanup must finish even on an impatient double Ctrl-C."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

DRIVER = textwrap.dedent(
    """
    import asyncio, sys
    from pathlib import Path

    import pod_cli
    from agent.pod import GpuChoice, PodConfig, PodManager
    from tests.pod_fakes import FaultyAPI

    import os
    mode, state = sys.argv[1], Path(sys.argv[2])
    TERMINATE_S = float(os.environ.get("MW_TEST_TERMINATE_S", "1.0"))
    EXTRA = {}
    if "MW_TEST_DEADLINE_S" in os.environ:
        EXTRA["cleanup_deadline_s"] = float(os.environ["MW_TEST_DEADLINE_S"])
        EXTRA["describe_pending"] = lambda: pod_cli.describe_pending(state)


    class SlowAPI(FaultyAPI):
        async def terminate_pod(self, pod_id):
            await asyncio.sleep(TERMINATE_S)  # slow API: the window in which signals arrive
            await super().terminate_pod(pod_id)
            (state / "TERMINATED").write_text(pod_id)


    cfg = PodConfig(
        image_ref="ghcr.io/rachitgoel89/mw-comfy:abc1234",
        network_volume_id="m4st8dtubr",
        gpu_preferences=[GpuChoice(gpu_type_id="NVIDIA A40", max_price_per_hr=0.69)],
        image_status="accepted", registry_auth_id="reg_123",
    )
    api = SlowAPI()
    mgr = PodManager(cfg, api, state_dir=state, poll_interval_s=0.05)


    async def main() -> int:
        if mode == "boot":
            api.running = False

            real_get = api.get_pod
            calls = []

            async def hang(pod_id):
                if not calls:  # only the first (boot) poll hangs; the cleanup poll works
                    calls.append(1)
                    print("BOOT_POLLING", flush=True)
                    await asyncio.sleep(3600)
                return await real_get(pod_id)

            api.get_pod = hang
            await mgr.up()
        else:
            session = await mgr.up()
            print("DOWNING", flush=True)
            await mgr.down(session, reason="operator_down")
        return 0


    sys.exit(pod_cli.run_with_signal_cleanup(main(), **EXTRA))
    """
)


def _run_driver(
    tmp_path: Path,
    mode: str,
    ready: str,
    sigs: list[int],
    extra_env: dict[str, str] | None = None,
) -> tuple[int, Path, str]:
    script = tmp_path / "driver.py"
    script.write_text(DRIVER, encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT), **(extra_env or {})}
    proc = subprocess.Popen(
        [sys.executable, str(script), mode, str(tmp_path)],
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    deadline = time.monotonic() + 20
    seen = ""
    while ready not in seen:
        assert time.monotonic() < deadline, "driver never reached the signalling point"
        seen = proc.stdout.readline()
        assert seen or proc.poll() is None, proc.stderr.read() if proc.stderr else ""
    time.sleep(0.2)
    for sig in sigs:
        proc.send_signal(sig)
        time.sleep(0.15)
    rc = proc.wait(timeout=30)
    err = proc.stderr.read() if proc.stderr else ""
    return rc, tmp_path / "TERMINATED", err


@pytest.mark.parametrize(("mode", "ready"), [("boot", "BOOT_POLLING"), ("down", "DOWNING")])
def test_sigint_during_up_or_down_completes_termination(
    tmp_path: Path, mode: str, ready: str
) -> None:
    rc, marker, _ = _run_driver(tmp_path, mode, ready, [signal.SIGINT])
    assert marker.exists()
    assert rc == 130


def test_second_signal_cannot_abort_cleanup(tmp_path: Path) -> None:
    rc, marker, _ = _run_driver(tmp_path, "down", "DOWNING", [signal.SIGINT, signal.SIGTERM])
    assert marker.exists()
    assert rc == 130
    assert not (tmp_path / "pending_down").exists()


def test_sighup_is_handled_like_sigint(tmp_path: Path) -> None:
    rc, marker, _ = _run_driver(tmp_path, "down", "DOWNING", [signal.SIGHUP])
    assert marker.exists()  # closing the terminal must not abort the termination
    assert rc == 128 + int(signal.SIGHUP)


def test_third_signal_prints_pod_and_marker_and_exits_130_immediately(tmp_path: Path) -> None:
    start = time.monotonic()
    rc, marker, err = _run_driver(
        tmp_path,
        "down",
        "DOWNING",
        [signal.SIGINT, signal.SIGINT, signal.SIGINT],
        {"MW_TEST_TERMINATE_S": "30", "MW_TEST_DEADLINE_S": "120"},
    )
    assert rc == 130
    assert time.monotonic() - start < 15  # did not wait for the 30 s terminate
    assert not marker.exists()
    assert "pod_1" in err  # the pod id to terminate by hand
    assert str(tmp_path / "pending_down") in err  # and where the marker is
    assert "pending_down" in (tmp_path / "pending_down").name
    assert "pod_id=pod_1" in (tmp_path / "pending_down").read_text(encoding="utf-8")


def test_cleanup_deadline_prints_manual_instruction_and_exits_nonzero(tmp_path: Path) -> None:
    rc, marker, err = _run_driver(
        tmp_path,
        "down",
        "DOWNING",
        [signal.SIGINT],
        {"MW_TEST_TERMINATE_S": "30", "MW_TEST_DEADLINE_S": "1"},
    )
    assert rc not in (0, 130)
    assert not marker.exists()
    assert "pod_1" in err
    assert "reap --yes" in err
