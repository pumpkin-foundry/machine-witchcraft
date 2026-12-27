"""MED-5: the host can see a dead/stale watchdog and a forbidden key (PM-19)."""

from __future__ import annotations

import json
from collections.abc import Sequence

import pytest

from agent.pod import ExecResult
from agent.pod.health import WatchdogHealth, check_watchdog


class FakeSSH:
    def __init__(self, result: ExecResult | BaseException) -> None:
        self.result = result
        self.argvs: list[list[str]] = []

    async def run(self, argv: Sequence[str], *, timeout_s: float = 30.0) -> ExecResult:
        self.argvs.append(list(argv))
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result

    async def read_file(self, path: str) -> bytes:  # pragma: no cover - protocol filler
        raise FileNotFoundError(path)

    async def ls_glob(self, pattern: str) -> list[str]:  # pragma: no cover
        return []


def _out(age: float | None, forbidden: bool = False) -> ExecResult:
    return ExecResult(0, json.dumps({"age_s": age, "key_forbidden": forbidden}), "")


async def test_fresh_heartbeat_is_healthy() -> None:
    h = await check_watchdog(FakeSSH(_out(12.0)))
    assert h == WatchdogHealth(healthy=True, age_s=12.0, key_forbidden=False, detail="ok")


async def test_stale_heartbeat_is_unhealthy_after_three_intervals() -> None:
    assert (await check_watchdog(FakeSSH(_out(89.0)), interval_s=30.0)).healthy is True
    stale = await check_watchdog(FakeSSH(_out(91.0)), interval_s=30.0)
    assert stale.healthy is False
    assert "stale" in stale.detail


async def test_missing_heartbeat_is_unhealthy() -> None:
    h = await check_watchdog(FakeSSH(_out(None)))
    assert h.healthy is False
    assert "no heartbeat" in h.detail


async def test_forbidden_key_marker_is_surfaced_even_with_a_fresh_heartbeat() -> None:
    h = await check_watchdog(FakeSSH(_out(5.0, forbidden=True)))
    assert h.healthy is False
    assert h.key_forbidden is True
    assert "WATCHDOG_KEY_FORBIDDEN" in h.detail


@pytest.mark.parametrize(
    "result",
    [ExecResult(255, "", "ssh: connect refused"), ExecResult(0, "not json", ""), OSError("boom")],
)
async def test_ssh_or_parse_failures_are_unhealthy_not_exceptions(
    result: ExecResult | BaseException,
) -> None:
    h = await check_watchdog(FakeSSH(result))
    assert h.healthy is False
    assert h.age_s is None


async def test_uses_the_explicit_venv_python() -> None:
    ssh = FakeSSH(_out(1.0))
    await check_watchdog(ssh)
    assert ssh.argvs[0][0] == "/opt/venv/bin/python3"


async def test_pod_status_row_reports_watchdog_health_for_managed_running_pods(
    monkeypatch: pytest.MonkeyPatch, tmp_path: object
) -> None:
    from pathlib import Path

    import pod_cli
    from agent.pod import GpuChoice, PodConfig, PodManager, RemotePod
    from tests.pod_fakes import FaultyAPI

    cfg = PodConfig(
        image_ref="ghcr.io/rachitgoel89/mw-comfy:abc1234",
        network_volume_id="m4st8dtubr",
        gpu_preferences=[GpuChoice(gpu_type_id="NVIDIA A40", max_price_per_hr=0.69)],
        image_status="accepted",
        registry_auth_id="r",
    )
    mgr = PodManager(cfg, FaultyAPI(), state_dir=Path(str(tmp_path)))
    probes: list[tuple[str, int]] = []

    def fake_ssh(host: str, port: int, key: Path, kh: Path) -> FakeSSH:
        probes.append((host, port))
        return FakeSSH(_out(200.0, forbidden=True))

    monkeypatch.setattr(pod_cli, "SSHExec", fake_ssh)
    managed = RemotePod(
        pod_id="p1",
        name="mw-comfy-0123abcd",
        desired_status="RUNNING",
        public_ip="1.2.3.4",
        ssh_port=22022,
    )
    other = RemotePod(pod_id="p2", name="my-manual-pod", desired_status="RUNNING")
    row = await pod_cli._status_row(mgr, cfg, managed)
    assert row["watchdog"]["healthy"] is False
    assert row["watchdog"]["key_forbidden"] is True
    assert "stale" in row["watchdog"]["detail"]
    assert probes == [("1.2.3.4", 22022)]
    assert "watchdog" not in await pod_cli._status_row(mgr, cfg, other)
    assert len(probes) == 1  # unmanaged pods are never probed
