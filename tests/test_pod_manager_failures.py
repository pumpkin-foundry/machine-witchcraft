"""C2/H1: PodManager.up()/down() must never leave a billing pod behind (PM-01/03/08/09/10/25)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from agent.pod import GpuChoice, PodConfig, PodDownFailedError, PodManager, PodState
from tests.pod_fakes import FakeClock, FaultyAPI, Interrupted, http_error


def _cfg() -> PodConfig:
    return PodConfig(
        image_ref="ghcr.io/rachitgoel89/mw-comfy:abc1234",
        network_volume_id="m4st8dtubr",
        gpu_preferences=[
            GpuChoice(gpu_type_id="NVIDIA A40", max_price_per_hr=0.69),
            GpuChoice(gpu_type_id="NVIDIA L40S", max_price_per_hr=0.99),
        ],
        protected_pod_ids=frozenset({"train_pod_1"}),
        image_status="accepted",
        registry_auth_id="reg_123",
    )


def _mgr(api: FaultyAPI, tmp_path: Path, clock: FakeClock | None = None) -> PodManager:
    fc = clock or FakeClock()
    return PodManager(
        _cfg(),
        api,
        state_dir=tmp_path,
        poll_interval_s=1.0,
        terminate_backoff_s=0.0,
        clock=fc.time,
        sleep=fc.sleep,
    )


def _marker(mgr: PodManager) -> str:
    return mgr.pending_down_path.read_text("utf-8") if mgr.pending_down_path.exists() else ""


# --- the four core reproductions (use only constructor args the old code also had) ---------


async def test_get_pod_error_after_create_terminates_pod(tmp_path: Path) -> None:
    api = FaultyAPI()
    api.running = False  # force the boot poll to call get_pod
    api.get_pod_exc = lambda n: Interrupted() if n == 1 else None
    mgr = PodManager(_cfg(), api, state_dir=tmp_path, poll_interval_s=0.0)
    with pytest.raises(Interrupted):
        await mgr.up()
    assert api.pods == {}
    assert not mgr.pending_down_path.exists()


async def test_create_readtimeout_where_pod_was_created_leaves_zero_pods(tmp_path: Path) -> None:
    api = FaultyAPI()
    api.create_exc_after_create = httpx.ReadTimeout("read timed out")
    mgr = PodManager(_cfg(), api, state_dir=tmp_path, poll_interval_s=0.0)
    with pytest.raises(httpx.ReadTimeout):
        await mgr.up()
    assert api.pods == {}
    assert "create" in api.calls
    assert "list" in api.calls[api.calls.index("create") :]  # swept by name


async def test_cancellation_during_boot_terminates_pod(tmp_path: Path) -> None:
    api = FaultyAPI()
    api.running = False
    api.get_pod_gate = asyncio.Event()  # get_pod blocks forever
    mgr = PodManager(_cfg(), api, state_dir=tmp_path, poll_interval_s=0.0)
    task = asyncio.ensure_future(mgr.up())
    for _ in range(50):
        await asyncio.sleep(0)
        if "get" in api.calls:
            break
    assert api.pods  # created
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert api.pods == {}
    assert not mgr.pending_down_path.exists()


async def test_journal_write_failure_after_create_terminates_pod(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api = FaultyAPI()
    mgr = PodManager(_cfg(), api, state_dir=tmp_path, poll_interval_s=0.0)
    real = mgr._append_session_event

    def flaky(session: object, kind: str) -> None:
        if kind == "booting":
            raise OSError(28, "No space left on device")
        real(session, kind)  # type: ignore[arg-type]

    monkeypatch.setattr(mgr, "_append_session_event", flaky)
    with pytest.raises(OSError, match="No space"):
        await mgr.up()
    assert api.pods == {}


# --- retries, markers, idempotency -----------------------------------------------------------


async def test_transient_get_pod_errors_are_retried_until_ready(tmp_path: Path) -> None:
    api = FaultyAPI()
    api.running = False

    def flaky(n: int) -> BaseException | None:
        if n <= 3:
            return http_error(502)
        pod = api.pods["pod_1"]  # the pod finishes booting on the 4th poll
        api.pods["pod_1"] = pod.model_copy(
            update={"desired_status": "RUNNING", "public_ip": "1.2.3.4", "ssh_port": 22}
        )
        return None

    api.get_pod_exc = flaky
    session = await _mgr(api, tmp_path).up()
    assert session.state == PodState.READY
    assert "pod_1" in api.pods
    assert api.get_pod_n == 4


async def test_boot_timeout_with_persistently_failing_get_pod_terminates(tmp_path: Path) -> None:
    api = FaultyAPI()
    api.running = False
    api.get_pod_exc = lambda n: http_error(502) if api.terminate_n == 0 else None
    mgr = _mgr(api, tmp_path)
    with pytest.raises(TimeoutError):
        await mgr.up()
    assert api.pods == {}
    assert _marker(mgr) == ""


async def test_create_timeout_and_list_failure_keeps_name_marker_then_reap_clears(
    tmp_path: Path,
) -> None:
    api = FaultyAPI()
    api.create_exc_after_create = httpx.ReadTimeout("read timed out")
    api.list_exc = http_error(503)
    mgr = _mgr(api, tmp_path)
    with pytest.raises(httpx.ReadTimeout):
        await mgr.up()
    assert api.pods  # could not be swept: still there
    assert "name=mw-comfy-" in _marker(mgr)

    api.list_exc = None
    assert await mgr.reap(dry_run=False, all_managed=True) == ["pod_1"]
    assert api.pods == {}
    assert _marker(mgr) == ""


async def test_marker_is_written_before_terminate_is_called(tmp_path: Path) -> None:
    api = FaultyAPI()
    mgr = _mgr(api, tmp_path)
    session = await mgr.up()
    seen: list[str] = []
    api.on_terminate = lambda pod_id: seen.append(_marker(mgr))
    await mgr.down(session, reason="operator_down")
    assert seen
    assert "pod_id=pod_1" in seen[0]
    assert _marker(mgr) == ""  # cleared only after confirmed gone


async def test_terminate_retries_with_backoff_then_succeeds(tmp_path: Path) -> None:
    api = FaultyAPI()
    mgr = _mgr(api, tmp_path)
    session = await mgr.up()
    api.terminate_exc = lambda n: http_error(503) if n <= 2 else None
    await mgr.down(session, reason="operator_down")
    assert api.pods == {}
    assert api.terminate_n == 3
    assert _marker(mgr) == ""


async def test_terminate_never_succeeds_raises_and_keeps_marker(tmp_path: Path) -> None:
    api = FaultyAPI()
    mgr = _mgr(api, tmp_path)
    session = await mgr.up()
    api.terminate_exc = lambda n: http_error(503)
    with pytest.raises(PodDownFailedError, match="reap --yes --pod pod_1"):
        await mgr.down(session, reason="operator_down")
    assert "pod_id=pod_1" in _marker(mgr)
    assert api.terminate_n == mgr.terminate_attempts


async def test_terminate_not_found_is_success_only_when_pod_is_confirmed_absent(
    tmp_path: Path,
) -> None:
    api = FaultyAPI()
    mgr = _mgr(api, tmp_path)
    session = await mgr.up()
    api.on_terminate = lambda pod_id: api.pods.pop(pod_id, None)  # already gone server-side
    api.terminate_exc = lambda n: http_error(404)
    await mgr.down(session, reason="operator_down")
    assert session.state == PodState.TERMINATED
    assert _marker(mgr) == ""


async def test_terminate_not_found_message_while_pod_still_billing_is_a_failure(
    tmp_path: Path,
) -> None:
    from agent.pod.runpod_api import RunPodAPIError

    api = FaultyAPI()
    mgr = _mgr(api, tmp_path)
    session = await mgr.up()
    bad = RunPodAPIError('RunPod GraphQL error: Field "podId" not found', definitive=True)
    api.terminate_exc = lambda n: bad
    with pytest.raises(PodDownFailedError):
        await mgr.down(session, reason="operator_down")
    assert "pod_1" in api.pods  # the pod kept billing and we did NOT claim it was gone
    assert "pod_id=pod_1" in _marker(mgr)
    assert session.state != PodState.TERMINATED


async def test_pod_still_present_after_poll_window_raises(tmp_path: Path) -> None:
    api = FaultyAPI()
    mgr = _mgr(api, tmp_path)
    session = await mgr.up()
    api.terminate_noop = True
    with pytest.raises(PodDownFailedError, match="still present"):
        await mgr.down(session, reason="operator_down")
    assert "pod_id=pod_1" in _marker(mgr)


async def test_down_twice_is_idempotent(tmp_path: Path) -> None:
    api = FaultyAPI()
    mgr = _mgr(api, tmp_path)
    session = await mgr.up()
    await mgr.down(session, reason="a")
    await mgr.down(session, reason="b")
    assert api.terminate_n == 1
    assert session.end_reason == "a"


async def test_cancel_during_down_still_completes_termination(tmp_path: Path) -> None:
    api = FaultyAPI()
    mgr = _mgr(api, tmp_path)
    session = await mgr.up()
    api.terminate_gate = asyncio.Event()
    task = asyncio.ensure_future(mgr.down(session, reason="operator_down"))
    for _ in range(50):
        await asyncio.sleep(0)
        if api.terminate_n:
            break
    task.cancel()
    task.cancel()  # a second cancel must not skip the termination either
    await asyncio.sleep(0)
    api.terminate_gate.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert api.pods == {}
    assert session.state == PodState.TERMINATED
    assert _marker(mgr) == ""


async def test_down_survives_journal_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api = FaultyAPI()
    mgr = _mgr(api, tmp_path)
    session = await mgr.up()

    def boom(*a: object, **k: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(mgr, "_append_session_event", boom)
    await mgr.down(session, reason="operator_down")
    assert api.pods == {}


async def test_jsonl_events_are_valid_after_failed_up(tmp_path: Path) -> None:
    api = FaultyAPI()
    api.running = False
    api.get_pod_exc = lambda n: http_error(502) if api.terminate_n == 0 else None
    mgr = _mgr(api, tmp_path)
    with pytest.raises(TimeoutError):
        await mgr.up()
    kinds = [json.loads(ln)["kind"] for ln in mgr.sessions_jsonl_path.read_text().splitlines()]
    assert kinds[0] == "creating"
    assert kinds[-1] == "terminated"
