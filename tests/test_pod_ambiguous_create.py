"""HIGH-1: an ambiguous create must never orphan a pod nor duplicate it on the next GPU."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest

from agent.pod import GpuChoice, PodConfig, PodManager
from agent.pod.runpod_api import RunPodAPIError
from tests.pod_fakes import FakeClock, FaultyAPI, http_error


def _cfg() -> PodConfig:
    return PodConfig(
        image_ref="ghcr.io/rachitgoel89/mw-comfy:abc1234",
        network_volume_id="m4st8dtubr",
        gpu_preferences=[
            GpuChoice(gpu_type_id="NVIDIA A40", max_price_per_hr=0.69),
            GpuChoice(gpu_type_id="NVIDIA RTX A6000", max_price_per_hr=0.79),
            GpuChoice(gpu_type_id="NVIDIA L40S", max_price_per_hr=0.99),
        ],
        protected_pod_ids=frozenset({"twin_1"}),
        image_status="accepted",
        registry_auth_id="reg_123",
    )


def _setup(tmp_path: Path) -> tuple[FaultyAPI, PodManager, FakeClock]:
    fc = FakeClock()
    api = FaultyAPI()
    api.clock = fc
    mgr = PodManager(
        _cfg(),
        api,
        state_dir=tmp_path,
        poll_interval_s=1.0,
        terminate_backoff_s=0.0,
        clock=fc.time,
        sleep=fc.sleep,
    )
    return api, mgr, fc


def _marker(mgr: PodManager) -> str:
    return mgr.pending_down_path.read_text("utf-8") if mgr.pending_down_path.exists() else ""


@pytest.mark.parametrize(
    "exc",
    [
        httpx.ReadTimeout("timeout"),
        http_error(503),
        RunPodAPIError("RunPod transport error: ConnectError"),
    ],
)
async def test_pod_that_becomes_visible_late_is_found_and_not_duplicated(
    tmp_path: Path, exc: BaseException
) -> None:
    api, mgr, fc = _setup(tmp_path)
    api.visible_after_s = 25.0  # RunPod commits the pod 25 s AFTER the failed response
    api.create_exc_after_create = exc  # type: ignore[assignment]
    with pytest.raises(type(exc)):
        await mgr.up()
    assert api.create_log == ["NVIDIA A40"]  # never fell through to the next GPU
    assert api.pods == {}  # the late pod was found by the re-list loop and terminated
    assert api._pending == []
    assert _marker(mgr) == ""
    assert fc.now >= 20.0  # it really waited across several 10 s re-lists


async def test_cancel_during_inflight_create_keeps_name_marker_and_reap_cleans(
    tmp_path: Path,
) -> None:
    api, mgr, fc = _setup(tmp_path)
    api.create_gate = asyncio.Event()  # request in flight, never answered
    api.commit_on_cancel = True
    api.visible_after_s = 5.0
    task = asyncio.ensure_future(mgr.up())
    for _ in range(50):
        await asyncio.sleep(0)
        if api.create_calls:
            break
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert "name=mw-comfy-" in _marker(mgr)  # kept: the pod may still appear
    assert api.pods == {}
    assert len(api._pending) == 1
    fc.now += 30.0  # the pod becomes visible
    assert len(await mgr.reap(dry_run=False)) == 1
    assert api.pods == {}
    assert _marker(mgr) == ""


async def test_definitive_graphql_rejection_falls_through(tmp_path: Path) -> None:
    api, mgr, _ = _setup(tmp_path)

    real = api.create_pod
    calls = {"n": 0}

    async def create(**kw: object) -> object:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RunPodAPIError("RunPod GraphQL error: bad gpu", definitive=True)
        return await real(**kw)  # type: ignore[arg-type]

    api.create_pod = create  # type: ignore[method-assign]
    session = await mgr.up()
    assert session.gpu_type_id == "NVIDIA RTX A6000"


async def test_successful_up_terminates_other_pods_with_the_same_name(tmp_path: Path) -> None:
    api, mgr, _ = _setup(tmp_path)
    api.twin_on_create = True  # a stray twin with the same exact name appears
    session = await mgr.up()
    assert session.pod_id == "pod_1"
    assert set(api.pods) == {"pod_1", "twin_1"}  # twin_1 is PROTECTED in this config: untouched


async def test_successful_up_terminates_unprotected_same_name_twin(tmp_path: Path) -> None:
    api, mgr, _ = _setup(tmp_path)
    api.twin_on_create = True
    mgr.config = mgr.config.model_copy(update={"protected_pod_ids": frozenset()})
    session = await mgr.up()
    assert set(api.pods) == {session.pod_id}
