"""HIGH-2: a pod killed mid-boot must not trigger the next GPU nor a 900 s wait."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent.pod import GpuChoice, PodConfig, PodManager
from tests.pod_fakes import FakeClock, FaultyAPI


def _mgr(api: FaultyAPI, tmp_path: Path, fc: FakeClock) -> PodManager:
    cfg = PodConfig(
        image_ref="ghcr.io/rachitgoel89/mw-comfy:abc1234",
        network_volume_id="m4st8dtubr",
        gpu_preferences=[
            GpuChoice(gpu_type_id="NVIDIA A40", max_price_per_hr=0.69),
            GpuChoice(gpu_type_id="NVIDIA RTX A6000", max_price_per_hr=0.79),
        ],
        image_status="accepted",
        registry_auth_id="reg_123",
    )
    return PodManager(
        cfg,
        api,
        state_dir=tmp_path,
        poll_interval_s=1.0,
        terminate_backoff_s=0.0,
        clock=fc.time,
        sleep=fc.sleep,
    )


async def test_pod_removed_mid_boot_raises_vanished_after_exactly_one_create(
    tmp_path: Path,
) -> None:
    from agent.pod.manager import PodVanishedError

    fc = FakeClock()
    api = FaultyAPI()
    api.running = False

    def kill_on_second_poll(n: int) -> BaseException | None:
        if n == 2:
            api.pods.pop("pod_1", None)  # reaped / deleted from the dashboard
        return None

    api.get_pod_exc = kill_on_second_poll
    with pytest.raises(PodVanishedError):
        await _mgr(api, tmp_path, fc).up()
    assert api.create_log == ["NVIDIA A40"]  # no next GPU
    assert fc.now < 60  # did not wait out the 900 s boot timeout
    assert api.pods == {}


@pytest.mark.parametrize("status", ["TERMINATED", "EXITED"])
async def test_terminal_status_mid_boot_raises_vanished(tmp_path: Path, status: str) -> None:
    from agent.pod.manager import PodVanishedError

    fc = FakeClock()
    api = FaultyAPI()
    api.running = False

    def flip(n: int) -> BaseException | None:
        if n >= 2 and "pod_1" in api.pods:
            api.pods["pod_1"] = api.pods["pod_1"].model_copy(update={"desired_status": status})
        return None

    api.get_pod_exc = flip
    with pytest.raises(PodVanishedError):
        await _mgr(api, tmp_path, fc).up()
    assert api.create_log == ["NVIDIA A40"]
    assert fc.now < 60
