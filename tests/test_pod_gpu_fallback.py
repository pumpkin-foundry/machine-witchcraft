"""H2/M1/M3: GPU type matching, price ceiling fail-closed, Q6 fallback order, adoption anchors."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest

from agent.pod import GpuChoice, PodConfig, PodManager, PriceCeilingExceededError, RemotePod
from agent.pod.manager import PodSpecMismatchError
from agent.pod.runpod_api import HttpxRunPodAPI, NoCapacityError
from tests.pod_fakes import FakeClock, FaultyAPI, GraphQLServer, gpu_pod_json

IMAGE = "ghcr.io/rachitgoel89/mw-comfy:abc1234"


def _cfg() -> PodConfig:
    return PodConfig(
        image_ref=IMAGE,
        network_volume_id="m4st8dtubr",
        gpu_preferences=[
            GpuChoice(gpu_type_id="NVIDIA A40", max_price_per_hr=0.69),
            GpuChoice(gpu_type_id="NVIDIA RTX A6000", max_price_per_hr=0.79),
            GpuChoice(gpu_type_id="NVIDIA L40S", max_price_per_hr=0.99),
        ],
        protected_pod_ids=frozenset({"train_pod_1"}),
        image_status="accepted",
        registry_auth_id="reg_123",
    )


def _mgr(api: object, tmp_path: Path) -> PodManager:
    fc = FakeClock()
    return PodManager(
        _cfg(),
        api,  # type: ignore[arg-type]
        state_dir=tmp_path,
        poll_interval_s=1.0,
        terminate_backoff_s=0.0,
        clock=fc.time,
        sleep=fc.sleep,
    )


async def test_fallback_order_a40_then_a6000_then_l40s(tmp_path: Path) -> None:
    api = FaultyAPI()
    api.capacity = {"NVIDIA L40S"}
    session = await _mgr(api, tmp_path).up()
    assert api.create_log == ["NVIDIA A40", "NVIDIA RTX A6000", "NVIDIA L40S"]
    assert session.gpu_type_id == "NVIDIA L40S"
    assert len(api.pods) == 1


async def test_all_choices_without_capacity_raises_with_tried_and_leaves_no_pod(
    tmp_path: Path,
) -> None:
    api = FaultyAPI()
    api.capacity = set()
    with pytest.raises(NoCapacityError) as ei:
        await _mgr(api, tmp_path).up()
    assert ei.value.tried == ["NVIDIA A40", "NVIDIA RTX A6000", "NVIDIA L40S"]
    assert api.pods == {}


async def test_price_ceiling_uses_requested_type_id_not_highest_ceiling(tmp_path: Path) -> None:
    api = FaultyAPI()
    # RTX A6000 ceiling is 0.79; 0.85 is under L40S's 0.99 but must still be rejected for it.
    api.cost_by_gpu = {"NVIDIA A40": 0.80, "NVIDIA RTX A6000": 0.85, "NVIDIA L40S": 0.90}
    session = await _mgr(api, tmp_path).up()
    assert api.create_log == ["NVIDIA A40", "NVIDIA RTX A6000", "NVIDIA L40S"]
    assert session.gpu_type_id == "NVIDIA L40S"
    assert [p for p in api.pods] == ["pod_3"]  # the two over-ceiling pods were terminated


async def test_every_choice_over_ceiling_raises_and_leaves_no_pod(tmp_path: Path) -> None:
    api = FaultyAPI()
    api.cost = 5.0
    with pytest.raises(PriceCeilingExceededError):
        await _mgr(api, tmp_path).up()
    assert api.pods == {}


async def test_unmatchable_gpu_fails_closed_and_terminates(tmp_path: Path) -> None:
    api = FaultyAPI()
    api.report_gpu = None  # API never tells us the GPU type id
    with pytest.raises(PodSpecMismatchError):
        await _mgr(api, tmp_path).up()
    assert api.pods == {}
    assert api.create_log == ["NVIDIA A40"]  # no fall-through to other choices


async def test_wrong_gpu_type_fails_closed(tmp_path: Path) -> None:
    api = FaultyAPI()
    api.report_gpu = "NVIDIA H100 80GB HBM3"
    with pytest.raises(PodSpecMismatchError):
        await _mgr(api, tmp_path).up()
    assert api.pods == {}


async def test_missing_cost_after_first_get_pod_terminates(tmp_path: Path) -> None:
    api = FaultyAPI()
    api.hide_cost = True
    with pytest.raises(PodSpecMismatchError, match="costPerHr"):
        await _mgr(api, tmp_path).up()
    assert api.pods == {}


async def test_ambiguous_create_never_falls_through_to_the_next_gpu(tmp_path: Path) -> None:
    api = FaultyAPI()
    api.create_exc_after_create = httpx.ReadTimeout("timeout")  # pod IS created
    with pytest.raises(httpx.ReadTimeout):
        await _mgr(api, tmp_path).up()
    assert api.create_log == ["NVIDIA A40"]  # exactly ONE create
    assert api.pods == {}


async def test_failed_sweep_stops_fallback_instead_of_duplicating(tmp_path: Path) -> None:
    api = FaultyAPI()
    api.create_exc_after_create = httpx.ReadTimeout("timeout")
    api.list_exc = RuntimeError("list down")  # cannot sweep
    with pytest.raises(httpx.ReadTimeout):
        await _mgr(api, tmp_path).up()
    assert api.create_log == ["NVIDIA A40"]  # NOT retried on the next GPU
    assert len(api.pods) == 1  # left for reap, marker retained
    assert "name=mw-comfy-" in (tmp_path / "pending_down").read_text()


# --- adoption --------------------------------------------------------------------------


def _remote(**kw: object) -> RemotePod:
    base: dict[str, object] = {
        "pod_id": "adopt1",
        "name": "mw-comfy-aaaa1111",
        "desired_status": "RUNNING",
        "image_ref": IMAGE,
        "network_volume_id": "m4st8dtubr",
        "gpu_type_id": "NVIDIA A40",
        "cost_per_hr": 0.44,
        "public_ip": "1.2.3.4",
        "ssh_port": 22,
        "created_at": datetime.now(UTC) - timedelta(minutes=5),
    }
    base.update(kw)
    return RemotePod(**base)  # type: ignore[arg-type]


async def test_adoption_stores_pods_real_deadline_anchored_on_created_at(tmp_path: Path) -> None:
    created = datetime.now(UTC) - timedelta(minutes=30)
    api = FaultyAPI()
    api.pods["adopt1"] = _remote(created_at=created)
    session = await _mgr(api, tmp_path).up()
    assert session.pod_id == "adopt1"
    # cap 3.0 / max(0.44, worst 0.99) * 3600 = 10909s after createdAt (NOT now + 10909)
    assert session.deadline_epoch == int(created.timestamp()) + 10909


@pytest.mark.parametrize(
    "override",
    [
        {"created_at": None},  # anchor unknown
        {"cost_per_hr": None},
        {"gpu_type_id": None},
        {"gpu_type_id": "NVIDIA H100 80GB HBM3"},
        {"cost_per_hr": 0.95},  # over A40 ceiling
        {"created_at": datetime.now(UTC) - timedelta(hours=3)},  # budget nearly gone
    ],
)
async def test_unsafe_pods_are_not_adopted(tmp_path: Path, override: dict[str, object]) -> None:
    api = FaultyAPI()
    api.pods["adopt1"] = _remote(**override)
    session = await _mgr(api, tmp_path).up()
    assert session.pod_id != "adopt1"
    assert "adopt1" not in api.pods  # terminated, replaced


# --- real API shape --------------------------------------------------------------------


async def test_graphql_create_no_capacity_body_raises_no_capacity_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "errors": [
                    {
                        "message": "There are no longer any instances available with the requested specifications."
                    }
                ],
                "data": {"podFindAndDeployOnDemand": None},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    api = HttpxRunPodAPI(api_key="k-test", client=client)
    with pytest.raises(NoCapacityError):
        await api.create_pod(
            name="mw-comfy-0123abcd",
            image_name=IMAGE,
            gpu_type_ids=["NVIDIA A40"],
            datacenter_ids=["CA-MTL-1"],
            network_volume_id="m4st8dtubr",
            registry_auth_id="reg",
            container_disk_gb=40,
            ports=["22/tcp"],
            env={"A": "b"},
        )
    await client.aclose()


async def test_graphql_schema_rejecting_optional_field_is_dropped_and_retried() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        query = json.loads(request.content)["query"]
        seen.append(query)
        if "createdAt" in query:
            return httpx.Response(
                200,
                json={"errors": [{"message": 'Cannot query field "createdAt" on type "Pod".'}]},
            )
        return httpx.Response(
            200, json={"data": {"myself": {"pods": [gpu_pod_json(created_at=None)]}}}
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    api = HttpxRunPodAPI(api_key="k-test", client=client)
    pods = await api.list_pods()
    assert pods[0].created_at is None
    assert pods[0].gpu_type_id == "NVIDIA A40"
    await api.list_pods()
    assert "createdAt" not in seen[-1]  # field dropped and remembered
    assert sum("createdAt" in q for q in seen) == 1
    await client.aclose()


async def test_full_flow_over_graphql_server_with_realistic_gpu_pod(tmp_path: Path) -> None:
    server = GraphQLServer()
    client = httpx.AsyncClient(transport=server.transport())
    api = HttpxRunPodAPI(api_key="k-test", client=client)
    fc = FakeClock()
    mgr = PodManager(
        _cfg(), api, state_dir=tmp_path, poll_interval_s=1.0, clock=fc.time, sleep=fc.sleep
    )
    session = await mgr.up()
    assert session.gpu_type_id == "NVIDIA A40"
    assert server.created[0]["gpuTypeId"] == "NVIDIA A40"
    assert server.created[0]["dataCenterId"] == "CA-MTL-1"
    await mgr.down(session, reason="done")
    assert server.pods == {}
    await client.aclose()
