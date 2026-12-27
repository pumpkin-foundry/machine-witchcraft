"""PM-29: the RunPod API key never appears in exceptions, markers, jsonl, logs or URLs."""

from __future__ import annotations

import logging
import traceback
from pathlib import Path

import httpx
import pytest

from agent.pod import GpuChoice, PodConfig, PodDownFailedError, PodManager
from agent.pod.runpod_api import HttpxRunPodAPI
from tests.pod_fakes import GraphQLServer

SENTINEL = "SENTINEL-key-DO-NOT-LEAK-0123456789"


def _cfg() -> PodConfig:
    return PodConfig(
        image_ref="ghcr.io/rachitgoel89/mw-comfy:abc1234",
        network_volume_id="m4st8dtubr",
        gpu_preferences=[GpuChoice(gpu_type_id="NVIDIA A40", max_price_per_hr=0.69)],
        image_status="accepted",
        registry_auth_id="reg_123",
    )


def _all_text(exc: BaseException) -> str:
    chain = "".join(traceback.format_exception(exc))
    return f"{exc!s}|{exc!r}|{chain}"


def _tree_text(root: Path) -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in root.rglob("*") if p.is_file())


@pytest.mark.parametrize("status", [401, 403, 500, 502])
async def test_http_status_errors_do_not_leak_key(status: int) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, text=f"nope {request.headers.get('authorization')}")

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    api = HttpxRunPodAPI(api_key=SENTINEL, client=client)
    with pytest.raises(RuntimeError) as ei:
        await api.list_pods()
    assert SENTINEL not in _all_text(ei.value)
    assert str(status) in str(ei.value)
    await client.aclose()


async def test_transport_and_graphql_errors_do_not_leak_key() -> None:
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"cannot connect to {request.url} auth={request.headers}")

    client = httpx.AsyncClient(transport=httpx.MockTransport(boom))
    api = HttpxRunPodAPI(api_key=SENTINEL, client=client)
    with pytest.raises(RuntimeError) as ei:
        await api.get_pod("p1")
    assert SENTINEL not in _all_text(ei.value)

    def echo(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"errors": [{"message": f"bad auth {SENTINEL} {request.url}"}]}
        )

    client2 = httpx.AsyncClient(transport=httpx.MockTransport(echo))
    api2 = HttpxRunPodAPI(api_key=SENTINEL, client=client2)
    with pytest.raises(RuntimeError) as ei2:
        await api2.terminate_pod("p1")
    assert SENTINEL not in _all_text(ei2.value)
    await client.aclose()
    await client2.aclose()


async def test_key_only_in_authorization_header_never_in_url(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    server = GraphQLServer()
    client = httpx.AsyncClient(transport=server.transport())
    api = HttpxRunPodAPI(api_key=SENTINEL, client=client)
    mgr = PodManager(_cfg(), api, state_dir=tmp_path, poll_interval_s=0.0, terminate_backoff_s=0.0)

    session = await mgr.up()
    server.terminate_status = 500
    with pytest.raises(PodDownFailedError) as ei:
        await mgr.down(session, reason="operator_down")

    assert server.requests
    for req in server.requests:
        assert SENTINEL not in str(req.url)
        assert req.headers["authorization"] == f"Bearer {SENTINEL}"
    assert SENTINEL not in _all_text(ei.value)
    assert mgr.pending_down_path.exists()
    assert SENTINEL not in _tree_text(tmp_path)  # marker + pod_sessions.jsonl + locks
    assert SENTINEL not in caplog.text
    await client.aclose()
