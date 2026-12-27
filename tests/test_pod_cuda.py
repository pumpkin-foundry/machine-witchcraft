"""CUDA allow-list: shipped config carries 13.x and the create payload sends it."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from agent.pod import PodConfig
from agent.pod.runpod_api import HttpxRunPodAPI, NoCapacityError

IMAGE = "ghcr.io/x/y@sha256:" + "a" * 64
CONFIG = Path(__file__).resolve().parent.parent / "configs" / "pod.json"


def test_shipped_pod_config_allows_cuda_13() -> None:
    cfg = PodConfig.model_validate(json.loads(CONFIG.read_text()))
    assert "13.0" in cfg.allowed_cuda_versions
    assert "13.2" in cfg.allowed_cuda_versions
    assert "12.4" in cfg.allowed_cuda_versions


async def test_create_payload_carries_allowed_cuda_versions() -> None:
    seen: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"data": {"podFindAndDeployOnDemand": None}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    api = HttpxRunPodAPI(api_key="k-test", client=client)
    try:
        with pytest.raises(NoCapacityError):
            await api.create_pod(
                name="mw-comfy-0123abcd",
                image_name=IMAGE,
                gpu_type_ids=["NVIDIA A40"],
                datacenter_ids=["CA-MTL-1"],
                network_volume_id="vol",
                registry_auth_id="reg",
                container_disk_gb=40,
                ports=["22/tcp"],
                env={"A": "b"},
                allowed_cuda_versions=["12.8", "13.0", "13.2"],
            )
    finally:
        await client.aclose()
    variables = seen[0]["variables"]
    assert isinstance(variables, dict)
    assert variables["input"]["allowedCudaVersions"] == ["12.8", "13.0", "13.2"]
