"""H4: only immutable image pins are accepted; the shipped config must be a digest pin."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from agent.pod import GpuChoice, PodConfig, PodManager
from agent.pod.models import validate_image_ref
from tests.pod_fakes import FaultyAPI

REPO = Path(__file__).resolve().parent.parent
DIGEST = "ghcr.io/rachitgoel89/mw-comfy@sha256:" + "a" * 64


@pytest.mark.parametrize(
    "ref",
    [
        DIGEST,
        "ghcr.io/rachitgoel89/mw-comfy:abc1234",
        "ghcr.io/rachitgoel89/mw-comfy:" + "0123456789abcdef" * 2 + "01234567",  # 40 hex
    ],
)
def test_validate_image_ref_accepts_immutable_pins(ref: str) -> None:
    assert validate_image_ref(ref) == ref


@pytest.mark.parametrize(
    "ref",
    [
        "ghcr.io/rachitgoel89/mw-comfy:unpinned-placeholder",
        "ghcr.io/rachitgoel89/mw-comfy:latest",
        "ghcr.io/rachitgoel89/mw-comfy:v1.2",
        "ghcr.io/rachitgoel89/mw-comfy",
        "ghcr.io/rachitgoel89/mw-comfy:abc12",  # too short to be a SHA
        "ghcr.io/rachitgoel89/mw-comfy@sha256:" + "a" * 63,
        "ghcr.io/rachitgoel89/mw-comfy@sha256:" + "G" * 64,
        "ghcr.io/rachitgoel89/mw-comfy@sha1:" + "a" * 40,
    ],
)
def test_validate_image_ref_rejects_floating_and_placeholder_refs(ref: str) -> None:
    with pytest.raises(ValueError, match="pinned"):
        validate_image_ref(ref)


def test_shipped_pod_config_is_a_digest_pin_with_provisional_note() -> None:
    raw = json.loads((REPO / "configs" / "pod.json").read_text(encoding="utf-8"))
    cfg = PodConfig.model_validate(raw)
    assert "@sha256:" in cfg.image_ref
    assert cfg.provisional_note is not None
    assert "UNVERIFIED" in cfg.provisional_note


def test_pod_config_rejects_placeholder() -> None:
    with pytest.raises(ValidationError, match="pinned"):
        PodConfig(
            image_ref="ghcr.io/rachitgoel89/mw-comfy:unpinned-placeholder",
            network_volume_id="m4st8dtubr",
            gpu_preferences=[GpuChoice(gpu_type_id="NVIDIA A40", max_price_per_hr=0.69)],
            image_status="accepted",
            registry_auth_id="reg_123",
        )


async def test_up_refuses_placeholder_before_calling_the_api(tmp_path: Path) -> None:
    # model_construct bypasses field validation: up() must still refuse on its own.
    cfg = PodConfig.model_construct(
        **PodConfig(
            image_ref=DIGEST,
            network_volume_id="m4st8dtubr",
            gpu_preferences=[GpuChoice(gpu_type_id="NVIDIA A40", max_price_per_hr=0.69)],
            image_status="accepted",
            registry_auth_id="reg_123",
        ).model_dump()
        | {"image_ref": "ghcr.io/rachitgoel89/mw-comfy:unpinned-placeholder"}
    )
    api = FaultyAPI()
    with pytest.raises(ValueError, match="pinned"):
        await PodManager(cfg, api, state_dir=tmp_path).up()
    assert api.calls == []
