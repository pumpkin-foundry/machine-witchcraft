"""Tests for agent/image.py — FluxBackend.generate() multi-LoRA stacking.

Covers the graph-chaining engine that replaces the old single-LoRA
use_lora/lora_name/lora_strength params with an ordered ``loras: Sequence
[LoraSpec]`` stack:

- Empty stack: byte-identical to the old use_lora=False output (no node
  injected, no rewiring).
- One-element stack: byte-identical to the old single-LoRA output (node
  "100", rewired to it).
- Multi-element stacks: each LoraLoader node chains from the previous
  node's outputs, with node 30/6 rewired to the LAST node in the chain.
- Duplicate resolved comfy_name across stack entries raises ValueError
  before any submit call happens.
- A pre-existing node at an id this method needs to inject raises
  ValueError naming the collision.
"""

import json
import uuid
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent.image import FluxBackend
from agent.models import ControlNetSpec, DetailRegionSpec, FluxJobSpec, LoraSpec

_MINIMAL_TEMPLATE: dict[str, Any] = {
    "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["11", 0]}},
    "11": {"class_type": "DualCLIPLoader", "inputs": {}},
    "12": {"class_type": "UNETLoader", "inputs": {}},
    "17": {"class_type": "KSampler", "inputs": {"steps": 20}},
    "22": {"class_type": "BasicGuider", "inputs": {"model": ["30", 0], "conditioning": ["26", 0]}},
    "25": {"class_type": "RandomNoise", "inputs": {"noise_seed": 0}},
    "26": {"class_type": "FluxGuidance", "inputs": {"guidance": 3.5}},
    "27": {"class_type": "EmptyLatentImage", "inputs": {"width": 1024, "height": 1024}},
    "30": {"class_type": "ModelSamplingFlux", "inputs": {"model": ["12", 0]}},
    "40": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["11", 0]}},
    "43": {
        "class_type": "FaceDetailer",
        "inputs": {"positive": ["26", 0], "negative": ["40", 0], "denoise": 0.4},
    },
    "44": {
        "class_type": "FaceDetailer",
        "inputs": {"positive": ["26", 0], "negative": ["40", 0], "denoise": 0.4},
    },
    "9": {"class_type": "SaveImage", "inputs": {"images": ["44", 0]}, "outputs": {}},
    "10": {"class_type": "VAELoader", "inputs": {}},
}


def _write_template(tmp_path: Path, template: dict[str, Any] = _MINIMAL_TEMPLATE) -> Path:
    template_path = tmp_path / "flux_api.json"
    template_path.write_text(json.dumps(template))
    return template_path


def _make_spec() -> FluxJobSpec:
    return FluxJobSpec(
        job_id=uuid.uuid4(),
        prompt="a test prompt",
        width=1024,
        height=1024,
        steps=20,
        cfg=3.5,
        seed=42,
    )


def _make_mock_client(captured_workflows: list[dict[str, Any]]) -> MagicMock:
    """Build a mock ComfyUIClient that records the submitted workflow graph."""
    client = MagicMock()

    async def capture_submit(workflow: dict[str, Any]) -> str:
        captured_workflows.append(workflow)
        return "prompt-id-123"

    client.submit = AsyncMock(side_effect=capture_submit)
    client.wait = AsyncMock(
        return_value={"9": {"images": [{"filename": "out.png", "subfolder": "", "type": "output"}]}}
    )
    client.download = AsyncMock(return_value=b"fake-png-bytes")
    client.upload_image = AsyncMock(return_value="mw_poses/mw_uploaded.png")
    return client


@pytest.mark.asyncio
async def test_generate_empty_lora_stack_injects_nothing(tmp_path: Path) -> None:
    """loras=() (the default) must not inject node "100" or rewire anything."""
    captured: list[dict[str, Any]] = []
    client = _make_mock_client(captured)
    backend = FluxBackend(client=client, workflow_path=_write_template(tmp_path))

    await backend.generate(_make_spec(), tmp_path / "out")

    assert "100" not in captured[0]
    assert captured[0]["30"]["inputs"]["model"] == ["12", 0]
    assert captured[0]["6"]["inputs"]["clip"] == ["11", 0]


@pytest.mark.asyncio
async def test_generate_single_lora_matches_legacy_node_shape(tmp_path: Path) -> None:
    """One LoraSpec produces the exact legacy single-LoRA node "100" shape."""
    captured: list[dict[str, Any]] = []
    client = _make_mock_client(captured)
    backend = FluxBackend(client=client, workflow_path=_write_template(tmp_path))

    lora = LoraSpec(lora_name="clover_lora.safetensors", lora_strength=0.85)
    await backend.generate(_make_spec(), tmp_path / "out", loras=[lora])

    node = captured[0]["100"]
    assert node["class_type"] == "LoraLoader"
    assert node["inputs"]["lora_name"] == "clover_lora.safetensors"
    assert node["inputs"]["strength_model"] == 0.85
    assert node["inputs"]["strength_clip"] == 0.85
    assert node["inputs"]["model"] == ["12", 0]
    assert node["inputs"]["clip"] == ["11", 0]
    assert captured[0]["30"]["inputs"]["model"] == ["100", 0]
    assert captured[0]["6"]["inputs"]["clip"] == ["100", 1]


@pytest.mark.asyncio
async def test_generate_two_loras_chains_second_from_first(tmp_path: Path) -> None:
    """Two LoraSpecs: "101" chains from "100"'s outputs, terminals point at "101"."""
    captured: list[dict[str, Any]] = []
    client = _make_mock_client(captured)
    backend = FluxBackend(client=client, workflow_path=_write_template(tmp_path))

    loras = [
        LoraSpec(lora_name="base_identity.safetensors", lora_strength=0.9),
        LoraSpec(lora_name="content_style.safetensors", lora_strength=0.6),
    ]
    await backend.generate(_make_spec(), tmp_path / "out", loras=loras)

    node_100 = captured[0]["100"]
    assert node_100["inputs"]["model"] == ["12", 0]
    assert node_100["inputs"]["clip"] == ["11", 0]
    assert node_100["inputs"]["lora_name"] == "base_identity.safetensors"

    node_101 = captured[0]["101"]
    assert node_101["inputs"]["model"] == ["100", 0]
    assert node_101["inputs"]["clip"] == ["100", 1]
    assert node_101["inputs"]["lora_name"] == "content_style.safetensors"

    # Must point at the LAST node in the chain, not the first.
    assert captured[0]["30"]["inputs"]["model"] == ["101", 0]
    assert captured[0]["6"]["inputs"]["clip"] == ["101", 1]


@pytest.mark.asyncio
async def test_generate_three_loras_chain_walks_correctly(tmp_path: Path) -> None:
    """Three LoraSpecs: walk the chain programmatically and verify each link."""
    captured: list[dict[str, Any]] = []
    client = _make_mock_client(captured)
    backend = FluxBackend(client=client, workflow_path=_write_template(tmp_path))

    loras = [
        LoraSpec(lora_name="first.safetensors"),
        LoraSpec(lora_name="second.safetensors"),
        LoraSpec(lora_name="third.safetensors"),
    ]
    await backend.generate(_make_spec(), tmp_path / "out", loras=loras)

    wf = captured[0]
    node_ids = [str(100 + i) for i in range(len(loras))]

    # First node in the chain pulls from the base loaders.
    first_node = wf[node_ids[0]]
    assert first_node["inputs"]["model"] == ["12", 0]
    assert first_node["inputs"]["clip"] == ["11", 0]

    # Every subsequent node pulls from the previous node's outputs.
    for prev_id, node_id in zip(node_ids, node_ids[1:], strict=False):
        node = wf[node_id]
        assert node["inputs"]["model"] == [prev_id, 0]
        assert node["inputs"]["clip"] == [prev_id, 1]

    # Terminals point at the last node in the chain.
    last_id = node_ids[-1]
    assert wf["30"]["inputs"]["model"] == [last_id, 0]
    assert wf["6"]["inputs"]["clip"] == [last_id, 1]


@pytest.mark.asyncio
async def test_generate_duplicate_comfy_name_raises_before_submit(tmp_path: Path) -> None:
    """Two LoraSpecs resolving to the same comfy_name raise ValueError, no submit."""
    captured: list[dict[str, Any]] = []
    client = _make_mock_client(captured)
    backend = FluxBackend(client=client, workflow_path=_write_template(tmp_path))

    loras = [
        LoraSpec(lora_name="dupe.safetensors", lora_strength=0.9),
        LoraSpec(remote_lora_path="/remote/models/loras/dupe.safetensors"),
    ]

    with pytest.raises(ValueError, match="dupe.safetensors"):
        await backend.generate(_make_spec(), tmp_path / "out", loras=loras)

    client.submit.assert_not_called()
    assert captured == []


@pytest.mark.asyncio
async def test_generate_colliding_node_id_raises(tmp_path: Path) -> None:
    """A workflow template with a pre-existing node "100" raises ValueError."""
    template = dict(_MINIMAL_TEMPLATE)
    template["100"] = {"class_type": "SomeExistingNode", "inputs": {}}
    captured: list[dict[str, Any]] = []
    client = _make_mock_client(captured)
    backend = FluxBackend(client=client, workflow_path=_write_template(tmp_path, template))

    with pytest.raises(ValueError, match="100"):
        await backend.generate(
            _make_spec(), tmp_path / "out", loras=[LoraSpec(lora_name="anything.safetensors")]
        )

    client.submit.assert_not_called()
    assert captured == []


# --- controlnet ------------------------------------------------------------


@pytest.mark.asyncio
async def test_generate_controlnet_none_is_byte_identical_to_no_controlnet_support(
    tmp_path: Path,
) -> None:
    """controlnet=None must not call upload_image, inject no 200-219 node,
    and produce a graph byte-identical to a build with no ControlNet
    support at all -- this is the regression gate for Phase 1.
    """
    captured: list[dict[str, Any]] = []
    client = _make_mock_client(captured)
    backend = FluxBackend(client=client, workflow_path=_write_template(tmp_path))

    await backend.generate(_make_spec(), tmp_path / "out")

    submitted = captured[0]
    assert not any(f"{n}" in submitted for n in range(200, 220))
    assert submitted["22"]["inputs"]["conditioning"] == ["26", 0]
    client.upload_image.assert_not_awaited()

    # Sidecar must have no "controlnet" key at all when controlnet=None.
    sidecar_paths = list((tmp_path / "out").glob("*.json"))
    assert len(sidecar_paths) == 1
    sidecar = json.loads(sidecar_paths[0].read_text())
    assert "controlnet" not in sidecar


@pytest.mark.asyncio
async def test_generate_controlnet_with_image_name_skips_upload(tmp_path: Path) -> None:
    captured: list[dict[str, Any]] = []
    client = _make_mock_client(captured)
    backend = FluxBackend(client=client, workflow_path=_write_template(tmp_path))

    cn = ControlNetSpec(
        control_net_name="union_pro.safetensors", image_name="mw_poses/preexisting.png"
    )
    await backend.generate(_make_spec(), tmp_path / "out", controlnet=cn)

    client.upload_image.assert_not_awaited()
    assert captured[0]["200"]["inputs"]["image"] == "mw_poses/preexisting.png"


@pytest.mark.asyncio
async def test_generate_controlnet_with_image_path_uploads_and_uses_result(tmp_path: Path) -> None:
    captured: list[dict[str, Any]] = []
    client = _make_mock_client(captured)
    backend = FluxBackend(client=client, workflow_path=_write_template(tmp_path))

    local_path = tmp_path / "skeleton.png"
    local_path.write_bytes(b"fake-png")
    cn = ControlNetSpec(control_net_name="union_pro.safetensors", image_path=local_path)
    await backend.generate(_make_spec(), tmp_path / "out", controlnet=cn)

    client.upload_image.assert_awaited_once_with(local_path)
    assert captured[0]["200"]["inputs"]["image"] == "mw_poses/mw_uploaded.png"


@pytest.mark.asyncio
async def test_generate_controlnet_upload_failure_propagates_before_submit(tmp_path: Path) -> None:
    captured: list[dict[str, Any]] = []
    client = _make_mock_client(captured)
    client.upload_image = AsyncMock(side_effect=RuntimeError("pod unreachable"))
    backend = FluxBackend(client=client, workflow_path=_write_template(tmp_path))

    local_path = tmp_path / "skeleton.png"
    local_path.write_bytes(b"fake-png")
    cn = ControlNetSpec(control_net_name="union_pro.safetensors", image_path=local_path)

    with pytest.raises(RuntimeError, match="pod unreachable"):
        await backend.generate(_make_spec(), tmp_path / "out", controlnet=cn)

    client.submit.assert_not_called()


@pytest.mark.asyncio
async def test_generate_controlnet_sidecar_records_resolved_image_name(tmp_path: Path) -> None:
    captured: list[dict[str, Any]] = []
    client = _make_mock_client(captured)
    backend = FluxBackend(client=client, workflow_path=_write_template(tmp_path))

    cn = ControlNetSpec(
        control_net_name="union_pro.safetensors", image_name="mw_poses/preexisting.png"
    )
    spec = _make_spec()
    await backend.generate(spec, tmp_path / "out", controlnet=cn)

    sidecar_path = tmp_path / "out" / f"{spec.job_id}.json"
    sidecar = json.loads(sidecar_path.read_text())
    assert sidecar["controlnet"]["resolved_image_name"] == "mw_poses/preexisting.png"
    assert sidecar["controlnet"]["control_net_name"] == "union_pro.safetensors"


@pytest.mark.asyncio
async def test_generate_controlnet_does_not_rewire_facedetailer(tmp_path: Path) -> None:
    """Downstream regression guard mirroring the graph-level test in
    tests/test_workflow_graph.py -- proves nothing in FluxBackend.generate()
    re-rewires nodes 43/44 after apply_controlnet() runs.
    """
    captured: list[dict[str, Any]] = []
    client = _make_mock_client(captured)
    backend = FluxBackend(client=client, workflow_path=_write_template(tmp_path))

    cn = ControlNetSpec(
        control_net_name="union_pro.safetensors", image_name="mw_poses/preexisting.png"
    )
    await backend.generate(_make_spec(), tmp_path / "out", controlnet=cn)

    submitted = captured[0]
    assert submitted["43"]["inputs"]["positive"] == ["26", 0]
    assert submitted["44"]["inputs"]["positive"] == ["26", 0]


# --- detail_regions ----------------------------------------------------------


def _make_region(**overrides: object) -> DetailRegionSpec:
    defaults: dict[str, object] = {
        "text": "bare bronzed skin, no clothing",
        "bbox": (0.25, 0.25, 0.5, 0.5),
        "denoise": 0.75,
    }
    defaults.update(overrides)
    return DetailRegionSpec(**defaults)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_generate_detail_regions_empty_is_byte_identical(tmp_path: Path) -> None:
    """detail_regions=() (the default) must not inject any 250-299 node and
    must produce a submitted graph byte-identical to a build with no
    detail-region support at all -- the regression gate for Phase 2.
    """
    captured_baseline: list[dict[str, Any]] = []
    client_baseline = _make_mock_client(captured_baseline)
    backend_baseline = FluxBackend(client=client_baseline, workflow_path=_write_template(tmp_path))
    await backend_baseline.generate(_make_spec(), tmp_path / "out_baseline")

    captured: list[dict[str, Any]] = []
    client = _make_mock_client(captured)
    backend = FluxBackend(client=client, workflow_path=_write_template(tmp_path))
    await backend.generate(_make_spec(), tmp_path / "out")

    assert json.dumps(captured[0], sort_keys=True) == json.dumps(
        captured_baseline[0], sort_keys=True
    )
    assert not any(f"{n}" in captured[0] for n in range(250, 350))


@pytest.mark.asyncio
async def test_generate_detail_regions_empty_sidecar_has_no_key(tmp_path: Path) -> None:
    captured: list[dict[str, Any]] = []
    client = _make_mock_client(captured)
    backend = FluxBackend(client=client, workflow_path=_write_template(tmp_path))
    spec = _make_spec()

    await backend.generate(spec, tmp_path / "out")

    sidecar_path = tmp_path / "out" / f"{spec.job_id}.json"
    sidecar = json.loads(sidecar_path.read_text())
    assert "detail_regions" not in sidecar


@pytest.mark.asyncio
async def test_generate_one_detail_region_injects_chain_and_rewires_node_9(
    tmp_path: Path,
) -> None:
    captured: list[dict[str, Any]] = []
    client = _make_mock_client(captured)
    backend = FluxBackend(client=client, workflow_path=_write_template(tmp_path))
    spec = _make_spec()
    region = _make_region()

    await backend.generate(spec, tmp_path / "out", detail_regions=[region])

    submitted = captured[0]
    assert all(f"{n}" in submitted for n in range(250, 264))
    assert submitted["9"]["inputs"]["images"] == ["263", 0]
    assert submitted["250"]["inputs"]["image"] == ["44", 0]

    sidecar_path = tmp_path / "out" / f"{spec.job_id}.json"
    sidecar = json.loads(sidecar_path.read_text())
    assert len(sidecar["detail_regions"]) == 1
    round_tripped = DetailRegionSpec.model_validate(sidecar["detail_regions"][0])
    assert round_tripped == region


@pytest.mark.asyncio
async def test_generate_detail_regions_width_height_propagate_to_node_250_and_27(
    tmp_path: Path,
) -> None:
    """The canvas-agreement contract (spec section 4.1, and section 7.3 of
    the crop-and-stitch refinement spec): the width/height
    apply_detail_regions() receives must match what patch_scalars() writes
    to node "27" -- asserted here, the only layer that can see both. The
    injected ImageCrop's rect must lie within those bounds (it is a crop
    rect, not the canvas size, so it is asserted as a bound, not equality).
    """
    captured: list[dict[str, Any]] = []
    client = _make_mock_client(captured)
    backend = FluxBackend(client=client, workflow_path=_write_template(tmp_path))
    spec = FluxJobSpec(
        job_id=uuid.uuid4(),
        prompt="a test prompt",
        width=832,
        height=1136,
        steps=20,
        cfg=3.5,
        seed=42,
    )

    await backend.generate(spec, tmp_path / "out", detail_regions=[_make_region()])

    submitted = captured[0]
    crop_inputs = submitted["250"]["inputs"]
    assert crop_inputs["x"] >= 0
    assert crop_inputs["y"] >= 0
    assert crop_inputs["x"] + crop_inputs["width"] <= 832
    assert crop_inputs["y"] + crop_inputs["height"] <= 1136
    assert submitted["27"]["inputs"]["width"] == 832
    assert submitted["27"]["inputs"]["height"] == 1136


@pytest.mark.asyncio
async def test_generate_six_detail_regions_raises_and_never_submits(tmp_path: Path) -> None:
    """A cap that fails after the pod starts working is not a cap."""
    captured: list[dict[str, Any]] = []
    client = _make_mock_client(captured)
    backend = FluxBackend(client=client, workflow_path=_write_template(tmp_path))
    regions = [_make_region() for _ in range(6)]

    with pytest.raises(ValueError, match="exceeding the cap"):
        await backend.generate(_make_spec(), tmp_path / "out", detail_regions=regions)

    client.submit.assert_not_called()
    assert captured == []


@pytest.mark.asyncio
async def test_generate_detail_regions_does_not_touch_facedetailer(tmp_path: Path) -> None:
    """Downstream regression guard mirroring the graph-level test in
    tests/test_workflow_graph.py -- proves FluxBackend.generate() does not
    re-rewire nodes 43/44 after apply_detail_regions() runs.
    """
    captured: list[dict[str, Any]] = []
    client = _make_mock_client(captured)
    backend = FluxBackend(client=client, workflow_path=_write_template(tmp_path))

    await backend.generate(_make_spec(), tmp_path / "out", detail_regions=[_make_region()])

    submitted = captured[0]
    assert submitted["43"]["inputs"]["positive"] == ["26", 0]
    assert submitted["44"]["inputs"]["positive"] == ["26", 0]


# --- base_image (staged flow, Phase 3) --------------------------------------


@pytest.mark.asyncio
async def test_generate_base_image_none_is_byte_identical(tmp_path: Path) -> None:
    """base_image=None (the default) must not call upload_image, inject no
    node 220, and produce a graph byte-identical to a build with no
    staged-flow support at all -- the regression gate for Phase 3.
    """
    captured_baseline: list[dict[str, Any]] = []
    client_baseline = _make_mock_client(captured_baseline)
    backend_baseline = FluxBackend(client=client_baseline, workflow_path=_write_template(tmp_path))
    await backend_baseline.generate(_make_spec(), tmp_path / "out_baseline")

    captured: list[dict[str, Any]] = []
    client = _make_mock_client(captured)
    backend = FluxBackend(client=client, workflow_path=_write_template(tmp_path))
    await backend.generate(_make_spec(), tmp_path / "out")

    assert json.dumps(captured[0], sort_keys=True) == json.dumps(
        captured_baseline[0], sort_keys=True
    )
    assert "220" not in captured[0]
    client.upload_image.assert_not_awaited()

    sidecar_paths = list((tmp_path / "out").glob("*.json"))
    assert len(sidecar_paths) == 1
    sidecar = json.loads(sidecar_paths[0].read_text())
    assert "base_image" not in sidecar


@pytest.mark.asyncio
async def test_generate_base_image_without_detail_regions_raises(tmp_path: Path) -> None:
    """base_image with an empty detail_regions is a ValueError -- it would
    submit a job whose entire output is a verbatim copy of its input, a
    pod-billing no-op that looks like success.
    """
    captured: list[dict[str, Any]] = []
    client = _make_mock_client(captured)
    backend = FluxBackend(client=client, workflow_path=_write_template(tmp_path))

    local_path = tmp_path / "base.png"
    local_path.write_bytes(b"fake-png")

    with pytest.raises(ValueError, match="detail_regions"):
        await backend.generate(_make_spec(), tmp_path / "out", base_image=local_path)

    client.submit.assert_not_called()
    client.upload_image.assert_not_awaited()


@pytest.mark.asyncio
async def test_generate_base_image_uploads_and_wires_node_220_before_regions(
    tmp_path: Path,
) -> None:
    captured: list[dict[str, Any]] = []
    client = _make_mock_client(captured)
    client.upload_image = AsyncMock(return_value="mw_poses/mw_base_uploaded.png")
    backend = FluxBackend(client=client, workflow_path=_write_template(tmp_path))

    local_path = tmp_path / "base.png"
    from PIL import Image as PILImage

    PILImage.new("RGB", (1024, 1024)).save(local_path)
    region = _make_region()

    await backend.generate(
        _make_spec(), tmp_path / "out", detail_regions=[region], base_image=local_path
    )

    client.upload_image.assert_awaited_once_with(local_path)
    submitted = captured[0]
    assert submitted["220"]["inputs"]["image"] == "mw_poses/mw_base_uploaded.png"
    # Ordering contract: region 0's ImageCrop must read from node 220, not
    # from the base chain's own detailer output.
    assert submitted["250"]["inputs"]["image"] == ["220", 0]


@pytest.mark.asyncio
async def test_generate_base_image_sidecar_records_provenance(tmp_path: Path) -> None:
    captured: list[dict[str, Any]] = []
    client = _make_mock_client(captured)
    client.upload_image = AsyncMock(return_value="mw_poses/mw_base_uploaded.png")
    backend = FluxBackend(client=client, workflow_path=_write_template(tmp_path))

    local_path = tmp_path / "base.png"
    from PIL import Image as PILImage

    PILImage.new("RGB", (1024, 1024)).save(local_path)
    spec = _make_spec()

    await backend.generate(
        spec, tmp_path / "out", detail_regions=[_make_region()], base_image=local_path
    )

    sidecar_path = tmp_path / "out" / f"{spec.job_id}.json"
    sidecar = json.loads(sidecar_path.read_text())
    assert sidecar["base_image"] == str(local_path)
    assert sidecar["base_image_resolved_name"] == "mw_poses/mw_base_uploaded.png"


@pytest.mark.asyncio
async def test_generate_base_image_with_controlnet_logs_warning_not_fatal(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """base_image + controlnet is legal but pointless (ControlNet
    conditions the base chain, which apply_base_image() prunes away
    entirely) -- a WARNING, not a raise, since a harmless leftover key in
    a copied config should not be fatal.
    """
    captured: list[dict[str, Any]] = []
    client = _make_mock_client(captured)
    client.upload_image = AsyncMock(return_value="mw_poses/mw_base_uploaded.png")
    backend = FluxBackend(client=client, workflow_path=_write_template(tmp_path))

    local_path = tmp_path / "base.png"
    from PIL import Image as PILImage

    PILImage.new("RGB", (1024, 1024)).save(local_path)
    cn = ControlNetSpec(
        control_net_name="union_pro.safetensors", image_name="mw_poses/preexisting.png"
    )

    with caplog.at_level("WARNING"):
        await backend.generate(
            _make_spec(),
            tmp_path / "out",
            controlnet=cn,
            detail_regions=[_make_region()],
            base_image=local_path,
        )

    assert any("pointless" in r.message or "no-op" in r.message for r in caplog.records)


@pytest.mark.asyncio
async def test_generate_staged_canvas_uses_base_image_size_not_spec(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """STAGED-CANVAS HAZARD regression pin (spec section 18.5, item 4).

    A staged job's base_image is 768x1152 while spec.width/height say
    1024x1024 -- a real, confirmed-live mismatch (see docs/superpowers/
    specs/2026-09-16-clothing-segmentation-regions.md section 18). The
    detail-region geometry passed into apply_detail_regions() must be
    computed against the BASE IMAGE's actual 768x1152 canvas, not the
    mismatched 1024x1024 spec dimensions -- asserted here via the injected
    ImageCrop node's rect, which must lie within 768x1152 and specifically
    must NOT fit inside the (wrong) 1024x1024 bound with room the true
    canvas would not have (i.e. it must actually reflect 768 width, not
    1024).
    """
    from PIL import Image as PILImage

    captured: list[dict[str, Any]] = []
    client = _make_mock_client(captured)
    client.upload_image = AsyncMock(return_value="mw_poses/mw_base_uploaded.png")
    backend = FluxBackend(client=client, workflow_path=_write_template(tmp_path))

    local_path = tmp_path / "base.png"
    PILImage.new("RGB", (768, 1152)).save(local_path)

    spec = FluxJobSpec(
        job_id=uuid.uuid4(),
        prompt="a test prompt",
        width=1024,
        height=1024,
        steps=20,
        cfg=3.5,
        seed=42,
    )
    region = _make_region()

    with caplog.at_level("WARNING"):
        await backend.generate(
            spec, tmp_path / "out", detail_regions=[region], base_image=local_path
        )

    submitted = captured[0]
    crop_inputs = submitted["250"]["inputs"]
    assert crop_inputs["x"] >= 0
    assert crop_inputs["y"] >= 0
    # The load-bearing assertions: the crop rect must fit inside the base
    # image's REAL 768x1152 canvas, not the mismatched 1024x1024 spec.
    assert crop_inputs["x"] + crop_inputs["width"] <= 768
    assert crop_inputs["y"] + crop_inputs["height"] <= 1152

    # And it must be computed EXACTLY for that canvas, not merely happen to
    # fit inside it by coincidence -- pin the exact rect a correct 768x1152
    # computation produces, and prove it differs from what the (buggy)
    # 1024x1024 spec-driven computation would have produced.
    from agent.workflow_graph import _region_crop_geometry, _region_rect

    correct_rect = _region_rect(region.bbox, 768, 1152, region.grow_mask_by)
    correct_crop = _region_crop_geometry(
        correct_rect, 768, 1152, region.crop_padding, region.target_size, region.feather
    )
    buggy_rect = _region_rect(region.bbox, 1024, 1024, region.grow_mask_by)
    buggy_crop = _region_crop_geometry(
        buggy_rect, 1024, 1024, region.crop_padding, region.target_size, region.feather
    )
    assert (correct_crop.crop_x, correct_crop.crop_y) != (buggy_crop.crop_x, buggy_crop.crop_y)
    assert (crop_inputs["x"], crop_inputs["y"]) == (correct_crop.crop_x, correct_crop.crop_y)
    assert (crop_inputs["width"], crop_inputs["height"]) == (
        correct_crop.crop_w,
        correct_crop.crop_h,
    )
    assert any("768" in r.message and "1152" in r.message for r in caplog.records)


@pytest.mark.asyncio
async def test_generate_staged_canvas_equal_dims_logs_no_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """When base_image's actual size matches spec.width/height exactly,
    no canvas-mismatch warning should fire -- nothing currently pins the
    equal-dimensions (no-warning) branch.
    """
    from PIL import Image as PILImage

    captured: list[dict[str, Any]] = []
    client = _make_mock_client(captured)
    client.upload_image = AsyncMock(return_value="mw_poses/mw_base_uploaded.png")
    backend = FluxBackend(client=client, workflow_path=_write_template(tmp_path))

    local_path = tmp_path / "base.png"
    PILImage.new("RGB", (1024, 1024)).save(local_path)

    with caplog.at_level("WARNING"):
        await backend.generate(
            _make_spec(), tmp_path / "out", detail_regions=[_make_region()], base_image=local_path
        )

    assert not any("spec.width/height are inert" in r.message for r in caplog.records)


@pytest.mark.asyncio
async def test_generate_base_image_corrupt_raises_before_upload(tmp_path: Path) -> None:
    """A corrupt/non-image base_image must raise PIL.UnidentifiedImageError
    and must NOT have triggered an upload -- pairs with the reordering fix
    that moved PIL.Image.open() before self.client.upload_image().
    """
    from PIL import UnidentifiedImageError

    captured: list[dict[str, Any]] = []
    client = _make_mock_client(captured)
    backend = FluxBackend(client=client, workflow_path=_write_template(tmp_path))

    local_path = tmp_path / "base.png"
    local_path.write_bytes(b"not-a-png")

    with pytest.raises(UnidentifiedImageError):
        await backend.generate(
            _make_spec(), tmp_path / "out", detail_regions=[_make_region()], base_image=local_path
        )

    client.upload_image.assert_not_awaited()
    client.submit.assert_not_called()


@pytest.mark.asyncio
async def test_generate_staged_canvas_honors_exif_orientation(tmp_path: Path) -> None:
    """A base image saved with EXIF orientation tag 6 (90-degree rotation)
    must have its canvas resolved from the EXIF-corrected size (what
    ComfyUI's LoadImage node actually loads via exif_transpose()), not the
    raw on-disk pixel size -- otherwise width/height would be silently
    swapped relative to the canvas ComfyUI renders against.
    """
    from PIL import Image as PILImage

    from agent.workflow_graph import _region_crop_geometry, _region_rect

    captured: list[dict[str, Any]] = []
    client = _make_mock_client(captured)
    client.upload_image = AsyncMock(return_value="mw_poses/mw_base_uploaded.png")
    backend = FluxBackend(client=client, workflow_path=_write_template(tmp_path))

    local_path = tmp_path / "base.jpg"
    raw_image = PILImage.new("RGB", (768, 1152))
    exif = raw_image.getexif()
    exif[0x0112] = 6  # Orientation tag: rotate 90 CW to display correctly.
    raw_image.save(local_path, "jpeg", exif=exif)

    region = _make_region()
    spec = _make_spec()

    await backend.generate(spec, tmp_path / "out", detail_regions=[region], base_image=local_path)

    # After exif_transpose(), the displayed/corrected canvas is 1152x768
    # (swapped from the raw 768x1152 stored pixels).
    correct_rect = _region_rect(region.bbox, 1152, 768, region.grow_mask_by)
    correct_crop = _region_crop_geometry(
        correct_rect, 1152, 768, region.crop_padding, region.target_size, region.feather
    )

    submitted = captured[0]
    crop_inputs = submitted["250"]["inputs"]
    assert (crop_inputs["x"], crop_inputs["y"]) == (correct_crop.crop_x, correct_crop.crop_y)
    assert (crop_inputs["width"], crop_inputs["height"]) == (
        correct_crop.crop_w,
        correct_crop.crop_h,
    )

    sidecar_path = tmp_path / "out" / f"{spec.job_id}.json"
    sidecar = json.loads(sidecar_path.read_text())
    assert (sidecar["canvas_width"], sidecar["canvas_height"]) == (1152, 768)


@pytest.mark.asyncio
async def test_generate_staged_canvas_non_png_base_image(tmp_path: Path) -> None:
    """The crop-rect-matches-canvas behavior must hold regardless of image
    format/mode -- pin it against a grayscale ("L" mode) base image, not
    just the RGB PNGs the other staged-canvas tests use.
    """
    from PIL import Image as PILImage

    from agent.workflow_graph import _region_crop_geometry, _region_rect

    captured: list[dict[str, Any]] = []
    client = _make_mock_client(captured)
    client.upload_image = AsyncMock(return_value="mw_poses/mw_base_uploaded.png")
    backend = FluxBackend(client=client, workflow_path=_write_template(tmp_path))

    local_path = tmp_path / "base.webp"
    PILImage.new("L", (768, 1152)).save(local_path, "webp")

    region = _make_region()
    spec = _make_spec()

    await backend.generate(spec, tmp_path / "out", detail_regions=[region], base_image=local_path)

    correct_rect = _region_rect(region.bbox, 768, 1152, region.grow_mask_by)
    correct_crop = _region_crop_geometry(
        correct_rect, 768, 1152, region.crop_padding, region.target_size, region.feather
    )

    submitted = captured[0]
    crop_inputs = submitted["250"]["inputs"]
    assert (crop_inputs["x"], crop_inputs["y"]) == (correct_crop.crop_x, correct_crop.crop_y)
    assert (crop_inputs["width"], crop_inputs["height"]) == (
        correct_crop.crop_w,
        correct_crop.crop_h,
    )
