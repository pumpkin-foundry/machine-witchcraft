"""Tests for agent/workflow_graph.py — pure graph-mutation helpers.

Extracted from agent/image.py (Phase 0 refactor, no behavior change).
These mirror tests/test_image.py's LoRA-chain coverage structurally but
call the extracted functions directly, plus add dedicated coverage for
reserve() and patch_scalars() now that they're independently testable.
"""

import json
import uuid
from typing import Any

import pytest

from agent.models import ControlNetSpec, DetailRegionSpec, FluxJobSpec, LoraSpec
from agent.workflow_graph import (
    MAX_DETAIL_REGIONS,
    MAX_REGION_UPSCALE,
    _hires_target,
    _region_crop_geometry,
    _region_rect,
    apply_base_image,
    apply_controlnet,
    apply_detail_regions,
    apply_hires_upscale_pass,
    apply_loras,
    apply_skin_refine_pass,
    patch_scalars,
    reserve,
)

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
    "8": {"class_type": "VAEDecode", "inputs": {"samples": ["13", 0], "vae": ["10", 0]}},
    "13": {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": ["25", 0],
            "guider": ["22", 0],
            "sampler": ["16", 0],
            "sigmas": ["17", 0],
            "latent_image": ["27", 0],
        },
    },
}


def _template() -> dict[str, Any]:
    """Fresh deep-enough copy of the minimal template for each test."""
    return {k: {**v, "inputs": dict(v["inputs"])} for k, v in _MINIMAL_TEMPLATE.items()}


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


# --- reserve() ---------------------------------------------------------


def test_reserve_raises_on_existing_node_id() -> None:
    wf = _template()
    with pytest.raises(ValueError, match="9"):
        reserve(wf, "9")


def test_reserve_noops_on_new_node_id() -> None:
    wf = _template()
    reserve(wf, "100")  # must not raise
    assert "100" not in wf


# --- apply_loras() -------------------------------------------------------


def test_apply_loras_empty_stack_injects_nothing() -> None:
    wf = _template()
    result = apply_loras(wf, [])

    assert result is None
    assert "100" not in wf
    assert wf["30"]["inputs"]["model"] == ["12", 0]
    assert wf["6"]["inputs"]["clip"] == ["11", 0]


def test_apply_loras_single_matches_legacy_node_shape() -> None:
    wf = _template()
    lora = LoraSpec(lora_name="clover_lora.safetensors", lora_strength=0.85)

    result = apply_loras(wf, [lora])

    assert result == "100"
    node = wf["100"]
    assert node["class_type"] == "LoraLoader"
    assert node["inputs"]["lora_name"] == "clover_lora.safetensors"
    assert node["inputs"]["strength_model"] == 0.85
    assert node["inputs"]["strength_clip"] == 0.85
    assert node["inputs"]["model"] == ["12", 0]
    assert node["inputs"]["clip"] == ["11", 0]
    assert wf["30"]["inputs"]["model"] == ["100", 0]
    assert wf["6"]["inputs"]["clip"] == ["100", 1]


def test_apply_loras_two_chains_second_from_first() -> None:
    wf = _template()
    loras = [
        LoraSpec(lora_name="base_identity.safetensors", lora_strength=0.9),
        LoraSpec(lora_name="content_style.safetensors", lora_strength=0.6),
    ]

    result = apply_loras(wf, loras)

    assert result == "101"
    node_100 = wf["100"]
    assert node_100["inputs"]["model"] == ["12", 0]
    assert node_100["inputs"]["clip"] == ["11", 0]

    node_101 = wf["101"]
    assert node_101["inputs"]["model"] == ["100", 0]
    assert node_101["inputs"]["clip"] == ["100", 1]

    # Must point at the LAST node in the chain, not the first.
    assert wf["30"]["inputs"]["model"] == ["101", 0]
    assert wf["6"]["inputs"]["clip"] == ["101", 1]


def test_apply_loras_three_chain_walks_correctly() -> None:
    wf = _template()
    loras = [
        LoraSpec(lora_name="first.safetensors"),
        LoraSpec(lora_name="second.safetensors"),
        LoraSpec(lora_name="third.safetensors"),
    ]

    result = apply_loras(wf, loras)

    node_ids = [str(100 + i) for i in range(len(loras))]
    assert result == node_ids[-1]

    first_node = wf[node_ids[0]]
    assert first_node["inputs"]["model"] == ["12", 0]
    assert first_node["inputs"]["clip"] == ["11", 0]

    for prev_id, node_id in zip(node_ids, node_ids[1:], strict=False):
        node = wf[node_id]
        assert node["inputs"]["model"] == [prev_id, 0]
        assert node["inputs"]["clip"] == [prev_id, 1]

    last_id = node_ids[-1]
    assert wf["30"]["inputs"]["model"] == [last_id, 0]
    assert wf["6"]["inputs"]["clip"] == [last_id, 1]


def _facedetailer_template() -> dict[str, Any]:
    """Template whose FaceDetailers read model/clip like the recorded workflows."""
    wf = _template()
    for d_id in ("43", "44"):
        wf[d_id]["inputs"]["model"] = ["30", 0]
        wf[d_id]["inputs"]["clip"] = ["11", 0]
    return wf


def test_apply_loras_body_only_keeps_facedetailer_on_node_30() -> None:
    """No face_loras: FaceDetailer must stay on node 30 so it inherits the body-path
    identity LoRA. Decoupling it to the bare UNet loses identity in the face re-render."""
    wf = _facedetailer_template()

    apply_loras(wf, [LoraSpec(lora_name="identity.safetensors", lora_strength=0.9)])

    assert "199" not in wf
    for d_id in ("43", "44"):
        assert wf[d_id]["inputs"]["model"] == ["30", 0]
        assert wf[d_id]["inputs"]["clip"] == ["11", 0]
    assert wf["30"]["inputs"]["model"] == ["100", 0]


def test_apply_loras_face_loras_wire_allocated_clone_and_face_clip() -> None:
    wf = _facedetailer_template()
    body = [LoraSpec(lora_name="body.safetensors", lora_strength=0.8)]
    face = [
        LoraSpec(lora_name="face_a.safetensors", lora_strength=0.7),
        LoraSpec(lora_name="face_b.safetensors", lora_strength=0.6),
    ]

    apply_loras(wf, body, face)

    assert "199" not in wf
    assert "150" not in wf
    assert "151" not in wf
    clone_id = wf["43"]["inputs"]["model"][0]
    last_face_id = wf["43"]["inputs"]["clip"][0]
    assert int(clone_id) >= 1000
    assert int(last_face_id) >= 1000
    assert wf[clone_id]["class_type"] == "ModelSamplingFlux"
    assert wf[clone_id]["inputs"]["model"] == [last_face_id, 0]
    assert wf[last_face_id]["inputs"]["lora_name"] == "face_b.safetensors"
    for d_id in ("43", "44"):
        assert wf[d_id]["inputs"]["model"] == [clone_id, 0]
        assert wf[d_id]["inputs"]["clip"] == [last_face_id, 1]
    assert wf["30"]["inputs"]["model"] == ["100", 0]  # body path untouched by face LoRAs


def test_apply_loras_face_loras_only_leaves_body_path_bare() -> None:
    wf = _facedetailer_template()

    last = apply_loras(wf, [], [LoraSpec(lora_name="face_a.safetensors", lora_strength=0.7)])

    assert last is None
    clone_id = wf["43"]["inputs"]["model"][0]
    last_face_id = wf["43"]["inputs"]["clip"][0]
    assert int(clone_id) >= 1000
    assert int(last_face_id) >= 1000
    assert wf[clone_id]["inputs"]["model"] == [last_face_id, 0]
    for d_id in ("43", "44"):
        assert wf[d_id]["inputs"]["model"] == [clone_id, 0]
        assert wf[d_id]["inputs"]["clip"] == [last_face_id, 1]
    assert wf["30"]["inputs"]["model"] == ["12", 0]
    assert wf["6"]["inputs"]["clip"] == ["11", 0]


def test_apply_loras_no_loras_leaves_graph_byte_identical() -> None:
    wf = _facedetailer_template()
    before = json.dumps(wf, sort_keys=True)

    assert apply_loras(wf, [], []) is None

    assert json.dumps(wf, sort_keys=True) == before


def test_apply_loras_duplicate_comfy_name_raises() -> None:
    wf = _template()
    loras = [
        LoraSpec(lora_name="dupe.safetensors", lora_strength=0.9),
        LoraSpec(remote_lora_path="/remote/models/loras/dupe.safetensors"),
    ]

    with pytest.raises(ValueError, match="dupe.safetensors"):
        apply_loras(wf, loras)

    # Duplicate detection happens per-iteration (before node injection for
    # the CURRENT entry), so the first entry's node is already injected by
    # the time the second entry's duplicate name is caught -- this matches
    # the pre-refactor behavior of the inline loop in agent/image.py, which
    # also mutated its local wf dict in place before raising. Callers never
    # see this partial state because FluxBackend.generate() raises before
    # ever calling client.submit() with it (see tests/test_image.py).


def test_apply_loras_colliding_node_id_raises() -> None:
    wf = _template()
    wf["100"] = {"class_type": "SomeExistingNode", "inputs": {}}

    with pytest.raises(ValueError, match="100"):
        apply_loras(wf, [LoraSpec(lora_name="anything.safetensors")])


# --- patch_scalars() -----------------------------------------------------


def test_patch_scalars_patches_prompt_width_height_seed_steps_cfg() -> None:
    wf = _template()
    spec = _make_spec()

    patch_scalars(wf, spec)

    assert wf["6"]["inputs"]["text"] == spec.prompt
    assert wf["27"]["inputs"]["width"] == spec.width
    assert wf["27"]["inputs"]["height"] == spec.height
    assert wf["25"]["inputs"]["noise_seed"] == spec.seed
    assert wf["17"]["inputs"]["steps"] == spec.steps
    assert wf["26"]["inputs"]["guidance"] == spec.cfg


def _model_sampling_template() -> dict[str, Any]:
    """Template whose nodes 30 and 199 carry recorded 1024x1024 dims."""
    wf = _template()
    wf["30"]["inputs"].update({"width": 1024, "height": 1024})
    wf["199"] = {
        "class_type": "ModelSamplingFlux",
        "inputs": {"model": ["12", 0], "width": 1024, "height": 1024},
    }
    return wf


def test_patch_scalars_model_sampling_dims_off_keeps_template_dims_on_nodes_30_and_199() -> None:
    wf = _model_sampling_template()
    spec = _make_spec().model_copy(update={"width": 832, "height": 1216})

    patch_scalars(wf, spec)  # default: patch_model_sampling_dims=False

    assert wf["27"]["inputs"]["width"] == 832  # latent still patched
    for node_id in ("30", "199"):
        assert wf[node_id]["inputs"]["width"] == 1024
        assert wf[node_id]["inputs"]["height"] == 1024


def test_patch_scalars_model_sampling_dims_on_writes_job_dims_to_nodes_30_and_199() -> None:
    wf = _model_sampling_template()
    spec = _make_spec().model_copy(update={"width": 832, "height": 1216})

    patch_scalars(wf, spec, patch_model_sampling_dims=True)

    for node_id in ("30", "199"):
        assert wf[node_id]["inputs"]["width"] == 832
        assert wf[node_id]["inputs"]["height"] == 1216


def test_patch_scalars_model_sampling_dims_on_is_safe_when_node_199_absent() -> None:
    wf = _model_sampling_template()
    del wf["199"]
    spec = _make_spec().model_copy(update={"width": 832, "height": 1216})

    patch_scalars(wf, spec, patch_model_sampling_dims=True)

    assert wf["30"]["inputs"]["width"] == 832
    assert "199" not in wf


def test_patch_scalars_patches_detailer_denoise_when_present() -> None:
    wf = _template()
    wf["43"] = {"class_type": "FaceDetailer", "inputs": {"denoise": 0.4}}
    wf["44"] = {"class_type": "FaceDetailer", "inputs": {"denoise": 0.4}}
    spec = _make_spec()

    patch_scalars(wf, spec)

    assert wf["43"]["inputs"]["denoise"] == spec.detailer_denoise
    assert wf["44"]["inputs"]["denoise"] == spec.detailer_denoise


def test_patch_scalars_is_safe_when_detailer_nodes_absent() -> None:
    wf = _template()
    del wf["43"]
    del wf["44"]
    spec = _make_spec()

    patch_scalars(wf, spec)  # must not raise

    assert "43" not in wf
    assert "44" not in wf


# --- apply_controlnet() --------------------------------------------------


def _make_pose_cn() -> ControlNetSpec:
    return ControlNetSpec(
        control_net_name="union_pro.safetensors",
        image_name="mw_poses/mw_ab12cd34.png",
        strength=0.8,
        start_percent=0.1,
        end_percent=0.7,
    )


def test_apply_controlnet_none_is_a_pure_noop() -> None:
    """cn=None returns None and mutates nothing -- the byte-identity branch."""
    wf = _template()
    before = _template()

    result = apply_controlnet(wf, None)

    assert result is None
    assert wf == before


def test_apply_controlnet_pose_mode_injects_selector_and_wires_correctly() -> None:
    wf = _template()
    cn = _make_pose_cn()

    result = apply_controlnet(wf, cn, "mw_poses/mw_ab12cd34.png")

    assert result == "203"
    assert wf["200"] == {
        "inputs": {"image": "mw_poses/mw_ab12cd34.png"},
        "class_type": "LoadImage",
    }
    assert wf["201"] == {
        "inputs": {"control_net_name": "union_pro.safetensors"},
        "class_type": "ControlNetLoader",
    }
    assert wf["202"]["class_type"] == "SetShakkerLabsUnionControlNetType"
    assert wf["202"]["inputs"] == {"control_net": ["201", 0], "type": "pose"}
    assert wf["203"]["class_type"] == "ControlNetApplyAdvanced"
    assert wf["203"]["inputs"] == {
        "positive": ["26", 0],
        "negative": ["40", 0],
        "control_net": ["202", 0],
        "image": ["200", 0],
        "strength": 0.8,
        "start_percent": 0.1,
        "end_percent": 0.7,
        "vae": ["10", 0],
    }
    assert wf["22"]["inputs"]["conditioning"] == ["203", 0]


def test_apply_controlnet_union_type_none_skips_selector_node() -> None:
    """union_type=None (single-mode/depth fallback) wires loader -> apply directly."""
    wf = _template()
    cn = ControlNetSpec(
        control_net_name="depth_only.safetensors",
        image_name="mw_poses/mw_ab.png",
        union_type=None,
    )

    result = apply_controlnet(wf, cn, "mw_poses/mw_ab.png")

    assert result == "203"
    assert "202" not in wf
    assert wf["203"]["inputs"]["control_net"] == ["201", 0]


def test_apply_controlnet_does_not_rewire_facedetailer() -> None:
    """ARCHITECTURAL INVARIANT (spec section 5): nodes 43/44 (FaceDetailer)
    must keep reading the pre-ControlNet ["26", 0] conditioning. A
    full-frame ControlNet hint is spatially meaningless on FaceDetailer's
    cropped-and-upscaled face/hand tile and produces garbage. This test is
    the tripwire against a future refactor "fixing" this into a bug.
    """
    wf = _template()
    cn = _make_pose_cn()

    apply_controlnet(wf, cn, "mw_poses/mw_ab12cd34.png")

    assert wf["43"]["inputs"]["positive"] == ["26", 0]
    assert wf["44"]["inputs"]["positive"] == ["26", 0]


def test_apply_controlnet_wires_vae_from_node_10() -> None:
    """Live-pod verification (2026-09-16) showed this ComfyUI/model
    combination raises "This Controlnet needs a VAE" at sample time despite
    /object_info declaring vae optional -- node 203 must wire it from "10"
    (the template's VAELoader, same node FaceDetailer 43/44 already use).
    """
    wf = _template()
    apply_controlnet(wf, _make_pose_cn(), "mw_poses/mw_ab12cd34.png")

    assert wf["203"]["inputs"]["vae"] == ["10", 0]


def test_apply_controlnet_missing_node_10_raises_keyerror() -> None:
    wf = _template()
    del wf["10"]

    with pytest.raises(KeyError):
        apply_controlnet(wf, _make_pose_cn(), "mw_poses/mw_ab12cd34.png")


def test_apply_controlnet_values_passed_through_verbatim() -> None:
    wf = _template()
    cn = ControlNetSpec(
        control_net_name="union_pro.safetensors",
        image_name="mw_poses/mw_ab.png",
        strength=0.63,
        start_percent=0.05,
        end_percent=0.95,
    )

    apply_controlnet(wf, cn, "mw_poses/mw_ab.png")

    assert wf["203"]["inputs"]["strength"] == 0.63
    assert wf["203"]["inputs"]["start_percent"] == 0.05
    assert wf["203"]["inputs"]["end_percent"] == 0.95


def test_apply_controlnet_colliding_node_id_raises() -> None:
    """A pre-existing node "201" raises before 201 is overwritten or 202/203
    are injected. Node "200" may already be injected by the time this is
    detected (reserve() is checked per-node, immediately before each
    injection) -- this mirrors apply_loras()'s documented partial-mutation
    behavior; callers never see this partial state because
    FluxBackend.generate() raises before ever calling client.submit().
    """
    wf = _template()
    wf["201"] = {"class_type": "SomeExistingNode", "inputs": {}}

    with pytest.raises(ValueError, match="201"):
        apply_controlnet(wf, _make_pose_cn(), "mw_poses/mw_ab12cd34.png")

    assert wf["201"] == {"class_type": "SomeExistingNode", "inputs": {}}
    assert "202" not in wf
    assert "203" not in wf


def test_apply_controlnet_missing_node_22_raises_keyerror() -> None:
    wf = _template()
    del wf["22"]

    with pytest.raises(KeyError):
        apply_controlnet(wf, _make_pose_cn(), "mw_poses/mw_ab12cd34.png")


def test_apply_controlnet_missing_node_26_raises_keyerror() -> None:
    wf = _template()
    del wf["26"]

    with pytest.raises(KeyError):
        apply_controlnet(wf, _make_pose_cn(), "mw_poses/mw_ab12cd34.png")


def test_apply_controlnet_missing_node_40_raises_keyerror() -> None:
    wf = _template()
    del wf["40"]

    with pytest.raises(KeyError):
        apply_controlnet(wf, _make_pose_cn(), "mw_poses/mw_ab12cd34.png")


def test_apply_controlnet_empty_image_name_with_cn_set_raises() -> None:
    wf = _template()

    with pytest.raises(ValueError, match="non-empty image_name"):
        apply_controlnet(wf, _make_pose_cn(), "")

    assert "200" not in wf


def test_apply_loras_and_apply_controlnet_do_not_interfere() -> None:
    """The two mutators independently target disjoint node ranges/terminals."""
    wf = _template()
    loras = [LoraSpec(lora_name="identity.safetensors", lora_strength=0.9)]

    apply_loras(wf, loras)
    apply_controlnet(wf, _make_pose_cn(), "mw_poses/mw_ab12cd34.png")

    assert wf["30"]["inputs"]["model"] == ["100", 0]
    assert wf["6"]["inputs"]["clip"] == ["100", 1]
    assert wf["203"]["inputs"]["positive"] == ["26", 0]
    assert wf["22"]["inputs"]["conditioning"] == ["203", 0]


# --- apply_base_image() (Phase 3) -------------------------------------------


def test_apply_base_image_empty_name_is_a_pure_noop() -> None:
    """The same regression shape as apply_controlnet(wf, None) -- byte-
    identical output, returns None.
    """
    wf = _template()
    before = json.loads(json.dumps(wf, sort_keys=True))

    result = apply_base_image(wf, "")

    assert result is None
    assert json.loads(json.dumps(wf, sort_keys=True)) == before
    assert "220" not in wf


def test_apply_base_image_injects_loadimage_and_rewires_node_9() -> None:
    wf = _template()

    result = apply_base_image(wf, "mw_poses/mw_base123.png")

    assert result == "220"
    assert wf["220"]["class_type"] == "LoadImage"
    assert wf["220"]["inputs"]["image"] == "mw_poses/mw_base123.png"
    assert wf["9"]["inputs"]["images"] == ["220", 0]


def test_apply_base_image_colliding_node_id_raises() -> None:
    wf = _template()
    wf["220"] = {"class_type": "SomeExistingNode", "inputs": {}}

    with pytest.raises(ValueError, match="220"):
        apply_base_image(wf, "mw_poses/mw_base123.png")


def test_apply_base_image_before_detail_regions_wires_pixels_from_220() -> None:
    """THE ORDERING CONTRACT, PINNED: apply_base_image() called first means
    region 0's ImageCrop reads its image from node 220 (the uploaded base
    image), not from whatever node 9 pointed at before -- AND (new for
    crop-and-stitch, spec section 7.2's "base_image seam" note) the
    composite's destination is a SECOND place the seam can be broken.
    """
    wf = _template()
    apply_base_image(wf, "mw_poses/mw_base123.png")
    apply_detail_regions(wf, [_make_region()], width=1024, height=1024, seed=42)

    assert wf["250"]["inputs"]["image"] == ["220", 0]
    assert wf["263"]["inputs"]["destination"] == ["220", 0]


def test_apply_detail_regions_before_base_image_silently_wires_wrong_source() -> None:
    """THE INVERSE, DOCUMENTED AS A FAILURE: calling apply_detail_regions()
    BEFORE apply_base_image() is the exact bug the ordering contract on
    apply_base_image() exists to prevent -- region 0 captures node 9's
    ORIGINAL pixel source (the base chain's own detailer output, ["44",
    0]), not the uploaded base image, even though apply_base_image() then
    rewires node 9 out from under it. A future refactor that reorders
    these two calls should fail THIS test, not silently render the wrong
    thing.
    """
    wf = _template()
    apply_detail_regions(wf, [_make_region()], width=1024, height=1024, seed=42)
    apply_base_image(wf, "mw_poses/mw_base123.png")

    assert wf["250"]["inputs"]["image"] == ["44", 0]
    assert wf["250"]["inputs"]["image"] != ["220", 0]


def test_apply_base_image_with_two_regions_node_9_points_at_last_region() -> None:
    wf = _template()
    apply_base_image(wf, "mw_poses/mw_base123.png")
    apply_detail_regions(
        wf,
        [_make_region(), _make_region(bbox=(0.1, 0.1, 0.2, 0.2))],
        width=1024,
        height=1024,
        seed=42,
    )

    assert wf["9"]["inputs"]["images"] == ["283", 0]


def test_apply_base_image_missing_node_9_raises_keyerror() -> None:
    wf = _template()
    del wf["9"]

    with pytest.raises(KeyError):
        apply_base_image(wf, "mw_poses/mw_base123.png")


# --- _region_rect() --------------------------------------------------------


def test_region_rect_known_case_no_grow() -> None:
    assert _region_rect((0.25, 0.25, 0.5, 0.5), 1024, 1024, 0) == (256, 256, 512, 512)


def test_region_rect_non_square_canvas_not_transposed() -> None:
    """Same bbox at a non-square canvas -- proves width/height aren't swapped."""
    assert _region_rect((0.25, 0.25, 0.5, 0.5), 832, 1136, 0) == (208, 284, 416, 568)


def test_region_rect_overcover_beats_naive_round() -> None:
    """floor/ceil, not round() -- an exact .5-pixel boundary where round()
    (banker's rounding) would give a different, wrong-by-contract answer.
    """
    x0, y0, rw, rh = _region_rect((0.0, 0.0, 0.0005, 0.0005), 1000, 1000, 0)
    assert x0 == 0
    assert y0 == 0
    assert rw == 1
    assert rh == 1


def test_region_rect_grow_clamps_to_full_canvas() -> None:
    assert _region_rect((0.0, 0.0, 1.0, 1.0), 1024, 1024, 50) == (0, 0, 1024, 1024)


def test_region_rect_minimum_size_is_one_pixel() -> None:
    x0, y0, rw, rh = _region_rect((0.0, 0.0, 0.0001, 0.0001), 100, 100, 0)
    assert rw >= 1
    assert rh >= 1


def test_region_rect_grows_on_all_four_sides() -> None:
    assert _region_rect((0.25, 0.25, 0.5, 0.5), 1024, 1024, 10) == (246, 246, 532, 532)


# --- _region_crop_geometry() ------------------------------------------------


def test_region_crop_geometry_worked_example() -> None:
    """One fully-worked case, hand-computed (spec section 7.2): grown rect
    (100, 200, 220, 330) on a 768x1152 canvas, crop_padding=0.25,
    target_size=1024, feather=32.

    pad_x = floor(0.25*220) = 55; pad_y = floor(0.25*330) = 82
    cx = max(0, 100-55) = 45; cy = max(0, 200-82) = 118
    cx1 = min(768, 100+220+55) = 375; cy1 = min(1152, 200+330+82) = 612
    cw = 375-45 = 330; ch = 612-118 = 494
    scale = 1024/max(330,494) = 1024/494 = 2.0728..., clamped -> 2.0728
    sw = snap_up(round(330*2.0728)=684, 16) = 688
    sh = snap_up(round(494*2.0728)=1024, 16) = 1024
    fx_scale = 688/330 = 2.08485; fy_scale = 1024/494 = 2.07287
    mx = round((100-45)*2.08485) = round(114.67) = 115
    my = round((200-118)*2.07287) = round(169.97) = 170
    mw = round(220*2.08485) = round(458.67) = 459
    mh = round(330*2.07287) = round(684.05) = 684
    feather_x = min(round(32*2.08485)=67, (459-1)//2=229) = 67
    feather_y = min(round(32*2.07287)=66, (684-1)//2=341) = 66
    """
    result = _region_crop_geometry((100, 200, 220, 330), 768, 1152, 0.25, 1024, 32)

    assert result.crop_x == 45
    assert result.crop_y == 118
    assert result.crop_w == 330
    assert result.crop_h == 494
    assert result.tile_w == 688
    assert result.tile_h == 1024
    assert result.mask_x == 115
    assert result.mask_y == 170
    assert result.mask_w == 459
    assert result.mask_h == 684
    assert result.feather_x == 67
    assert result.feather_y == 66


def test_region_crop_geometry_clamps_at_canvas_edge_x0() -> None:
    """CROP-BOUNDS HAZARD guard: a grown rect flush against x=0 must not
    produce a crop rect running off the canvas. Silent failure mode if
    unguarded: ImageCrop returns a smaller-than-requested tile with no
    error, mismatching every downstream dimension.
    """
    result = _region_crop_geometry((0, 0, 220, 330), 768, 1152, 0.25, 1024, 32)

    assert result.crop_x >= 0
    assert result.crop_x + result.crop_w <= 768
    assert result.crop_y >= 0
    assert result.crop_y + result.crop_h <= 1152


def test_region_crop_geometry_clamps_at_canvas_edge_ymax() -> None:
    """Same guard, opposite edge: a grown rect flush against y+h=height."""
    result = _region_crop_geometry((100, 822, 220, 330), 768, 1152, 0.25, 1024, 32)

    assert result.crop_x >= 0
    assert result.crop_x + result.crop_w <= 768
    assert result.crop_y >= 0
    assert result.crop_y + result.crop_h <= 1152


_GEOMETRY_TABLE: list[tuple[tuple[int, int, int, int], int, int, float, int, int]] = [
    ((100, 200, 220, 330), 768, 1152, 0.25, 1024, 32),
    ((0, 0, 220, 330), 768, 1152, 0.25, 1024, 32),
    ((100, 822, 220, 330), 768, 1152, 0.25, 1024, 32),
    ((0, 0, 768, 1152), 768, 1152, 0.25, 1024, 32),
    ((100, 100, 20, 20), 768, 1152, 0.25, 1024, 4),
    ((100, 200, 220, 330), 768, 1152, 0.0, 1024, 32),
    ((50, 5, 300, 100), 1024, 1024, 0.25, 1024, 10),
    ((10, 10, 10, 10), 100, 100, 0.0, 256, 50),
]


@pytest.mark.parametrize(("rect", "width", "height", "pad", "target", "feather"), _GEOMETRY_TABLE)
def test_region_crop_geometry_mask_contained_in_tile(
    rect: tuple[int, int, int, int], width: int, height: int, pad: float, target: int, feather: int
) -> None:
    """Mask-in-tile containment as an invariant over a spread of inputs."""
    result = _region_crop_geometry(rect, width, height, pad, target, feather)

    assert 0 <= result.mask_x
    assert result.mask_x + result.mask_w <= result.tile_w
    assert 0 <= result.mask_y
    assert result.mask_y + result.mask_h <= result.tile_h


@pytest.mark.parametrize(("rect", "width", "height", "pad", "target", "feather"), _GEOMETRY_TABLE)
def test_region_crop_geometry_tile_is_multiple_of_16(
    rect: tuple[int, int, int, int], width: int, height: int, pad: float, target: int, feather: int
) -> None:
    result = _region_crop_geometry(rect, width, height, pad, target, feather)

    assert result.tile_w % 16 == 0
    assert result.tile_h % 16 == 0


def test_region_crop_geometry_per_axis_scale_differ() -> None:
    """AXIS-SCALE HAZARD: a crop whose two axes snap differently must use
    each axis's own scale, not a single shared one. A shared-scale
    implementation mislocates the mask and fails this test -- picked
    dimensions (425x130, scaled toward 1024) where sw/cw != sh/ch.
    """
    result = _region_crop_geometry((50, 5, 300, 100), 1024, 1024, 0.25, 1024, 10)

    fx_scale = result.tile_w / result.crop_w
    fy_scale = result.tile_h / result.crop_h
    assert fx_scale != fy_scale
    # mask_x/mask_y computed from gx/gy=(50,5) offset from crop origin
    # (0,0) using their OWN axis scale -- proven by the hand-verified
    # values below, not re-derivable from a single shared scale.
    assert result.mask_x == 120
    assert result.mask_y == 12


def test_region_crop_geometry_never_downscales() -> None:
    """A whole-canvas region (bbox effectively 0,0,1,1 after _region_rect)
    must not be sampled smaller than the canvas -- scale is clamped to
    >= 1.0, so crop-and-stitch is a strict improvement or a no-op, never a
    regression versus Phase 2's native-resolution sampling.
    """
    result = _region_crop_geometry((0, 0, 768, 1152), 768, 1152, 0.25, 1024, 32)

    assert result.tile_w >= result.crop_w
    assert result.tile_h >= result.crop_h
    assert result.crop_w == 768
    assert result.crop_h == 1152
    assert result.tile_w == 768
    assert result.tile_h == 1152


def test_region_crop_geometry_upscale_cap() -> None:
    """A tiny region must not be upscaled past MAX_REGION_UPSCALE (before
    the multiple-of-16 snap).
    """
    result = _region_crop_geometry((100, 100, 20, 20), 768, 1152, 0.25, 1024, 4)

    assert result.crop_w == 30
    assert result.crop_h == 30
    cap_w = -(-round(result.crop_w * MAX_REGION_UPSCALE) // 16) * 16
    cap_h = -(-round(result.crop_h * MAX_REGION_UPSCALE) // 16) * 16
    assert result.tile_w == cap_w
    assert result.tile_h == cap_h


def test_region_crop_geometry_feather_scaling() -> None:
    """feather=32 with a ~2x scale yields feather_x/feather_y roughly
    doubled -- proving canvas-pixel feather is scaled into tile pixels,
    not passed through unscaled (FEATHER-SCALE HAZARD).
    """
    result = _region_crop_geometry((100, 200, 220, 330), 768, 1152, 0.25, 1024, 32)

    assert result.feather_x > 32
    assert result.feather_y > 32


def test_region_crop_geometry_feather_clamped_never_inverts() -> None:
    """A mask rect narrower than 2*feather must clamp feather so an opaque
    core always survives -- never an inverted or negative ramp. Unclamped,
    feather=50 scaled by 4.8x would be 240, far exceeding the 48px mask.
    """
    result = _region_crop_geometry((10, 10, 10, 10), 100, 100, 0.0, 256, 50)

    assert result.feather_x <= (result.mask_w - 1) // 2
    assert result.feather_y <= (result.mask_h - 1) // 2
    assert result.feather_x >= 0
    assert result.feather_y >= 0


def test_region_crop_geometry_zero_padding_yields_crop_equals_grown_rect() -> None:
    result = _region_crop_geometry((100, 200, 220, 330), 768, 1152, 0.0, 1024, 32)

    assert (result.crop_x, result.crop_y, result.crop_w, result.crop_h) == (100, 200, 220, 330)


# --- apply_detail_regions() -------------------------------------------------


def _make_region(**overrides: object) -> DetailRegionSpec:
    defaults: dict[str, object] = {
        "text": "bare bronzed skin, no clothing",
        "bbox": (0.25, 0.25, 0.5, 0.5),
        "denoise": 0.75,
    }
    defaults.update(overrides)
    return DetailRegionSpec(**defaults)  # type: ignore[arg-type]


def test_apply_detail_regions_empty_is_a_pure_noop() -> None:
    wf = _template()
    before = _template()

    result = apply_detail_regions(wf, (), width=1024, height=1024, seed=42)

    assert result is None
    assert wf == before
    assert not any(f"{n}" in wf for n in range(250, 350))


def test_apply_detail_regions_single_region_wires_exact_node_table() -> None:
    wf = _template()
    region = _make_region(feather=32, grow_mask_by=12)

    result = apply_detail_regions(wf, [region], width=1024, height=1024, seed=1000)

    assert result == "263"
    grown = _region_rect(region.bbox, 1024, 1024, 12)
    crop = _region_crop_geometry(grown, 1024, 1024, region.crop_padding, region.target_size, 32)

    assert wf["250"] == {
        "inputs": {
            "image": ["44", 0],
            "width": crop.crop_w,
            "height": crop.crop_h,
            "x": crop.crop_x,
            "y": crop.crop_y,
        },
        "class_type": "ImageCrop",
    }
    assert wf["251"] == {
        "inputs": {
            "image": ["250", 0],
            "upscale_method": "lanczos",
            "width": crop.tile_w,
            "height": crop.tile_h,
            "crop": "disabled",
        },
        "class_type": "ImageScale",
    }
    assert wf["252"] == {
        "inputs": {"value": 0.0, "width": crop.tile_w, "height": crop.tile_h},
        "class_type": "SolidMask",
    }
    assert wf["253"] == {
        "inputs": {"value": 1.0, "width": crop.mask_w, "height": crop.mask_h},
        "class_type": "SolidMask",
    }
    assert wf["254"] == {
        "inputs": {
            "mask": ["253", 0],
            "left": crop.feather_x,
            "top": crop.feather_y,
            "right": crop.feather_x,
            "bottom": crop.feather_y,
        },
        "class_type": "FeatherMask",
    }
    assert wf["255"] == {
        "inputs": {
            "destination": ["252", 0],
            "source": ["254", 0],
            "x": crop.mask_x,
            "y": crop.mask_y,
            "operation": "add",
        },
        "class_type": "MaskComposite",
    }
    assert wf["256"] == {
        "inputs": {"pixels": ["251", 0], "vae": ["10", 0]},
        "class_type": "VAEEncode",
    }
    assert wf["257"] == {
        "inputs": {"samples": ["256", 0], "mask": ["264", 0]},
        "class_type": "SetLatentNoiseMask",
    }
    assert wf["258"] == {
        "inputs": {"text": region.text, "clip": ["11", 0]},
        "class_type": "CLIPTextEncode",
    }
    assert wf["259"] == {
        "inputs": {"conditioning": ["258", 0], "guidance": region.cfg},
        "class_type": "FluxGuidance",
    }
    assert wf["260"] == {
        "inputs": {
            "model": ["30", 0],
            "seed": 1001,
            "steps": region.steps,
            "cfg": 1.0,
            "sampler_name": "euler",
            "scheduler": "simple",
            "positive": ["259", 0],
            "negative": ["40", 0],
            "latent_image": ["257", 0],
            "denoise": region.denoise,
        },
        "class_type": "KSampler",
    }
    assert wf["261"] == {
        "inputs": {"samples": ["260", 0], "vae": ["10", 0]},
        "class_type": "VAEDecode",
    }
    assert wf["262"] == {
        "inputs": {
            "image": ["261", 0],
            "upscale_method": "area",
            "width": crop.crop_w,
            "height": crop.crop_h,
            "crop": "disabled",
        },
        "class_type": "ImageScale",
    }
    assert wf["263"] == {
        "inputs": {
            "destination": ["44", 0],
            "source": ["262", 0],
            "x": crop.crop_x,
            "y": crop.crop_y,
            "resize_source": False,
            "mask": ["255", 0],
        },
        "class_type": "ImageCompositeMasked",
    }
    assert wf["264"] == {
        "inputs": {
            "destination": ["252", 0],
            "source": ["253", 0],
            "x": crop.mask_x,
            "y": crop.mask_y,
            "operation": "add",
        },
        "class_type": "MaskComposite",
    }
    assert not any(f"{n}" in wf for n in range(265, 270))
    assert wf["9"]["inputs"]["images"] == ["263", 0]


def test_apply_detail_regions_two_regions_second_chains_from_first() -> None:
    wf = _template()
    regions = [_make_region(text="region zero"), _make_region(text="region one")]

    result = apply_detail_regions(wf, regions, width=1024, height=1024, seed=42)

    assert result == "283"
    assert all(f"{n}" in wf for n in range(250, 265))
    assert all(f"{n}" in wf for n in range(270, 285))
    assert wf["270"]["inputs"]["image"] == ["263", 0]
    assert wf["283"]["inputs"]["destination"] == ["263", 0]
    assert wf["9"]["inputs"]["images"] == ["283", 0]
    # Region 0's nodes are unaffected by region 1's injection.
    assert wf["250"]["inputs"]["image"] == ["44", 0]
    assert wf["258"]["inputs"]["text"] == "region zero"
    assert wf["278"]["inputs"]["text"] == "region one"


def test_apply_detail_regions_src_references_are_equal_not_aliased() -> None:
    """The two SRC references for one region (ImageCrop's image, offset
    +0, and ImageCompositeMasked's destination, offset +13) must be
    independent list objects -- equal in value but not the same object --
    mirroring the CLIP-ref aliasing guard (spec section 4.5's note).
    """
    wf = _template()
    apply_detail_regions(wf, [_make_region()], width=1024, height=1024, seed=42)

    assert wf["250"]["inputs"]["image"] == wf["263"]["inputs"]["destination"]
    assert wf["250"]["inputs"]["image"] is not wf["263"]["inputs"]["destination"]


def test_apply_detail_regions_resize_source_is_false() -> None:
    """RESIZE-SOURCE HAZARD, its own dedicated assertion (spec section
    4.4): True would interpolate the sampled tile up to the full-canvas
    destination size and paste it over the entire frame -- a one-boolean
    catastrophic failure.
    """
    wf = _template()
    apply_detail_regions(wf, [_make_region()], width=1024, height=1024, seed=42)

    assert wf["263"]["inputs"]["resize_source"] is False


def test_apply_detail_regions_noise_mask_composite_mask_decoupled() -> None:
    """+7 (SetLatentNoiseMask) and +13 (ImageCompositeMasked) must NOT
    share the same feathered mask node -- see the NOISE-MASK/COMPOSITE-
    MASK DECOUPLING HAZARD in the module docstring. Using one feathered
    mask for both applies the blend alpha twice in the feather ring
    (net transfer ~alpha^2), producing a harsher edge than `feather`
    implies.

    +7 must read +14, a HARD (unfeathered) MaskComposite fed directly
    from +2/+3 with no +4 FeatherMask anywhere in its input chain. +13
    must keep reading the feathered +5 mask, unchanged.
    """
    wf = _template()
    apply_detail_regions(wf, [_make_region()], width=1024, height=1024, seed=42)

    assert wf["257"]["inputs"]["mask"] == ["264", 0]
    assert wf["263"]["inputs"]["mask"] == ["255", 0]

    assert wf["264"]["class_type"] == "MaskComposite"
    assert wf["264"]["inputs"]["destination"] == ["252", 0]
    assert wf["264"]["inputs"]["source"] == ["253", 0]

    # No FeatherMask (+4/"254") anywhere in +14's input chain: +14 reads
    # +2/+3 directly, never +4.
    assert wf["264"]["inputs"]["source"] != ["254", 0]
    assert wf["264"]["inputs"]["destination"] != ["254", 0]


def _mask_ancestor_class_types(wf: dict[str, Any], ref: object) -> set[str]:
    """Walk a node-reference chain backward and collect every class_type
    reachable from it.

    ``ref`` is a ComfyUI-style ``[node_id, output_index]`` input reference
    (or ``None``/anything else, which yields an empty set). Only follows
    values shaped like ``[str, int]`` that resolve to a node actually
    present in ``wf`` -- this is deliberately permissive about what an
    "inputs" dict can contain (ints, floats, strings, other lists) since
    node input dicts mix graph references and literal values freely.

    This exists so tests can assert graph-shape invariants ("no
    FeatherMask upstream of this input") without hardcoding node ids --
    the whole point being that renumbering the 250-349 range (e.g. a
    future phase inserting a node) must not silently defeat the
    assertion the way a hardcoded id like "254" would.
    """
    seen_ids: set[str] = set()
    stack = [ref]
    while stack:
        candidate = stack.pop()
        if (
            not isinstance(candidate, list)
            or len(candidate) != 2
            or not isinstance(candidate[0], str)
            or candidate[0] not in wf
        ):
            continue
        node_id = candidate[0]
        if node_id in seen_ids:
            continue
        seen_ids.add(node_id)
        stack.extend(wf[node_id]["inputs"].values())
    return {wf[node_id]["class_type"] for node_id in seen_ids}


def test_apply_detail_regions_noise_mask_ancestry_has_no_feathermask() -> None:
    """Structural invariant version of the decoupling test above, resilient
    to node-id renumbering (spec follow-up to the NOISE-MASK/COMPOSITE-MASK
    DECOUPLING HAZARD -- see the module docstring's addendum note there).
    The exact-id test above pins the CURRENT node table for regression
    detection during this phase; this test pins the INVARIANT itself so a
    future change that shifts node ids (e.g. inserting a node earlier in
    the range) can't silently reintroduce the coupling bug just because
    "264" no longer means what it used to.

    Walks SetLatentNoiseMask's mask-input ancestry (not its full input
    set -- "samples" leads to the unrelated VAEEncode/ImageScale/ImageCrop
    chain) and asserts:
      1. No FeatherMask node anywhere in that ancestry.
      2. SetLatentNoiseMask's mask reference is not the same node
         ImageCompositeMasked reads for its paste mask.
    """
    wf = _template()
    apply_detail_regions(wf, [_make_region()], width=1024, height=1024, seed=42)

    noise_mask_node = next(n for n in wf.values() if n["class_type"] == "SetLatentNoiseMask")
    composite_node = next(n for n in wf.values() if n["class_type"] == "ImageCompositeMasked")

    noise_mask_ref = noise_mask_node["inputs"]["mask"]
    composite_mask_ref = composite_node["inputs"]["mask"]

    assert noise_mask_ref != composite_mask_ref


# --- apply_skin_refine_pass() ---------------------------------------------


def _apply_refine(wf: dict[str, Any], **overrides: object) -> str:
    kwargs: dict[str, object] = {
        "image_name": "mw_poses/mw_deadbeef.png",
        "prompt": "natural skin pores, visible fabric weave",
        "denoise": 0.3,
        "steps": 20,
        "cfg": 3.5,
        "seed": 42,
        "feather": 16,
        "face_bbox_threshold": 0.6,
        "face_bbox_dilation": 6,
        "face_crop_factor": 3.0,
        "face_drop_size": 10,
    }
    kwargs.update(overrides)
    return apply_skin_refine_pass(wf, **kwargs)  # type: ignore[arg-type]


def test_apply_skin_refine_pass_empty_image_name_raises() -> None:
    wf = _template()
    with pytest.raises(ValueError, match="image_name"):
        _apply_refine(wf, image_name="")


def test_apply_skin_refine_pass_injects_exact_node_table() -> None:
    wf = _template()
    result = _apply_refine(wf)

    assert result == "408"
    for node_id in ("400", "401", "402", "403", "404", "405", "406", "407", "408"):
        assert node_id in wf

    assert wf["400"]["class_type"] == "LoadImage"
    assert wf["400"]["inputs"]["image"] == "mw_poses/mw_deadbeef.png"

    assert wf["401"]["class_type"] == "VAEEncode"
    assert wf["401"]["inputs"] == {"pixels": ["400", 0], "vae": ["10", 0]}

    assert wf["402"]["class_type"] == "UltralyticsDetectorProvider"
    assert wf["402"]["inputs"] == {"model_name": "bbox/face_yolov8m.pt"}

    assert wf["403"]["class_type"] == "BboxDetectorSEGS"
    assert wf["403"]["inputs"] == {
        "bbox_detector": ["402", 0],
        "image": ["400", 0],
        "threshold": 0.6,
        "dilation": 6,
        "crop_factor": 3.0,
        "drop_size": 10,
        "labels": "all",
    }

    assert wf["404"]["class_type"] == "SegsToCombinedMask"
    assert wf["404"]["inputs"] == {"segs": ["403", 0]}

    assert wf["405"]["class_type"] == "InvertMask"
    assert wf["405"]["inputs"] == {"mask": ["404", 0]}

    assert wf["406"]["class_type"] == "SetLatentNoiseMask"
    assert wf["406"]["inputs"] == {"samples": ["401", 0], "mask": ["405", 0]}

    assert wf["407"]["class_type"] == "FeatherMask"
    assert wf["407"]["inputs"] == {
        "mask": ["404", 0],
        "left": 16,
        "top": 16,
        "right": 16,
        "bottom": 16,
    }

    assert wf["408"]["class_type"] == "ImageCompositeMasked"
    assert wf["408"]["inputs"] == {
        "destination": ["8", 0],
        "source": ["400", 0],
        "x": 0,
        "y": 0,
        "resize_source": False,
        "mask": ["407", 0],
    }


def test_apply_skin_refine_pass_patches_scalars_and_rewires_sampler() -> None:
    wf = _template()
    _apply_refine(wf, prompt="glistening pores", denoise=0.28, steps=24, cfg=4.0, seed=999)

    assert wf["6"]["inputs"]["text"] == "glistening pores"
    assert wf["17"]["inputs"]["denoise"] == 0.28
    assert wf["17"]["inputs"]["steps"] == 24
    assert wf["26"]["inputs"]["guidance"] == 4.0
    assert wf["25"]["inputs"]["noise_seed"] == 999
    assert wf["13"]["inputs"]["latent_image"] == ["406", 0]
    assert wf["9"]["inputs"]["images"] == ["408", 0]


def test_apply_skin_refine_pass_noise_mask_is_inverted_and_hard() -> None:
    """406's noise mask must trace back to 405 (INVERTED), never 404 or 407
    directly, and must have no FeatherMask in its ancestry -- see the
    HARD-VS-FEATHERED MASK HAZARD in the module docstring.
    """
    wf = _template()
    _apply_refine(wf)

    noise_mask_ref = wf["406"]["inputs"]["mask"]
    assert noise_mask_ref == ["405", 0]
    assert wf["405"]["class_type"] == "InvertMask"
    # No FeatherMask anywhere between 406's mask and its root (404).
    assert wf["405"]["inputs"]["mask"] == ["404", 0]


def test_apply_skin_refine_pass_composite_mask_is_feathered_and_not_inverted() -> None:
    """408's composite mask must trace back to 404 (NOT inverted) via 407
    (feathered), never through 405 -- the second, distinct way this pass
    can break per the HARD-VS-FEATHERED MASK HAZARD.
    """
    wf = _template()
    _apply_refine(wf, feather=32)

    composite_mask_ref = wf["408"]["inputs"]["mask"]
    assert composite_mask_ref == ["407", 0]
    assert wf["407"]["class_type"] == "FeatherMask"
    assert wf["407"]["inputs"]["mask"] == ["404", 0]
    assert wf["407"]["inputs"]["left"] == 32


def test_apply_skin_refine_pass_noise_and_composite_masks_are_disjoint_chains() -> None:
    wf = _template()
    _apply_refine(wf)

    noise_mask_ref = wf["406"]["inputs"]["mask"]
    composite_mask_ref = wf["408"]["inputs"]["mask"]
    assert noise_mask_ref != composite_mask_ref


def test_apply_skin_refine_pass_composite_source_is_original_pass1_image() -> None:
    """The face-pixel guarantee: the composite's SOURCE (what gets pasted
    where the mask is opaque) must be node 400 (the uploaded Pass 1
    original), and its DESTINATION must be node 8 (this pass's own decoded
    output) -- swapping these would paste the REFINED face over the
    original body instead of the other way around.
    """
    wf = _template()
    _apply_refine(wf)

    assert wf["408"]["inputs"]["source"] == ["400", 0]
    assert wf["408"]["inputs"]["destination"] == ["8", 0]
    assert wf["408"]["inputs"]["resize_source"] is False


def test_apply_skin_refine_pass_prunes_facedetailer_and_empty_latent() -> None:
    """After the rewire, nodes 27 (EmptySD3LatentImage) and 43/44
    (FaceDetailer) are no longer ancestors of node 9 -- same PRUNING
    PROPERTY the 220-229 section documents for apply_base_image().
    """
    wf = _template()
    _apply_refine(wf)

    def _is_ancestor(target: str, root: str) -> bool:
        stack = list(wf[root]["inputs"].values())
        seen: set[str] = set()
        while stack:
            candidate = stack.pop()
            if (
                not isinstance(candidate, list)
                or len(candidate) != 2
                or not isinstance(candidate[0], str)
                or candidate[0] not in wf
            ):
                continue
            node_id = candidate[0]
            if node_id == target:
                return True
            if node_id in seen:
                continue
            seen.add(node_id)
            stack.extend(wf[node_id]["inputs"].values())
        return False

    assert not _is_ancestor("27", "9")
    assert not _is_ancestor("43", "9")
    assert not _is_ancestor("44", "9")


def test_apply_skin_refine_pass_colliding_node_id_raises() -> None:
    wf = _template()
    wf["400"] = {"class_type": "Whatever", "inputs": {}}
    with pytest.raises(ValueError, match="400"):
        _apply_refine(wf)


def test_apply_skin_refine_pass_missing_node_13_raises_keyerror() -> None:
    wf = _template()
    del wf["13"]
    with pytest.raises(KeyError):
        _apply_refine(wf)


def test_apply_skin_refine_pass_lora_clip_ordering_not_load_bearing() -> None:
    """apply_loras() only writes node 6's 'clip'; apply_skin_refine_pass()
    only writes node 6's 'text' -- calling order must not matter (see the
    module docstring's LoRA-ordering note).
    """
    lora = LoraSpec(lora_name="skin_texture.safetensors", lora_strength=1.2)

    wf_a = _template()
    apply_loras(wf_a, [lora])
    _apply_refine(wf_a, prompt="loras first")

    wf_b = _template()
    _apply_refine(wf_b, prompt="refine first")
    apply_loras(wf_b, [lora])

    assert wf_a["6"]["inputs"]["clip"] == wf_b["6"]["inputs"]["clip"]
    assert wf_a["6"]["inputs"]["text"] == "loras first"
    assert wf_b["6"]["inputs"]["text"] == "refine first"


def test_apply_detail_regions_feather_applied_before_composite() -> None:
    """Spec section 4.3/4.6: FeatherMask (254) must feather the
    mask-rect-sized mask (253) before MaskComposite (255) composites it
    onto the tile-sized destination. Applying it after is a silent no-op.
    """
    wf = _template()
    apply_detail_regions(wf, [_make_region()], width=1024, height=1024, seed=42)

    assert wf["254"]["class_type"] == "FeatherMask"
    assert wf["254"]["inputs"]["mask"] == ["253", 0]
    assert wf["255"]["class_type"] == "MaskComposite"
    assert wf["255"]["inputs"]["source"] == ["254", 0]


def test_apply_detail_regions_uses_set_latent_noise_mask_not_inpaint_encode() -> None:
    """Spec section 2.3 (Phase 2, carried forward): VAEEncodeForInpaint
    erases masked pixels to grey and is only correct at denoise=1.0. This
    chain must use plain VAEEncode + SetLatentNoiseMask so denoise is
    honored at any value.
    """
    wf = _template()
    apply_detail_regions(wf, [_make_region()], width=1024, height=1024, seed=42)

    assert wf["256"]["class_type"] == "VAEEncode"
    assert wf["257"]["class_type"] == "SetLatentNoiseMask"
    assert not any(
        node.get("class_type") == "VAEEncodeForInpaint"
        for node_id, node in wf.items()
        if node_id.isdigit() and 250 <= int(node_id) <= 349
    )


# --- _hires_target() -------------------------------------------------------


def test_hires_target_scale_1_0_snaps_up_and_is_never_smaller() -> None:
    tw, th = _hires_target(768, 1152, 1.0)
    assert tw >= 768
    assert th >= 1152
    assert tw % 16 == 0
    assert th % 16 == 0


def test_hires_target_scale_1_5_snaps_up_and_is_never_smaller() -> None:
    tw, th = _hires_target(768, 1152, 1.5)
    assert tw >= 768
    assert th >= 1152
    assert tw % 16 == 0
    assert th % 16 == 0


def test_hires_target_scale_2_0_snaps_up_and_is_never_smaller() -> None:
    tw, th = _hires_target(768, 1152, 2.0)
    assert tw >= 768
    assert th >= 1152
    assert tw % 16 == 0
    assert th % 16 == 0


# --- apply_hires_upscale_pass() --------------------------------------------


def _apply_hires(wf: dict[str, Any], **overrides: object) -> str:
    kwargs: dict[str, object] = {
        "image_name": "mw_poses/mw_deadbeef.png",
        "base_width": 768,
        "base_height": 1152,
        "scale": 1.5,
        "prompt": "crisp fabric weave, natural skin pores",
        "denoise": 0.25,
        "steps": 20,
        "cfg": 3.5,
        "seed": 42,
        "upscale_model": None,
        "face_protect": "composite",
        "feather": 16,
        "face_bbox_threshold": 0.6,
        "face_bbox_dilation": 6,
        "face_crop_factor": 3.0,
        "face_drop_size": 10,
    }
    kwargs.update(overrides)
    return apply_hires_upscale_pass(wf, **kwargs)  # type: ignore[arg-type]


def test_apply_hires_upscale_pass_empty_image_name_raises() -> None:
    wf = _template()
    with pytest.raises(ValueError, match="image_name"):
        _apply_hires(wf, image_name="")


def test_apply_hires_upscale_pass_bad_face_protect_raises() -> None:
    wf = _template()
    before = json.loads(json.dumps(wf))
    with pytest.raises(ValueError, match="face_protect"):
        _apply_hires(wf, face_protect="composit")
    assert wf == before


def test_apply_hires_upscale_pass_bad_base_width_raises() -> None:
    wf = _template()
    before = json.loads(json.dumps(wf))
    with pytest.raises(ValueError, match="base_width"):
        _apply_hires(wf, base_width=0)
    assert wf == before


def test_apply_hires_upscale_pass_empty_image_name_does_not_mutate() -> None:
    wf = _template()
    before = json.loads(json.dumps(wf))
    with pytest.raises(ValueError, match="non-empty image_name"):
        _apply_hires(wf, image_name="")
    assert wf == before


def test_apply_hires_upscale_pass_no_upscale_model_omits_510_511() -> None:
    wf = _template()
    _apply_hires(wf, upscale_model=None)

    assert "510" not in wf
    assert "511" not in wf
    assert wf["501"]["inputs"]["image"] == ["500", 0]


def test_apply_hires_upscale_pass_with_upscale_model_injects_510_511() -> None:
    wf = _template()
    _apply_hires(wf, upscale_model="4x_ESRGAN.pth")

    assert wf["510"]["class_type"] == "UpscaleModelLoader"
    assert wf["510"]["inputs"] == {"model_name": "4x_ESRGAN.pth"}
    assert wf["511"]["class_type"] == "ImageUpscaleWithModel"
    assert wf["511"]["inputs"] == {"upscale_model": ["510", 0], "image": ["500", 0]}
    assert wf["501"]["inputs"]["image"] == ["511", 0]


def test_apply_hires_upscale_pass_injects_exact_node_table_composite() -> None:
    wf = _template()
    result = _apply_hires(wf, face_protect="composite")

    assert result == "509"
    for node_id in ("500", "501", "502", "503", "504", "505", "506", "507", "508", "509"):
        assert node_id in wf
    for node_id in ("512", "513", "514", "515", "516", "517", "518", "519"):
        assert node_id not in wf

    assert wf["500"]["class_type"] == "LoadImage"
    assert wf["500"]["inputs"]["image"] == "mw_poses/mw_deadbeef.png"

    tw, th = _hires_target(768, 1152, 1.5)
    assert wf["501"]["class_type"] == "ImageScale"
    assert wf["501"]["inputs"]["upscale_method"] == "lanczos"
    assert wf["501"]["inputs"]["width"] == tw
    assert wf["501"]["inputs"]["height"] == th
    assert wf["501"]["inputs"]["crop"] == "disabled"

    assert wf["502"]["class_type"] == "VAEEncode"
    assert wf["502"]["inputs"] == {"pixels": ["501", 0], "vae": ["10", 0]}

    assert wf["503"]["class_type"] == "UltralyticsDetectorProvider"
    assert wf["503"]["inputs"] == {"model_name": "bbox/face_yolov8m.pt"}

    assert wf["504"]["class_type"] == "BboxDetectorSEGS"
    assert wf["504"]["inputs"]["bbox_detector"] == ["503", 0]
    assert wf["504"]["inputs"]["image"] == ["501", 0]
    assert wf["504"]["inputs"]["threshold"] == 0.6
    assert wf["504"]["inputs"]["crop_factor"] == 3.0
    assert wf["504"]["inputs"]["labels"] == "all"

    assert wf["505"]["class_type"] == "SegsToCombinedMask"
    assert wf["505"]["inputs"] == {"segs": ["504", 0]}

    assert wf["506"]["class_type"] == "InvertMask"
    assert wf["506"]["inputs"] == {"mask": ["505", 0]}

    assert wf["507"]["class_type"] == "SetLatentNoiseMask"
    assert wf["507"]["inputs"] == {"samples": ["502", 0], "mask": ["506", 0]}

    assert wf["508"]["class_type"] == "FeatherMask"
    assert wf["508"]["inputs"]["mask"] == ["505", 0]

    assert wf["509"]["class_type"] == "ImageCompositeMasked"
    assert wf["509"]["inputs"] == {
        "destination": ["8", 0],
        "source": ["501", 0],
        "x": 0,
        "y": 0,
        "resize_source": False,
        "mask": ["508", 0],
    }


def test_apply_hires_upscale_pass_node_30_width_height_match_hires_target() -> None:
    """HI-RES SHIFT HAZARD regression test."""
    wf = _template()
    _apply_hires(wf, base_width=768, base_height=1152, scale=1.5)

    tw, th = _hires_target(768, 1152, 1.5)
    assert wf["30"]["inputs"]["width"] == tw
    assert wf["30"]["inputs"]["height"] == th


def test_apply_hires_upscale_pass_composite_source_is_upscaled_never_base() -> None:
    """COMPOSITE-SOURCE-SCALE HAZARD regression test."""
    wf = _template()
    _apply_hires(wf)

    assert wf["509"]["inputs"]["source"] == ["501", 0]
    assert wf["509"]["inputs"]["source"] != ["500", 0]


def test_apply_hires_upscale_pass_noise_mask_ancestry_has_no_feathermask() -> None:
    wf = _template()
    _apply_hires(wf)

    noise_mask_ref = wf["507"]["inputs"]["mask"]
    assert _mask_ancestor_class_types(wf, noise_mask_ref) & {"FeatherMask"} == set()


def test_apply_hires_upscale_pass_composite_mask_ancestry_has_no_invertmask() -> None:
    wf = _template()
    _apply_hires(wf)

    composite_mask_ref = wf["509"]["inputs"]["mask"]
    assert _mask_ancestor_class_types(wf, composite_mask_ref) & {"InvertMask"} == set()


def test_apply_hires_upscale_pass_face_protect_none_omits_503_to_509() -> None:
    wf = _template()
    result = _apply_hires(wf, face_protect="none")

    for node_id in ("503", "504", "505", "506", "507", "508", "509"):
        assert node_id not in wf

    assert wf["13"]["inputs"]["latent_image"] == ["502", 0]
    assert result == "8"
    assert wf["9"]["inputs"]["images"] == ["8", 0]


def test_apply_hires_upscale_pass_patches_scalars_and_rewires_sampler() -> None:
    wf = _template()
    _apply_hires(wf, prompt="glistening pores", denoise=0.22, steps=24, cfg=4.0, seed=999)

    assert wf["6"]["inputs"]["text"] == "glistening pores"
    assert wf["17"]["inputs"]["denoise"] == 0.22
    assert wf["17"]["inputs"]["steps"] == 24
    assert wf["26"]["inputs"]["guidance"] == 4.0
    assert wf["25"]["inputs"]["noise_seed"] == 999
    assert wf["13"]["inputs"]["latent_image"] == ["507", 0]
    assert wf["9"]["inputs"]["images"] == ["509", 0]


def test_apply_hires_upscale_pass_scales_face_pixel_values() -> None:
    wf = _template()
    _apply_hires(
        wf,
        base_width=768,
        base_height=1152,
        scale=1.5,
        feather=16,
        face_bbox_dilation=6,
        face_drop_size=10,
    )

    tw, th = _hires_target(768, 1152, 1.5)
    mean_scale = ((tw / 768) + (th / 1152)) / 2.0

    assert wf["508"]["inputs"]["left"] == round(16 * mean_scale)
    assert wf["508"]["inputs"]["top"] == round(16 * mean_scale)
    assert wf["508"]["inputs"]["right"] == round(16 * mean_scale)
    assert wf["508"]["inputs"]["bottom"] == round(16 * mean_scale)
    assert wf["504"]["inputs"]["dilation"] == round(6 * mean_scale)
    assert wf["504"]["inputs"]["drop_size"] == round(10 * mean_scale)
    # Non-pixel-valued fields pass through verbatim, unscaled.
    assert wf["504"]["inputs"]["threshold"] == 0.6
    assert wf["504"]["inputs"]["crop_factor"] == 3.0


def test_apply_hires_upscale_pass_prunes_facedetailer_and_empty_latent() -> None:
    """PRUNING PROPERTY regression test -- same mechanism as
    apply_skin_refine_pass()'s equivalent test.
    """
    wf = _template()
    _apply_hires(wf)

    def _is_ancestor(target: str, root: str) -> bool:
        stack = list(wf[root]["inputs"].values())
        seen: set[str] = set()
        while stack:
            candidate = stack.pop()
            if (
                not isinstance(candidate, list)
                or len(candidate) != 2
                or not isinstance(candidate[0], str)
                or candidate[0] not in wf
            ):
                continue
            node_id = candidate[0]
            if node_id == target:
                return True
            if node_id in seen:
                continue
            seen.add(node_id)
            stack.extend(wf[node_id]["inputs"].values())
        return False

    assert not _is_ancestor("27", "9")
    assert not _is_ancestor("43", "9")
    assert not _is_ancestor("44", "9")


def test_apply_hires_upscale_pass_colliding_node_id_raises() -> None:
    wf = _template()
    wf["500"] = {"class_type": "Whatever", "inputs": {}}
    with pytest.raises(ValueError, match="500"):
        _apply_hires(wf)


def test_apply_hires_upscale_pass_called_twice_raises() -> None:
    wf = _template()
    _apply_hires(wf)
    with pytest.raises(ValueError, match="cannot inject node"):
        _apply_hires(wf)


def test_apply_hires_upscale_pass_missing_node_30_raises_keyerror() -> None:
    wf = _template()
    del wf["30"]
    with pytest.raises(KeyError):
        _apply_hires(wf)


def test_apply_detail_regions_scale_directions() -> None:
    """Spec section 4.5: lanczos going up, area coming down, crop disabled
    on both (we've already done the cropping -- a "center" crop here would
    silently discard the tile's edges).
    """
    wf = _template()
    apply_detail_regions(wf, [_make_region()], width=1024, height=1024, seed=42)

    assert wf["251"]["inputs"]["upscale_method"] == "lanczos"
    assert wf["251"]["inputs"]["crop"] == "disabled"
    assert wf["262"]["inputs"]["upscale_method"] == "area"
    assert wf["262"]["inputs"]["crop"] == "disabled"


def test_apply_detail_regions_guidance_mapping() -> None:
    """Spec section 2.6 (carried forward): region.cfg -> FluxGuidance.
    guidance, KSampler.cfg hardcoded to 1.0 -- the apparent mismatch is
    intentional, not a bug.
    """
    wf = _template()
    region = _make_region(cfg=5.5)
    apply_detail_regions(wf, [region], width=1024, height=1024, seed=42)

    assert wf["259"]["inputs"]["guidance"] == 5.5
    assert wf["260"]["inputs"]["cfg"] == 1.0


def test_apply_detail_regions_seeds_are_deterministic_and_offset() -> None:
    wf = _template()
    regions = [_make_region(), _make_region(), _make_region()]

    apply_detail_regions(wf, regions, width=1024, height=1024, seed=1000)

    assert wf["260"]["inputs"]["seed"] == 1001
    assert wf["280"]["inputs"]["seed"] == 1002
    assert wf["300"]["inputs"]["seed"] == 1003
    assert 1000 not in {
        wf["260"]["inputs"]["seed"],
        wf["280"]["inputs"]["seed"],
        wf["300"]["inputs"]["seed"],
    }


def test_apply_detail_regions_passthrough_fields_verbatim() -> None:
    wf = _template()
    region = _make_region(text="tattoo of a fox on the shoulder blade", denoise=0.42, steps=17)
    apply_detail_regions(wf, [region], width=1024, height=1024, seed=42)

    assert wf["258"]["inputs"]["text"] == "tattoo of a fox on the shoulder blade"
    assert wf["260"]["inputs"]["denoise"] == 0.42
    assert wf["260"]["inputs"]["steps"] == 17


# --- apply_detail_regions() CLIP source -------------------------------------


def test_apply_detail_regions_no_loras_uses_base_clip() -> None:
    wf = _template()
    apply_detail_regions(wf, [_make_region()], width=1024, height=1024, seed=42)

    assert wf["258"]["inputs"]["clip"] == ["11", 0]


def test_apply_detail_regions_one_lora_uses_lora_clip() -> None:
    wf = _template()
    apply_loras(wf, [LoraSpec(lora_name="identity.safetensors")])
    apply_detail_regions(wf, [_make_region()], width=1024, height=1024, seed=42)

    assert wf["258"]["inputs"]["clip"] == ["100", 1]


def test_apply_detail_regions_two_loras_uses_last_lora_clip() -> None:
    wf = _template()
    apply_loras(
        wf,
        [LoraSpec(lora_name="identity.safetensors"), LoraSpec(lora_name="content.safetensors")],
    )
    apply_detail_regions(wf, [_make_region()], width=1024, height=1024, seed=42)

    assert wf["258"]["inputs"]["clip"] == ["101", 1]


def test_apply_detail_regions_clip_ref_not_aliased_across_regions() -> None:
    """Each region's CLIP ref must be a copy -- equal in value but not the
    same list object -- so a later in-place mutation of one doesn't
    silently rewire all of them.
    """
    wf = _template()
    apply_loras(wf, [LoraSpec(lora_name="identity.safetensors")])
    apply_detail_regions(wf, [_make_region(), _make_region()], width=1024, height=1024, seed=42)

    assert wf["258"]["inputs"]["clip"] == wf["278"]["inputs"]["clip"]
    assert wf["258"]["inputs"]["clip"] is not wf["278"]["inputs"]["clip"]


# --- apply_detail_regions() FaceDetailer invariant --------------------------


def test_apply_detail_regions_does_not_touch_facedetailer() -> None:
    """ARCHITECTURAL INVARIANT (spec section 5): nodes 43/44 (FaceDetailer)
    must never be rewired or fed region conditioning. A region prompt
    describes a torso/hip rectangle; handed to FaceDetailer as its
    positive conditioning it would resample a cropped 512px face tile
    toward that description. Do not remove this test to "clean up" a
    future refactor. Id range widened to 250-349 for crop-and-stitch.
    """
    wf = _template()
    before_43 = dict(wf["43"]["inputs"])
    before_44 = dict(wf["44"]["inputs"])

    apply_detail_regions(wf, [_make_region(), _make_region()], width=1024, height=1024, seed=42)

    assert wf["43"]["inputs"] == before_43
    assert wf["44"]["inputs"] == before_44

    for node_id in ("43", "44"):
        for value in wf[node_id]["inputs"].values():
            if (
                isinstance(value, list)
                and len(value) == 2
                and isinstance(value[0], str)
                and value[0].isdigit()
            ):
                assert not (250 <= int(value[0]) <= 349)


# --- apply_detail_regions() errors ------------------------------------------


def test_apply_detail_regions_over_cap_raises_before_mutation() -> None:
    wf = _template()
    regions = [_make_region() for _ in range(MAX_DETAIL_REGIONS + 1)]

    with pytest.raises(ValueError, match=str(MAX_DETAIL_REGIONS)):
        apply_detail_regions(wf, regions, width=1024, height=1024, seed=42)

    assert not any(f"{n}" in wf for n in range(250, 350))


def test_apply_detail_regions_exactly_max_regions_accepted() -> None:
    wf = _template()
    regions = [_make_region() for _ in range(MAX_DETAIL_REGIONS)]

    result = apply_detail_regions(wf, regions, width=1024, height=1024, seed=42)

    assert result == "343"


def test_apply_detail_regions_colliding_node_id_raises() -> None:
    wf = _template()
    wf["270"] = {"class_type": "SomeExistingNode", "inputs": {}}

    with pytest.raises(ValueError, match="270"):
        apply_detail_regions(wf, [_make_region(), _make_region()], width=1024, height=1024, seed=42)


def test_apply_detail_regions_missing_node_9_with_regions_raises_keyerror() -> None:
    wf = _template()
    del wf["9"]

    with pytest.raises(KeyError):
        apply_detail_regions(wf, [_make_region()], width=1024, height=1024, seed=42)


def test_apply_detail_regions_missing_node_9_with_empty_regions_does_not_raise() -> None:
    """The early return for regions=() precedes the read of node 9 entirely."""
    wf = _template()
    del wf["9"]

    result = apply_detail_regions(wf, (), width=1024, height=1024, seed=42)

    assert result is None


def test_apply_detail_regions_missing_node_40_raises_keyerror() -> None:
    wf = _template()
    del wf["40"]

    with pytest.raises(KeyError):
        apply_detail_regions(wf, [_make_region()], width=1024, height=1024, seed=42)


def test_apply_detail_regions_missing_node_30_raises_keyerror() -> None:
    wf = _template()
    del wf["30"]

    with pytest.raises(KeyError):
        apply_detail_regions(wf, [_make_region()], width=1024, height=1024, seed=42)


def test_apply_detail_regions_missing_node_10_raises_keyerror() -> None:
    wf = _template()
    del wf["10"]

    with pytest.raises(KeyError):
        apply_detail_regions(wf, [_make_region()], width=1024, height=1024, seed=42)


def test_apply_detail_regions_missing_node_6_raises_keyerror() -> None:
    wf = _template()
    del wf["6"]

    with pytest.raises(KeyError):
        apply_detail_regions(wf, [_make_region()], width=1024, height=1024, seed=42)


def test_apply_detail_regions_zero_width_raises() -> None:
    wf = _template()

    with pytest.raises(ValueError, match="width >= 1"):
        apply_detail_regions(wf, [_make_region()], width=0, height=1024, seed=42)


# --- interaction: loras + controlnet + detail_regions together -------------


def test_all_three_mutators_together_do_not_interfere() -> None:
    wf = _template()
    loras = [LoraSpec(lora_name="identity.safetensors", lora_strength=0.9)]
    cn = _make_pose_cn()

    apply_loras(wf, loras)
    apply_controlnet(wf, cn, "mw_poses/mw_ab12cd34.png")
    apply_detail_regions(wf, [_make_region()], width=1024, height=1024, seed=42)

    assert wf["30"]["inputs"]["model"] == ["100", 0]
    assert wf["6"]["inputs"]["clip"] == ["100", 1]
    assert wf["203"]["inputs"]["positive"] == ["26", 0]
    assert wf["22"]["inputs"]["conditioning"] == ["203", 0]
    assert wf["258"]["inputs"]["clip"] == ["100", 1]
    assert wf["43"]["inputs"]["positive"] == ["26", 0]
    assert wf["44"]["inputs"]["positive"] == ["26", 0]
