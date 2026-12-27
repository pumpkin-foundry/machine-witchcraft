"""Tests for NodeAllocator and strict per-injector freeze bands (Inc 7b, GR-15..GR-18)."""

from __future__ import annotations

import copy
from typing import Any
from uuid import uuid4

import pytest

from agent.graph import (
    NodeAllocator,
    apply_base_image,
    apply_controlnet,
    apply_detail_regions,
    apply_hires_upscale_pass,
    apply_loras,
    apply_skin_refine_pass,
    patch_scalars,
    reserve,
)
from agent.models import ControlNetSpec, DetailRegionSpec, FluxJobSpec, LoraSpec


def _full_template() -> dict[str, Any]:
    return {
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["11", 0]}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["13", 0], "vae": ["10", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["44", 0]}},
        "10": {"class_type": "VAELoader", "inputs": {}},
        "11": {"class_type": "DualCLIPLoader", "inputs": {}},
        "12": {"class_type": "UNETLoader", "inputs": {}},
        "13": {"class_type": "SamplerCustomAdvanced", "inputs": {"latent_image": ["27", 0]}},
        "17": {"class_type": "BasicScheduler", "inputs": {"steps": 20, "denoise": 1.0}},
        "22": {
            "class_type": "BasicGuider",
            "inputs": {"model": ["30", 0], "conditioning": ["26", 0]},
        },
        "25": {"class_type": "RandomNoise", "inputs": {"noise_seed": 0}},
        "26": {"class_type": "FluxGuidance", "inputs": {"conditioning": ["6", 0], "guidance": 3.5}},
        "27": {"class_type": "EmptySD3LatentImage", "inputs": {"width": 1024, "height": 1024}},
        "30": {
            "class_type": "ModelSamplingFlux",
            "inputs": {"model": ["12", 0], "width": 1024, "height": 1024},
        },
        "40": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["11", 0]}},
        "43": {
            "class_type": "FaceDetailer",
            "inputs": {
                "model": ["30", 0],
                "clip": ["11", 0],
                "positive": ["26", 0],
                "negative": ["40", 0],
                "denoise": 0.4,
            },
        },
        "44": {
            "class_type": "FaceDetailer",
            "inputs": {
                "model": ["30", 0],
                "clip": ["11", 0],
                "positive": ["26", 0],
                "negative": ["40", 0],
                "denoise": 0.4,
            },
        },
    }


# --- GR-15: Allocator determinism and monotonicity -------------------------


def test_allocator_starts_at_floor_and_is_deterministic_and_monotonic() -> None:
    wf1 = _full_template()
    wf1["519"] = {"class_type": "Dummy", "inputs": {}}
    wf1["non_numeric_meta"] = {"class_type": "Meta", "inputs": {}}
    wf2 = copy.deepcopy(wf1)

    a1 = NodeAllocator(wf1)
    a2 = NodeAllocator(wf2)
    ids1 = [a1.add(wf1, "TestNode", {"i": i}) for i in range(5)]
    ids2 = [a2.add(wf2, "TestNode", {"i": i}) for i in range(5)]

    assert ids1 == ["1000", "1001", "1002", "1003", "1004"]
    assert ids1 == ids2
    assert all(int(nid) >= 1000 for nid in ids1)
    assert all(not (100 <= int(nid) <= 519) for nid in ids1)


def test_allocator_starts_above_existing_high_ids() -> None:
    wf = _full_template()
    wf["1042"] = {"class_type": "PriorStageNode", "inputs": {}}
    wf["note"] = {"class_type": "Note", "inputs": {}}

    alloc = NodeAllocator(wf)
    nid = alloc.add(wf, "NewNode", {})
    assert nid == "1043"


def test_allocator_rejects_floor_below_1000() -> None:
    with pytest.raises(ValueError, match="1000"):
        NodeAllocator(_full_template(), floor=500)


# --- GR-17: Two allocator instances on the same wf -------------------------


def test_two_allocators_on_same_wf_yield_disjoint_ids() -> None:
    wf = _full_template()
    a1 = NodeAllocator(wf)
    a2 = NodeAllocator(wf)

    emitted = [
        a1.add(wf, "N", {"src": "a1"}),
        a2.add(wf, "N", {"src": "a2"}),
        a1.add(wf, "N", {"src": "a1"}),
        a2.add(wf, "N", {"src": "a2"}),
    ]
    assert len(set(emitted)) == 4
    assert all(int(nid) >= 1000 for nid in emitted)


# --- GR-16: Worst-case combination + reserve() collision guard -------------


def test_worst_case_combination_has_no_collisions_and_is_deterministic() -> None:
    regions = [
        DetailRegionSpec(bbox=(0.1 + 0.15 * i, 0.2, 0.1, 0.1), text=f"region {i}", denoise=0.5)
        for i in range(5)
    ]
    body_loras = [LoraSpec(lora_name=f"body_{i}.safetensors", lora_strength=0.7) for i in range(3)]
    face_loras = [LoraSpec(lora_name=f"face_{i}.safetensors", lora_strength=0.8) for i in range(2)]
    cn = ControlNetSpec(
        control_net_name="cn.safetensors",
        union_type="pose",
        image_name="pose.png",
        strength=0.6,
    )

    def _build() -> tuple[dict[str, Any], list[str]]:
        wf = _full_template()
        alloc = NodeAllocator(wf)
        apply_loras(wf, body_loras, face_loras, alloc=alloc)
        apply_controlnet(wf, cn, image_name="pose.png")
        apply_detail_regions(wf, regions, width=768, height=1152, seed=42)
        extra = [alloc.add(wf, "ExtraNode", {"k": i}) for i in range(3)]
        return wf, extra

    wf_a, extra_a = _build()
    wf_b, extra_b = _build()
    assert wf_a == wf_b
    assert extra_a == extra_b

    # Calling reserve() on any already-allocated id must raise ValueError (GR-16).
    for nid in extra_a:
        with pytest.raises(ValueError, match=nid):
            reserve(wf_a, nid)


# --- GR-18: Strict per-injector freeze rules -------------------------------


def _added_int_ids(before: set[str], wf: dict[str, Any]) -> set[int]:
    added = set(wf.keys()) - before
    assert added, "expected injector to add at least one node"
    return {int(nid) for nid in added}


def test_strict_freeze_legacy_body_loras_only_100_149() -> None:
    wf = _full_template()
    before = set(wf.keys())
    apply_loras(wf, [LoraSpec(lora_name="body.safetensors", lora_strength=0.8)])
    ids = _added_int_ids(before, wf)
    assert all(100 <= i <= 149 for i in ids), f"unexpected body LoRA ids: {ids}"


def test_strict_freeze_face_loras_and_clone_only_ge_1000() -> None:
    wf = _full_template()
    before = set(wf.keys())
    apply_loras(wf, [], [LoraSpec(lora_name="face.safetensors", lora_strength=0.8)])
    ids = _added_int_ids(before, wf)
    assert all(i >= 1000 for i in ids), f"face path emitted legacy id(s): {ids}"


def test_strict_freeze_controlnet_only_200_219() -> None:
    wf = _full_template()
    before = set(wf.keys())
    apply_controlnet(
        wf,
        ControlNetSpec(control_net_name="cn.safetensors", union_type="pose", image_name="pose.png"),
        image_name="pose.png",
    )
    ids = _added_int_ids(before, wf)
    assert all(200 <= i <= 219 for i in ids), f"unexpected ControlNet ids: {ids}"


def test_strict_freeze_base_image_only_220_229() -> None:
    wf = _full_template()
    before = set(wf.keys())
    apply_base_image(wf, "base.png")
    ids = _added_int_ids(before, wf)
    assert all(220 <= i <= 229 for i in ids), f"unexpected base_image ids: {ids}"


def test_strict_freeze_detail_regions_only_250_349() -> None:
    wf = _full_template()
    before = set(wf.keys())
    apply_detail_regions(
        wf,
        [DetailRegionSpec(bbox=(0.2, 0.2, 0.2, 0.2), text="detail", denoise=0.5)],
        width=768,
        height=1152,
        seed=1,
    )
    ids = _added_int_ids(before, wf)
    assert all(250 <= i <= 349 for i in ids), f"unexpected detail_region ids: {ids}"


def test_strict_freeze_skin_refine_only_400_419() -> None:
    wf = _full_template()
    before = set(wf.keys())
    apply_skin_refine_pass(
        wf,
        image_name="p1.png",
        prompt="skin",
        denoise=0.2,
        steps=10,
        cfg=3.5,
        seed=1,
        feather=16,
        face_bbox_threshold=0.5,
        face_bbox_dilation=10,
        face_crop_factor=3.0,
        face_drop_size=10,
    )
    ids = _added_int_ids(before, wf)
    assert all(400 <= i <= 419 for i in ids), f"unexpected skin_refine ids: {ids}"


def test_strict_freeze_hires_only_500_519() -> None:
    wf = _full_template()
    before = set(wf.keys())
    apply_hires_upscale_pass(
        wf,
        image_name="p1.png",
        base_width=768,
        base_height=1152,
        scale=1.5,
        prompt="hires",
        denoise=0.2,
        steps=10,
        cfg=3.5,
        seed=1,
        upscale_model="4x.pth",
        face_protect="composite",
        feather=16,
        face_bbox_threshold=0.5,
        face_bbox_dilation=10,
        face_crop_factor=3.0,
        face_drop_size=10,
    )
    ids = _added_int_ids(before, wf)
    assert all(500 <= i <= 519 for i in ids), f"unexpected hires ids: {ids}"


# --- Clone skipped when detailers are pruned (spec 4.2) --------------------


def test_face_clone_skipped_when_detailers_pruned() -> None:
    wf = _full_template()
    del wf["43"]
    del wf["44"]
    before = set(wf.keys())

    apply_loras(
        wf,
        [LoraSpec(lora_name="body.safetensors", lora_strength=0.8)],
        [LoraSpec(lora_name="face.safetensors", lora_strength=0.7)],
    )

    added = set(wf.keys()) - before
    assert added == {"100"}
    assert all(int(nid) < 1000 for nid in added)


def test_patch_scalars_dims_on_patches_allocated_face_clone() -> None:
    wf = _full_template()
    apply_loras(wf, [], [LoraSpec(lora_name="face.safetensors", lora_strength=0.7)])
    clone_id = wf["43"]["inputs"]["model"][0]
    assert int(clone_id) >= 1000

    spec = FluxJobSpec(
        job_id=uuid4(),
        prompt="p",
        width=768,
        height=1152,
        seed=1,
        steps=20,
        cfg=3.5,
        output_dir="output",
    )
    patch_scalars(wf, spec, patch_model_sampling_dims=True)

    assert wf["30"]["inputs"]["width"] == 768
    assert wf["30"]["inputs"]["height"] == 1152
    assert wf[clone_id]["inputs"]["width"] == 768
    assert wf[clone_id]["inputs"]["height"] == 1152
