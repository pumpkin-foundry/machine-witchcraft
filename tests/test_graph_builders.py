"""Tests for Inc 7c graph builders and WL canonicalize (GR-01/02/06/07/16/18/22/23/28/29)."""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from agent.graph import (
    APPLY_PULID_REQUIRED_INPUTS,
    NodeAllocator,
    apply_controlnet,
    apply_detail_regions,
    apply_img2img_input,
    apply_loras,
    apply_pulid,
    apply_pulid_to_face_path,
    apply_split_text_encode,
    canonicalize,
    configure_detailers,
    find_detailer_nodes,
    patch_scalars,
    set_unet,
)
from agent.models import ControlNetSpec, DetailRegionSpec, FluxJobSpec, LoraSpec

TEMPLATE_PATH = Path(__file__).resolve().parent.parent / "configs" / "flux_api_pod.json"


def _pod_template() -> dict[str, Any]:
    return copy.deepcopy(json.loads(TEMPLATE_PATH.read_text(encoding="utf-8")))


def _relabel_graph(wf: dict[str, Any], mapping: dict[str, str]) -> dict[str, Any]:
    node_ids = set(wf.keys())
    out: dict[str, Any] = {}
    for old_id, node in wf.items():
        new_inputs: dict[str, Any] = {}
        for k, v in node["inputs"].items():
            if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) and v[0] in node_ids:
                new_inputs[k] = [mapping[v[0]], v[1]]
            else:
                new_inputs[k] = copy.deepcopy(v)
        out[mapping[old_id]] = {"class_type": node["class_type"], "inputs": new_inputs}
    return out


# --- GR-06 / GR-07: PuLID main + face-path builders ------------------------


def test_apply_pulid_wiring_and_symmetric_assertion() -> None:
    wf = _pod_template()
    before = set(wf.keys())
    alloc = NodeAllocator(wf)

    nodes = apply_pulid(wf, alloc, ref_image_name="gold_v2.png", weight=0.9, end_at=1.0)

    added = set(wf.keys()) - before
    assert all(int(nid) >= 1000 for nid in added), f"GR-18 violation: {added}"
    assert wf["22"]["inputs"]["model"] == [nodes.apply_node_id, 0]
    assert wf["17"]["inputs"]["model"] == ["30", 0]  # BasicScheduler stays on 30 (GR-06)
    apply_inputs = wf[nodes.apply_node_id]["inputs"]
    assert apply_inputs["model"] == ["30", 0]
    assert set(apply_inputs.keys()) == APPLY_PULID_REQUIRED_INPUTS


def test_apply_pulid_raises_if_guider_model_not_node_30() -> None:
    wf = _pod_template()
    wf["22"]["inputs"]["model"] = ["999", 0]
    alloc = NodeAllocator(wf)

    with pytest.raises(ValueError, match="22"):
        apply_pulid(wf, alloc, ref_image_name="gold_v2.png")


def test_apply_pulid_rejects_empty_ref_image() -> None:
    wf = _pod_template()
    with pytest.raises(ValueError, match="ref_image_name"):
        apply_pulid(wf, NodeAllocator(wf), ref_image_name="")


def test_apply_pulid_to_face_path_shares_loaders() -> None:
    wf = _pod_template()
    alloc = NodeAllocator(wf)
    apply_loras(wf, [], [LoraSpec(lora_name="face.safetensors", lora_strength=0.8)], alloc=alloc)
    face_model_handle = list(wf["43"]["inputs"]["model"])

    pulid_nodes = apply_pulid(wf, alloc, ref_image_name="gold_v2.png", weight=0.9, end_at=1.0)
    face_apply_id = apply_pulid_to_face_path(
        wf, alloc, pulid_nodes, face_model_handle, weight=0.6, end_at=1.0
    )

    assert int(face_apply_id) >= 1000
    assert face_apply_id != pulid_nodes.apply_node_id
    # Exactly one loader of each type, two ApplyPulidFlux nodes (GR-07).
    class_counts: dict[str, int] = {}
    for node in wf.values():
        ct = node["class_type"]
        class_counts[ct] = class_counts.get(ct, 0) + 1
    assert class_counts["PulidFluxModelLoader"] == 1
    assert class_counts["PulidFluxInsightFaceLoader"] == 1
    assert class_counts["PulidFluxEvaClipLoader"] == 1
    assert class_counts["ApplyPulidFlux"] == 2
    assert wf[face_apply_id]["inputs"]["model"] == face_model_handle
    assert wf[face_apply_id]["inputs"]["pulid_flux"] == [pulid_nodes.pulid_loader_id, 0]


# --- GR-28: apply_img2img_input + set_unet ---------------------------------


@pytest.mark.parametrize("bad_denoise", [1.0, 1.0000001, 0.0, -0.1, float("nan"), float("inf")])
def test_apply_img2img_input_rejects_invalid_denoise(bad_denoise: float) -> None:
    wf = _pod_template()
    with pytest.raises(ValueError, match="denoise"):
        apply_img2img_input(wf, NodeAllocator(wf), image_name="stage1.png", denoise=bad_denoise)


def test_apply_img2img_input_wires_sampler_and_scheduler_with_allocator() -> None:
    wf = _pod_template()
    before = set(wf.keys())
    alloc = NodeAllocator(wf)

    load_id, encode_id = apply_img2img_input(wf, alloc, image_name="stage1.png", denoise=0.19)

    added = set(wf.keys()) - before
    assert added == {load_id, encode_id}
    assert all(int(nid) >= 1000 for nid in added)
    assert wf[load_id] == {"class_type": "LoadImage", "inputs": {"image": "stage1.png"}}
    assert wf[encode_id] == {
        "class_type": "VAEEncode",
        "inputs": {"pixels": [load_id, 0], "vae": ["10", 0]},
    }
    assert wf["13"]["inputs"]["latent_image"] == [encode_id, 0]
    assert wf["17"]["inputs"]["denoise"] == 0.19


def test_set_unet_updates_node_12_and_rejects_empty() -> None:
    wf = _pod_template()
    set_unet(wf, "flux1-krea-dev_fp8_scaled.safetensors", weight_dtype="fp8_e4m3fn")
    assert wf["12"]["inputs"]["unet_name"] == "flux1-krea-dev_fp8_scaled.safetensors"
    assert wf["12"]["inputs"]["weight_dtype"] == "fp8_e4m3fn"

    with pytest.raises(ValueError, match="unet_name"):
        set_unet(wf, "")


# --- GR-01 / GR-02: configure_detailers by detector model ------------------


def test_configure_detailers_discriminates_by_detector_model_not_literal_id() -> None:
    wf = _pod_template()
    # Relabel 43 -> 77 and 44 -> 88 so literal ids cannot be assumed.
    mapping = {k: k for k in wf}
    mapping["43"] = "77"
    mapping["44"] = "88"
    wf = _relabel_graph(wf, mapping)

    found = find_detailer_nodes(wf)
    assert found == {"face": "77", "hands": "88"}

    remaining = configure_detailers(
        wf, face={"denoise": 0.22, "steps": 20, "scheduler": "beta"}, hands=None
    )
    assert remaining == {"face": "77", "hands": None}
    assert "88" not in wf
    assert "42" not in wf  # unreferenced hand detector provider pruned
    assert wf["77"]["inputs"]["denoise"] == 0.22
    assert wf["77"]["inputs"]["scheduler"] == "beta"
    assert wf["9"]["inputs"]["images"] == ["77", 0]


def test_configure_detailers_prune_both_wires_saveimage_to_vaedecode() -> None:
    wf = _pod_template()
    remaining = configure_detailers(wf, face=None, hands=None)
    assert remaining == {"face": None, "hands": None}
    assert "43" not in wf
    assert "44" not in wf
    assert wf["9"]["inputs"]["images"] == ["8", 0]

    # apply_loras after pruning both detailers must skip face-path cloning.
    before = set(wf.keys())
    apply_loras(
        wf,
        [LoraSpec(lora_name="body.safetensors", lora_strength=0.8)],
        [LoraSpec(lora_name="face.safetensors", lora_strength=0.8)],
    )
    assert set(wf.keys()) - before == {"100"}


# --- GR-29: apply_split_text_encode ----------------------------------------


def test_apply_split_text_encode_swaps_node_6_and_patch_scalars_skips_text() -> None:
    wf = _pod_template()
    apply_loras(wf, [LoraSpec(lora_name="skin.safetensors", lora_strength=0.6)])
    apply_detail_regions(
        wf,
        [DetailRegionSpec(bbox=(0.2, 0.2, 0.2, 0.2), text="region prompt", denoise=0.4)],
        width=768,
        height=1152,
        seed=42,
    )

    apply_split_text_encode(wf, t5xxl="detailed scene", clip_l="short tags", guidance=3.2)

    assert wf["6"]["class_type"] == "CLIPTextEncodeFlux"
    assert wf["6"]["inputs"]["clip"] == ["100", 1]
    assert wf["6"]["inputs"]["t5xxl"] == "detailed scene"
    assert wf["6"]["inputs"]["clip_l"] == "short tags"
    assert wf["6"]["inputs"]["guidance"] == 3.2
    assert "text" not in wf["6"]["inputs"]

    spec = FluxJobSpec(
        job_id=uuid4(),
        prompt="should not overwrite",
        width=768,
        height=1152,
        seed=99,
        steps=24,
        cfg=3.5,
        output_dir="output",
    )
    patch_scalars(wf, spec)
    assert "text" not in wf["6"]["inputs"]
    assert wf["6"]["inputs"]["t5xxl"] == "detailed scene"
    # Detail-region CLIPTextEncode (node 258) stays untouched.
    assert wf["258"]["class_type"] == "CLIPTextEncode"
    assert wf["258"]["inputs"]["text"] == "region prompt"


# --- GR-16: Full worst-case combination with all Inc 7c builders -----------


def test_full_worst_case_combination_all_builders_no_collisions() -> None:
    wf = _pod_template()
    alloc = NodeAllocator(wf)
    body = [LoraSpec(lora_name=f"body_{i}.safetensors", lora_strength=0.7) for i in range(2)]
    face = [LoraSpec(lora_name=f"face_{i}.safetensors", lora_strength=0.8) for i in range(2)]
    cn = ControlNetSpec(
        control_net_name="cn.safetensors", union_type="pose", image_name="pose.png", strength=0.55
    )
    regions = [
        DetailRegionSpec(bbox=(0.1 + 0.15 * i, 0.2, 0.1, 0.1), text=f"r{i}", denoise=0.4)
        for i in range(5)
    ]

    apply_loras(wf, body, face, alloc=alloc)
    pulid_nodes = apply_pulid(wf, alloc, ref_image_name="gold_v2.png", weight=0.9, end_at=1.0)
    face_model = list(wf["43"]["inputs"]["model"])
    face_pulid_id = apply_pulid_to_face_path(wf, alloc, pulid_nodes, face_model, weight=0.5)
    wf["43"]["inputs"]["model"] = [face_pulid_id, 0]
    apply_controlnet(wf, cn, image_name="pose.png")
    apply_img2img_input(wf, alloc, image_name="stage1.png", denoise=0.2)
    apply_split_text_encode(wf, t5xxl="t5 prompt", clip_l="clip prompt")
    apply_detail_regions(wf, regions, width=768, height=1152, seed=7)

    assert int(face_pulid_id) >= 1000
    assert wf["6"]["class_type"] == "CLIPTextEncodeFlux"
    assert wf["22"]["inputs"]["model"] == [pulid_nodes.apply_node_id, 0]


# --- GR-22 / GR-23: WL canonicalize property tests -------------------------


def test_canonicalize_is_relabel_invariant_over_200_random_permutations() -> None:
    wf = _pod_template()
    alloc = NodeAllocator(wf)
    apply_loras(
        wf,
        [LoraSpec(lora_name="body.safetensors", lora_strength=0.8)],
        [LoraSpec(lora_name="face.safetensors", lora_strength=0.9)],
        alloc=alloc,
    )
    apply_pulid(wf, alloc, ref_image_name="gold_v2.png", weight=0.9, end_at=1.0)
    apply_detail_regions(
        wf,
        [DetailRegionSpec(bbox=(0.2, 0.2, 0.3, 0.3), text="detail", denoise=0.35)],
        width=768,
        height=1152,
        seed=123,
    )

    baseline = canonicalize(wf)
    keys = list(wf.keys())
    rng = random.Random(20261214)

    for _ in range(200):
        shuffled_targets = [f"n{i}" for i in range(len(keys))]
        rng.shuffle(shuffled_targets)
        mapping = dict(zip(keys, shuffled_targets, strict=True))
        permuted = _relabel_graph(wf, mapping)
        assert canonicalize(permuted) == baseline


def test_canonicalize_is_wiring_sensitive_for_identical_literal_loras() -> None:
    """GR-23: swapping edges between two identical-literal nodes must change canonical form."""
    base_wf: dict[str, Any] = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "a.safetensors"}},
        "2": {"class_type": "UNETLoader", "inputs": {"unet_name": "b.safetensors"}},
        "3": {
            "class_type": "LoraLoader",
            "inputs": {"lora_name": "same.safetensors", "strength": 0.5, "model": ["1", 0]},
        },
        "4": {
            "class_type": "LoraLoader",
            "inputs": {"lora_name": "same.safetensors", "strength": 0.5, "model": ["2", 0]},
        },
        "5": {"class_type": "SamplerA", "inputs": {"model": ["3", 0]}},
        "6": {"class_type": "SamplerB", "inputs": {"model": ["4", 0]}},
    }
    swapped_wf = copy.deepcopy(base_wf)
    swapped_wf["5"]["inputs"]["model"] = ["4", 0]
    swapped_wf["6"]["inputs"]["model"] = ["3", 0]

    assert canonicalize(base_wf) != canonicalize(swapped_wf)


def test_canonicalize_is_wiring_sensitive_for_identical_empty_clip_encoders() -> None:
    """GR-23: two empty-prompt CLIPTextEncode nodes wired to different CLIPs."""
    base_wf: dict[str, Any] = {
        "1": {"class_type": "CLIPLoader", "inputs": {"name": "clip_a"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"name": "clip_b"}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["1", 0]}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["2", 0]}},
        "5": {"class_type": "Consumer", "inputs": {"pos": ["3", 0], "neg": ["4", 0]}},
    }
    swapped_wf = copy.deepcopy(base_wf)
    swapped_wf["5"]["inputs"]["pos"] = ["4", 0]
    swapped_wf["5"]["inputs"]["neg"] = ["3", 0]

    assert canonicalize(base_wf) != canonicalize(swapped_wf)
