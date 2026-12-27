"""Tests for RenderRecipe, invariants, trigger prepending, and stage builder (Inc 8, GR-01..33)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from agent.graph import find_detailer_nodes
from agent.models import ControlNetSpec, LoraSpec
from agent.recipe import (
    DEFAULT_LORA_CATALOG_PATH,
    FaceDetailerSpec,
    PulidSpec,
    RenderRecipe,
    StageSpec,
    apply_trigger_words,
    build_stage_workflow,
    check_invariants,
    load_lora_catalog,
    normalize_lora_name,
    recipe_sha256,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_PATH = REPO_ROOT / "configs" / "flux_api_pod.json"
H6_RECIPE_PATH = REPO_ROOT / "recipes" / "persona1_two_stage_v1.json"
HERO5_RECIPE_PATH = REPO_ROOT / "recipes" / "_parity_hero5.json"


def _template() -> dict[str, Any]:
    return json.loads(TEMPLATE_PATH.read_text(encoding="utf-8"))


# --- GR-01 / GR-02 / GR-03: Golden recipes & single_face_detailer ----------


def test_shipped_h6_recipe_has_zero_violations_and_exactly_one_face_detailer_in_graph() -> None:
    catalog = load_lora_catalog(DEFAULT_LORA_CATALOG_PATH)
    recipe = RenderRecipe.model_validate_json(H6_RECIPE_PATH.read_text(encoding="utf-8"))

    findings = check_invariants(recipe, catalog)
    violations = [f for f in findings if f.level == "violation"]
    assert not violations, f"unexpected violations on shipped H6 recipe: {violations}"

    # Build both stages and count FACE FaceDetailer nodes across the graphs (GR-01/GR-02).
    tpl = _template()
    wf0, trig0, not_app0 = build_stage_workflow(
        tpl, recipe.stages[0], seed=920001, catalog=catalog, filename_prefix="mw/test_0_1"
    )
    wf1, trig1, not_app1 = build_stage_workflow(
        tpl,
        recipe.stages[1],
        seed=920001,
        catalog=catalog,
        input_image_name="stage0.png",
        filename_prefix="mw/test_1_1",
    )

    assert find_detailer_nodes(wf0) == {"face": None, "hands": None}
    assert find_detailer_nodes(wf1)["face"] is not None
    assert find_detailer_nodes(wf1)["hands"] is None
    assert wf0["9"]["inputs"]["filename_prefix"] == "mw/test_0_1"
    assert wf1["9"]["inputs"]["filename_prefix"] == "mw/test_1_1"
    assert "aidmarealisticskin" in trig0
    assert "skin imperfections." in trig0
    assert "saree" in not_app1  # face-path-only trigger recorded, not leaked to global prompt
    assert "saree" not in wf1["6"]["inputs"]["text"]


def test_parity_hero5_recipe_requires_and_uses_single_face_detailer_waiver() -> None:
    catalog = load_lora_catalog(DEFAULT_LORA_CATALOG_PATH)
    recipe = RenderRecipe.model_validate_json(HERO5_RECIPE_PATH.read_text(encoding="utf-8"))

    findings = check_invariants(recipe, catalog)
    assert not [f for f in findings if f.level == "violation"]
    assert any(f.key == "single_face_detailer" and f.waived for f in findings)

    # Without waiver -> violation (GR-03).
    unwaived = recipe.model_copy(update={"overrides": frozenset()})
    findings2 = check_invariants(unwaived, catalog)
    assert any(f.key == "single_face_detailer" and f.level == "violation" for f in findings2)


# --- GR-04 / GR-05: PuLID stage 0 only, end_at == 1.0, face_detailer.pulid -


def test_pulid_invariants_stage0_and_end_at_and_face_detailer_waiver() -> None:
    catalog = load_lora_catalog(DEFAULT_LORA_CATALOG_PATH)
    recipe = RenderRecipe.model_validate_json(H6_RECIPE_PATH.read_text(encoding="utf-8"))

    # end_at = 0.9999999 rejected; 1 accepted (GR-04).
    bad_stage0 = recipe.stages[0].model_copy(
        update={"pulid": PulidSpec(reference_image=Path("ref.png"), end_at=0.9999999)}
    )
    bad_rec = recipe.model_copy(update={"stages": [bad_stage0, recipe.stages[1]]})
    assert any(
        f.key == "pulid_end_at" and f.level == "violation"
        for f in check_invariants(bad_rec, catalog)
    )

    # Main-path PuLID in stage 1 rejected (GR-04).
    bad_stage1 = recipe.stages[1].model_copy(
        update={"pulid": PulidSpec(reference_image=Path("ref.png"), end_at=1.0)}
    )
    bad_rec2 = recipe.model_copy(update={"stages": [recipe.stages[0], bad_stage1]})
    assert any(
        f.key == "single_pulid" and f.level == "violation"
        for f in check_invariants(bad_rec2, catalog)
    )

    # FaceDetailerSpec.pulid requires waiver "pulid_on_face_detailer" (GR-05 / C4).
    assert "apply_to_face_detailer" not in PulidSpec.model_fields
    fd_with_pulid = FaceDetailerSpec(
        denoise=0.22, pulid=PulidSpec(reference_image=Path("ref.png"), end_at=1.0)
    )
    stage1_e2 = recipe.stages[1].model_copy(update={"face_detailer": fd_with_pulid})
    e2_unwaived = recipe.model_copy(update={"stages": [recipe.stages[0], stage1_e2]})
    assert any(
        f.key == "pulid_on_face_detailer" and f.level == "violation"
        for f in check_invariants(e2_unwaived, catalog)
    )
    e2_waived = e2_unwaived.model_copy(update={"overrides": frozenset({"pulid_on_face_detailer"})})
    assert not [f for f in check_invariants(e2_waived, catalog) if f.level == "violation"]


# --- GR-08 / GR-09 / GR-10 / GR-11: Mode-aware LoRAs & catalog -------------


def test_wardrobe_lora_invariants_and_catalog_normalisation() -> None:
    catalog = load_lora_catalog(DEFAULT_LORA_CATALOG_PATH)
    assert normalize_lora_name("loras/Foo.safetensors") == "Foo.safetensors"
    assert normalize_lora_name("/remote/models/loras/bar.safetensors") == "bar.safetensors"

    nude_lora = LoraSpec(lora_name="remove_clothing_censors_v2.safetensors", lora_strength=0.7)
    unknown_lora = LoraSpec(lora_name="not_in_catalog.safetensors", lora_strength=0.5)

    # Clothed mode forbids nude LoRA on body, face, and skin_refine carriers (GR-08).
    stage = StageSpec(
        name="base",
        kind="txt2img",
        width=768,
        height=1152,
        body_loras=[nude_lora],
        skin_refine_loras=[nude_lora],
        face_detailer=FaceDetailerSpec(denoise=0.22, loras=[nude_lora]),
    )
    rec = RenderRecipe(
        recipe_name="clothed_bad",
        character_id="persona_1",
        wardrobe_mode="clothed",
        stages=[stage],
    )
    violations = [f for f in check_invariants(rec, catalog) if f.key == "wardrobe_loras"]
    assert len(violations) == 3

    # Unknown LoRA -> violation (GR-09).
    rec_unk = RenderRecipe(
        recipe_name="unknown_lora_test",
        character_id="persona_1",
        wardrobe_mode="clothed",
        stages=[
            StageSpec(
                name="base", kind="txt2img", width=768, height=1152, body_loras=[unknown_lora]
            )
        ],
    )
    assert any(
        f.key == "lora_in_catalog" and f.level == "violation"
        for f in check_invariants(rec_unk, catalog)
    )

    # Nude mode without nude stack -> WARNING, not violation (rev-2 Section 13).
    rec_plain = RenderRecipe(
        recipe_name="plain_flux_nude",
        character_id="persona_1",
        wardrobe_mode="nude",
        stages=[StageSpec(name="base", kind="txt2img", width=768, height=1152)],
    )
    findings = check_invariants(rec_plain, catalog)
    assert any(f.key == "nude_stack" and f.level == "warning" for f in findings)
    assert not [f for f in findings if f.level == "violation"]


# --- GR-12 / GR-13 / GR-14: Trigger words idempotency & clip_l cap ---------


def test_trigger_words_idempotent_zero_strength_and_clip_l_limit() -> None:
    catalog = load_lora_catalog(DEFAULT_LORA_CATALOG_PATH)
    stage = StageSpec(
        name="base",
        kind="txt2img",
        width=768,
        height=1152,
        t5xxl="candid 35mm photo",
        clip_l="village portrait",
        body_loras=[
            LoraSpec(lora_name="detailed_imperfect_skin_flux.safetensors", lora_strength=0.4),
            LoraSpec(lora_name="real_skin_texture_flux.safetensors", lora_strength=0.5),
            LoraSpec(lora_name="saree_lora.safetensors", lora_strength=0.0),  # disabled (GR-14)
        ],
    )
    t5_1, cl_1, prep_1, _ = apply_trigger_words(stage, catalog)
    assert prep_1 == [
        "aidmarealisticskin",
        "skin imperfections.",
    ]  # catalog order, 0-strength skipped
    assert t5_1.startswith("aidmarealisticskin, skin imperfections. ")
    assert cl_1 is not None
    assert cl_1.startswith("aidmarealisticskin, skin imperfections. ")

    # Idempotent: applying a second time adds nothing (GR-12).
    stage2 = stage.model_copy(update={"t5xxl": t5_1, "clip_l": cl_1})
    t5_2, cl_2, prep_2, _ = apply_trigger_words(stage2, catalog)
    assert prep_2 == []
    assert t5_2 == t5_1
    assert cl_2 == cl_1

    # clip_l > 50 words AFTER prepend raises ValueError (GR-12).
    long_clip = " ".join(["word"] * 49)
    stage_long = stage.model_copy(update={"clip_l": long_clip})
    with pytest.raises(ValueError, match="50 words"):
        apply_trigger_words(stage_long, catalog)


# --- GR-20 / GR-30 / GR-31 / GR-32: Defaults, validation, sha256 -----------


def test_recipe_validation_defaults_warning_and_canonical_sha256() -> None:
    catalog = load_lora_catalog(DEFAULT_LORA_CATALOG_PATH)

    # GR-20: flags default OFF/None.
    default_stage = StageSpec(name="base", kind="txt2img", width=768, height=1152)
    assert default_stage.patch_model_sampling_dims is False
    assert default_stage.clip_l is None
    assert default_stage.pulid is None
    assert default_stage.face_detailer is None

    # GR-30: invalid stage shapes & extra fields rejected.
    with pytest.raises(ValidationError):
        StageSpec(name="base", kind="txt2img")  # missing width/height
    with pytest.raises(ValidationError):
        StageSpec(name="refine", kind="img2img", width=768, height=1152, denoise=0.2)
    with pytest.raises(ValidationError):
        RenderRecipe(
            recipe_name="Bad Name!",
            character_id="persona_1",
            wardrobe_mode="clothed",
            stages=[default_stage],
        )

    # GR-31: controlnet_strength_floor is a warning, not a violation.
    weak_cn = StageSpec(
        name="base",
        kind="txt2img",
        width=768,
        height=1152,
        controlnet=ControlNetSpec(
            control_net_name="cn.safetensors",
            union_type="pose",
            image_name="p.png",
            strength=0.45,
        ),
    )
    rec_cn = RenderRecipe(
        recipe_name="weak_cn",
        character_id="persona_1",
        wardrobe_mode="clothed",
        stages=[weak_cn],
    )
    assert any(
        f.key == "controlnet_strength_floor" and f.level == "warning"
        for f in check_invariants(rec_cn, catalog)
    )

    # GR-32: canonical recipe_sha256 invariant to float repr (0.9 vs 0.90).
    r1 = RenderRecipe.model_validate_json(H6_RECIPE_PATH.read_text(encoding="utf-8"))
    raw = json.loads(H6_RECIPE_PATH.read_text(encoding="utf-8"))
    raw["stages"][0]["pulid"]["weight"] = 0.9000000000
    r2 = RenderRecipe.model_validate(raw)
    assert recipe_sha256(r1) == recipe_sha256(r2)
