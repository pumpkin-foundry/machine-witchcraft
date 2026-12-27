"""Real parity: shipped recipes must rebuild the RECORDED hero graphs (REVIEW-B C2/H1/H2/M2-M4).

Fixtures under ``tests/fixtures/parity/`` are scrubbed copies of the recorded ComfyUI
workflows (H6 and H5, stage 1 = pose lock, stage 2 = Krea refine): the prompt text is
replaced by ``PLACEHOLDER_PROMPT`` (the recorded trigger prefix is kept), nothing else
is altered. ``canonicalize`` prunes nodes unreachable from SaveImage (recorded graphs
keep skipped detailers as orphans) and is otherwise relabel-invariant and exact.

Documented waivers (hero5 parity recipe only):
* ``single_face_detailer`` - recorded H5 runs a FaceDetailer in BOTH stages.
* ``single_pulid`` - recorded H5 stage 2 keeps main-path PuLID on.
Both are listed in ``recipe.overrides`` and echoed into every stage meta.json.
"""

from __future__ import annotations

import copy
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from agent.graph import canonicalize, configure_detailers, find_detailer_nodes, patch_scalars
from agent.models import FluxJobSpec
from agent.recipe import (
    DEFAULT_LORA_CATALOG_PATH,
    PulidSpec,
    RenderRecipe,
    StageSpec,
    apply_trigger_words,
    build_stage_workflow,
    check_invariants,
    load_lora_catalog,
    read_png_size,
)
from tests.recipe_helpers import with_dummy_reference

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "parity"
TEMPLATE_PATH = REPO_ROOT / "configs" / "flux_api_pod.json"
H6_RECIPE_PATH = REPO_ROOT / "recipes" / "persona1_two_stage_v1.json"
HERO5_RECIPE_PATH = REPO_ROOT / "recipes" / "_parity_hero5.json"
PLACEHOLDER = "PLACEHOLDER_PROMPT"
RECORDED_PREFIX = "aidmarealisticskin, skin imperfections. "
SEED = 920001


def _template() -> dict[str, Any]:
    return json.loads(TEMPLATE_PATH.read_text(encoding="utf-8"))


def _fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / f"{name}.workflow.json").read_text(encoding="utf-8"))


def _signature_counter(wf: dict[str, Any]) -> Counter[str]:
    """Link-free node signatures of the pruned graph, for a readable diff on mismatch."""
    canon = canonicalize(wf)
    sigs: Counter[str] = Counter()
    for node in canon.values():
        lits = {k: v for k, v in node["inputs"].items() if not isinstance(v, list)}
        sigs[json.dumps([node["class_type"], lits], sort_keys=True)] += 1
    return sigs


def _assert_parity(built: dict[str, Any], recorded: dict[str, Any], label: str) -> None:
    if canonicalize(built) == canonicalize(recorded):
        return
    b, r = _signature_counter(built), _signature_counter(recorded)
    only_built = sorted((b - r).elements())
    only_recorded = sorted((r - b).elements())
    pytest.fail(
        f"{label}: canonical graph differs from recorded.\n"
        f"only in built: {only_built}\nonly in recorded: {only_recorded}"
    )


def _build_stage(
    recipe_path: Path, idx: int, recorded: dict[str, Any], *, img2img: bool
) -> dict[str, Any]:
    catalog = load_lora_catalog(DEFAULT_LORA_CATALOG_PATH)
    recipe = RenderRecipe.model_validate_json(recipe_path.read_text(encoding="utf-8"))
    stage = recipe.stages[idx].model_copy(update={"t5xxl": PLACEHOLDER})
    kwargs: dict[str, Any] = {"filename_prefix": "ComfyUI"}
    if img2img:
        kwargs["input_image_name"] = recorded["700"]["inputs"]["image"]
        kwargs["input_size"] = (768, 1152)
    else:
        kwargs["controlnet_image_name"] = recorded["200"]["inputs"]["image"]
    if stage.pulid is not None:
        kwargs["pulid_ref_image_name"] = recorded["600"]["inputs"]["image"]
    wf, _, _ = build_stage_workflow(_template(), stage, seed=SEED, catalog=catalog, **kwargs)
    return wf


def test_parity_h6() -> None:
    for idx, name, img2img in ((0, "h6_stage1", False), (1, "h6_stage2", True)):
        recorded = _fixture(name)
        built = _build_stage(H6_RECIPE_PATH, idx, recorded, img2img=img2img)
        _assert_parity(built, recorded, f"H6 {name}")


def test_parity_hero5() -> None:
    for idx, name, img2img in ((0, "h5_stage1", False), (1, "h5_stage2", True)):
        recorded = _fixture(name)
        built = _build_stage(HERO5_RECIPE_PATH, idx, recorded, img2img=img2img)
        _assert_parity(built, recorded, f"H5 {name}")


def test_parity_fixtures_contain_no_prose_or_infrastructure_strings() -> None:
    for path in sorted(FIXTURES.glob("*.workflow.json")):
        wf = json.loads(path.read_text(encoding="utf-8"))
        assert wf["6"]["inputs"]["text"] == RECORDED_PREFIX + PLACEHOLDER
        for node in wf.values():
            for key, value in node["inputs"].items():
                if isinstance(value, str):
                    assert len(value) < 70, f"{path.name}: long string in {key}"
        raw = path.read_text(encoding="utf-8").lower()
        for bad in ("runpod", "proxy", "http", "token", "secret", "api_key"):
            assert bad not in raw


def test_parity_hero5_recipe_waivers_are_exactly_the_documented_ones() -> None:
    catalog = load_lora_catalog(DEFAULT_LORA_CATALOG_PATH)
    recipe = RenderRecipe.model_validate_json(HERO5_RECIPE_PATH.read_text(encoding="utf-8"))
    assert recipe.overrides == frozenset({"single_face_detailer", "single_pulid"})
    findings = check_invariants(recipe, catalog)
    assert not [f for f in findings if f.level == "violation"]
    assert {f.key for f in findings if f.waived} == {"single_face_detailer", "single_pulid"}


def test_check_invariants_single_pulid_is_violation_without_waiver_and_waivable() -> None:
    catalog = load_lora_catalog(DEFAULT_LORA_CATALOG_PATH)
    raw = json.loads(HERO5_RECIPE_PATH.read_text(encoding="utf-8"))
    raw["overrides"] = ["single_face_detailer"]
    recipe = RenderRecipe.model_validate(raw)
    findings = check_invariants(recipe, catalog)
    assert any(f.key == "single_pulid" and f.level == "violation" for f in findings)


# --- (b) sampler scheduler / sampler_name are written to the graph ---------


def _txt2img_stage(**over: Any) -> StageSpec:
    data: dict[str, Any] = {
        "name": "pose_lock",
        "kind": "txt2img",
        "width": 768,
        "height": 1152,
        "t5xxl": "x",
    }
    data.update(over)
    return StageSpec.model_validate(data)


def test_build_stage_workflow_writes_sampler_scheduler() -> None:
    catalog = load_lora_catalog(DEFAULT_LORA_CATALOG_PATH)
    stage = _txt2img_stage(sampler={"steps": 26, "guidance": 2.5, "scheduler": "beta"})
    wf, _, _ = build_stage_workflow(_template(), stage, seed=1, catalog=catalog)
    assert wf["17"]["inputs"]["scheduler"] == "beta"
    assert wf["17"]["inputs"]["steps"] == 26
    assert wf["26"]["inputs"]["guidance"] == 2.5


def test_build_stage_workflow_writes_sampler_name() -> None:
    catalog = load_lora_catalog(DEFAULT_LORA_CATALOG_PATH)
    stage = _txt2img_stage(sampler={"sampler_name": "dpmpp_2m"})
    wf, _, _ = build_stage_workflow(_template(), stage, seed=1, catalog=catalog)
    assert wf["16"]["inputs"]["sampler_name"] == "dpmpp_2m"


# --- (c) face and hand denoise are independent -----------------------------


def test_configure_then_patch_scalars_keeps_face_and_hand_denoise_independent() -> None:
    wf = _template()
    configure_detailers(wf, face={"denoise": 0.22}, hands={"denoise": 0.4})
    spec = FluxJobSpec(
        job_id="00000000-0000-0000-0000-000000000001", prompt="x", seed=1, detailer_denoise=0.22
    )
    patch_scalars(wf, spec, patch_detailer_denoise=False)
    ids = find_detailer_nodes(wf)
    assert ids["face"] is not None
    assert ids["hands"] is not None
    assert wf[ids["face"]]["inputs"]["denoise"] == 0.22
    assert wf[ids["hands"]]["inputs"]["denoise"] == 0.4


def test_patch_scalars_legacy_default_still_writes_both_detailers() -> None:
    wf = _template()
    spec = FluxJobSpec(
        job_id="00000000-0000-0000-0000-000000000001", prompt="x", seed=1, detailer_denoise=0.3
    )
    patch_scalars(wf, spec)
    assert wf["43"]["inputs"]["denoise"] == 0.3
    assert wf["44"]["inputs"]["denoise"] == 0.3


def test_build_stage_workflow_face_and_hand_denoise_independent() -> None:
    catalog = load_lora_catalog(DEFAULT_LORA_CATALOG_PATH)
    stage = _txt2img_stage(
        face_detailer={"denoise": 0.22, "scheduler": "beta"},
        hand_detailer={"denoise": 0.4, "scheduler": "simple"},
    )
    wf, _, _ = build_stage_workflow(_template(), stage, seed=1, catalog=catalog)
    ids = find_detailer_nodes(wf)
    assert wf[ids["face"] or ""]["inputs"]["denoise"] == 0.22
    assert wf[ids["hands"] or ""]["inputs"]["denoise"] == 0.4


def test_build_stage_workflow_hands_only_denoise_not_overwritten() -> None:
    catalog = load_lora_catalog(DEFAULT_LORA_CATALOG_PATH)
    stage = _txt2img_stage(hand_detailer={"denoise": 0.15})
    wf, _, _ = build_stage_workflow(_template(), stage, seed=1, catalog=catalog)
    ids = find_detailer_nodes(wf)
    assert ids["face"] is None
    assert wf[ids["hands"] or ""]["inputs"]["denoise"] == 0.15


# --- (e) canonicalize prunes unreachable nodes ------------------------------


def test_canonicalize_prunes_nodes_unreachable_from_save_image() -> None:
    base = _fixture("h6_stage2")
    with_orphan = copy.deepcopy(base)
    with_orphan["9999"] = {"class_type": "LoadImage", "inputs": {"image": "orphan.png"}}
    assert canonicalize(with_orphan) == canonicalize(base)
    # an orphan chain that *does* feed SaveImage must still matter
    changed = copy.deepcopy(base)
    changed["17"]["inputs"]["denoise"] = 0.5
    assert canonicalize(changed) != canonicalize(base)


def test_canonicalize_without_save_image_keeps_all_nodes() -> None:
    wf = {"1": {"class_type": "A", "inputs": {}}, "2": {"class_type": "B", "inputs": {}}}
    assert len(canonicalize(wf)) == 2


# --- (f) trigger prefix join -------------------------------------------------


def test_trigger_prefix_matches_recorded_text_exactly() -> None:
    catalog = load_lora_catalog(DEFAULT_LORA_CATALOG_PATH)
    recipe = RenderRecipe.model_validate_json(H6_RECIPE_PATH.read_text(encoding="utf-8"))
    stage = recipe.stages[0].model_copy(update={"t5xxl": PLACEHOLDER})
    t5, _, _, _ = apply_trigger_words(stage, catalog)
    assert t5 == RECORDED_PREFIX + PLACEHOLDER
    assert t5 == _fixture("h6_stage1")["6"]["inputs"]["text"]


def test_trigger_prefix_non_terminal_trigger_uses_comma_join() -> None:
    catalog = load_lora_catalog(DEFAULT_LORA_CATALOG_PATH)
    stage = _txt2img_stage(
        body_loras=[{"lora_name": "real_skin_texture_flux.safetensors", "lora_strength": 0.5}],
        t5xxl="a photo",
    )
    t5, _, _, _ = apply_trigger_words(stage, catalog)
    assert t5 == "aidmarealisticskin, a photo"


# --- (g) PuLID InsightFace provider ------------------------------------------


def _pulid_stage(**pulid_over: Any) -> StageSpec:
    pulid: dict[str, Any] = {"reference_image": "ref.png"}
    pulid.update(pulid_over)
    return _txt2img_stage(pulid=pulid)


def _provider(wf: dict[str, Any]) -> str:
    nodes = [n for n in wf.values() if n["class_type"] == "PulidFluxInsightFaceLoader"]
    assert len(nodes) == 1
    return str(nodes[0]["inputs"]["provider"])


def test_pulid_provider_defaults_to_cuda() -> None:
    catalog = load_lora_catalog(DEFAULT_LORA_CATALOG_PATH)
    wf, _, _ = build_stage_workflow(
        _template(), _pulid_stage(), seed=1, catalog=catalog, pulid_ref_image_name="ref.png"
    )
    assert _provider(wf) == "CUDA"


def test_pulid_provider_explicit_cpu_is_honoured_and_invalid_rejected() -> None:
    catalog = load_lora_catalog(DEFAULT_LORA_CATALOG_PATH)
    wf, _, _ = build_stage_workflow(
        _template(),
        _pulid_stage(provider="CPU"),
        seed=1,
        catalog=catalog,
        pulid_ref_image_name="ref.png",
    )
    assert _provider(wf) == "CPU"
    with pytest.raises(ValidationError):
        PulidSpec.model_validate({"reference_image": "r.png", "provider": "TPU"})


def test_face_path_pulid_loader_uses_face_spec_provider() -> None:
    catalog = load_lora_catalog(DEFAULT_LORA_CATALOG_PATH)
    stage = _txt2img_stage(
        face_detailer={
            "denoise": 0.3,
            "pulid": {"reference_image": "ref.png", "provider": "CPU"},
        }
    )
    wf, _, _ = build_stage_workflow(
        _template(), stage, seed=1, catalog=catalog, pulid_ref_image_name="ref.png"
    )
    assert _provider(wf) == "CPU"


# --- (h) skin_refine_loras: explicit error, never a silent no-op -------------


def test_skin_refine_loras_is_an_invariant_violation_and_builder_error() -> None:
    catalog = load_lora_catalog(DEFAULT_LORA_CATALOG_PATH)
    raw = json.loads(H6_RECIPE_PATH.read_text(encoding="utf-8"))
    raw["stages"][1]["skin_refine_loras"] = [
        {"lora_name": "real_skin_texture_flux.safetensors", "lora_strength": 0.5}
    ]
    recipe = RenderRecipe.model_validate(raw)
    findings = check_invariants(recipe, catalog)
    assert any(
        f.key == "skin_refine_loras_unsupported" and f.level == "violation" for f in findings
    )
    with pytest.raises(ValueError, match="skin_refine_loras"):
        build_stage_workflow(
            _template(), recipe.stages[1], seed=1, catalog=catalog, input_image_name="a.png"
        )


# --- (i) img2img uses the previous stage's real dimensions -------------------


def test_img2img_uses_input_size_for_latent_node() -> None:
    catalog = load_lora_catalog(DEFAULT_LORA_CATALOG_PATH)
    stage = StageSpec.model_validate(
        {"name": "krea_refine", "kind": "img2img", "denoise": 0.2, "t5xxl": "x"}
    )
    wf, _, _ = build_stage_workflow(
        _template(),
        stage,
        seed=1,
        catalog=catalog,
        input_image_name="a.png",
        input_size=(768, 1152),
    )
    assert wf["27"]["inputs"]["width"] == 768
    assert wf["27"]["inputs"]["height"] == 1152


def test_img2img_without_input_size_keeps_legacy_1024_default() -> None:
    catalog = load_lora_catalog(DEFAULT_LORA_CATALOG_PATH)
    stage = StageSpec.model_validate(
        {"name": "krea_refine", "kind": "img2img", "denoise": 0.2, "t5xxl": "x"}
    )
    wf, _, _ = build_stage_workflow(
        _template(), stage, seed=1, catalog=catalog, input_image_name="a.png"
    )
    assert wf["27"]["inputs"]["width"] == 1024


def test_read_png_size_parses_ihdr_and_rejects_garbage(tmp_path: Path) -> None:
    import struct

    good = tmp_path / "ok.png"
    good.write_bytes(
        b"\x89PNG\r\n\x1a\n" + struct.pack(">I4sII", 13, b"IHDR", 768, 1152) + b"\x00" * 9
    )
    assert read_png_size(good) == (768, 1152)
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not a png")
    assert read_png_size(bad) is None
    assert read_png_size(tmp_path / "missing.png") is None


# --- backward compatibility: agy-shaped recipes (structure only) -------------


def _agy_recipe(*, with_controlnet: bool, nude: bool) -> dict[str, Any]:
    """Structure-only copy of the dataset recipe shape (schema_version=1); placeholder prompt."""
    stage0: dict[str, Any] = {
        "name": "pose_lock",
        "kind": "txt2img",
        "unet": "flux1-dev-fp8.safetensors",
        "width": 768,
        "height": 1152,
        "denoise": 1.0,
        "sampler": {
            "steps": 24,
            "guidance": 3.5,
            "sampler_name": "euler",
            "scheduler": "simple",
        },
        "t5xxl": PLACEHOLDER,
        "body_loras": (
            [
                {"lora_name": "remove_clothing_censors_v2.safetensors", "lora_strength": 0.7},
                {"lora_name": "natural_breasts_flux.safetensors", "lora_strength": 0.6},
            ]
            if nude
            else []
        ),
        "controlnet": (
            {
                "control_net_name": "FLUX.1-dev-ControlNet-Union-Pro.safetensors",
                "union_type": "pose",
                "image_name": "mw_poses/mw_0000000000000000.png",
                "strength": 0.55,
                "start_percent": 0.0,
                "end_percent": 0.45,
            }
            if with_controlnet
            else None
        ),
        "pulid": {
            "reference_image": "output/persona_1_gold_v2_seed910004.png",
            "weight": 0.9,
            "start_at": 0.0,
            "end_at": 1.0,
        },
        "face_detailer": None,
        "hand_detailer": None,
        "patch_model_sampling_dims": False,
    }
    stage1: dict[str, Any] = {
        "name": "krea_refine",
        "kind": "img2img",
        "unet": "flux1-krea-dev_fp8_scaled.safetensors",
        "denoise": 0.19,
        "sampler": {
            "steps": 20,
            "guidance": 3.5,
            "sampler_name": "euler",
            "scheduler": "simple",
        },
        "t5xxl": PLACEHOLDER,
        "body_loras": [
            {"lora_name": "amateurphoto-v6-forcu.safetensors", "lora_strength": 0.35},
            {"lora_name": "real_skin_texture_flux.safetensors", "lora_strength": 0.5},
            {"lora_name": "detailed_imperfect_skin_flux.safetensors", "lora_strength": 0.4},
        ],
        "face_detailer": {
            "denoise": 0.28,
            "steps": 20,
            "scheduler": "beta",
            "loras": [{"lora_name": "saree_lora.safetensors", "lora_strength": 0.9}],
            "pulid": None,
        },
        "hand_detailer": {"denoise": 0.28, "steps": 18, "scheduler": "beta"},
        "patch_model_sampling_dims": False,
    }
    return {
        "schema_version": 1,
        "recipe_name": "ds_compat_shape",
        "character_id": "persona_1",
        "wardrobe_mode": "nude_draped" if nude else "clothed",
        "pose_id": "wide_one_arm_sway" if with_controlnet else "selfie_pov_mid",
        "stages": [stage0, stage1],
        "overrides": [],
    }


@pytest.mark.parametrize(("with_controlnet", "nude"), [(True, True), (False, False)])
def test_compat_agy_shaped_recipe_loads_validates_and_builds(
    with_controlnet: bool, nude: bool
) -> None:
    catalog = load_lora_catalog(DEFAULT_LORA_CATALOG_PATH)
    recipe = RenderRecipe.model_validate(_agy_recipe(with_controlnet=with_controlnet, nude=nude))
    assert not [f for f in check_invariants(recipe, catalog) if f.level == "violation"]
    wf0, _, _ = build_stage_workflow(
        _template(),
        recipe.stages[0],
        seed=7,
        catalog=catalog,
        pulid_ref_image_name="ref.png",
        controlnet_image_name="pose.png" if with_controlnet else "",
    )
    wf1, _, _ = build_stage_workflow(
        _template(), recipe.stages[1], seed=7, catalog=catalog, input_image_name="s0.png"
    )
    assert wf0["17"]["inputs"]["scheduler"] == "simple"
    assert wf0["27"]["inputs"]["width"] == 768
    ids = find_detailer_nodes(wf1)
    assert wf1[ids["face"] or ""]["inputs"]["denoise"] == 0.28
    assert wf1[ids["hands"] or ""]["inputs"]["denoise"] == 0.28
    assert wf1[ids["hands"] or ""]["inputs"]["steps"] == 18
    assert wf1["17"]["inputs"]["scheduler"] == "simple"
    assert ("ControlNetApplyAdvanced" in {n["class_type"] for n in wf0.values()}) is with_controlnet


# --- runner: waivers recorded in meta, real PNG size threaded to img2img -----


async def test_runner_records_overrides_and_waived_invariants_in_stage_meta(
    tmp_path: Path,
) -> None:
    from agent.runner import run_recipe
    from tests.test_runner import FakeComfyRunnerClient

    recipe = with_dummy_reference(
        RenderRecipe.model_validate_json(HERO5_RECIPE_PATH.read_text(encoding="utf-8"))
    )
    client = FakeComfyRunnerClient()
    await run_recipe(
        recipe,
        template=_template(),
        catalog=load_lora_catalog(DEFAULT_LORA_CATALOG_PATH),
        client=client,
        output_root=tmp_path,
        seed=SEED,
        run_id="11111111-1111-1111-1111-111111111111",
    )
    run_dir = tmp_path / "runs" / "11111111-1111-1111-1111-111111111111"
    meta = json.loads((run_dir / "1_krea_refine.meta.json").read_text(encoding="utf-8"))
    assert meta["overrides"] == ["single_face_detailer", "single_pulid"]
    assert meta["waived_invariants"] == ["single_face_detailer", "single_pulid"]


async def test_runner_threads_real_png_size_into_img2img_stage(tmp_path: Path) -> None:
    from agent.runner import run_recipe
    from tests.test_runner import FakeComfyRunnerClient

    recipe = with_dummy_reference(
        RenderRecipe.model_validate_json(H6_RECIPE_PATH.read_text(encoding="utf-8"))
    )
    client = FakeComfyRunnerClient()  # its fake download is a real 16x16 PNG
    await run_recipe(
        recipe,
        template=_template(),
        catalog=load_lora_catalog(DEFAULT_LORA_CATALOG_PATH),
        client=client,
        output_root=tmp_path,
        seed=SEED,
        run_id="22222222-2222-2222-2222-222222222222",
    )
    assert client.submitted[0]["27"]["inputs"]["width"] == 768
    assert client.submitted[1]["27"]["inputs"]["width"] == 16
    assert client.submitted[1]["27"]["inputs"]["height"] == 16
