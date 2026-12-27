"""Recipe models, LoRA catalog, invariants, trigger prepending, and stage builder (Inc 8)."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import struct
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_serializer, model_validator

from agent.graph import (
    NodeAllocator,
    _patch,
    apply_controlnet,
    apply_detail_regions,
    apply_img2img_input,
    apply_loras,
    apply_pulid,
    apply_pulid_to_face_path,
    apply_split_text_encode,
    configure_detailers,
    patch_scalars,
    set_unet,
)
from agent.models import ControlNetSpec, DetailRegionSpec, FluxJobSpec, LoraSpec
from agent.qa.models import WardrobeMode

STAGE_NAMES: Final[frozenset[str]] = frozenset({"base", "krea_refine", "pose_lock", "refine"})
DEFAULT_LORA_CATALOG_PATH: Final[Path] = (
    Path(__file__).resolve().parent.parent / "configs" / "lora_catalog.json"
)
MAX_CLIP_L_WORDS: Final[int] = 50


class LoraCatalogEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tags: list[str] = Field(default_factory=list)
    trigger: str | None = None


class LoraCatalog(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    loras: dict[str, LoraCatalogEntry]


def load_lora_catalog(path: Path = DEFAULT_LORA_CATALOG_PATH) -> LoraCatalog:
    return LoraCatalog.model_validate_json(path.read_text(encoding="utf-8"))


def normalize_lora_name(raw: str) -> str:
    """Normalize a LoRA path: strip leading ``loras/``, take basename, preserve case (GR-10)."""
    cleaned = raw.replace("\\", "/")
    if cleaned.startswith("loras/"):
        cleaned = cleaned[len("loras/") :]
    return cleaned.rsplit("/", maxsplit=1)[-1]


class ExperimentRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    arm: str = Field(min_length=1)
    pair_key: str = Field(min_length=1)


class PulidSpec(BaseModel):
    """Main-path PuLID spec (``apply_to_face_detailer`` deliberately removed per C4)."""

    model_config = ConfigDict(extra="forbid")

    reference_image: Path
    weight: float = Field(default=0.9, gt=0.0, le=2.0)
    start_at: float = Field(default=0.0, ge=0.0, le=1.0)
    end_at: float = Field(default=1.0, ge=0.0, le=1.0)
    model_file: str = "pulid_flux_v0.9.1.safetensors"
    # InsightFace execution provider. Recorded hero graphs used CUDA; agy's recipes carry no
    # such key, so the default is what they get (they run on GPU pods).
    provider: Literal["CPU", "CUDA", "ROCM"] = "CUDA"


class FaceDetailerSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    denoise: float = Field(gt=0.0, le=1.0)
    steps: int = Field(default=20, ge=1)
    scheduler: str = "beta"
    loras: list[LoraSpec] = Field(default_factory=list)
    pulid: PulidSpec | None = None


class HandDetailerSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    denoise: float = Field(gt=0.0, le=1.0)
    steps: int = Field(default=20, ge=1)
    scheduler: str = "simple"


class SamplerSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    steps: int = Field(default=20, ge=1)
    guidance: float = Field(default=3.5, gt=0.0)
    sampler_name: str = "euler"
    scheduler: str = "simple"


class StageSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    kind: Literal["txt2img", "img2img"]
    unet: str = "flux1-dev-fp8.safetensors"
    weight_dtype: str | None = None
    width: int | None = Field(default=None, ge=64)
    height: int | None = Field(default=None, ge=64)
    denoise: float = Field(default=1.0, gt=0.0, le=1.0)
    sampler: SamplerSpec = Field(default_factory=SamplerSpec)
    t5xxl: str = ""
    clip_l: str | None = None
    body_loras: list[LoraSpec] = Field(default_factory=list)
    detail_regions: list[DetailRegionSpec] = Field(default_factory=list)
    skin_refine_loras: list[LoraSpec] = Field(default_factory=list)
    controlnet: ControlNetSpec | None = None
    pulid: PulidSpec | None = None
    face_detailer: FaceDetailerSpec | None = None
    hand_detailer: HandDetailerSpec | None = None
    patch_model_sampling_dims: bool = False

    @model_validator(mode="after")
    def _validate_stage_shape(self) -> StageSpec:
        if self.kind == "txt2img":
            if self.width is None or self.height is None:
                raise ValueError("txt2img stage requires both width and height")
        else:
            if self.width is not None or self.height is not None:
                raise ValueError("img2img stage forbids explicit width/height")
            if self.denoise >= 1.0:
                raise ValueError("img2img stage requires denoise < 1.0")
        return self


class RenderRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    recipe_name: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    character_id: str = Field(min_length=1)
    wardrobe_mode: WardrobeMode
    pose_id: str | None = None
    skeleton: Path | None = None
    experiment: ExperimentRef | None = None
    stages: list[StageSpec] = Field(min_length=1, max_length=4)
    overrides: frozenset[str] = frozenset()

    @field_serializer("overrides")
    def _serialize_overrides(self, value: frozenset[str]) -> list[str]:
        # A frozenset iterates in string-hash order, which differs per process
        # (PYTHONHASHSEED): sort so the JSON form, and recipe_sha256, are stable.
        return sorted(value)


class InvariantFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str
    level: Literal["violation", "warning"]
    message: str
    waived: bool = False


def _canonicalize_numbers(obj: Any) -> Any:
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, float):
        return round(obj, 10)
    if isinstance(obj, dict):
        return {k: _canonicalize_numbers(v) for k, v in sorted(obj.items())}
    if isinstance(obj, list):
        return [_canonicalize_numbers(v) for v in obj]
    return obj


def recipe_sha256(recipe: RenderRecipe) -> str:
    """Canonical SHA-256 of ``recipe`` invariant to key order / whitespace / float repr (GR-32)."""
    data = _canonicalize_numbers(recipe.model_dump(mode="json"))
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _normalize_trigger_text(text: str) -> str:
    collapsed = re.sub(r"\s+", " ", text.strip().lower())
    return collapsed.rstrip(".,;:!?")


def _prompt_starts_with_trigger(prompt: str, trigger: str) -> tuple[bool, str]:
    """Prefix check (M2-E): does ``prompt`` START with ``trigger``?

    'Appears anywhere' was wrong: prose that happens to contain a trigger phrase (the H6 prompt
    says 'skin imperfections' once) suppressed the prepend and changed the recorded text.
    Returns ``(present, remaining_prompt)`` where ``remaining_prompt`` is the normalised prompt
    with the leading trigger and its separators removed.
    """
    norm_trig = _normalize_trigger_text(trigger)
    norm_prompt = re.sub(r"\s+", " ", prompt.strip().lower())
    if not norm_trig:
        return True, norm_prompt
    m = re.match(re.escape(norm_trig) + r"(?!\w)[\s.,;:!?]*", norm_prompt)
    if m is None:
        return False, norm_prompt
    return True, norm_prompt[m.end() :]


def _missing_leading_triggers(prompt: str, triggers: list[str]) -> list[str]:
    """Triggers (in order) that the prompt does not already open with.

    Present triggers are consumed in sequence from the start of the prompt, so a prompt that is
    already ``<trigger block> <prose>`` yields ``[]`` (idempotent) and one that merely mentions
    a trigger later yields that trigger as missing.
    """
    remaining = prompt
    missing: list[str] = []
    for trig in triggers:
        present, rest = _prompt_starts_with_trigger(remaining, trig)
        if present:
            remaining = rest
        else:
            missing.append(trig)
    return missing


def _join_triggers(triggers: list[str], text: str) -> str:
    """Prefix ``text`` with ``triggers``; a sentence-final trigger ('x.') joins with a space.

    The recorded graphs read ``aidmarealisticskin, skin imperfections. <prompt>`` (no comma
    after the period); a comma join is kept for triggers that do not end a sentence.
    """
    if not triggers:
        return text
    prefix = ", ".join(triggers)
    sep = " " if prefix.endswith((".", "!", "?")) else ", "
    return f"{prefix}{sep}{text}".strip(", ")


def apply_trigger_words(
    stage: StageSpec,
    catalog: LoraCatalog,
) -> tuple[str, str | None, list[str], list[str]]:
    """Prepend body-path LoRA triggers idempotently; record face-only triggers as unapplied (GR-12/13/14).

    Returns:
        ``(new_t5xxl, new_clip_l, triggers_prepended, trigger_not_applied)``.
    Raises:
        ValueError: If ``clip_l`` exceeds ``MAX_CLIP_L_WORDS`` (50 words) AFTER prepend.
    """
    body_names = {
        normalize_lora_name(lora.comfy_name)
        for lora in stage.body_loras
        if lora.lora_strength > 0.0
    }
    face_names: set[str] = set()
    if stage.face_detailer is not None:
        face_names = {
            normalize_lora_name(lora.comfy_name)
            for lora in stage.face_detailer.loras
            if lora.lora_strength > 0.0
        }

    # Catalog-order deterministic iteration (GR-12).
    to_prepend_t5: list[str] = []
    to_prepend_clip: list[str] = []
    triggers_prepended: list[str] = []
    trigger_not_applied: list[str] = []

    body_triggers: list[str] = []
    for lora_key, entry in catalog.loras.items():
        if not entry.trigger:
            continue
        if lora_key in body_names:
            body_triggers.append(entry.trigger)
        elif lora_key in face_names:
            # Face-path-only trigger is NOT added to global prompt (GR-13).
            trigger_not_applied.append(entry.trigger)

    to_prepend_t5 = _missing_leading_triggers(stage.t5xxl, body_triggers)
    triggers_prepended = list(to_prepend_t5)
    if stage.clip_l is not None:
        to_prepend_clip = _missing_leading_triggers(stage.clip_l, body_triggers)

    new_t5 = _join_triggers(to_prepend_t5, stage.t5xxl)
    new_clip: str | None = stage.clip_l
    if stage.clip_l is not None and to_prepend_clip:
        new_clip = _join_triggers(to_prepend_clip, stage.clip_l)

    if new_clip is not None:
        word_count = len(new_clip.split())
        if word_count > MAX_CLIP_L_WORDS:
            raise ValueError(
                f"clip_l exceeds {MAX_CLIP_L_WORDS} words after trigger prepend ({word_count} words)"
            )

    return new_t5, new_clip, triggers_prepended, trigger_not_applied


def check_invariants(
    recipe: RenderRecipe,
    catalog: LoraCatalog,
    *,
    experiments: Mapping[str, Any] | None = None,
) -> list[InvariantFinding]:
    """Validate all Section 4.4 recipe invariants, returning violations and warnings."""
    findings: list[InvariantFinding] = []
    overrides = recipe.overrides

    def _emit(
        key: str, level: Literal["violation", "warning"], msg: str, *, waivable: bool = False
    ) -> None:
        if waivable and key in overrides:
            findings.append(InvariantFinding(key=key, level="warning", message=msg, waived=True))
        else:
            findings.append(InvariantFinding(key=key, level=level, message=msg, waived=False))

    # Experiment registration check.
    if recipe.experiment is not None and experiments is not None:
        exp = experiments.get(recipe.experiment.id)
        if not isinstance(exp, dict):
            _emit(
                "experiment_unknown", "violation", f"unknown experiment id {recipe.experiment.id!r}"
            )
        else:
            arms = exp.get("arms", {})
            if not isinstance(arms, dict) or recipe.experiment.arm not in arms:
                _emit(
                    "experiment_arm_unknown",
                    "violation",
                    f"unknown arm {recipe.experiment.arm!r} for experiment {recipe.experiment.id!r}",
                )

    # single_face_detailer (FACE detailers only; hand detailers do not count — GR-01/03).
    fd_stages = [i for i, s in enumerate(recipe.stages) if s.face_detailer is not None]
    if len(fd_stages) > 1:
        _emit(
            "single_face_detailer",
            "violation",
            f"face_detailer enabled on {len(fd_stages)} stages ({fd_stages}); max 1",
            waivable=True,
        )

    for idx, stage in enumerate(recipe.stages):
        # stage_name_vocab
        if stage.name not in STAGE_NAMES:
            _emit(
                "stage_name_vocab",
                "violation",
                f"stage {idx} name {stage.name!r} not in {sorted(STAGE_NAMES)}",
            )

        # img2img_not_first
        if idx == 0 and stage.kind == "img2img":
            _emit("img2img_not_first", "violation", "stage 0 cannot be img2img")

        # controlnet_txt2img_only & controlnet_strength_floor
        if stage.controlnet is not None:
            if stage.kind != "txt2img":
                _emit(
                    "controlnet_txt2img_only",
                    "violation",
                    f"stage {idx} ({stage.kind}) cannot use controlnet",
                )
            if stage.controlnet.strength < 0.5:
                _emit(
                    "controlnet_strength_floor",
                    "warning",
                    f"stage {idx} controlnet strength {stage.controlnet.strength} < 0.5",
                )

        # single_pulid & pulid_end_at (GR-04)
        if stage.pulid is not None:
            if idx != 0:
                _emit(
                    "single_pulid",
                    "violation",
                    f"main-path pulid is only allowed in stage 0 (found in {idx})",
                    waivable=True,
                )
            if stage.pulid.end_at < 1.0:
                _emit(
                    "pulid_end_at",
                    "violation",
                    f"stage {idx} pulid end_at={stage.pulid.end_at} < 1.0",
                )

        # pulid_on_face_detailer (C4)
        if stage.face_detailer is not None and stage.face_detailer.pulid is not None:
            if stage.face_detailer.pulid.end_at < 1.0:
                _emit(
                    "pulid_end_at",
                    "violation",
                    f"stage {idx} face_detailer.pulid end_at={stage.face_detailer.pulid.end_at} < 1.0",
                )
            _emit(
                "pulid_on_face_detailer",
                "violation",
                f"stage {idx} sets FaceDetailerSpec.pulid (requires waiver)",
                waivable=True,
            )

        # skin_refine_loras is validated but no builder applies it: refuse rather than no-op.
        if stage.skin_refine_loras:
            _emit(
                "skin_refine_loras_unsupported",
                "violation",
                f"stage {idx} sets skin_refine_loras, which build_stage_workflow does not apply "
                "(it would be a silent no-op); put the LoRAs in body_loras instead",
            )

        # Collect LoRAs from every carrier (GR-08/09/10): body, face, skin_refine, detail_regions.
        carriers: list[tuple[str, list[LoraSpec]]] = [
            ("body_loras", stage.body_loras),
            ("skin_refine_loras", stage.skin_refine_loras),
        ]
        if stage.face_detailer is not None:
            carriers.append(("face_detailer.loras", stage.face_detailer.loras))

        for carrier_name, lora_list in carriers:
            for lora in lora_list:
                norm = normalize_lora_name(lora.comfy_name)
                entry = catalog.loras.get(norm)
                if entry is None:
                    _emit(
                        "lora_in_catalog",
                        "violation",
                        f"stage {idx} {carrier_name}: unknown_lora {norm!r} not in lora_catalog.json",
                    )
                    continue
                if recipe.wardrobe_mode == "clothed" and "nude" in entry.tags:
                    _emit(
                        "wardrobe_loras",
                        "violation",
                        f"stage {idx} {carrier_name}: nude-tagged LoRA {norm!r} forbidden in clothed mode",
                    )

    # nude_stack / nude_draped_stack warnings (rev-2 Section 13: WARNING, not violation).
    if recipe.wardrobe_mode in ("nude", "nude_draped"):
        stage0_tags: set[str] = set()
        for lora in recipe.stages[0].body_loras:
            entry = catalog.loras.get(normalize_lora_name(lora.comfy_name))
            if entry is not None:
                stage0_tags.update(entry.tags)
        if "nude" not in stage0_tags:
            key = "nude_stack" if recipe.wardrobe_mode == "nude" else "nude_draped_stack"
            _emit(
                key,
                "warning",
                f"wardrobe_mode={recipe.wardrobe_mode} has no nude-tagged LoRA on stage 0 body_loras",
            )

    return findings


def build_stage_workflow(
    template: dict[str, Any],
    stage: StageSpec,
    *,
    seed: int,
    catalog: LoraCatalog,
    input_image_name: str = "",
    pulid_ref_image_name: str = "",
    controlnet_image_name: str = "",
    filename_prefix: str | None = None,
    input_size: tuple[int, int] | None = None,
) -> tuple[dict[str, Any], list[str], list[str]]:
    """Build a single stage's ComfyUI workflow dict in normative Section 4.5 order.

    Args:
        input_size: ``(width, height)`` of the image an img2img stage refines (the previous
            stage's real output). Used for the latent node and detail-region geometry; when
            omitted an img2img stage falls back to the legacy 1024x1024 canvas.

    Returns ``(workflow, triggers_prepended, trigger_not_applied)``.

    Raises:
        ValueError: If ``stage.skin_refine_loras`` is set (not applied by this builder).
    """
    if stage.skin_refine_loras:
        raise ValueError(
            "StageSpec.skin_refine_loras is not applied by build_stage_workflow; "
            "move the LoRAs to body_loras (refusing a silent no-op)"
        )
    wf = copy.deepcopy(template)
    alloc = NodeAllocator(wf)

    new_t5, new_clip_l, triggers_prepended, trigger_not_applied = apply_trigger_words(
        stage, catalog
    )

    # 1. UNet
    set_unet(wf, stage.unet, weight_dtype=stage.weight_dtype)

    # 2. Detailers FIRST (so apply_loras skips face-path clone when both are pruned — spec 4.5).
    face_cfg = (
        {
            "denoise": stage.face_detailer.denoise,
            "steps": stage.face_detailer.steps,
            "scheduler": stage.face_detailer.scheduler,
        }
        if stage.face_detailer is not None
        else None
    )
    hand_cfg = (
        {
            "denoise": stage.hand_detailer.denoise,
            "steps": stage.hand_detailer.steps,
            "scheduler": stage.hand_detailer.scheduler,
        }
        if stage.hand_detailer is not None
        else None
    )
    remaining_detailers = configure_detailers(wf, face=face_cfg, hands=hand_cfg)

    # 3. LoRAs
    face_loras = stage.face_detailer.loras if stage.face_detailer is not None else []
    apply_loras(wf, stage.body_loras, face_loras, alloc=alloc)

    # 4. PuLID (main path + optional face path)
    pulid_nodes = None
    if stage.pulid is not None:
        pulid_nodes = apply_pulid(
            wf,
            alloc,
            ref_image_name=pulid_ref_image_name or stage.pulid.reference_image.name,
            weight=stage.pulid.weight,
            start_at=stage.pulid.start_at,
            end_at=stage.pulid.end_at,
            model_file=stage.pulid.model_file,
            insightface_provider=stage.pulid.provider,
        )
    if (
        stage.face_detailer is not None
        and stage.face_detailer.pulid is not None
        and remaining_detailers["face"] is not None
    ):
        face_node_id = remaining_detailers["face"]
        if pulid_nodes is None:
            # Share freshly created loaders without altering guider 22.
            p_spec = stage.face_detailer.pulid
            p_loader = alloc.add(wf, "PulidFluxModelLoader", {"pulid_file": p_spec.model_file})
            i_loader = alloc.add(wf, "PulidFluxInsightFaceLoader", {"provider": p_spec.provider})
            e_loader = alloc.add(wf, "PulidFluxEvaClipLoader", {})
            r_node = alloc.add(
                wf,
                "LoadImage",
                {"image": pulid_ref_image_name or p_spec.reference_image.name},
            )
            from agent.graph import PulidNodes

            pulid_nodes = PulidNodes(p_loader, i_loader, e_loader, r_node, "")
        face_model_handle = list(wf[face_node_id]["inputs"]["model"])
        face_apply_id = apply_pulid_to_face_path(
            wf,
            alloc,
            pulid_nodes,
            face_model_handle,
            weight=stage.face_detailer.pulid.weight,
            start_at=stage.face_detailer.pulid.start_at,
            end_at=stage.face_detailer.pulid.end_at,
        )
        wf[face_node_id]["inputs"]["model"] = [face_apply_id, 0]

    # 5. ControlNet
    if stage.controlnet is not None:
        apply_controlnet(
            wf,
            stage.controlnet,
            image_name=controlnet_image_name or (stage.controlnet.image_name or ""),
        )

    # 6. Split text encode (optional, default OFF)
    if new_clip_l is not None:
        apply_split_text_encode(
            wf, t5xxl=new_t5, clip_l=new_clip_l, guidance=stage.sampler.guidance
        )

    # 7. Scalars
    default_w, default_h = input_size if input_size is not None else (1024, 1024)
    width = stage.width if stage.width is not None else default_w
    height = stage.height if stage.height is not None else default_h
    job_spec = FluxJobSpec(
        job_id=uuid4(),
        prompt=new_t5,
        width=width,
        height=height,
        seed=seed,
        steps=stage.sampler.steps,
        cfg=stage.sampler.guidance,
        detailer_denoise=stage.face_detailer.denoise if stage.face_detailer else 0.4,
    )
    patch_scalars(
        wf,
        job_spec,
        patch_model_sampling_dims=stage.patch_model_sampling_dims,
        # configure_detailers already set face/hand denoise independently.
        patch_detailer_denoise=False,
    )
    # SamplerSpec.sampler_name / scheduler have no FluxJobSpec field; write them directly.
    _patch(wf, "16", "sampler_name", stage.sampler.sampler_name)
    _patch(wf, "17", "scheduler", stage.sampler.scheduler)

    # 8. Img2img input (overrides node 13 latent_image + node 17 denoise)
    if stage.kind == "img2img":
        apply_img2img_input(wf, alloc, image_name=input_image_name, denoise=stage.denoise)

    # 9. Detail regions
    if stage.detail_regions:
        apply_detail_regions(wf, stage.detail_regions, width=width, height=height, seed=seed)

    # 10. Deterministic SaveImage filename_prefix (A7)
    if filename_prefix is not None and "9" in wf:
        wf["9"]["inputs"]["filename_prefix"] = filename_prefix

    return wf, triggers_prepended, trigger_not_applied


def read_png_size(path: Path) -> tuple[int, int] | None:
    """Return ``(width, height)`` from a PNG's IHDR chunk, or None if unreadable/not a PNG."""
    try:
        with path.open("rb") as fh:
            head = fh.read(24)
    except OSError:
        return None
    if len(head) < 24 or head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
        return None
    width, height = struct.unpack(">II", head[16:24])
    if width <= 0 or height <= 0:
        return None
    return int(width), int(height)
