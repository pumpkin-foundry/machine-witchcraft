"""Pydantic v2 models for all agent service boundaries.

This module defines the core data models used across the Machine Witchcraft
system, covering:
- Ollama API integration (options, requests, responses)
- Prompt generation (positive/negative prompts, seed tracking)
- Character profiles (LoRA configuration, reference imagery)
- Job specifications (generation parameters, resolution, post-processing)
- Regional effects (mask coordinates for targeted enhancements)
- Memory system (decision logging, session history)

All models follow Pydantic v2 conventions with comprehensive validation.
"""

import re
from datetime import datetime
from pathlib import Path
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator, model_validator


class OllamaOptions(BaseModel):
    """Ollama model inference options.

    Attributes:
        temperature: Sampling temperature [0.0, 2.0]. Higher = more creative.
        top_k: Constrains sampling to top k most likely tokens.
        top_p: Nucleus sampling parameter [0.0, 1.0].
        min_p: Minimum probability threshold for token sampling [0.0, 1.0].
        repeat_penalty: Penalty for repeated tokens (≥ 0.0).
        frequency_penalty: Penalty based on token frequency.
        presence_penalty: Penalty for token presence in earlier output.
        num_ctx: Context window size in tokens (≥ 512).
        num_gpu: Number of GPU layers to offload (≥ 0).
        seed: Random seed for reproducibility.
    """

    temperature: float = Field(ge=0.0, le=2.0)
    top_k: int = Field(ge=1)
    top_p: float = Field(ge=0.0, le=1.0)
    min_p: float = Field(ge=0.0, le=1.0)
    repeat_penalty: float = Field(ge=0.0)
    frequency_penalty: float
    presence_penalty: float
    num_ctx: int = Field(ge=512)
    num_gpu: int = Field(ge=0)
    seed: int


class OllamaRequest(BaseModel):
    """Request to Ollama API for text generation.

    Attributes:
        model: Ollama model identifier (e.g., "dolphin-mixtral:8x7b").
        prompt: Text prompt to generate from.
        system: System message / prompt prefix.
        options: Inference options (temperature, sampling, context, etc.).
        stream: Whether to stream response tokens (default False).
        keep_alive: Duration to keep model in memory (e.g., "3600s", default "3600s").
            This is a top-level request parameter, not part of options.
    """

    model: str
    prompt: str
    system: str
    options: OllamaOptions
    stream: bool = False
    keep_alive: str = "3600s"


class PromptOutput(BaseModel):
    """Structured output from the prompt generation system.

    Attributes:
        positive: Positive prompt text (desired attributes, composition).
        negative: Negative prompt text (artifacts to avoid).
        seed: Random seed used for generation.
        notes: Optional generation notes (style, lighting notes, etc.).
        character_id: Which character this prompt was generated for.
        generated_at: Timestamp of generation.
    """

    positive: str
    negative: str
    seed: int
    notes: str
    character_id: str
    generated_at: datetime

    @field_validator("seed", mode="before")
    @classmethod
    def parse_seed(cls, v: object) -> int:
        """Parse seed from string or int.

        Handles Ollama response format like "SEED: 42" by extracting
        the numeric portion using regex.

        Args:
            v: Input value (string or int).

        Returns:
            Parsed integer seed value.

        Raises:
            ValueError: If no numeric value can be extracted.
        """
        if isinstance(v, str):
            match = re.search(r"\d+", v)
            if match:
                return int(match.group())
            raise ValueError(f"Cannot parse seed from: {v!r}")
        if isinstance(v, int):
            return v
        raise ValueError(f"Cannot parse seed from: {v!r}")


class LoraSpec(BaseModel):
    """One LoRA to apply during generation -- either a character's identity LoRA
    or a standalone content/capability LoRA, composed into an ordered stack by
    the caller. This module has no opinion on which; agent/image.py just applies
    whatever stack it's given, in order.

    Attributes:
        lora_name: ComfyUI-facing checkpoint filename (basename only, must match
            a file already present in the ComfyUI server's models/loras/). Takes
            precedence over remote_lora_path/lora_path if multiple are set.
        lora_path: Local path to the .safetensors file (informational / for
            local tooling; not read by agent/image.py, which only needs the
            resolved filename).
        remote_lora_path: Full path on the ComfyUI server, if different from
            just the local basename.
        lora_strength: Weight applied to both strength_model and strength_clip
            in the injected LoraLoader node.
    """

    lora_name: str | None = None
    lora_path: Path | None = None
    remote_lora_path: str | None = None
    lora_strength: float = Field(default=1.0, ge=0.0, le=2.0)

    @property
    def comfy_name(self) -> str:
        """Resolve the ComfyUI-facing filename.

        Precedence: lora_name > basename(remote_lora_path) > basename(lora_path).

        Returns:
            The resolved ComfyUI checkpoint filename.
        """
        if self.lora_name:
            return self.lora_name
        if self.remote_lora_path:
            return Path(self.remote_lora_path).name
        if self.lora_path:
            return self.lora_path.name
        raise ValueError(
            "unreachable -- model_validator should have caught this"
        )  # pragma: no cover

    @model_validator(mode="after")
    def _require_at_least_one_source(self) -> LoraSpec:
        """Ensure at least one of lora_name/remote_lora_path/lora_path is set.

        Returns:
            The validated LoraSpec instance.

        Raises:
            ValueError: If all three source fields are None.
        """
        if not (self.lora_name or self.remote_lora_path or self.lora_path):
            raise ValueError(
                "LoraSpec requires at least one of lora_name, remote_lora_path, or lora_path"
            )
        return self


class ControlNetSpec(BaseModel):
    """One ControlNet to apply during generation -- job-level and
    character-agnostic, same composable role as LoraSpec. agent/image.py
    has no opinion on provenance; it just applies whatever spec it's given.

    Phase 1 covers the Flux Union ControlNet "pose" mode (Shakker-Labs
    FLUX.1-dev-ControlNet-Union-Pro) as the primary path, with a
    single-mode (e.g. depth) ControlNet as a zero-new-code fallback via
    ``union_type=None`` -- see docs/superpowers/specs/
    2026-09-16-flux-controlnet-pose-mode-phase1.md section 11.

    Attributes:
        control_net_name: ComfyUI-facing checkpoint filename (basename
            only, must match a file already present in the ComfyUI
            server's models/controlnet/).
        union_type: The ``type`` string passed to
            SetShakkerLabsUnionControlNetType (KJNodes), selecting the
            control mode baked into the Union-Pro checkpoint at training
            time. Default "pose" is this phase's whole point. ``None``
            means this is a single-mode ControlNet (e.g. a dedicated depth
            checkpoint) -- no selector node is injected. Deliberately
            mirrors the KJNodes option list verbatim (including the space
            in "low quality"), NOT the core SetUnionControlNetType
            vocabulary (e.g. "openpose") -- that node's index ordering is
            the InstantX/xinsir convention and is wrong for this
            checkpoint; picking it silently sends the wrong mode index and
            produces plausible-but-wrong output, not an error.
        image_name: Filename already present in the ComfyUI server's
            input/ directory, referenced directly by the injected
            LoadImage. May include a subfolder prefix
            ("mw_poses/mw_ab12cd34.png").
        image_path: Local path to a skeleton PNG that must be uploaded
            before submit. FluxBackend.generate() resolves this to a
            server-side name via ComfyUIClient.upload_image().
        strength: ControlNet conditioning strength. Default 0.75, the
            midpoint of the researched 0.7-0.85 operating band. Upper
            bound 2.0 (not ComfyUI's native 10.0) so a fat-fingered 10 is
            rejected while EXP-001's 1.0 sweep cell stays reachable.
        start_percent: Sampling-schedule fraction at which ControlNet
            conditioning begins applying.
        end_percent: Sampling-schedule fraction at which ControlNet
            conditioning stops applying. Default 0.8 per the over-bake
            guidance for Flux ControlNets -- this default is load-bearing,
            do not "clean it up" to 1.0.
    """

    control_net_name: str = Field(min_length=1)
    union_type: (
        Literal["auto", "canny", "tile", "depth", "blur", "pose", "gray", "low quality"] | None
    ) = "pose"
    image_name: str | None = None
    image_path: Path | None = None
    strength: float = Field(default=0.75, ge=0.0, le=2.0)
    start_percent: float = Field(default=0.0, ge=0.0, le=1.0)
    end_percent: float = Field(default=0.8, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _require_exactly_one_image_source(self) -> ControlNetSpec:
        """Ensure exactly one of image_name/image_path is set.

        Unlike LoraSpec there is no useful precedence story if both are
        set -- one implies an upload side effect and the other does not --
        so both-set is rejected rather than resolved by priority.

        Returns:
            The validated ControlNetSpec instance.

        Raises:
            ValueError: If both or neither of image_name/image_path are set.
        """
        if bool(self.image_name) == bool(self.image_path):
            raise ValueError(
                "ControlNetSpec requires exactly one of image_name or image_path, "
                f"got image_name={self.image_name!r} image_path={self.image_path!r}"
            )
        return self

    @model_validator(mode="after")
    def _require_start_before_end(self) -> ControlNetSpec:
        """Ensure start_percent < end_percent strictly.

        Equal values would silently produce a no-op ControlNet (zero-width
        active window), which is worse than a loud error.

        Returns:
            The validated ControlNetSpec instance.

        Raises:
            ValueError: If start_percent >= end_percent.
        """
        if self.start_percent >= self.end_percent:
            raise ValueError(
                f"ControlNetSpec.start_percent ({self.start_percent}) must be < "
                f"end_percent ({self.end_percent})"
            )
        return self


class DetailRegionSpec(BaseModel):
    """One deterministic bounding-box detail-region inpaint pass -- job-level
    and character-agnostic, same composable role as LoraSpec/ControlNetSpec.
    agent/workflow_graph.py has no opinion on provenance; it applies whatever
    it is given.

    Phase 2 (docs/superpowers/specs/2026-09-16-flux-detail-region-inpaint-
    phase2.md) covers two use cases: clothing removal over a torso/hip
    rectangle, and decorative detail (tattoo) placement over a small
    rectangle. Both are the same mechanism at different region sizes and
    denoise strengths.

    ``bbox`` provenance now has three sources -- hand-authored,
    ``agent.pose_regions`` (joint-anchored, spec 2026-09-16-flux-pose-
    derived-detail-regions.md), and ``agent.garment_regions``
    (segmentation-derived, spec 2026-09-16-clothing-segmentation-
    regions.md) -- and this model still has no opinion on which produced
    a given box. No fields were added or changed for the segmentation
    source; ``bbox`` was already a plain normalized rectangle and stays
    one.

    Name note: this repo already has an unrelated ``Region`` model (pixel
    ``mask_coords``, used by the legacy ``JobSpec.regions`` field).
    ``DetailRegionSpec`` is deliberately a different name with a different
    shape and normalized coordinates -- do not merge them or "harmonize"
    the coordinate conventions; ``Region`` is legacy and untouched by this
    phase.

    Attributes:
        text: The region-local positive prompt, encoded by the region's own
            CLIPTextEncode. This is NOT appended to the global prompt and
            the global prompt is NOT prepended to it -- the region sampler
            sees only this text. Keep it descriptive of the region's desired
            content and its immediate surroundings (e.g. "bare bronzed skin,
            natural skin texture, no clothing, soft studio light").
        bbox: ``(x, y, w, h)`` as fractions of the canvas, origin top-left,
            x/y the top-left corner. Normalized rather than pixel so one job
            config survives a resolution change. Validated by
            ``_check_bbox_in_bounds``.
        denoise: Required, no default -- this is the load-bearing parameter
            and the correct value differs by roughly 2x between the two
            in-scope use cases, so a single baked default would be quietly
            wrong for one of them every time. ``gt=0.0`` because
            ``denoise=0.0`` is a silent no-op region -- an entire extra
            sampler pass that changes nothing -- which is strictly worse
            than a validation error.

            Recommended starting points (not findings -- nothing in this
            repo has measured them yet):

            | Use case                         | denoise   | feather | grow_mask_by |
            |-----------------------------------|-----------|---------|--------------|
            | Garment removal (torso, hips)      | 0.65-0.85 | 24-48   | 8-16         |
            | Decorative detail / tattoo          | 0.35-0.55 | 4-12    | 2-6          |
        feather: Pixels of linear alpha ramp inward from each edge of the
            grown rectangle, applied at region-mask scale (feathering the
            region-sized mask BEFORE compositing it onto the canvas -- see
            the FEATHER-ORDER HAZARD in agent/workflow_graph.py). ``0``
            gives a hard edge, which for skin will show a visible seam.
        grow_mask_by: Pixels the authored rectangle is inflated by on all
            four sides before masking, clamped to the canvas. Exists so the
            feather ramp has margin to eat into without pulling the opaque
            core inside the authored region.
        cfg: Written to the region's FluxGuidance.guidance, NOT to
            KSampler.cfg (which is hardcoded to 1.0 for Flux's
            guidance-distilled sampling). Default 3.5 matches
            FluxJobSpec.cfg and template node "26".
        steps: Region sampler steps. Default 20 matches the template.
            ``le=200`` keeps a fat-fingered value from turning a 5-region
            job into an overnight run.
        crop_padding: Context ring around the grown rectangle, as a
            fraction of the grown rectangle's OWN width/height, per side
            (docs/superpowers/specs/2026-09-16-flux-crop-stitch-refinement.md
            section 5). ``0.25`` means a rect 220px wide is cropped 55px
            wider on each side, clamped to the canvas. Exists because a
            sampler given zero context has nothing to match skin tone,
            lighting direction, or grain against and produces a visible
            patch. ``0.0`` is legal ("crop exactly the grown rect"). The
            ``2.0`` upper bound is a fat-finger guard -- at that value the
            crop is 5x the region per dimension, which for most regions
            clamps to the whole canvas.
        target_size: The long edge of the sampled tile, in pixels, before
            the multiple-of-16 snap. A target, not a guarantee: the actual
            scale is ``clamp(target_size / max(crop_w, crop_h), 1.0, 4.0)``
            (see ``_region_crop_geometry()``) -- a small region hits the 4x
            cap first, and a region larger than ``target_size`` is sampled
            at its native crop size rather than downscaled. Default 1024
            matches ``FaceDetailer``'s ``max_size`` on both templates.
            ``ge=256`` rejects a tile too small to be useful; ``le=2048``
            is the VRAM guard bounding the worst-case sampler pass.
    """

    text: str = Field(min_length=1)
    bbox: tuple[float, float, float, float]
    denoise: float = Field(gt=0.0, le=1.0)
    feather: int = Field(default=16, ge=0, le=512)
    grow_mask_by: int = Field(default=8, ge=0, le=256)
    cfg: float = Field(default=3.5, ge=0.0, le=100.0)
    steps: int = Field(default=20, ge=1, le=200)
    crop_padding: float = Field(default=0.25, ge=0.0, le=2.0)
    target_size: int = Field(default=1024, ge=256, le=2048)

    @model_validator(mode="after")
    def _check_bbox_in_bounds(self) -> DetailRegionSpec:
        """Ensure bbox has positive area and lies entirely within the unit canvas.

        Returns:
            The validated DetailRegionSpec instance.

        Raises:
            ValueError: If w/h are not both positive, if x/y are negative,
                or if x+w / y+h exceed 1.0 (out-of-canvas is rejected, not
                silently clamped -- a caller's rectangle running off the
                frame means their mental model of the composition is
                wrong).
        """
        x, y, w, h = self.bbox
        if w <= 0.0 or h <= 0.0:
            raise ValueError(
                f"DetailRegionSpec.bbox must have positive width and height, got "
                f"w={w}, h={h} (bbox={self.bbox})"
            )
        if x < 0.0 or y < 0.0:
            raise ValueError(
                f"DetailRegionSpec.bbox x/y must be >= 0.0, got x={x}, y={y} (bbox={self.bbox})"
            )
        if x + w > 1.0 or y + h > 1.0:
            raise ValueError(
                f"DetailRegionSpec.bbox must lie within the unit canvas, got "
                f"x+w={x + w}, y+h={y + h} (bbox={self.bbox})"
            )
        return self


class CharacterProfile(BaseModel):
    """Configuration and state for a single character LoRA.

    Attributes:
        character_id: Unique identifier for character.
        physical_descriptors: Key-value dict of physical attributes (face shape, hair color,
            etc.). Default empty: tracked character files omit it and carry it only in the
            gitignored ``characters/<id>.local.json`` overlay.
        core_identity: Free-text anchor describing the character's fixed
            identity for prompt generation
            (default "" for legacy rows predating this field).
        character_type: Whether the character is human or non-human, used
            to select the lexicon the (removed) video prompt builder applied (default
            "human" for legacy rows predating this field).
        negative_allowlist: Terms explicitly permitted to bypass the
            default negative-prompt lexicon for this character (default
            empty list for legacy rows predating this field).
        negative_extra: Additional character-specific negative-prompt
            terms appended on top of the default lexicon (default empty
            list for legacy rows predating this field).
        lora_path: Local path to .safetensors LoRA file (None if the
            character has no trained LoRA yet, e.g. a non-human mascot
            that renders from base model + prompt alone).
        remote_lora_path: Remote storage path (None until synced by AssetSyncManager).
        lora_strength: Weight of LoRA influence [0.0, 1.0] (default 0.85).
        use_lora: Whether this character should have a LoRA injected during
            generation at all (default True preserves legacy behavior for
            rows predating this field; characters with no trained LoRA,
            e.g. capybara/Clover, set this False).
        style_register: Free-text rendering-style anchor describing how
            this character should always be depicted (e.g. photorealistic
            photography language for a human, or flat-vector cel-shaded
            illustration language for a cartoon mascot). Consumed by the
            Ollama system prompt in enrich_prompt.py so style assumptions are
            never hardcoded to one character (default preserves the
            existing Persona-1 photorealistic behavior for legacy rows
            predating this field).
        seed_bank: List of seed integers for deterministic variation.
        reference_image_path: Optional path to reference image for finetuning or validation.
        created_at: Timestamp of profile creation.
        updated_at: Timestamp of last update.
    """

    character_id: str
    physical_descriptors: dict[str, str] = Field(default_factory=dict)
    core_identity: str = ""
    character_type: Literal["human", "non_human"] = "human"
    negative_allowlist: list[str] = Field(default_factory=list)
    negative_extra: list[str] = Field(default_factory=list)
    lora_path: Path | None = None
    remote_lora_path: str | None = None
    lora_strength: float = 0.85
    use_lora: bool = True
    style_register: str = (
        "photorealistic candid photography, raw unedited photo, natural skin pores, "
        "no post-processing"
    )
    seed_bank: list[int]
    reference_image_path: Path | None = None
    created_at: datetime
    updated_at: datetime


class Region(BaseModel):
    """Spatial region for targeted post-processing or effects.

    Attributes:
        label: Human-readable region label (e.g., "face", "background").
        mask_coords: Bounding box as (x_min, y_min, x_max, y_max) in pixels.
    """

    label: str
    mask_coords: tuple[int, int, int, int]


class Resolution(BaseModel):
    """Image resolution in pixels.

    Attributes:
        width: Image width in pixels.
        height: Image height in pixels.
    """

    width: int
    height: int


class PostProcessConfig(BaseModel):
    """Post-processing configuration for upscaling and enhancement.

    Attributes:
        mode: Enhancement method ("realesrgan" for fast upscaling,
            "magnific" for AI-powered detail synthesis).
        magnific_preset: Magnific enhancement preset name
            (default "texture_enhance_v2").
    """

    mode: Literal["realesrgan", "magnific"] = "realesrgan"
    magnific_preset: str = "texture_enhance_v2"


class JobSpec(BaseModel):
    """Complete specification for a single image generation job.

    This model captures all parameters needed to reproduce an image:
    character, seed, prompt, resolution, generation params, and
    post-processing config.

    Attributes:
        job_id: Unique UUID for this job.
        character_id: Which character to generate.
        remote_lora_path: Remote path to LoRA (None until synced).
        lora_strength: LoRA weight [0.0, 1.0] (default 0.85).
        prompt: Generated positive/negative prompts.
        regions: List of regional effects to apply.
        resolution: Output resolution.
        seed: Base random seed.
        steps: Diffusion steps (default 28).
        cfg: Classifier-free guidance scale (default 3.5).
        post_process: Post-processing config.
    """

    job_id: UUID
    character_id: str
    remote_lora_path: str | None = None
    lora_strength: float = 0.85
    prompt: PromptOutput
    regions: list[Region]
    resolution: Resolution
    seed: int
    steps: int = 28
    cfg: float = 3.5
    post_process: PostProcessConfig = Field(default_factory=PostProcessConfig)


class MemoryRecord(BaseModel):
    """Single record in the agent's persistent memory system.

    Used for logging decisions, job metadata, character profiles,
    and session history.

    Attributes:
        id: Auto-incremented primary key (None for unsaved records).
        character_id: Associated character (None for session-level records).
        content: Text content of the memory.
        embedding: Optional dense vector representation for semantic search.
        record_type: Categorizes the record (decision/job/profile/session).
        created_at: Timestamp of record creation.
    """

    id: int | None = None
    character_id: str | None = None
    content: str
    embedding: list[float] | None = None
    record_type: Literal["decision", "job", "profile", "session"]
    created_at: datetime


class VideoPromptSchema(BaseModel):
    """Structured shot description for Wan2.1 text-to-video prompting.

    Represents exactly one shot; callers loop over instances to build a
    multi-shot sequence rather than using a list-wrapper model. Field order
    matches Wan2.1's documented Entity -> Scene -> Motion -> Aesthetic ->
    Style prompting order.

    No validators are defined on this model. Content validation (motion
    verbs, slang, camera-move rules, anatomy contradictions, etc.) requires
    both a VideoPromptSchema instance AND a CharacterProfile together,
    which does not fit Pydantic's single-model field_validator/
    model_validator shape cleanly. That validation lived in
    the (since removed) video prompt builder, so this model stays trivially
    constructible from raw legacy/malformed data without raising.

    Attributes:
        shot_index: Position of this shot within a multi-shot sequence
            (0-based).
        entity: Who/what is in the shot, including distinguishing physical
            detail.
        scene: Setting/background description.
        motion: The one explicit action for this shot (rate/amplitude).
        aesthetic: Lighting, camera movement (Director Framework), lens
            choice.
        style: Art style descriptor.
        camera_move: Optional camera movement instruction. None means no
            camera movement for this shot.
    """

    shot_index: int
    entity: str
    scene: str
    motion: str
    aesthetic: str
    style: str
    camera_move: str | None = None


class GarmentSwapJobSpec(BaseModel):
    """Complete specification for a single garment-swap / virtual try-on job
    via the FASHN-VTON ComfyUI custom node pack (ComfyUI-FASHN-VTON). This is
    a standalone generation mode, independent of FluxJobSpec -- it has no
    prompt/width/height/LoRA concepts, only a person photo, a garment photo,
    and FASHN-VTON's own inference parameters.

    Attributes:
        person_image: Local path to an already-rendered person photo.
            Resolved relative to the job config file's parent directory by
            the caller (garment_swap_from_json.py), same convention as
            ControlNetSpec.image_path elsewhere in this repo.
        garment_image: Local path to the garment reference photo. Same
            path-resolution convention as person_image.
        category: Which garment slot is being swapped. Required, no
            default -- same rationale as DetailRegionSpec.denoise: this is
            load-bearing (FASHN-VTON segments/composites differently per
            category) and a baked default would be silently wrong for
            whichever category isn't the default, every time.
        garment_photo_type: Whether garment_image shows the garment on a
            model or as a flat-lay product photo. Required, no default --
            same rationale as category.
        steps: FASHN-VTON inference steps. Default 30, the midpoint of the
            node's own documented 20-50 recommended range.
        cfg: FASHN-VTON guidance_scale. Default 1.5, the low end of the
            node's own documented 1.5-3.0 recommended range.
        seed: Random seed for reproducibility. None (the default) means a
            random seed is chosen by the caller at submission time, mirroring
            generate_from_json.py's existing missing-seed handling.
        output_dir: Directory the generated PNG and sidecar JSON are written
            to. Default "output", same convention as the main pipeline's
            output_dir.
    """

    person_image: Path
    garment_image: Path
    category: Literal["tops", "bottoms", "one-pieces"]
    garment_photo_type: Literal["model", "flat-lay"]
    steps: int = Field(default=30, ge=1, le=200)
    cfg: float = Field(default=1.5, ge=0.0, le=100.0)
    seed: int | None = None
    output_dir: str = "output"


class SkinRefineJobSpec(BaseModel):
    """Complete specification for a single face-protected skin/garment-texture
    refine pass (Pass 2 of the two-pass identity/texture decoupling design --
    see docs/superpowers/specs/2026-09-17-face-identity-verification.md for
    the problem this solves). Standalone generation mode, independent of
    FluxJobSpec/generate_from_json.py, same "no shared job-spec machinery"
    posture as GarmentSwapJobSpec -- this pass reads an already-rendered Pass
    1 PNG and refines it img2img, it does not create a canvas from scratch.

    Attributes:
        base_image: Local path to the Pass 1 output PNG to refine. Resolved
            relative to the job config file's parent directory by the
            caller (refine_skin_from_json.py), same convention as
            GarmentSwapJobSpec.person_image/ControlNetSpec.image_path
            elsewhere in this repo.
        prompt: Positive prompt text for this pass's own CLIPTextEncode
            (patched onto the shared template's node "6", same node the
            main pipeline uses -- this pass has no separate global prompt
            concept, only this one). Typically skin-texture/garment-texture
            focused, since identity fidelity was already Pass 1's job.
        loras: Ordered LoRA stack for this pass, applied via the existing
            apply_loras() (reused verbatim, not reinvented) -- typically the
            skin/anatomy LoRAs Pass 1 had to under-weight to protect
            identity, now free to run heavier since this pass never touches
            face pixels (see the face-pixel guarantee on
            apply_skin_refine_pass()). Default empty list -- not enforced
            non-empty, since a caller could legitimately want a texture pass
            with no extra LoRAs, but an empty stack makes this pass a
            no-op-ish plain img2img denoise and is very unlikely to be what
            was intended.
        denoise: Required, no default -- same load-bearing-parameter
            rationale as DetailRegionSpec.denoise: the correct value is
            highly image- and LoRA-strength-dependent, so a single baked
            default would be silently wrong most of the time. ``gt=0.0``
            because denoise=0.0 is a silent no-op pass; ``le=1.0`` is
            BasicScheduler's own native range. Spec brief's suggested
            starting range is 0.2-0.35 (not enforced -- a recommendation in
            the docstring only, mirroring DetailRegionSpec's table
            convention).
        steps: Sampler steps for this pass. Default 20, matches the
            template's BasicScheduler default and DetailRegionSpec.steps.
        cfg: Written to the shared template's node "26" (FluxGuidance),
            NOT to a KSampler.cfg (which stays hardcoded at 1.0 for Flux's
            guidance-distilled sampling, same convention as
            DetailRegionSpec.cfg / FluxJobSpec.cfg). Default 3.5 matches
            both of those.
        seed: Random seed for reproducibility. None (the default) means a
            random seed is chosen by the caller at submission time, same
            convention as GarmentSwapJobSpec.seed.
        feather: Pixels of linear alpha ramp inward from the face mask's
            edge, used ONLY for the final face-pixel-guarantee composite
            (apply_skin_refine_pass() step 8) -- NEVER for the noise mask,
            which must stay hard/unfeathered per the NOISE-MASK/COMPOSITE-
            MASK DECOUPLING hazard this pass deliberately follows (see
            agent/workflow_graph.py module docstring, 400-419 section).
            Same rationale as DetailRegionSpec.feather: ``0`` gives a hard
            edge, which on skin shows a visible seam at the composite
            boundary.
        face_bbox_threshold: UltralyticsDetectorProvider/BboxDetectorSEGS
            detection-confidence threshold for the face bbox. Default 0.6
            matches configs/flux_api_pod.json node "43" (the existing face
            FaceDetailer's own bbox_threshold) -- this pass detects the same
            face bbox FaceDetailer does, for the opposite purpose
            (protecting it instead of refining it), so it inherits that
            node's live-tuned value rather than inventing a new one.
        face_bbox_dilation: Pixels the detected face bbox is dilated by
            before becoming a mask. Default 6, matches node "43"'s
            bbox_dilation.
        face_crop_factor: BboxDetectorSEGS's crop_factor, sizing the SEGS
            crop_region each detected face's local mask is placed against
            (SegsToCombinedMask reads crop_region, not just the tight bbox,
            to place each SEG's mask onto the full-canvas MASK -- an
            undersized crop_factor clips the placed mask). Default 3.0,
            matches node "43"'s bbox_crop_factor.
        face_drop_size: BboxDetectorSEGS's drop_size -- detections smaller
            than this many pixels (either dimension) are discarded. Default
            10, matches node "43"'s drop_size.
        output_dir: Directory the refined PNG and provenance sidecar JSON
            are written to. Default "output/refine_pass", the directory
            created specifically for this feature's test outputs.
    """

    base_image: Path
    prompt: str = Field(min_length=1)
    loras: list[LoraSpec] = Field(default_factory=list)
    denoise: float = Field(gt=0.0, le=1.0)
    steps: int = Field(default=20, ge=1, le=200)
    cfg: float = Field(default=3.5, ge=0.0, le=100.0)
    seed: int | None = None
    feather: int = Field(default=16, ge=0, le=512)
    face_bbox_threshold: float = Field(default=0.6, ge=0.0, le=1.0)
    face_bbox_dilation: int = Field(default=6, ge=-512, le=512)
    face_crop_factor: float = Field(default=3.0, ge=1.0, le=100.0)
    face_drop_size: int = Field(default=10, ge=1, le=16384)
    output_dir: str = "output/refine_pass"


class HiResUpscaleJobSpec(BaseModel):
    """Complete specification for a single hi-res upscale/finishing pass
    (Phase 4, the last stage of the pipeline -- Base generate -> targeted
    accessory/detail-region pass -> skin-texture refine pass -> THIS pass).
    Standalone generation mode, independent of FluxJobSpec/
    generate_from_json.py, same "no shared job-spec machinery" posture as
    SkinRefineJobSpec/GarmentSwapJobSpec -- this pass reads an already-
    rendered prior-pass PNG and upscales+refines it img2img, it does not
    create a canvas from scratch.

    Attributes:
        base_image: Local path to the prior-pass output PNG to upscale.
            Resolved relative to the job config file's parent directory by
            the caller (upscale_from_json.py), same convention as
            SkinRefineJobSpec.base_image elsewhere in this repo.
        prompt: Positive prompt text for this pass's own CLIPTextEncode
            (patched onto the shared template's node "6").
        loras: Ordered LoRA stack for this pass, applied via the existing
            apply_loras() (reused verbatim, not reinvented). Default empty
            list -- not enforced non-empty, same rationale as
            SkinRefineJobSpec.loras.
        scale: Multiplier applied to the base image's real pixel
            dimensions to compute the target hi-res size (before the
            multiple-of-16 snap in agent.workflow_graph._hires_target()).
            The ``le=2.0`` cap is UNMEASURED headroom on a 32GB pod, not a
            model or ComfyUI limit -- raising it requires a measured VRAM
            run first, not just an edit to this bound.
        denoise: Required, no default -- same load-bearing-parameter
            rationale as SkinRefineJobSpec.denoise/DetailRegionSpec.denoise:
            the correct value is highly image- and scale-dependent, so a
            single baked default would be silently wrong most of the time.
            ``gt=0.0`` because denoise=0.0 is a silent no-op pass; ``le=1.0``
            is BasicScheduler's own native range. Recommended starting
            point is 0.15-0.30 (not enforced -- a recommendation in this
            docstring only). Above roughly 0.4 at hi-res on Flux tends to
            resolve texture into NEW structure rather than refine the
            existing structure -- this is an unmeasured estimate based on
            how denoise behaves at this pass's low-noise/high-resolution
            regime elsewhere in this pipeline, not a verified finding for
            this specific pass; treat it as a starting intuition to test
            against, not a guarantee.
        steps: Sampler steps for this pass. Default 20, matches
            SkinRefineJobSpec.steps/DetailRegionSpec.steps.
        cfg: Written to the shared template's node "26" (FluxGuidance),
            NOT to a KSampler.cfg (which stays hardcoded at 1.0 for Flux's
            guidance-distilled sampling). Default 3.5, matching the rest
            of this pipeline.
        seed: Random seed for reproducibility. None (the default) means a
            random seed is chosen by the caller at submission time, same
            convention as SkinRefineJobSpec.seed.
        upscale_model: Optional ESRGAN-family upscale model filename for
            agent.workflow_graph.apply_hires_upscale_pass()'s
            ImageUpscaleWithModel node. The filename must already exist in
            the ComfyUI server's models/upscale_models/ directory -- a
            wrong filename is a submit-time 400 from ComfyUI (missing node
            input resolution), NOT a silent fallback to plain lanczos.
            ``None`` (the default) skips the model-based upscale entirely
            and uses plain lanczos resize only.
        face_protect: ``"composite"`` (the default) runs the full
            face-detect/protect chain, pasting the prior pass's ORIGINAL
            face pixels back over this pass's output -- the same
            face-pixel guarantee SkinRefineJobSpec's pass provides.
            ``"none"`` skips that chain entirely and lets the sampler
            touch every pixel including the face. Both tradeoffs stated
            plainly: ``"none"`` forfeits the identity guarantee the refine
            pass (Phase 3) established -- there is no belt-and-suspenders
            protection left once this pass runs in that mode.
            ``"composite"`` can leave a visibly softer face than the
            freshly-resampled body at higher scale factors, since the
            face pixels are literally unchanged from the prior pass while
            everything else was freshly upscaled and denoised.
        feather: Pixels of linear alpha ramp inward from the face mask's
            edge, used ONLY for the final face-pixel-guarantee composite
            -- NEVER for the noise mask, which must stay hard/unfeathered
            (see agent/workflow_graph.py's 500-519 module-docstring
            section, HI-RES SHIFT / FACE-MASK-SCALE / cross-referenced
            HARD-VS-FEATHERED MASK hazards). This value is in BASE-image
            pixels (the prior pass's real pixel dimensions) -- the
            builder (apply_hires_upscale_pass()), not this caller, scales
            it into target-resolution pixels before use. Ignored when
            face_protect="none".
        face_bbox_threshold: BboxDetectorSEGS detection-confidence
            threshold for the face bbox. NOT pixel-valued -- passed
            through verbatim, never scaled. Default 0.6, matching
            SkinRefineJobSpec.face_bbox_threshold. Ignored when
            face_protect="none".
        face_bbox_dilation: Pixels the detected face bbox is dilated by
            before becoming a mask. This value is in BASE-image pixels --
            the builder scales it, not this caller. Default 6, matching
            SkinRefineJobSpec.face_bbox_dilation. Ignored when
            face_protect="none".
        face_crop_factor: BboxDetectorSEGS's crop_factor. NOT pixel-valued
            -- passed through verbatim, never scaled. Default 3.0,
            matching SkinRefineJobSpec.face_crop_factor. Ignored when
            face_protect="none".
        face_drop_size: BboxDetectorSEGS's drop_size -- detections smaller
            than this many pixels (either dimension) are discarded. This
            value is in BASE-image pixels -- the builder scales it, not
            this caller. Default 10, matching
            SkinRefineJobSpec.face_drop_size. Ignored when
            face_protect="none".
        output_dir: Directory the finished PNG and provenance sidecar JSON
            are written to. Default "output/hires_pass".
    """

    base_image: Path
    prompt: str = Field(min_length=1)
    loras: list[LoraSpec] = Field(default_factory=list)
    scale: float = Field(default=1.5, ge=1.0, le=2.0)
    denoise: float = Field(gt=0.0, le=1.0)
    steps: int = Field(default=20, ge=1, le=200)
    cfg: float = Field(default=3.5, ge=0.0, le=100.0)
    seed: int | None = None
    upscale_model: str | None = None
    face_protect: Literal["composite", "none"] = "composite"
    feather: int = Field(default=16, ge=0, le=512)
    face_bbox_threshold: float = Field(default=0.6, ge=0.0, le=1.0)
    face_bbox_dilation: int = Field(default=6, ge=-512, le=512)
    face_crop_factor: float = Field(default=3.0, ge=1.0, le=100.0)
    face_drop_size: int = Field(default=10, ge=1, le=16384)
    output_dir: str = "output/hires_pass"


class FluxJobSpec(BaseModel):
    """Complete specification for a single Flux.1-dev generation job.

    Captures all parameters needed to reproduce an image: prompt, spatial
    dimensions, sampler settings, and seed.

    Attributes:
        job_id: Unique UUID for this job.
        prompt: Positive text prompt describing the desired image.
        width: Output width in pixels (default: 1024).
        height: Output height in pixels (default: 1024).
        steps: Diffusion sampler steps (default 20).
        cfg: Classifier-free guidance scale (Flux Guidance, default 3.5).
        seed: Random seed for reproducibility.
        detailer_denoise: Intensity of the post-generation face/hand
            detailer pass (0.0 = no change, 1.0 = full repaint of the
            detected region). Default 0.4 is a moderate touch-up.
    """

    job_id: UUID
    prompt: str
    width: int = 1024
    height: int = 1024
    steps: int = Field(default=20, ge=1)
    cfg: float = 3.5
    seed: int
    detailer_denoise: float = Field(default=0.4, ge=0.0, le=1.0)
