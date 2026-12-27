from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import ValidationError

from agent.models import (
    CharacterProfile,
    ControlNetSpec,
    DetailRegionSpec,
    GarmentSwapJobSpec,
    HiResUpscaleJobSpec,
    JobSpec,
    LoraSpec,
    MemoryRecord,
    OllamaOptions,
    OllamaRequest,
    PostProcessConfig,
    PromptOutput,
    Region,
    Resolution,
    SkinRefineJobSpec,
    VideoPromptSchema,
)


def test_ollama_options_valid() -> None:
    opts = OllamaOptions(
        temperature=0.95,
        top_k=80,
        top_p=0.97,
        min_p=0.01,
        repeat_penalty=1.0,
        frequency_penalty=0.0,
        presence_penalty=0.0,
        num_ctx=32768,
        num_gpu=20,
        keep_alive="3600s",
        seed=42,
    )
    assert opts.temperature == 0.95
    assert opts.num_gpu == 20


def test_ollama_options_rejects_negative_temperature() -> None:
    with pytest.raises(ValidationError):
        OllamaOptions(
            temperature=-0.1,
            top_k=80,
            top_p=0.97,
            min_p=0.01,
            repeat_penalty=1.0,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            num_ctx=32768,
            num_gpu=20,
            keep_alive="3600s",
            seed=42,
        )


def test_character_profile_valid() -> None:
    now = datetime.now(UTC)
    profile = CharacterProfile(
        character_id="machine-witch",
        physical_descriptors={"face": "sharp features", "hair": "dark"},
        lora_path=Path("/tmp/machine-witch_r32.safetensors"),
        lora_strength=0.85,
        seed_bank=[42, 7134],
        created_at=now,
        updated_at=now,
    )
    assert profile.remote_lora_path is None  # not synced yet


def test_character_profile_video_prompt_defaults() -> None:
    """Test legacy-row defaults for the VideoPromptSchema-related fields."""
    now = datetime.now(UTC)
    profile = CharacterProfile(
        character_id="machine-witch",
        physical_descriptors={"face": "sharp features", "hair": "dark"},
        lora_path=Path("/tmp/machine-witch_r32.safetensors"),
        seed_bank=[42],
        created_at=now,
        updated_at=now,
    )
    assert profile.core_identity == ""
    assert profile.character_type == "human"
    assert profile.negative_allowlist == []
    assert profile.negative_extra == []


def test_video_prompt_schema_valid_construction() -> None:
    shot = VideoPromptSchema(
        shot_index=0,
        entity="the woman",
        scene="a quiet kitchen",
        motion="she slowly reaches for the cup",
        aesthetic="warm morning light, 50mm lens",
        style="cinematic photorealism",
    )
    assert shot.camera_move is None


def test_video_prompt_schema_accepts_camera_move() -> None:
    shot = VideoPromptSchema(
        shot_index=1,
        entity="the woman",
        scene="a quiet kitchen",
        motion="she slowly reaches for the cup",
        aesthetic="warm morning light, 50mm lens",
        style="cinematic photorealism",
        camera_move="slow pan across the room",
    )
    assert shot.camera_move == "slow pan across the room"


def test_video_prompt_schema_constructs_from_malformed_data_without_raising() -> None:
    """VideoPromptSchema must stay parseable from raw/malformed content —
    all content validation lives in prompt_builder, not here."""
    shot = VideoPromptSchema(
        shot_index=0,
        entity="CHARACTER: a sexy green smoke creature",
        scene="",
        motion="stands perfectly still",
        aesthetic="",
        style="",
    )
    assert shot.entity == "CHARACTER: a sexy green smoke creature"


def test_job_spec_remote_lora_optional() -> None:
    now = datetime.now(UTC)
    job = JobSpec(
        job_id=uuid4(),
        character_id="machine-witch",
        prompt=PromptOutput(
            positive="cinematic portrait",
            negative="blurry, low quality",
            seed=42,
            notes="",
            character_id="machine-witch",
            generated_at=now,
        ),
        regions=[],
        resolution=Resolution(width=2048, height=2048),
        seed=42,
        steps=28,
        cfg=3.5,
        post_process=PostProcessConfig(),
    )
    assert job.remote_lora_path is None  # populated later by AssetSyncManager


def test_region_validates_coords() -> None:
    r = Region(label="face", mask_coords=(0, 0, 512, 512))
    assert r.mask_coords == (0, 0, 512, 512)


def test_memory_record_types() -> None:
    now = datetime.now(UTC)
    rec = MemoryRecord(
        content="Generated moody forest prompt for machine-witch",
        record_type="decision",
        created_at=now,
    )
    assert rec.id is None
    assert rec.embedding is None


def test_ollama_request_has_keep_alive_field() -> None:
    """Test that keep_alive is a top-level OllamaRequest field, not in options."""
    opts = OllamaOptions(
        temperature=0.95,
        top_k=80,
        top_p=0.97,
        min_p=0.01,
        repeat_penalty=1.0,
        frequency_penalty=0.0,
        presence_penalty=0.0,
        num_ctx=32768,
        num_gpu=20,
        seed=42,
    )
    req = OllamaRequest(
        model="dolphin-mixtral:8x7b",
        prompt="Generate an image prompt",
        system="You are a prompt engineer",
        options=opts,
        keep_alive="5400s",
    )
    assert req.keep_alive == "5400s"
    assert not hasattr(opts, "keep_alive")


def test_ollama_request_keep_alive_defaults_to_3600s() -> None:
    """Test that keep_alive defaults to 3600s."""
    opts = OllamaOptions(
        temperature=0.95,
        top_k=80,
        top_p=0.97,
        min_p=0.01,
        repeat_penalty=1.0,
        frequency_penalty=0.0,
        presence_penalty=0.0,
        num_ctx=32768,
        num_gpu=20,
        seed=42,
    )
    req = OllamaRequest(
        model="dolphin-mixtral:8x7b",
        prompt="Generate an image prompt",
        system="You are a prompt engineer",
        options=opts,
    )
    assert req.keep_alive == "3600s"


def test_ollama_options_no_keep_alive_field() -> None:
    """Test that OllamaOptions does not have keep_alive."""
    opts = OllamaOptions(
        temperature=0.95,
        top_k=80,
        top_p=0.97,
        min_p=0.01,
        repeat_penalty=1.0,
        frequency_penalty=0.0,
        presence_penalty=0.0,
        num_ctx=32768,
        num_gpu=20,
        seed=42,
    )
    assert not hasattr(opts, "keep_alive")


def test_prompt_output_seed_accepts_string() -> None:
    """Test that PromptOutput.seed accepts 'SEED: 42' string format."""
    now = datetime.now(UTC)
    prompt = PromptOutput(
        positive="cinematic portrait",
        negative="blurry",
        seed="SEED: 42",  # type: ignore[arg-type]
        notes="",
        character_id="test-char",
        generated_at=now,
    )
    assert prompt.seed == 42


def test_prompt_output_seed_accepts_int() -> None:
    """Test that PromptOutput.seed accepts plain int."""
    now = datetime.now(UTC)
    prompt = PromptOutput(
        positive="cinematic portrait",
        negative="blurry",
        seed=42,
        notes="",
        character_id="test-char",
        generated_at=now,
    )
    assert prompt.seed == 42


def test_prompt_output_seed_with_complex_string() -> None:
    """Test that PromptOutput.seed extracts first number from complex strings."""
    now = datetime.now(UTC)
    prompt = PromptOutput(
        positive="cinematic portrait",
        negative="blurry",
        seed="The seed is 7134 and something else",  # type: ignore[arg-type]
        notes="",
        character_id="test-char",
        generated_at=now,
    )
    assert prompt.seed == 7134


def test_lora_spec_comfy_name_prefers_lora_name_when_all_set() -> None:
    """comfy_name precedence: lora_name wins over remote_lora_path/lora_path."""
    spec = LoraSpec(
        lora_name="explicit_name.safetensors",
        remote_lora_path="/remote/other_remote.safetensors",
        lora_path=Path("/local/other_local.safetensors"),
    )
    assert spec.comfy_name == "explicit_name.safetensors"


def test_lora_spec_comfy_name_falls_back_to_remote_lora_path_basename() -> None:
    """comfy_name uses basename(remote_lora_path) when lora_name is unset."""
    spec = LoraSpec(remote_lora_path="/remote/dir/detail_lora.safetensors")
    assert spec.comfy_name == "detail_lora.safetensors"


def test_lora_spec_comfy_name_falls_back_to_lora_path_basename() -> None:
    """comfy_name uses basename(lora_path) when only lora_path is set."""
    spec = LoraSpec(lora_path=Path("/local/dir/style_lora.safetensors"))
    assert spec.comfy_name == "style_lora.safetensors"


def test_lora_spec_requires_at_least_one_source() -> None:
    """LoraSpec with no lora_name/remote_lora_path/lora_path raises."""
    with pytest.raises(ValidationError):
        LoraSpec()


def test_lora_spec_rejects_strength_above_max() -> None:
    """lora_strength above 2.0 is rejected."""
    with pytest.raises(ValidationError):
        LoraSpec(lora_name="foo.safetensors", lora_strength=5.0)


def test_lora_spec_rejects_negative_strength() -> None:
    """lora_strength below 0.0 is rejected."""
    with pytest.raises(ValidationError):
        LoraSpec(lora_name="foo.safetensors", lora_strength=-1.0)


def test_control_net_spec_valid_with_only_image_name() -> None:
    """ControlNetSpec with only image_name (no image_path) is valid."""
    spec = ControlNetSpec(control_net_name="union_pro.safetensors", image_name="mw_poses/mw_ab.png")
    assert spec.image_path is None
    assert spec.strength == 0.75
    assert spec.end_percent == 0.8
    assert spec.union_type == "pose"


def test_control_net_spec_valid_with_only_image_path() -> None:
    """ControlNetSpec with only image_path (no image_name) is valid."""
    spec = ControlNetSpec(
        control_net_name="union_pro.safetensors",
        image_path=Path("/local/skeleton.png"),
    )
    assert spec.image_name is None


def test_control_net_spec_rejects_both_image_sources_set() -> None:
    """Both image_name and image_path set raises -- ambiguous which wins."""
    with pytest.raises(ValidationError):
        ControlNetSpec(
            control_net_name="union_pro.safetensors",
            image_name="mw_poses/mw_ab.png",
            image_path=Path("/local/skeleton.png"),
        )


def test_control_net_spec_rejects_neither_image_source_set() -> None:
    """Neither image_name nor image_path set raises."""
    with pytest.raises(ValidationError):
        ControlNetSpec(control_net_name="union_pro.safetensors")


def test_control_net_spec_rejects_start_equal_end() -> None:
    """start_percent == end_percent is a no-op ControlNet and is rejected."""
    with pytest.raises(ValidationError):
        ControlNetSpec(
            control_net_name="union_pro.safetensors",
            image_name="mw_poses/mw_ab.png",
            start_percent=0.5,
            end_percent=0.5,
        )


def test_control_net_spec_rejects_start_greater_than_end() -> None:
    """start_percent > end_percent raises."""
    with pytest.raises(ValidationError):
        ControlNetSpec(
            control_net_name="union_pro.safetensors",
            image_name="mw_poses/mw_ab.png",
            start_percent=0.9,
            end_percent=0.1,
        )


def test_control_net_spec_rejects_core_union_vocabulary() -> None:
    """union_type='openpose' (core SetUnionControlNetType vocabulary) is
    rejected -- this is the tripwire for a regression back to the wrong
    mode-selector node (see agent/workflow_graph.py apply_controlnet()).
    """
    with pytest.raises(ValidationError):
        ControlNetSpec(
            control_net_name="union_pro.safetensors",
            image_name="mw_poses/mw_ab.png",
            union_type="openpose",  # type: ignore[arg-type]
        )


def test_control_net_spec_accepts_union_type_none_for_single_mode_fallback() -> None:
    """union_type=None expresses a single-mode (e.g. depth) ControlNet."""
    spec = ControlNetSpec(
        control_net_name="depth_only.safetensors",
        image_name="mw_poses/mw_ab.png",
        union_type=None,
    )
    assert spec.union_type is None


def test_control_net_spec_rejects_strength_above_max() -> None:
    """strength above 2.0 is rejected."""
    with pytest.raises(ValidationError):
        ControlNetSpec(
            control_net_name="union_pro.safetensors",
            image_name="mw_poses/mw_ab.png",
            strength=2.1,
        )


def test_control_net_spec_rejects_negative_strength() -> None:
    """strength below 0.0 is rejected."""
    with pytest.raises(ValidationError):
        ControlNetSpec(
            control_net_name="union_pro.safetensors",
            image_name="mw_poses/mw_ab.png",
            strength=-0.1,
        )


# --- DetailRegionSpec -----------------------------------------------------


def test_detail_region_spec_valid_with_only_required_fields() -> None:
    """Only text/bbox/denoise given -- defaults fill in the rest."""
    spec = DetailRegionSpec(text="bare skin, no clothing", bbox=(0.1, 0.1, 0.5, 0.5), denoise=0.75)
    assert spec.feather == 16
    assert spec.grow_mask_by == 8
    assert spec.cfg == 3.5
    assert spec.steps == 20
    # Crop-and-stitch refinement (docs/superpowers/specs/
    # 2026-09-16-flux-crop-stitch-refinement.md section 5) -- these two
    # defaults are the argued operating point, honestly labelled as a
    # tripwire: a failure here means the operating point changed silently.
    assert spec.crop_padding == 0.25
    assert spec.target_size == 1024


def test_detail_region_spec_rejects_crop_padding_below_zero() -> None:
    with pytest.raises(ValidationError):
        DetailRegionSpec(text="t", bbox=(0.1, 0.1, 0.5, 0.5), denoise=0.5, crop_padding=-0.1)


def test_detail_region_spec_rejects_crop_padding_above_two() -> None:
    with pytest.raises(ValidationError):
        DetailRegionSpec(text="t", bbox=(0.1, 0.1, 0.5, 0.5), denoise=0.5, crop_padding=2.1)


def test_detail_region_spec_accepts_crop_padding_boundaries() -> None:
    lo = DetailRegionSpec(text="t", bbox=(0.1, 0.1, 0.5, 0.5), denoise=0.5, crop_padding=0.0)
    hi = DetailRegionSpec(text="t", bbox=(0.1, 0.1, 0.5, 0.5), denoise=0.5, crop_padding=2.0)
    assert lo.crop_padding == 0.0
    assert hi.crop_padding == 2.0


def test_detail_region_spec_rejects_target_size_below_256() -> None:
    with pytest.raises(ValidationError):
        DetailRegionSpec(text="t", bbox=(0.1, 0.1, 0.5, 0.5), denoise=0.5, target_size=255)


def test_detail_region_spec_rejects_target_size_above_2048() -> None:
    with pytest.raises(ValidationError):
        DetailRegionSpec(text="t", bbox=(0.1, 0.1, 0.5, 0.5), denoise=0.5, target_size=2049)


def test_detail_region_spec_accepts_target_size_boundaries() -> None:
    lo = DetailRegionSpec(text="t", bbox=(0.1, 0.1, 0.5, 0.5), denoise=0.5, target_size=256)
    hi = DetailRegionSpec(text="t", bbox=(0.1, 0.1, 0.5, 0.5), denoise=0.5, target_size=2048)
    assert lo.target_size == 256
    assert hi.target_size == 2048


def test_detail_region_spec_round_trips_crop_padding_and_target_size() -> None:
    """The sidecar-JSON contract for the two new fields specifically, at
    non-default values.
    """
    spec = DetailRegionSpec(
        text="t",
        bbox=(0.1, 0.1, 0.5, 0.5),
        denoise=0.5,
        crop_padding=0.4,
        target_size=1536,
    )
    round_tripped = DetailRegionSpec.model_validate(spec.model_dump(mode="json"))
    assert round_tripped == spec
    assert round_tripped.crop_padding == 0.4
    assert round_tripped.target_size == 1536


def test_detail_region_spec_backward_compatible_with_phase2_only_keys() -> None:
    """A dict with only Phase 2's keys (no crop_padding/target_size) must
    still validate and pick up the new defaults -- this is what proves
    existing experiments/configs/*.json job configs still load unchanged.
    """
    legacy = {
        "text": "bare skin, no clothing",
        "bbox": (0.1, 0.1, 0.5, 0.5),
        "denoise": 0.75,
        "feather": 24,
        "grow_mask_by": 12,
    }
    spec = DetailRegionSpec.model_validate(legacy)
    assert spec.crop_padding == 0.25
    assert spec.target_size == 1024


def test_detail_region_spec_rejects_negative_x() -> None:
    with pytest.raises(ValidationError):
        DetailRegionSpec(text="t", bbox=(-0.1, 0.1, 0.5, 0.5), denoise=0.5)


def test_detail_region_spec_rejects_negative_y() -> None:
    with pytest.raises(ValidationError):
        DetailRegionSpec(text="t", bbox=(0.1, -0.1, 0.5, 0.5), denoise=0.5)


def test_detail_region_spec_rejects_x_plus_w_over_one() -> None:
    with pytest.raises(ValidationError):
        DetailRegionSpec(text="t", bbox=(0.6, 0.1, 0.5, 0.5), denoise=0.5)


def test_detail_region_spec_rejects_y_plus_h_over_one() -> None:
    with pytest.raises(ValidationError):
        DetailRegionSpec(text="t", bbox=(0.1, 0.6, 0.5, 0.5), denoise=0.5)


def test_detail_region_spec_accepts_whole_canvas_bbox() -> None:
    """(0.0, 0.0, 1.0, 1.0) -- exactly flush to every edge -- must be accepted."""
    spec = DetailRegionSpec(text="t", bbox=(0.0, 0.0, 1.0, 1.0), denoise=0.5)
    assert spec.bbox == (0.0, 0.0, 1.0, 1.0)


def test_detail_region_spec_accepts_bbox_flush_to_far_edge() -> None:
    """(0.9, 0.9, 0.1, 0.1) -- exactly flush to the bottom-right corner."""
    spec = DetailRegionSpec(text="t", bbox=(0.9, 0.9, 0.1, 0.1), denoise=0.5)
    assert spec.bbox == (0.9, 0.9, 0.1, 0.1)


def test_detail_region_spec_rejects_zero_width() -> None:
    with pytest.raises(ValidationError):
        DetailRegionSpec(text="t", bbox=(0.1, 0.1, 0.0, 0.5), denoise=0.5)


def test_detail_region_spec_rejects_zero_height() -> None:
    with pytest.raises(ValidationError):
        DetailRegionSpec(text="t", bbox=(0.1, 0.1, 0.5, 0.0), denoise=0.5)


def test_detail_region_spec_rejects_negative_width() -> None:
    with pytest.raises(ValidationError):
        DetailRegionSpec(text="t", bbox=(0.1, 0.1, -0.5, 0.5), denoise=0.5)


def test_detail_region_spec_rejects_bbox_missing_height() -> None:
    """bbox arity is enforced by the tuple[float, float, float, float]
    annotation itself -- Pydantic raises before the validator runs.
    """
    with pytest.raises(ValidationError):
        DetailRegionSpec(text="t", bbox=(0.1, 0.1, 0.5), denoise=0.5)  # type: ignore[arg-type]


def test_detail_region_spec_rejects_bbox_with_five_elements() -> None:
    with pytest.raises(ValidationError):
        DetailRegionSpec(text="t", bbox=(0.1, 0.1, 0.5, 0.5, 0.9), denoise=0.5)  # type: ignore[arg-type]


def test_detail_region_spec_rejects_zero_denoise() -> None:
    """denoise=0.0 is a silent no-op region (an entire extra sampler pass
    that changes nothing) -- gt=0.0, not ge=0.0, so this must be rejected.
    A failure here means someone weakened gt to ge; see spec section 3.
    """
    with pytest.raises(ValidationError):
        DetailRegionSpec(text="t", bbox=(0.1, 0.1, 0.5, 0.5), denoise=0.0)


def test_detail_region_spec_rejects_denoise_above_one() -> None:
    with pytest.raises(ValidationError):
        DetailRegionSpec(text="t", bbox=(0.1, 0.1, 0.5, 0.5), denoise=1.01)


def test_detail_region_spec_accepts_denoise_of_one() -> None:
    spec = DetailRegionSpec(text="t", bbox=(0.1, 0.1, 0.5, 0.5), denoise=1.0)
    assert spec.denoise == 1.0


def test_detail_region_spec_rejects_empty_text() -> None:
    with pytest.raises(ValidationError):
        DetailRegionSpec(text="", bbox=(0.1, 0.1, 0.5, 0.5), denoise=0.5)


def test_detail_region_spec_rejects_zero_steps() -> None:
    with pytest.raises(ValidationError):
        DetailRegionSpec(text="t", bbox=(0.1, 0.1, 0.5, 0.5), denoise=0.5, steps=0)


def test_detail_region_spec_rejects_negative_feather() -> None:
    with pytest.raises(ValidationError):
        DetailRegionSpec(text="t", bbox=(0.1, 0.1, 0.5, 0.5), denoise=0.5, feather=-1)


def test_detail_region_spec_round_trips_through_model_dump() -> None:
    """The sidecar-JSON contract: model_dump(mode='json') -> model_validate
    round-trips to an equal DetailRegionSpec.
    """
    spec = DetailRegionSpec(
        text="bare bronzed skin, no clothing",
        bbox=(0.28, 0.30, 0.44, 0.22),
        denoise=0.75,
        feather=32,
        grow_mask_by=12,
        cfg=4.0,
        steps=25,
    )
    round_tripped = DetailRegionSpec.model_validate(spec.model_dump(mode="json"))
    assert round_tripped == spec


def test_prompt_output_seed_rejects_invalid_string() -> None:
    """Test that PromptOutput.seed rejects strings with no digits."""
    now = datetime.now(UTC)
    with pytest.raises(ValidationError):
        PromptOutput(
            positive="cinematic portrait",
            negative="blurry",
            seed="no numbers here",  # type: ignore[arg-type]
            notes="",
            character_id="test-char",
            generated_at=now,
        )


def test_garment_swap_job_spec_valid_construction() -> None:
    spec = GarmentSwapJobSpec(
        person_image=Path("person.png"),
        garment_image=Path("garment.png"),
        category="tops",
        garment_photo_type="model",
    )
    assert spec.steps == 30
    assert spec.cfg == 1.5
    assert spec.seed is None
    assert spec.output_dir == "output"


def test_garment_swap_job_spec_requires_category() -> None:
    with pytest.raises(ValidationError):
        GarmentSwapJobSpec(
            person_image=Path("person.png"),
            garment_image=Path("garment.png"),
            garment_photo_type="model",  # type: ignore[call-arg]
        )


def test_garment_swap_job_spec_requires_garment_photo_type() -> None:
    with pytest.raises(ValidationError):
        GarmentSwapJobSpec(
            person_image=Path("person.png"),
            garment_image=Path("garment.png"),
            category="tops",  # type: ignore[call-arg]
        )


def test_garment_swap_job_spec_rejects_invalid_category() -> None:
    with pytest.raises(ValidationError):
        GarmentSwapJobSpec(
            person_image=Path("person.png"),
            garment_image=Path("garment.png"),
            category="shoes",  # type: ignore[arg-type]
            garment_photo_type="model",
        )


def test_garment_swap_job_spec_accepts_explicit_seed() -> None:
    spec = GarmentSwapJobSpec(
        person_image=Path("person.png"),
        garment_image=Path("garment.png"),
        category="bottoms",
        garment_photo_type="flat-lay",
        seed=42,
    )
    assert spec.seed == 42


def test_garment_swap_job_spec_custom_steps_and_cfg() -> None:
    spec = GarmentSwapJobSpec(
        person_image=Path("person.png"),
        garment_image=Path("garment.png"),
        category="one-pieces",
        garment_photo_type="model",
        steps=40,
        cfg=2.5,
    )
    assert spec.steps == 40
    assert spec.cfg == 2.5


def test_skin_refine_job_spec_valid_construction() -> None:
    spec = SkinRefineJobSpec(
        base_image=Path("pass1_output.png"),
        prompt="natural skin pores, visible fabric weave",
        denoise=0.3,
    )
    assert spec.loras == []
    assert spec.steps == 20
    assert spec.cfg == 3.5
    assert spec.seed is None
    assert spec.feather == 16
    assert spec.face_bbox_threshold == 0.6
    assert spec.face_bbox_dilation == 6
    assert spec.face_crop_factor == 3.0
    assert spec.face_drop_size == 10
    assert spec.output_dir == "output/refine_pass"


def test_skin_refine_job_spec_requires_denoise() -> None:
    with pytest.raises(ValidationError):
        SkinRefineJobSpec(
            base_image=Path("pass1_output.png"),
            prompt="natural skin pores",
        )  # type: ignore[call-arg]


def test_skin_refine_job_spec_rejects_zero_denoise() -> None:
    with pytest.raises(ValidationError):
        SkinRefineJobSpec(
            base_image=Path("pass1_output.png"),
            prompt="natural skin pores",
            denoise=0.0,
        )


def test_skin_refine_job_spec_rejects_denoise_above_one() -> None:
    with pytest.raises(ValidationError):
        SkinRefineJobSpec(
            base_image=Path("pass1_output.png"),
            prompt="natural skin pores",
            denoise=1.5,
        )


def test_skin_refine_job_spec_requires_nonempty_prompt() -> None:
    with pytest.raises(ValidationError):
        SkinRefineJobSpec(
            base_image=Path("pass1_output.png"),
            prompt="",
            denoise=0.3,
        )


def test_skin_refine_job_spec_accepts_lora_stack() -> None:
    spec = SkinRefineJobSpec(
        base_image=Path("pass1_output.png"),
        prompt="natural skin pores",
        denoise=0.3,
        loras=[LoraSpec(lora_name="skin_texture.safetensors", lora_strength=1.4)],
    )
    assert len(spec.loras) == 1
    assert spec.loras[0].comfy_name == "skin_texture.safetensors"
    assert spec.loras[0].lora_strength == 1.4


def test_skin_refine_job_spec_accepts_explicit_seed_and_face_tuning() -> None:
    spec = SkinRefineJobSpec(
        base_image=Path("pass1_output.png"),
        prompt="natural skin pores",
        denoise=0.25,
        seed=42,
        feather=32,
        face_bbox_threshold=0.7,
        face_bbox_dilation=10,
        face_crop_factor=2.5,
        face_drop_size=20,
    )
    assert spec.seed == 42
    assert spec.feather == 32
    assert spec.face_bbox_threshold == 0.7
    assert spec.face_bbox_dilation == 10
    assert spec.face_crop_factor == 2.5
    assert spec.face_drop_size == 20


def test_hires_upscale_job_spec_valid_construction() -> None:
    spec = HiResUpscaleJobSpec(
        base_image=Path("refine_pass_output.png"),
        prompt="crisp fabric weave, natural skin pores",
        denoise=0.25,
    )
    assert spec.loras == []
    assert spec.scale == 1.5
    assert spec.steps == 20
    assert spec.cfg == 3.5
    assert spec.seed is None
    assert spec.upscale_model is None
    assert spec.face_protect == "composite"
    assert spec.feather == 16
    assert spec.face_bbox_threshold == 0.6
    assert spec.face_bbox_dilation == 6
    assert spec.face_crop_factor == 3.0
    assert spec.face_drop_size == 10
    assert spec.output_dir == "output/hires_pass"


def test_hires_upscale_job_spec_rejects_scale_above_2_0() -> None:
    with pytest.raises(ValidationError):
        HiResUpscaleJobSpec(
            base_image=Path("refine_pass_output.png"),
            prompt="crisp fabric weave",
            denoise=0.25,
            scale=2.5,
        )


def test_hires_upscale_job_spec_rejects_zero_denoise() -> None:
    with pytest.raises(ValidationError):
        HiResUpscaleJobSpec(
            base_image=Path("refine_pass_output.png"),
            prompt="crisp fabric weave",
            denoise=0.0,
        )


def test_hires_upscale_job_spec_requires_denoise() -> None:
    with pytest.raises(ValidationError):
        HiResUpscaleJobSpec(
            base_image=Path("refine_pass_output.png"),
            prompt="crisp fabric weave",
        )  # type: ignore[call-arg]


def test_hires_upscale_job_spec_rejects_unknown_face_protect() -> None:
    with pytest.raises(ValidationError):
        HiResUpscaleJobSpec(
            base_image=Path("refine_pass_output.png"),
            prompt="crisp fabric weave",
            denoise=0.25,
            face_protect="whatever",  # type: ignore[arg-type]
        )


def test_hires_upscale_job_spec_accepts_upscale_model_and_face_tuning() -> None:
    spec = HiResUpscaleJobSpec(
        base_image=Path("refine_pass_output.png"),
        prompt="crisp fabric weave",
        denoise=0.2,
        scale=2.0,
        upscale_model="4x_ESRGAN.pth",
        face_protect="none",
        feather=32,
        face_bbox_threshold=0.7,
        face_bbox_dilation=10,
        face_crop_factor=2.5,
        face_drop_size=20,
    )
    assert spec.upscale_model == "4x_ESRGAN.pth"
    assert spec.face_protect == "none"
    assert spec.scale == 2.0
    assert spec.feather == 32
    assert spec.face_bbox_threshold == 0.7
    assert spec.face_bbox_dilation == 10
    assert spec.face_crop_factor == 2.5
    assert spec.face_drop_size == 20
