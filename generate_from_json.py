import argparse
import asyncio
import json
import random
import uuid
from pathlib import Path

from agent.characters import character_lora_spec, comfy_lora_name, load_character
from agent.comfy import ComfyUIClient
from agent.image import FluxBackend
from agent.models import ControlNetSpec, DetailRegionSpec, FluxJobSpec, LoraSpec


async def main() -> None:
    parser = argparse.ArgumentParser(
        description="Submit a prompt to ComfyUI directly from a JSON file."
    )
    parser.add_argument(
        "--config", type=str, default="prompt.json", help="Path to the JSON configuration file"
    )
    parser.add_argument(
        "--workflow",
        type=str,
        default=None,
        help="Override the ComfyUI workflow graph (e.g. configs/flux_api_pod.json for the "
        "RunPod pod's fp8 model filenames, vs the local Mac's full-precision defaults)",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: {config_path} not found.")
        return

    with open(config_path) as f:
        config = json.load(f)

    character_id = config.get("character_id")
    if not character_id:
        raise SystemExit(f"{config_path}: missing required field 'character_id'")
    profile = load_character(character_id)

    identity = config["identity"] if "identity" in config else profile.core_identity

    if "use_lora" in config or "lora_name" in config or "lora_strength" in config:
        use_lora = config["use_lora"] if "use_lora" in config else profile.use_lora
        lora_name = config["lora_name"] if "lora_name" in config else comfy_lora_name(profile)
        lora_strength = (
            config["lora_strength"] if "lora_strength" in config else profile.lora_strength
        )
        identity_spec = (
            LoraSpec(lora_name=lora_name, lora_strength=lora_strength) if use_lora else None
        )
    else:
        identity_spec = character_lora_spec(profile)

    try:
        extra_loras = (
            [LoraSpec.model_validate(e) for e in config["extra_loras"]]
            if "extra_loras" in config
            else []
        )
    except Exception as e:
        raise ValueError(f"{config_path}: invalid 'extra_loras' entry: {e}") from e

    try:
        face_loras = (
            [LoraSpec.model_validate(e) for e in config["face_loras"]]
            if "face_loras" in config
            else []
        )
    except Exception as e:
        raise ValueError(f"{config_path}: invalid 'face_loras' entry: {e}") from e

    final_loras = ([identity_spec] if identity_spec else []) + extra_loras

    try:
        controlnet = None
        if "controlnet" in config:
            cn_config = dict(config["controlnet"])
            if "image_path" in cn_config:
                # Relative image_path is resolved against the config file's
                # parent directory, not CWD -- a job JSON should be
                # relocatable/runnable from anywhere without the reference
                # image silently resolving to the wrong file.
                cn_config["image_path"] = str(
                    (config_path.parent / cn_config["image_path"]).resolve()
                )
            controlnet = ControlNetSpec.model_validate(cn_config)
    except Exception as e:
        raise ValueError(f"{config_path}: invalid 'controlnet': {e}") from e

    try:
        detail_regions = (
            [DetailRegionSpec.model_validate(r) for r in config["detail_regions"]]
            if "detail_regions" in config
            else []
        )
    except Exception as e:
        raise ValueError(f"{config_path}: invalid 'detail_regions' entry: {e}") from e

    base_image: Path | None = None
    if "base_image" in config:
        # Resolved relative to the config file's parent directory, exactly
        # as controlnet.image_path already is (established precedent --
        # spec docs/superpowers/specs/
        # 2026-09-16-flux-pose-derived-detail-regions.md section 6.2 --
        # followed here, not reinvented).
        base_image = (config_path.parent / config["base_image"]).resolve()

    seed = config.get("seed")
    if seed is None:
        seed = random.randint(0, 2**32 - 1)

    out_dir = config.get("output_dir", "output")
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    modules = [
        identity,
        config.get("outfit"),
        config.get("accessories"),
        config.get("tattoos"),
        config.get("physique"),
        config.get("pose"),
        config.get("expression"),
        config.get("setting"),
        config.get("mood"),
        config.get("camera"),
    ]

    final_prompt = config.get("prompt")
    if not final_prompt:
        valid_modules = [m.strip() for m in modules if m]
        final_prompt = (
            ". ".join(valid_modules) + "." if valid_modules else "a highly detailed portrait."
        )

    spec = FluxJobSpec(
        job_id=uuid.uuid4(),
        prompt=final_prompt,
        width=config.get("width", 1024),
        height=config.get("height", 1024),
        steps=config.get("steps", 20),
        cfg=config.get("cfg", 3.5),
        seed=seed,
        detailer_denoise=config.get("detailer_denoise", 0.4),
    )

    client = ComfyUIClient()
    if args.workflow:
        backend = FluxBackend(client=client, workflow_path=Path(args.workflow))
    else:
        backend = FluxBackend(client=client)

    print(f"Submitting prompt from {config_path} to ComfyUI...")
    print(f"Target Output: {out_dir}")

    try:
        out_path = await backend.generate(
            spec,
            Path(out_dir),
            loras=final_loras,
            face_loras=face_loras,
            controlnet=controlnet,
            detail_regions=detail_regions,
            base_image=base_image,
        )
        print(f"\nImage generated successfully at: {out_path}")

        # backend.generate() already wrote a sidecar JSON (spec + prompt_id);
        # merge in the LoRA resolution so it's possible to tell after the
        # fact which LoRAs were applied, without clobbering prompt_id.
        sidecar_path = Path(out_dir) / f"{spec.job_id}.json"
        sidecar = json.loads(sidecar_path.read_text())
        sidecar["character_id"] = character_id
        sidecar["loras"] = [s.model_dump(mode="json") for s in final_loras]
        sidecar_path.write_text(json.dumps(sidecar, indent=2))
    finally:
        await client.aclose()


if __name__ == "__main__":
    asyncio.run(main())
