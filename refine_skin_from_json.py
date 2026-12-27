"""Standalone CLI entry point for the face-protected skin/garment-texture
refine pass (Pass 2 of the two-pass identity/texture decoupling design --
see docs/superpowers/specs/2026-09-17-face-identity-verification.md).

Pass 1 (unchanged, already exists) is a normal generate_from_json.py run
with lora_strength=1.0 in the job config, maximizing identity fidelity.
This script is Pass 2: it takes Pass 1's output PNG, uploads it, and runs
an img2img refine pass through agent.workflow_graph.apply_skin_refine_pass()
(low-denoise, noise-masked away from the face) plus agent.workflow_graph.
apply_loras() for the skin/anatomy LoRA stack, with a final belt-and-
suspenders composite that pastes the ORIGINAL Pass 1 face pixels back over
the refined output -- so the face is guaranteed pixel-identical to Pass 1
by construction, not just "probably preserved by low denoise".

Mirrors garment_swap_from_json.py's CLI shape, config-relative path
resolution, and provenance sidecar conventions -- read that file first, it
is the pattern this one follows. Unlike garment_swap_from_json.py this
script DOES reuse the main Flux workflow template (configs/flux_api_pod.json
or the --workflow override), since this pass needs the actual Flux UNet/
CLIP/VAE loaders and LoRA-chaining machinery apply_loras() already provides
-- there is no separate template file to build from scratch here.
"""

import argparse
import asyncio
import json
import random
import uuid
from pathlib import Path

from agent.comfy import ComfyUIClient
from agent.models import SkinRefineJobSpec
from agent.workflow_graph import apply_loras, apply_skin_refine_pass

_DEFAULT_WORKFLOW = Path(__file__).parent / "configs" / "flux_api.json"


async def main() -> None:
    parser = argparse.ArgumentParser(
        description="Submit a face-protected skin/garment-texture refine pass to ComfyUI."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="refine_skin.json",
        help="Path to the JSON configuration file",
    )
    parser.add_argument(
        "--workflow",
        type=str,
        default=None,
        help="Override the ComfyUI workflow graph (e.g. configs/flux_api_pod.json for the "
        "RunPod pod's fp8 model filenames, vs the local Mac's full-precision defaults). "
        "Always pass configs/flux_api_pod.json for real pod submissions -- see "
        "docs/OPERATOR_GUIDE.md.",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: {config_path} not found.")
        raise SystemExit(1)

    with open(config_path) as f:
        config = json.load(f)

    try:
        config = dict(config)
        # Resolved relative to the config file's parent directory, not CWD --
        # same convention as person_image/garment_image in
        # garment_swap_from_json.py and controlnet.image_path in
        # generate_from_json.py.
        if "base_image" in config:
            config["base_image"] = str((config_path.parent / config["base_image"]).resolve())
        job = SkinRefineJobSpec.model_validate(config)
    except Exception as e:
        raise ValueError(f"{config_path}: invalid skin-refine job config: {e}") from e

    seed = job.seed if job.seed is not None else random.randint(0, 2**32 - 1)

    out_dir = Path(job.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    workflow_path = Path(args.workflow) if args.workflow else _DEFAULT_WORKFLOW
    template = json.loads(workflow_path.read_text())

    client = ComfyUIClient()
    print(f"Submitting skin-refine job from {config_path} to ComfyUI...")
    print(f"Target Output: {out_dir}")

    try:
        base_image_ref = await client.upload_image(job.base_image)

        # Order is not load-bearing between these two (see
        # agent/workflow_graph.py's module docstring, "LoRA-ordering note"
        # under the 400-419 section) -- apply_loras() first, matching the
        # main pipeline's convention elsewhere in this repo.
        apply_loras(template, job.loras)
        apply_skin_refine_pass(
            template,
            image_name=base_image_ref,
            prompt=job.prompt,
            denoise=job.denoise,
            steps=job.steps,
            cfg=job.cfg,
            seed=seed,
            feather=job.feather,
            face_bbox_threshold=job.face_bbox_threshold,
            face_bbox_dilation=job.face_bbox_dilation,
            face_crop_factor=job.face_crop_factor,
            face_drop_size=job.face_drop_size,
        )

        prompt_id = await client.submit(template)
        outputs = await client.wait(prompt_id)

        node_output = outputs["9"]["images"][0]
        data = await client.download(
            filename=node_output["filename"],
            subfolder=node_output.get("subfolder", ""),
            type_=node_output.get("type", "output"),
        )

        job_id = uuid.uuid4()
        img_path = out_dir / f"{job_id}.png"
        img_path.write_bytes(data)

        sidecar_path = out_dir / f"{job_id}.json"
        sidecar = {
            "job_id": str(job_id),
            "base_image": str(job.base_image),
            "loras": [s.model_dump(mode="json") for s in job.loras],
            "denoise": job.denoise,
            "steps": job.steps,
            "cfg": job.cfg,
            "seed": seed,
            "feather": job.feather,
            "face_bbox_threshold": job.face_bbox_threshold,
            "face_bbox_dilation": job.face_bbox_dilation,
            "face_crop_factor": job.face_crop_factor,
            "face_drop_size": job.face_drop_size,
            "prompt_id": prompt_id,
        }
        sidecar_path.write_text(json.dumps(sidecar, indent=2))

        print(f"\nImage generated successfully at: {img_path}")
    finally:
        await client.aclose()


if __name__ == "__main__":
    asyncio.run(main())
