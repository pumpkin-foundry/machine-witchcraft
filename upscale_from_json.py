"""Standalone CLI entry point for the hi-res upscale/finishing pass (Phase
4, the last stage of the pipeline -- Base generate -> targeted accessory/
detail-region pass -> skin-texture refine pass -> THIS pass).

Takes a prior-pass output PNG, uploads it, and runs a plain pixel-space
upscale (lanczos, optional ESRGAN-family model) plus one full-frame
low-denoise Flux pass through agent.workflow_graph.apply_hires_upscale_pass()
(optionally noise-masked away from the face) plus agent.workflow_graph.
apply_loras() for this pass's LoRA stack, with an optional final
belt-and-suspenders composite that pastes the ORIGINAL prior-pass face
pixels back over the upscaled output.

Mirrors refine_skin_from_json.py's CLI shape, config-relative path
resolution, and provenance sidecar conventions -- read that file first, it
is the pattern this one follows. Like refine_skin_from_json.py this script
DOES reuse the main Flux workflow template (configs/flux_api_pod.json or
the --workflow override), since this pass needs the actual Flux UNet/CLIP/
VAE loaders and LoRA-chaining machinery apply_loras() already provides.

New responsibility versus refine_skin_from_json.py: this module reads the
base image's REAL pixel dimensions with Pillow (this module cannot know
them any other way -- agent/workflow_graph.py stays I/O-free by design,
same STAGED-CANVAS-HAZARD-style responsibility split documented in
agent/workflow_graph.py's module docstring) and passes them into
apply_hires_upscale_pass() as base_width/base_height. The resolved base
and target dimensions are printed before submission -- jobs are billed
pod-time, so a mis-scaled job should be visible before it runs, not
discovered after the pod bill arrives.
"""

import argparse
import asyncio
import json
import random
import uuid
from pathlib import Path

from PIL import Image

from agent.comfy import ComfyUIClient
from agent.models import HiResUpscaleJobSpec
from agent.workflow_graph import _hires_target, apply_hires_upscale_pass, apply_loras

_DEFAULT_WORKFLOW = Path(__file__).parent / "configs" / "flux_api.json"


async def main() -> None:
    parser = argparse.ArgumentParser(
        description="Submit a hi-res upscale/finishing pass to ComfyUI."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="upscale.json",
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
        # Resolved relative to the config file's parent directory, not CWD
        # -- same convention as base_image in refine_skin_from_json.py.
        if "base_image" in config:
            config["base_image"] = str((config_path.parent / config["base_image"]).resolve())
        job = HiResUpscaleJobSpec.model_validate(config)
    except Exception as e:
        raise ValueError(f"{config_path}: invalid hi-res upscale job config: {e}") from e

    seed = job.seed if job.seed is not None else random.randint(0, 2**32 - 1)

    out_dir = Path(job.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    workflow_path = Path(args.workflow) if args.workflow else _DEFAULT_WORKFLOW
    template = json.loads(workflow_path.read_text())

    base_width, base_height = Image.open(job.base_image).size
    target_width, target_height = _hires_target(base_width, base_height, job.scale)
    print(f"{base_width}x{base_height} -> {target_width}x{target_height} (scale {job.scale})")

    client = ComfyUIClient()
    print(f"Submitting hi-res upscale job from {config_path} to ComfyUI...")
    print(f"Target Output: {out_dir}")

    try:
        base_image_ref = await client.upload_image(job.base_image)

        apply_loras(template, job.loras)
        apply_hires_upscale_pass(
            template,
            image_name=base_image_ref,
            base_width=base_width,
            base_height=base_height,
            scale=job.scale,
            prompt=job.prompt,
            denoise=job.denoise,
            steps=job.steps,
            cfg=job.cfg,
            seed=seed,
            upscale_model=job.upscale_model,
            face_protect=job.face_protect,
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
            "base_width": base_width,
            "base_height": base_height,
            "target_width": target_width,
            "target_height": target_height,
            "scale": job.scale,
            "loras": [s.model_dump(mode="json") for s in job.loras],
            "denoise": job.denoise,
            "steps": job.steps,
            "cfg": job.cfg,
            "seed": seed,
            "upscale_model": job.upscale_model,
            "face_protect": job.face_protect,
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
