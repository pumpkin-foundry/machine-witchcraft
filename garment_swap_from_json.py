"""Standalone CLI entry point for garment-swap / virtual try-on jobs.

Submits a 5-node FASHN-VTON graph (LoadImage x2 -> FashnVtonLoader ->
FashnVtonInference -> SaveImage) to ComfyUI, independent of the main Flux
generation pipeline (generate_from_json.py). Mirrors that script's CLI shape,
config-relative path resolution, and provenance sidecar conventions, but does
not share its FluxJobSpec/workflow-template machinery -- there is no template
file for this graph; it is built directly in Python.
"""

import argparse
import asyncio
import json
import random
import uuid
from pathlib import Path
from typing import Any

from agent.comfy import ComfyUIClient
from agent.models import GarmentSwapJobSpec

_FASHN_VTON_MODEL = "fashn-ai/fashn-vton-1.5"


def build_garment_swap_workflow(
    person_image_ref: str,
    garment_image_ref: str,
    spec: GarmentSwapJobSpec,
    seed: int,
) -> dict[str, Any]:
    """Construct the 5-node FASHN-VTON ComfyUI API-format graph.

    This exact node shape was verified working via a manual spike test on
    the live pod -- replicate it as-is, do not redesign it.

    Args:
        person_image_ref: Server-side image reference for the person photo,
            as returned by ComfyUIClient.upload_image() (already includes
            any subfolder prefix -- do not prepend it again).
        garment_image_ref: Server-side image reference for the garment
            photo, same convention as person_image_ref.
        spec: Resolved job specification (category, garment_photo_type,
            steps, cfg).
        seed: Resolved seed to submit (spec.seed if set, else a caller-
            chosen random seed -- this function never generates one itself,
            so a submitted graph is always reproducible from its own inputs).

    Returns:
        A node-id-keyed ComfyUI API-format workflow graph.
    """
    return {
        "1": {
            "class_type": "LoadImage",
            "inputs": {"image": person_image_ref},
        },
        "2": {
            "class_type": "LoadImage",
            "inputs": {"image": garment_image_ref},
        },
        "3": {
            "class_type": "FashnVtonLoader",
            "inputs": {"model": _FASHN_VTON_MODEL},
        },
        "4": {
            "class_type": "FashnVtonInference",
            "inputs": {
                "pipeline": ["3", 0],
                "person_image": ["1", 0],
                "garment_image": ["2", 0],
                "garment_photo_type": spec.garment_photo_type,
                "category": spec.category,
                "skip_cfg_last_n_steps": 1,
                "segmentation_free": True,
                "steps": spec.steps,
                "cfg": spec.cfg,
                "seed": seed,
                "keep_model_loaded": True,
                "pose_source": "auto",
                "parser_backend": "fashn_human_parser",
            },
        },
        "5": {
            "class_type": "SaveImage",
            "inputs": {"filename_prefix": "garment_swap", "images": ["4", 0]},
        },
    }


async def main() -> None:
    parser = argparse.ArgumentParser(
        description="Submit a garment-swap / virtual try-on job to ComfyUI via FASHN-VTON."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="garment_swap.json",
        help="Path to the JSON configuration file",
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
        # same convention as controlnet.image_path in generate_from_json.py.
        if "person_image" in config:
            config["person_image"] = str((config_path.parent / config["person_image"]).resolve())
        if "garment_image" in config:
            config["garment_image"] = str((config_path.parent / config["garment_image"]).resolve())
        job = GarmentSwapJobSpec.model_validate(config)
    except Exception as e:
        raise ValueError(f"{config_path}: invalid garment-swap job config: {e}") from e

    seed = job.seed if job.seed is not None else random.randint(0, 2**32 - 1)

    out_dir = Path(job.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    client = ComfyUIClient()
    print(f"Submitting garment-swap job from {config_path} to ComfyUI...")
    print(f"Target Output: {out_dir}")

    try:
        person_ref = await client.upload_image(job.person_image)
        garment_ref = await client.upload_image(job.garment_image)

        workflow = build_garment_swap_workflow(person_ref, garment_ref, job, seed)

        prompt_id = await client.submit(workflow)
        outputs = await client.wait(prompt_id)

        node_output = outputs["5"]["images"][0]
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
            "person_image": str(job.person_image),
            "garment_image": str(job.garment_image),
            "category": job.category,
            "garment_photo_type": job.garment_photo_type,
            "steps": job.steps,
            "cfg": job.cfg,
            "seed": seed,
            "prompt_id": prompt_id,
        }
        sidecar_path.write_text(json.dumps(sidecar, indent=2))

        print(f"\nImage generated successfully at: {img_path}")
    finally:
        await client.aclose()


if __name__ == "__main__":
    asyncio.run(main())
