"""Face-protected skin/garment refine pass for ComfyUI Flux graphs (legacy band 400-419)."""

from typing import Any

from agent.graph.core import _patch, _require_node, reserve


def apply_skin_refine_pass(
    wf: dict[str, Any],
    *,
    image_name: str,
    prompt: str,
    denoise: float,
    steps: int,
    cfg: float,
    seed: int,
    feather: int,
    face_bbox_threshold: float,
    face_bbox_dilation: int,
    face_crop_factor: float,
    face_drop_size: int,
) -> str:
    """Inject the face-protected skin/garment-texture refine pass.

    Pure graph mutation, no I/O, no ComfyUI client -- mirrors apply_loras()/
    apply_controlnet()/apply_base_image(). Node ids live in the 400-419
    range (see module docstring for the full 9-node table and the
    HARD-VS-FEATHERED MASK HAZARD). Reuses the template's existing Flux
    sampling chain (nodes "6"/"8"/"9"/"10"/"13"/"16"/"17"/"22"/"26"/"30")
    rather than injecting a second, redundant sampler subgraph -- only
    node "13"'s ``latent_image`` and node "9"'s ``images`` are rewired,
    plus scalar patches to "6"/"17"/"25"/"26".

    Unlike apply_controlnet()/apply_base_image(), there is no ``None``/
    no-op branch: this function is only ever called by a caller that has
    already decided to run this pass (refine_skin_from_json.py), so
    ``image_name`` is always required and this always mutates the graph.

    LoRAs are NOT applied here -- call the existing ``apply_loras()``
    separately (order relative to this function is not load-bearing, see
    the module docstring's "LoRA-ordering note").

    Args:
        wf: The workflow graph dict to mutate in place.
        image_name: Already-uploaded server-side filename for the Pass 1
            output PNG (e.g. from ``ComfyUIClient.upload_image()``). Must
            be non-empty.
        prompt: Positive prompt text, patched onto node "6"'s ``text``.
        denoise: BasicScheduler denoise strength for this pass, patched
            onto node "17".
        steps: BasicScheduler step count, patched onto node "17".
        cfg: FluxGuidance guidance value, patched onto node "26".
        seed: RandomNoise seed, patched onto node "25".
        feather: Pixels of alpha ramp for the FINAL COMPOSITE mask (node
            407) only -- never applied to the noise mask (node 405), which
            stays hard. See the HARD-VS-FEATHERED MASK HAZARD.
        face_bbox_threshold: BboxDetectorSEGS detection-confidence
            threshold for the face bbox.
        face_bbox_dilation: BboxDetectorSEGS bbox dilation, in pixels.
        face_crop_factor: BboxDetectorSEGS crop_factor.
        face_drop_size: BboxDetectorSEGS drop_size, in pixels.

    Returns:
        The node id of the final ImageCompositeMasked node ("408").

    Raises:
        ValueError: If ``image_name`` is empty, or if any node id this
            function needs to inject already exists in ``wf`` (via
            reserve()).
        KeyError: If template-owned prerequisite nodes "6", "8", "9", "10",
            "13", "17", "25", or "26" are missing from ``wf``.
    """
    if not image_name:
        raise ValueError(
            "apply_skin_refine_pass() requires a non-empty image_name -- "
            "the caller must upload the Pass 1 output first"
        )

    for node_id in ("6", "8", "9", "10", "13", "17", "25", "26"):
        _require_node(wf, node_id)

    reserve(wf, "400")
    wf["400"] = {
        "inputs": {"image": image_name},
        "class_type": "LoadImage",
    }

    reserve(wf, "401")
    wf["401"] = {
        "inputs": {"pixels": ["400", 0], "vae": ["10", 0]},
        "class_type": "VAEEncode",
    }

    reserve(wf, "402")
    wf["402"] = {
        "inputs": {"model_name": "bbox/face_yolov8m.pt"},
        "class_type": "UltralyticsDetectorProvider",
    }

    reserve(wf, "403")
    wf["403"] = {
        "inputs": {
            "bbox_detector": ["402", 0],
            "image": ["400", 0],
            "threshold": face_bbox_threshold,
            "dilation": face_bbox_dilation,
            "crop_factor": face_crop_factor,
            "drop_size": face_drop_size,
            "labels": "all",
        },
        "class_type": "BboxDetectorSEGS",
    }

    reserve(wf, "404")
    wf["404"] = {
        "inputs": {"segs": ["403", 0]},
        "class_type": "SegsToCombinedMask",
    }

    # 405: HARD, INVERTED (1 everywhere except the face) -- feeds ONLY the
    # noise mask (406). No FeatherMask in this chain, on purpose.
    reserve(wf, "405")
    wf["405"] = {
        "inputs": {"mask": ["404", 0]},
        "class_type": "InvertMask",
    }

    reserve(wf, "406")
    wf["406"] = {
        "inputs": {"samples": ["401", 0], "mask": ["405", 0]},
        "class_type": "SetLatentNoiseMask",
    }

    # 407: FEATHERED, NOT inverted (opaque on the face) -- feeds ONLY the
    # final composite mask (408). Fed from 404 directly (not from 405),
    # per the HARD-VS-FEATHERED MASK HAZARD: composite and noise masks must
    # never share a chain.
    reserve(wf, "407")
    wf["407"] = {
        "inputs": {
            "mask": ["404", 0],
            "left": feather,
            "top": feather,
            "right": feather,
            "bottom": feather,
        },
        "class_type": "FeatherMask",
    }

    reserve(wf, "408")
    wf["408"] = {
        "inputs": {
            "destination": ["8", 0],
            "source": ["400", 0],
            "x": 0,
            "y": 0,
            "resize_source": False,
            "mask": ["407", 0],
        },
        "class_type": "ImageCompositeMasked",
    }

    _patch(wf, "6", "text", prompt)
    _patch(wf, "17", "denoise", denoise)
    _patch(wf, "17", "steps", steps)
    _patch(wf, "26", "guidance", cfg)
    _patch(wf, "25", "noise_seed", seed)
    _patch(wf, "13", "latent_image", ["406", 0])
    _patch(wf, "9", "images", ["408", 0])

    return "408"
