"""Hi-res upscale/finishing pass for ComfyUI Flux graphs (legacy band 500-519)."""

from math import ceil
from typing import Any

from agent.graph.core import _TILE_MULTIPLE, _patch, _require_node, _snap_up, reserve


def _hires_target(width: int, height: int, scale: float) -> tuple[int, int]:
    """Compute the hi-res pass's snapped target pixel dimensions.

    Pure arithmetic, no graph construction -- directly unit-testable
    without a template dict, same posture as ``_region_rect()``/
    ``_snap_up()``. Reuses ``_snap_up()`` (the file's existing snap-up
    helper -- see its docstring) rather than duplicating the multiple-of-16
    rounding logic.

    Args:
        width: Base-image width, in pixels.
        height: Base-image height, in pixels.
        scale: Multiplier applied to both dimensions before snapping.

    Returns:
        ``(tw, th)`` -- both guaranteed multiples of 16, and guaranteed
        ``tw >= width`` and ``th >= height`` (snap up, never down).
    """
    tw = _snap_up(ceil(width * scale), _TILE_MULTIPLE)
    th = _snap_up(ceil(height * scale), _TILE_MULTIPLE)
    return tw, th


def apply_hires_upscale_pass(
    wf: dict[str, Any],
    *,
    image_name: str,
    base_width: int,
    base_height: int,
    scale: float,
    prompt: str,
    denoise: float,
    steps: int,
    cfg: float,
    seed: int,
    upscale_model: str | None,
    face_protect: str,
    feather: int,
    face_bbox_threshold: float,
    face_bbox_dilation: int,
    face_crop_factor: float,
    face_drop_size: int,
) -> str:
    """Inject the hi-res upscale/finishing pass (Phase 4).

    Pure graph mutation, no I/O, no ComfyUI client -- mirrors
    apply_skin_refine_pass(). Node ids live in the 500-519 range (see
    module docstring for the full node table and the HI-RES SHIFT /
    COMPOSITE-SOURCE-SCALE / FACE-MASK-SCALE hazards). Reuses the
    template's existing Flux sampling chain (nodes "6"/"8"/"9"/"10"/"13"/
    "17"/"25"/"26"/"30") exactly the way apply_skin_refine_pass() does --
    only node "13"'s ``latent_image``, node "9"'s ``images``, and node
    "30"'s ``width``/``height`` are rewired, plus scalar patches to
    "6"/"17"/"26"/"25".

    ``base_width``/``base_height`` are passed in because this module
    cannot open image files itself -- same I/O responsibility split as the
    STAGED-CANVAS HAZARD (the caller, upscale_from_json.py, reads the
    prior-pass PNG's real pixel dimensions with Pillow and passes them
    here).

    There is no ``None``/no-op branch: this function is only ever called
    by a caller that has already decided to run this pass, so
    ``image_name`` is always required and this always mutates the graph
    (same posture as apply_skin_refine_pass()).

    LoRAs are NOT applied here -- call the existing ``apply_loras()``
    separately.

    Args:
        wf: The workflow graph dict to mutate in place.
        image_name: Already-uploaded server-side filename for the prior
            pass's output PNG. Must be non-empty.
        base_width: The prior pass's output image's real pixel width.
        base_height: The prior pass's output image's real pixel height.
        scale: Multiplier applied to base_width/base_height to compute the
            target size (before the multiple-of-16 snap in
            ``_hires_target()``).
        prompt: Positive prompt text, patched onto node "6"'s ``text``.
        denoise: BasicScheduler denoise strength for this pass, patched
            onto node "17".
        steps: BasicScheduler step count, patched onto node "17".
        cfg: FluxGuidance guidance value, patched onto node "26".
        seed: RandomNoise seed, patched onto node "25".
        upscale_model: Optional ESRGAN-family model filename for
            ImageUpscaleWithModel (nodes 510/511). ``None`` skips the
            model-based upscale entirely and node 501 reads straight from
            node 500 (plain lanczos resize).
        face_protect: ``"composite"`` runs the full face-detect/protect
            chain (nodes 503-509); ``"none"`` skips it entirely and feeds
            node "9" directly from node "8" (see module docstring).
        feather: BASE-image pixels of alpha ramp for the final composite
            mask (node 508) -- scaled to target-resolution pixels
            internally by the mean axis scale factor. Ignored when
            face_protect="none".
        face_bbox_threshold: BboxDetectorSEGS detection-confidence
            threshold for the face bbox. Passed through verbatim (not
            pixel-valued). Ignored when face_protect="none".
        face_bbox_dilation: BASE-image pixels the detected face bbox is
            dilated by -- scaled internally. Ignored when
            face_protect="none".
        face_crop_factor: BboxDetectorSEGS's crop_factor. Passed through
            verbatim (not pixel-valued). Ignored when face_protect="none".
        face_drop_size: BASE-image pixels below which a detection is
            discarded -- scaled internally. Ignored when
            face_protect="none".

    Returns:
        The node id now feeding node "9"'s ``images`` input -- "509" when
        face_protect="composite", "8" when face_protect="none".

    Raises:
        ValueError: If ``image_name`` is empty, if ``face_protect`` is not
            ``"composite"`` or ``"none"``, if ``base_width < 1`` or
            ``base_height < 1``, or if any node id this function needs to
            inject already exists in ``wf`` (via reserve()). All
            precondition checks happen before any mutation.
        KeyError: If template-owned prerequisite nodes "6", "8", "9", "10",
            "13", "17", "25", "26", or "30" are missing from ``wf``.
    """
    if not image_name:
        raise ValueError(
            "apply_hires_upscale_pass() requires a non-empty image_name -- "
            "the caller must upload the prior-pass output first"
        )
    if face_protect not in ("composite", "none"):
        raise ValueError(
            "apply_hires_upscale_pass() face_protect must be 'composite' or "
            f"'none', got {face_protect!r}"
        )
    if base_width < 1 or base_height < 1:
        raise ValueError(
            "apply_hires_upscale_pass() requires base_width >= 1 and "
            f"base_height >= 1, got base_width={base_width}, base_height={base_height}"
        )

    for node_id in ("6", "8", "9", "10", "13", "17", "25", "26", "30"):
        _require_node(wf, node_id)

    tw, th = _hires_target(base_width, base_height, scale)

    # FACE-MASK-SCALE HAZARD: feather/dilation/drop_size arrive as
    # BASE-image pixels and must be scaled by the MEAN of the two axis
    # scale factors before use -- see the module docstring's entry.
    x_scale = tw / base_width
    y_scale = th / base_height
    mean_scale = (x_scale + y_scale) / 2.0

    def _scale_px(value: int) -> int:
        return max(0, round(value * mean_scale))

    scaled_feather = _scale_px(feather)
    scaled_dilation = _scale_px(face_bbox_dilation)
    scaled_drop_size = _scale_px(face_drop_size)

    reserve(wf, "500")
    wf["500"] = {"inputs": {"image": image_name}, "class_type": "LoadImage"}

    upscale_source: list[Any] = ["500", 0]
    if upscale_model is not None:
        reserve(wf, "510")
        wf["510"] = {
            "inputs": {"model_name": upscale_model},
            "class_type": "UpscaleModelLoader",
        }

        reserve(wf, "511")
        wf["511"] = {
            "inputs": {"upscale_model": ["510", 0], "image": ["500", 0]},
            "class_type": "ImageUpscaleWithModel",
        }
        upscale_source = ["511", 0]

    reserve(wf, "501")
    wf["501"] = {
        "inputs": {
            "image": upscale_source,
            "upscale_method": "lanczos",
            "width": tw,
            "height": th,
            "crop": "disabled",
        },
        "class_type": "ImageScale",
    }

    reserve(wf, "502")
    wf["502"] = {
        "inputs": {"pixels": ["501", 0], "vae": ["10", 0]},
        "class_type": "VAEEncode",
    }

    latent_image_ref: list[Any]
    images_ref: list[Any]

    if face_protect == "composite":
        reserve(wf, "503")
        wf["503"] = {
            "inputs": {"model_name": "bbox/face_yolov8m.pt"},
            "class_type": "UltralyticsDetectorProvider",
        }

        reserve(wf, "504")
        wf["504"] = {
            "inputs": {
                "bbox_detector": ["503", 0],
                # COMPOSITE-SOURCE-SCALE HAZARD applies here too (not just
                # 509's source): this must be the UPSCALED image (501), so
                # detected bboxes are in the same pixel space the mask
                # ultimately gets composited against.
                "image": ["501", 0],
                "threshold": face_bbox_threshold,
                "dilation": scaled_dilation,
                "crop_factor": face_crop_factor,
                "drop_size": scaled_drop_size,
                "labels": "all",
            },
            "class_type": "BboxDetectorSEGS",
        }

        reserve(wf, "505")
        wf["505"] = {
            "inputs": {"segs": ["504", 0]},
            "class_type": "SegsToCombinedMask",
        }

        # 506: HARD, INVERTED -- feeds ONLY the noise mask (507). No
        # FeatherMask in this chain, on purpose (HARD-VS-FEATHERED MASK
        # HAZARD, cross-referenced from the 400-419 section).
        reserve(wf, "506")
        wf["506"] = {
            "inputs": {"mask": ["505", 0]},
            "class_type": "InvertMask",
        }

        reserve(wf, "507")
        wf["507"] = {
            "inputs": {"samples": ["502", 0], "mask": ["506", 0]},
            "class_type": "SetLatentNoiseMask",
        }

        # 508: FEATHERED, NOT inverted -- feeds ONLY the final composite
        # mask (509). Fed from 505 directly (not from 506), per the
        # HARD-VS-FEATHERED MASK HAZARD: composite and noise masks must
        # never share a chain.
        reserve(wf, "508")
        wf["508"] = {
            "inputs": {
                "mask": ["505", 0],
                "left": scaled_feather,
                "top": scaled_feather,
                "right": scaled_feather,
                "bottom": scaled_feather,
            },
            "class_type": "FeatherMask",
        }

        reserve(wf, "509")
        wf["509"] = {
            "inputs": {
                "destination": ["8", 0],
                # COMPOSITE-SOURCE-SCALE HAZARD: source must be the
                # UPSCALED image node (501), never the original
                # base-resolution LoadImage (500).
                "source": ["501", 0],
                "x": 0,
                "y": 0,
                "resize_source": False,
                "mask": ["508", 0],
            },
            "class_type": "ImageCompositeMasked",
        }

        latent_image_ref = ["507", 0]
        images_ref = ["509", 0]
    else:
        # face_protect == "none": no bbox/mask chain at all. Node "8" is
        # the template's OWN existing VAEDecode of whatever node "13"
        # samples -- once "13" is repointed to 502 below, "8" already IS
        # the decoded hires-refined output, so this mode needs no new node
        # to feed node "9" (see the module docstring's face_protect="none"
        # paragraph for the full rationale).
        latent_image_ref = ["502", 0]
        images_ref = ["8", 0]

    _patch(wf, "6", "text", prompt)
    _patch(wf, "17", "denoise", denoise)
    _patch(wf, "17", "steps", steps)
    _patch(wf, "26", "guidance", cfg)
    _patch(wf, "25", "noise_seed", seed)
    # HI-RES SHIFT HAZARD fix: patch_scalars() does NOT do this for the
    # main generation path (see module docstring) -- this pass must do it
    # itself.
    _patch(wf, "30", "width", tw)
    _patch(wf, "30", "height", th)
    _patch(wf, "13", "latent_image", latent_image_ref)
    _patch(wf, "9", "images", images_ref)

    return str(images_ref[0])
