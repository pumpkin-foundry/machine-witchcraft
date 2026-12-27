"""Clothing-segmentation-derived detail regions.

Per docs/superpowers/specs/2026-09-16-clothing-segmentation-regions.md
(this document is referred to below simply as "the spec"). This module
REPLACES joint-anchored geometry for garment-extent estimation
(``agent/pose_regions.py``'s ``derive_torso_region()``/
``derive_hip_region()``) -- see the spec section 1 for the measured
evidence: the garment silhouette is not a function of the skeleton, and
no amount of joint-offset tuning fixes that.

**This module imports nothing from ``agent.pose_regions`` and
``agent.pose_regions`` imports nothing from this module (spec section
3.1). Two sibling modules, one shared output type (``DetailRegionSpec``),
zero coupling, no cycle possible.** ``agent/pose_regions.py`` is untouched
by this document except for a docstring pointer (spec section 3.3).

THE THREE-LAYER SPLIT (load-bearing, do not collapse -- spec section 4.1),
deliberately the same shape as ``agent/pose_regions.py`` so a reader of
one module can read the other:

    parse_human()          I/O + torch/transformers.  Untestable without
                            the model asset.
           |  ParseResult (numpy uint8 (H, W) label array + id2label dict)
           v
    class_mask()            pure numpy.   Fully unit-testable, hand-authored
    mask_to_bbox()           arrays.      All clamping, trimming, margin,
                                           rejection.
           |  tuple[float, float, float, float]
           v
    derive_*_garment_region()   thin composition.  Returns DetailRegionSpec.

The seam between layer 1 and layer 2 is a plain ``numpy`` array plus a
plain dict. Every geometry rule, every margin default, every clamp, every
degenerate rejection lives in layer 2 and is tested by hand-building an
8x10 ``uint8`` array with a rectangle of class ids in it -- no model
file, no ``torch`` import, no image. ``numpy`` is already a pinned
dependency (``numpy>=2,<3``), so **CI stays green with none of ``torch``,
``torchvision``, or ``transformers`` installed**. This is the
non-negotiable property; ``tests/test_garment_regions.py`` tests it
explicitly.

IMPORT DISCIPLINE: ``torch``, ``torchvision``, and ``transformers`` are
imported LOCALLY, inside ``parse_human()``, never at module scope. This
module -- and its geometry half -- must be fully importable and testable
on a machine with none of them installed. Do not hoist the imports.

**``torchvision`` is a hard runtime requirement, not an optional
accelerator, and it is not a transitive dependency of ``transformers``.**
Under the pinned ``transformers 5.x``, ``SegformerImageProcessor`` is
torchvision-**backed**: ``transformers/models/segformer/
image_processing_segformer.py`` line 25 is a module-scope
``import torchvision.transforms.v2.functional as tvF``, and the class is
built on ``TorchvisionBackend``. Because ``transformers`` resolves its
public names lazily, ``from transformers import SegformerImageProcessor``
**succeeds** without ``torchvision`` present and only fails at
``.from_pretrained()`` **call** time. The consequence: a missing
``torchvision`` surfaces as a confusing ``ImportError`` in the middle of
the first real derivation, not at install time and not at import time.
``parse_human()``'s dependency-check must therefore name **all three**
packages and point at ``requirements-parser.txt`` -- do not let this be
discovered by a failed parse.

HAZARDS (spec section 5, recorded verbatim here, greppable):

``AUTODOWNLOAD HAZARD`` -- ``from_pretrained()`` silently downloads
~256 MB over the network by default. Every load in this module must pass
``local_files_only=True``, and a missing model directory must raise
``ParserModelNotFoundError`` with the fetch command. Do not "helpfully"
add a download fallback.

``LABEL-VOCAB HAZARD`` -- the two supported profiles' integer
vocabularies are incompatible and deceptively similar. ``5`` is
``Skirt``/``skirt`` in both (coincidence); ``7`` is ``Dress`` in ATR and
``belt`` in FASHN. A hardcoded integer is a class-silent bug that
produces a plausible box around the wrong garment. Resolve only by name
through ``ParserProfile``, and assert the loaded ``model.config.id2label``
equals ``profile.id2label`` at load time. Integer literals for classes
appear nowhere but the profile constants.

``LOGIT-UPSAMPLE HAZARD`` -- SegFormer emits logits at 1/4 resolution.
Interpolate the LOGITS bilinearly to the original image size and *then*
``argmax``. Doing it in the other order and resizing the label map either
blocks the boundaries (nearest) or invents class ids that were never
predicted (bilinear over integers).

``PREPROCESS-RESAMPLE HAZARD`` -- ``SegformerImageProcessor``'s default
resize is PIL LANCZOS/BILINEAR, but FASHN is trained with
``cv2.INTER_AREA``. This module resizes to ``profile.input_size`` itself
with ``Image.Resampling.BOX`` (an exact box-average) and passes
``do_resize=False``. Do not "simplify" by letting the processor resize.

``AXIS-ORDER HAZARD`` -- ``ParseResult.labels`` is ``(H, W)``;
``DetailRegionSpec.bbox`` is ``(x, y, w, h)``. ``x`` comes from axis 1,
``y`` from axis 0. A transpose here produces a box that is confidently,
symmetrically wrong and looks like a segmentation failure. Pinned by a
non-square-array test.

``DRESS-AMBIGUITY HAZARD`` -- a one-piece dress is a single class
spanning both halves of the body. ``derive_upper_garment_region()`` on a
dress-wearing subject returns a full-length box; so does
``derive_lower_garment_region()``. Both are plausible-looking and both
are wrong. Guard: if ``dress`` pixels exceed ``_DRESS_DOMINANCE`` (0.5) of
the selected class union, raise ``GarmentAmbiguityError`` naming the
fraction and directing the operator to ``derive_full_garment_region()``.
Do not auto-switch.

``ASPECT-RATIO HAZARD`` -- inherited verbatim from ``agent/pose_regions.py``
and unchanged: this module never sees the render's target
``width``/``height``, so normalized coordinates derived from one aspect
ratio are simply wrong on a canvas ComfyUI center-crops to another. Use
``pose_regions.assert_canvas_matches()`` from the CALLER
(``derive_regions.py``), never from inside this module, which would
violate the zero-coupling rule above.

``SYNTHETIC-INPUT`` note (not a hazard, a property to understand) -- in
the staged two-pass flow, pass 2 parses a rendered, possibly
partially-undressed image. Under ``FASHN_PROFILE`` this is well-defined:
removed garment parses as ``torso``, surviving garment as ``top``, so a
re-derivation after a partial pass produces a smaller mask and converges.
Under ``ATR_PROFILE`` bare midriff has no class and the behavior is
undefined. If re-derivation appears to "lose" the region, check which
profile is active before suspecting anything else.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from agent.models import DetailRegionSpec

logger = logging.getLogger(__name__)

# 0.5% of frame. Below this the parser found essentially nothing and any
# box it produces is noise -- refuse loudly rather than return a
# confidently-wrong sliver (spec section 4.5).
_DEFAULT_MIN_COVERAGE: Final[float] = 0.005

# Copied deliberately from pose_regions._DEFAULT_MIN_EXTENT and for the
# same reason: a 1-pixel sliver is a full extra sampler pass that
# accomplishes nothing and still bills. Two modules, same number, same
# rationale -- this module defines its own constant rather than importing
# pose_regions', per the zero-coupling rule in the module docstring. The
# duplication is intentional.
_DEFAULT_MIN_EXTENT: Final[float] = 0.02

_DEFAULT_TRIM: Final[float] = 0.005

# Fraction of the selected class union's pixels that must be `dress` for
# the DRESS-AMBIGUITY HAZARD guard to fire (spec section 5).
_DRESS_DOMINANCE: Final[float] = 0.5

# repo_id -> the alias tools/fetch_parser_model.sh accepts, for building
# fetch-command hints in error messages. Not exhaustive by design -- a
# custom ParserProfile falls back to printing its own repo_id.
_PROFILE_ALIASES: Final[dict[str, str]] = {
    "fashn-ai/fashn-human-parser": "fashn",
    "mattmdjaga/segformer_b2_clothes": "atr",
}


@dataclass(frozen=True)
class ParserProfile:
    """A swappable human-parsing model + its label vocabulary (spec 4.2).

    Attributes:
        repo_id: HuggingFace repo id, e.g. ``"fashn-ai/fashn-human-parser"``.
        revision: An immutable commit SHA. Never ``"main"`` -- a model repo
            that silently changes weights under a pinned pipeline is the
            same failure class as an unpinned dependency, except it
            produces different numbers instead of an import error.
        input_size: ``(width, height)`` the model was trained at.
        id2label: The FULL expected vocabulary, verbatim from the repo's
            ``config.json``.
        upper: Class names composing the upper-garment mask.
        lower: Class names composing the lower-garment mask.
        full: Class names composing the full-garment (dress) mask.
    """

    repo_id: str
    revision: str
    input_size: tuple[int, int]
    id2label: Mapping[int, str]
    upper: frozenset[str]
    lower: frozenset[str]
    full: frozenset[str]


# Fetched 2026-09-16 from huggingface.co/api/models/fashn-ai/fashn-human-parser
# and the repo's raw config.json (spec section 2.1 / 4.2).
FASHN_PROFILE: Final[ParserProfile] = ParserProfile(
    repo_id="fashn-ai/fashn-human-parser",
    revision="1f80c34dbab321c5730dda5c3fea279fd3e97498",
    input_size=(384, 576),
    id2label={
        0: "background",
        1: "face",
        2: "hair",
        3: "top",
        4: "dress",
        5: "skirt",
        6: "pants",
        7: "belt",
        8: "bag",
        9: "hat",
        10: "scarf",
        11: "glasses",
        12: "arms",
        13: "hands",
        14: "legs",
        15: "feet",
        16: "torso",
        17: "jewelry",
    },
    upper=frozenset({"top", "dress"}),
    lower=frozenset({"skirt", "pants", "dress"}),
    full=frozenset({"top", "dress", "skirt", "pants"}),
)

# Fetched 2026-09-16 from huggingface.co/api/models/mattmdjaga/segformer_b2_clothes
# and the repo's raw config.json (spec section 2.1 / 4.2).
ATR_PROFILE: Final[ParserProfile] = ParserProfile(
    repo_id="mattmdjaga/segformer_b2_clothes",
    revision="584abc1e1d260e23c0fc627c5217a09b2b461046",
    input_size=(512, 512),
    id2label={
        0: "Background",
        1: "Hat",
        2: "Hair",
        3: "Sunglasses",
        4: "Upper-clothes",
        5: "Skirt",
        6: "Pants",
        7: "Dress",
        8: "Belt",
        9: "Left-shoe",
        10: "Right-shoe",
        11: "Face",
        12: "Left-leg",
        13: "Right-leg",
        14: "Left-arm",
        15: "Right-arm",
        16: "Bag",
        17: "Scarf",
    },
    upper=frozenset({"Upper-clothes", "Dress"}),
    lower=frozenset({"Skirt", "Pants", "Dress"}),
    full=frozenset({"Upper-clothes", "Dress", "Skirt", "Pants"}),
)

# The one-identifier swap (spec section 2.3 / 4.2). Flip this to
# ATR_PROFILE and re-fetch (tools/fetch_parser_model.sh atr) if FASHN
# underperforms -- that is the entire migration.
_DEFAULT_PROFILE: Final[ParserProfile] = FASHN_PROFILE


@dataclass(frozen=True)
class ParseResult:
    """The output of one ``parse_human()`` call.

    Attributes:
        labels: ``(H, W)`` ``uint8`` array of per-pixel class ids, at the
            ORIGINAL image resolution (already upsampled from the
            model's 1/4-resolution logits -- see the LOGIT-UPSAMPLE
            HAZARD).
        id2label: The class id -> name vocabulary that produced ``labels``
            (copied from the ``ParserProfile`` used, not read back from
            the model at derivation time).
        image_path: The source image path, for provenance in logs and
            error messages.
    """

    labels: NDArray[np.uint8]
    id2label: dict[int, str]
    image_path: Path


class GarmentParseError(Exception):
    """Base class for every failure raised by this module."""


class ParserModelNotFoundError(GarmentParseError):
    """The parser model asset directory is absent.

    Never auto-downloaded (AUTODOWNLOAD HAZARD) -- the message carries the
    resolved directory and the exact fetch command.
    """


class GarmentNotFoundError(GarmentParseError):
    """The selected class union's coverage is below ``min_coverage``."""


class GarmentAmbiguityError(GarmentParseError):
    """A one-piece dress dominates the selected class union (DRESS-AMBIGUITY HAZARD)."""


class DegenerateRegionError(GarmentParseError):
    """The derived geometry is degenerate after clamping to ``[0, 1]``."""


def _default_model_dir(profile: ParserProfile) -> Path:
    """Resolve the parser model directory per the spec 4.3 resolution order.

    Resolution order: an explicit ``model_dir`` argument (handled by the
    caller, not here), else ``$MW_PARSER_MODEL_DIR``, else
    ``~/.cache/machine-witchcraft/human-parser/<profile.repo_id with "/"
    replaced by "--">``. Exactly the ``_default_model_path()`` resolution
    order ``agent/pose_regions.py`` already uses.

    Returns:
        The resolved model directory (not guaranteed to exist -- callers
        must check and raise ``ParserModelNotFoundError`` themselves).
    """
    import os

    env_dir = os.environ.get("MW_PARSER_MODEL_DIR")
    if env_dir:
        return Path(env_dir)
    return (
        Path.home()
        / ".cache"
        / "machine-witchcraft"
        / "human-parser"
        / profile.repo_id.replace("/", "--")
    )


def _profile_alias(profile: ParserProfile) -> str:
    """Best-effort alias for ``tools/fetch_parser_model.sh``, for error messages."""
    return _PROFILE_ALIASES.get(profile.repo_id, profile.repo_id)


def parse_human(
    image_path: Path,
    *,
    profile: ParserProfile = _DEFAULT_PROFILE,
    model_dir: Path | None = None,
) -> ParseResult:
    """Run the pinned SegFormer human parser on a photographic (or rendered) image.

    Behavioral contract (spec section 4.3), in order: resolve the model
    directory, refuse to auto-download, import the three heavy
    dependencies locally, load the model with ``local_files_only=True``,
    verify the loaded vocabulary matches ``profile.id2label`` exactly,
    resize the image ourselves with ``Image.Resampling.BOX`` (PREPROCESS-
    RESAMPLE HAZARD), run inference, upsample the LOGITS before
    ``argmax`` (LOGIT-UPSAMPLE HAZARD), and log one provenance line.

    Args:
        image_path: Local path to a photographic or rendered image.
        profile: The model + vocabulary to use. Default ``FASHN_PROFILE``.
        model_dir: Explicit override for the model asset directory. Takes
            precedence over ``$MW_PARSER_MODEL_DIR`` and the default cache
            location.

    Returns:
        A ``ParseResult`` with per-pixel class ids at the image's original
        resolution.

    Raises:
        ParserModelNotFoundError: If the resolved model directory does not
            exist (or lacks ``config.json``). The message carries the
            resolved path and the exact fetch command.
        GarmentParseError: On missing torch/torchvision/transformers, a
            vocabulary mismatch between the loaded model and ``profile``,
            or an unreadable/non-image file (wrapped ``from e``, never
            swallowed).
    """
    resolved_model_dir = model_dir if model_dir is not None else _default_model_dir(profile)
    if not resolved_model_dir.exists() or not (resolved_model_dir / "config.json").exists():
        raise ParserModelNotFoundError(
            f"parser model not found at {resolved_model_dir} -- fetch it with: "
            f"bash tools/fetch_parser_model.sh {_profile_alias(profile)}"
        )

    # Local imports only -- see module docstring's IMPORT DISCIPLINE
    # section. This module must remain importable, and its geometry half
    # fully testable, on a machine with none of these installed.
    try:
        import torch

        # Deliberately unused beyond this import statement. transformers'
        # lazy-import machinery lets `from transformers import
        # SegformerImageProcessor` succeed without torchvision present and
        # only raises ImportError at .from_pretrained() CALL time (see the
        # module docstring's IMPORT DISCIPLINE section and spec section
        # 11's torchvision risk entry). This import converts that late,
        # confusing failure into an early, clearly-attributed one. Do NOT
        # remove this as an unused import.
        import torchvision  # noqa: F401
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
    except ImportError as e:
        raise GarmentParseError(
            "torch, torchvision, and transformers are required by parse_human() "
            "(pip install -r requirements-parser.txt); the rest of "
            "agent.garment_regions works without them"
        ) from e

    from PIL import Image as PILImage

    model = SegformerForSemanticSegmentation.from_pretrained(
        str(resolved_model_dir), local_files_only=True
    )
    processor = SegformerImageProcessor.from_pretrained(
        str(resolved_model_dir), local_files_only=True
    )

    config_id2label = model.config.id2label
    if config_id2label is None:
        raise GarmentParseError(
            f"loaded model at {resolved_model_dir} has no id2label in its config -- "
            "cannot verify vocabulary (LABEL-VOCAB HAZARD)"
        )
    loaded_id2label = {int(k): v for k, v in config_id2label.items()}
    expected_id2label = dict(profile.id2label)
    if loaded_id2label != expected_id2label:
        raise GarmentParseError(
            f"loaded model id2label does not match profile {profile.repo_id!r}'s "
            f"expected vocabulary -- loaded={loaded_id2label} "
            f"expected={expected_id2label}"
        )

    try:
        with PILImage.open(image_path) as raw_image:
            rgb_image = raw_image.convert("RGB")
            orig_w, orig_h = rgb_image.size
            # Resize ourselves with BOX (an exact box-average, the same
            # operation cv2.INTER_AREA performs on downscale) and pass
            # do_resize=False below -- PREPROCESS-RESAMPLE HAZARD.
            resized_image = rgb_image.resize(profile.input_size, PILImage.Resampling.BOX)
    except Exception as e:
        raise GarmentParseError(f"could not read image at {image_path}: {e}") from e

    inputs = processor(images=resized_image, return_tensors="pt", do_resize=False)

    with torch.no_grad():
        logits = model(**inputs).logits

    # LOGIT-UPSAMPLE HAZARD: interpolate the LOGITS to the original size,
    # then argmax -- never the other way round.
    upsampled_logits = torch.nn.functional.interpolate(
        logits, size=(orig_h, orig_w), mode="bilinear", align_corners=False
    )
    labels: NDArray[np.uint8] = (
        upsampled_logits.argmax(dim=1)[0].to(torch.uint8).numpy().astype(np.uint8)
    )

    total_pixels = labels.size
    unique_ids, pixel_counts = np.unique(labels, return_counts=True)
    class_fractions = {
        expected_id2label.get(int(class_id), str(int(class_id))): round(
            float(count) / total_pixels, 4
        )
        for class_id, count in zip(unique_ids, pixel_counts, strict=True)
        if float(count) / total_pixels > 0.001
    }
    logger.info(
        "parse_human: source=%s repo_id=%s revision=%s size=%dx%d class_fractions=%s",
        image_path,
        profile.repo_id,
        profile.revision,
        orig_w,
        orig_h,
        class_fractions,
    )

    return ParseResult(labels=labels, id2label=expected_id2label, image_path=image_path)


def class_ids_for(id2label: Mapping[int, str], names: Iterable[str]) -> frozenset[int]:
    """Resolve class names to integer ids, by name only (LABEL-VOCAB HAZARD).

    Args:
        id2label: The vocabulary to resolve against (typically
            ``ParseResult.id2label`` or a ``ParserProfile.id2label``).
        names: Class names to resolve.

    Returns:
        The resolved set of integer class ids.

    Raises:
        GarmentParseError: If any name is not present in ``id2label``. The
            message names the unknown class and lists the available
            vocabulary.
    """
    name_to_id = {name: class_id for class_id, name in id2label.items()}
    ids: set[int] = set()
    for name in names:
        if name not in name_to_id:
            raise GarmentParseError(
                f"unknown class name {name!r} -- not in vocabulary: {sorted(id2label.values())}"
            )
        ids.add(name_to_id[name])
    return frozenset(ids)


def class_mask(labels: NDArray[np.uint8], ids: frozenset[int]) -> NDArray[np.bool_]:
    """Boolean mask of every pixel whose class id is in ``ids``.

    Args:
        labels: ``(H, W)`` per-pixel class ids.
        ids: The class ids to select.

    Returns:
        A ``(H, W)`` boolean array.
    """
    return np.isin(labels, np.array(sorted(ids), dtype=np.int64))


def _trimmed_span(counts: NDArray[np.int64], trim: float) -> tuple[int, int]:
    """Walk the cumulative sum of ``counts`` and return the percentile-trimmed span.

    Returns the first index whose cumulative share exceeds ``trim`` and
    the last index whose remaining share (from the far end) exceeds
    ``trim``. Four lines of numpy, needs no new dependency, and handles
    the scattered-speckle failure mode (many stray true pixels) that
    connected-component labelling would not (spec section 4.4).

    Args:
        counts: 1-D array of per-index pixel counts (a column-sum or
            row-sum of a boolean mask).
        trim: Fraction of the total count to trim from each end,
            ``[0, 1)``.

    Returns:
        ``(lo, hi)`` -- inclusive pixel indices into ``counts``.
    """
    total = float(counts.sum())
    cumulative = np.cumsum(counts)
    lo = int(np.argmax(cumulative > trim * total))
    reverse_cumulative = np.cumsum(counts[::-1])
    hi_from_right = int(np.argmax(reverse_cumulative > trim * total))
    hi = len(counts) - 1 - hi_from_right
    return lo, hi


def mask_to_bbox(
    mask: NDArray[np.bool_],
    *,
    trim: float,
    margin_x: float,
    margin_top: float,
    margin_bottom: float,
    min_coverage: float,
    min_extent: float,
    kind: str,
    image_path: Path,
) -> tuple[float, float, float, float]:
    """Pure geometry: percentile-trim, normalize, margin, clamp, reject.

    This is layer 2 of the spec's three-layer split (spec section 4.1) --
    the single place every clamp and every rejection lives, the analogue
    of ``pose_regions.joints_to_bbox()``. In order (spec section 4.4):

    1. ``coverage = mask.sum() / mask.size``; below ``min_coverage`` raises
       ``GarmentNotFoundError``.
    2. Percentile-trimmed extent per axis, in pixels, via
       ``_trimmed_span()`` on the column sums (x) and row sums (y).
       AXIS-ORDER HAZARD: columns are axis 1 and give x; rows are axis 0
       and give y.
    3. Normalize to ``[0, 1]``-ish fractions of ``W``/``H``.
    4. Margins as fractions of the MASK'S OWN normalized extent
       (scale-invariant -- the same discipline ``torso_h`` gives
       ``pose_regions.py``).
    5. Clamp all four edges to ``[0, 1]``.
    6. Reject a post-clamp sliver (``DegenerateRegionError``).
    7. Return ``(x0, y0, w, h)``.

    Args:
        mask: ``(H, W)`` boolean array, typically from ``class_mask()``.
        trim: Fraction of pixel mass to trim from each end of each axis
            before computing the extent. Handles scattered speckle; does
            NOT handle one large spurious blob (spec section 4.4).
        margin_x: Fraction of the mask's own normalized width to expand
            (or, if negative, contract) both x edges by.
        margin_top: Fraction of the mask's own normalized height to expand
            the top edge upward by.
        margin_bottom: Fraction of the mask's own normalized height to
            expand the bottom edge downward by.
        min_coverage: Minimum ``mask.sum() / mask.size`` required. Below
            this the parser found essentially nothing.
        min_extent: Minimum post-clamp width/height, as a fraction of
            canvas.
        kind: Region kind (e.g. ``"upper"``, ``"lower"``, ``"full"``), for
            error messages.
        image_path: Source image path, for error messages.

    Returns:
        ``(x, y, w, h)`` -- clamped, positive-area, normalized bbox.

    Raises:
        GarmentNotFoundError: If ``coverage < min_coverage``. The message
            carries coverage, the threshold, and the mask pixel count.
        DegenerateRegionError: If the post-clamp box's width or height
            falls below ``min_extent``. The message carries the pre-clamp
            box, the post-clamp box, and coverage.
    """
    coverage = float(mask.sum()) / mask.size
    if coverage < min_coverage:
        raise GarmentNotFoundError(
            f"cannot derive {kind} region from {image_path}: coverage={coverage:.5f} "
            f"< min_coverage={min_coverage:.5f} (mask has {int(mask.sum())} true pixels "
            f"of {mask.size})"
        )

    height, width = mask.shape
    col_counts = mask.sum(axis=0)
    row_counts = mask.sum(axis=1)

    x0_px, x1_px = _trimmed_span(col_counts, trim)
    y0_px, y1_px = _trimmed_span(row_counts, trim)

    x0 = x0_px / width
    x1 = (x1_px + 1) / width
    y0 = y0_px / height
    y1 = (y1_px + 1) / height

    pre_margin_box = (x0, y0, x1 - x0, y1 - y0)

    mask_w = x1 - x0
    mask_h = y1 - y0
    x0 -= margin_x * mask_w
    x1 += margin_x * mask_w
    y0 -= margin_top * mask_h
    y1 += margin_bottom * mask_h

    pre_clamp_box = (x0, y0, x1 - x0, y1 - y0)

    clamped_x0 = max(0.0, min(x0, 1.0))
    clamped_x1 = max(0.0, min(x1, 1.0))
    clamped_y0 = max(0.0, min(y0, 1.0))
    clamped_y1 = max(0.0, min(y1, 1.0))

    w = clamped_x1 - clamped_x0
    h = clamped_y1 - clamped_y0

    if w < min_extent or h < min_extent:
        raise DegenerateRegionError(
            f"cannot derive {kind} region from {image_path}: clamped box w={w:.4f} "
            f"h={h:.4f} falls below min_extent={min_extent}. "
            f"pre-margin box={tuple(round(v, 4) for v in pre_margin_box)}, "
            f"pre-clamp box={tuple(round(v, 4) for v in pre_clamp_box)}, "
            f"post-clamp box=({clamped_x0:.4f}, {clamped_y0:.4f}, {w:.4f}, {h:.4f}), "
            f"coverage={coverage:.5f}"
        )

    logger.info(
        "mask_to_bbox: kind=%s coverage=%.5f pre_margin_box=%s post_margin_box=%s",
        kind,
        coverage,
        tuple(round(v, 4) for v in pre_margin_box),
        (round(clamped_x0, 4), round(clamped_y0, 4), round(w, 4), round(h, 4)),
    )

    return clamped_x0, clamped_y0, w, h


def _derive_garment_region(
    image_path: Path,
    text: str,
    *,
    denoise: float,
    class_names: frozenset[str],
    kind: str,
    check_dress_ambiguity: bool,
    parsed: ParseResult | None,
    profile: ParserProfile,
    margin_x: float,
    margin_top: float,
    margin_bottom: float,
    trim: float,
    min_coverage: float,
    min_extent: float,
    model_dir: Path | None,
    region_kwargs: dict[str, Any],
) -> DetailRegionSpec:
    """Shared composition core for the three ``derive_*_garment_region()`` wrappers.

    Upper and lower garment derivation use identical percentile/margin/
    clamp arithmetic (spec section 3.2) -- they differ only in which
    class-name set forms the mask and in the per-region margin defaults
    the wrappers pin. Duplicating that arithmetic across two functions
    would create two places for the same bug, so it lives here once.

    Args:
        image_path: Local path to an image. Still required even when
            ``parsed=`` is given, for provenance in logs and error
            messages.
        text: Region-local positive prompt, forwarded verbatim.
        denoise: Forwarded verbatim to ``DetailRegionSpec.denoise``.
        class_names: The class-name set defining the garment mask
            (typically ``profile.upper``/``profile.lower``/``profile.full``).
        kind: ``"upper"``, ``"lower"``, or ``"full"``, for logs and errors.
        check_dress_ambiguity: Whether to run the DRESS-AMBIGUITY HAZARD
            guard. ``derive_full_garment_region()`` does not.
        parsed: If given, ``parse_human()`` is NOT called and the image is
            never opened -- lets one parse serve all three wrappers.
        profile: The profile used to resolve class names, both for the
            garment mask and (if ``check_dress_ambiguity``) the dress
            class.
        margin_x, margin_top, margin_bottom: Forwarded to ``mask_to_bbox()``.
        trim, min_coverage, min_extent: Forwarded to ``mask_to_bbox()``.
        model_dir: Forwarded to ``parse_human()`` when ``parsed`` is not
            given. Ignored when ``parsed`` is given.
        region_kwargs: Forwarded verbatim to ``DetailRegionSpec``.

    Returns:
        A ``DetailRegionSpec`` for the requested garment region.

    Raises:
        ParserModelNotFoundError, GarmentParseError: Via ``parse_human()``
            when ``parsed`` is not given.
        GarmentAmbiguityError: If ``check_dress_ambiguity`` and dress
            pixels exceed ``_DRESS_DOMINANCE`` of the selected class union.
        GarmentNotFoundError: If coverage is below ``min_coverage``.
        DegenerateRegionError: If the clamped box is a sliver.
    """
    resolved_parsed = (
        parsed
        if parsed is not None
        else parse_human(image_path, profile=profile, model_dir=model_dir)
    )

    ids = class_ids_for(resolved_parsed.id2label, class_names)
    mask = class_mask(resolved_parsed.labels, ids)

    if check_dress_ambiguity:
        # The dress class name is whatever name appears in BOTH profile.upper
        # and profile.lower -- true for FASHN ("dress") and ATR ("Dress"),
        # and avoids hardcoding either vocabulary's literal string here
        # (LABEL-VOCAB HAZARD).
        dress_names = profile.upper & profile.lower
        if dress_names:
            dress_ids = class_ids_for(resolved_parsed.id2label, dress_names)
            dress_mask = class_mask(resolved_parsed.labels, dress_ids)
            selected_count = int(mask.sum())
            if selected_count > 0:
                dress_fraction = float(dress_mask.sum()) / selected_count
                if dress_fraction > _DRESS_DOMINANCE:
                    raise GarmentAmbiguityError(
                        f"cannot derive {kind} garment region from {image_path}: "
                        f"dress pixels are {dress_fraction:.2%} of the selected class "
                        f"union (threshold {_DRESS_DOMINANCE:.0%}) -- this looks like a "
                        "one-piece dress, which spans both halves of the body. Use "
                        "derive_full_garment_region() instead."
                    )

    bbox = mask_to_bbox(
        mask,
        trim=trim,
        margin_x=margin_x,
        margin_top=margin_top,
        margin_bottom=margin_bottom,
        min_coverage=min_coverage,
        min_extent=min_extent,
        kind=kind,
        image_path=image_path,
    )

    logger.info(
        "_derive_garment_region: source=%s kind=%s profile=%s revision=%s "
        "classes=%s ids=%s bbox=%s",
        image_path,
        kind,
        profile.repo_id,
        profile.revision,
        sorted(class_names),
        sorted(ids),
        tuple(round(v, 4) for v in bbox),
    )

    return DetailRegionSpec(text=text, bbox=bbox, denoise=denoise, **region_kwargs)


def derive_upper_garment_region(
    image_path: Path,
    text: str,
    *,
    denoise: float,
    parsed: ParseResult | None = None,
    profile: ParserProfile = _DEFAULT_PROFILE,
    margin_x: float = 0.08,
    margin_top: float = 0.10,
    margin_bottom: float = 0.15,
    trim: float = _DEFAULT_TRIM,
    min_coverage: float = _DEFAULT_MIN_COVERAGE,
    min_extent: float = _DEFAULT_MIN_EXTENT,
    model_dir: Path | None = None,
    **region_kwargs: Any,
) -> DetailRegionSpec:
    """Derive an upper-garment (bra/top/dress-top) DetailRegionSpec.

    Selects ``profile.upper`` (``{top, dress}`` under FASHN,
    ``{Upper-clothes, Dress}`` under ATR). Runs the DRESS-AMBIGUITY HAZARD
    guard first: on a dress-wearing subject this would otherwise return a
    full-length box.

    Margin defaults (spec section 4.5): top is larger than x because
    straps are the thinnest structure in the mask and thin structures are
    where segmentation IoU is worst; bottom is largest because a hem sits
    against bare skin with low contrast, and because the bottom edge is
    where the spec section 1 bug's second-largest error was. These are
    argued starting points, not measured findings -- the acceptance
    target in the spec's rollout section is what validates them.

    Args:
        image_path: Local path to an image. Required even when ``parsed=``
            is given, for provenance.
        text: Region-local positive prompt, forwarded verbatim.
        denoise: Forwarded verbatim to ``DetailRegionSpec.denoise``.
        parsed: If given, ``parse_human()`` is NOT called and the image is
            never opened -- lets one parse serve all three wrappers.
        profile: The parser profile. Default ``FASHN_PROFILE``.
        margin_x, margin_top, margin_bottom: Fractions of the mask's own
            normalized extent to expand each edge by.
        trim: Percentile trim fraction. Default 0.005.
        min_coverage: Minimum coverage fraction. Default 0.005.
        min_extent: Minimum post-clamp width/height. Default 0.02.
        model_dir: Forwarded to ``parse_human()`` when ``parsed`` is not
            given.
        **region_kwargs: Forwarded verbatim to ``DetailRegionSpec`` --
            ``feather``, ``grow_mask_by``, ``cfg``, ``steps``,
            ``crop_padding``, ``target_size``. This module has no opinion
            on them, with one exception that INVERTS
            ``agent/pose_regions.py``'s caveat: a joint-derived box was
            carefully inset and ``grow_mask_by`` partly undid it (hence
            that module's ``<= 4`` advice); a garment-derived box is
            deliberately outset, and ``grow_mask_by`` is aligned with its
            intent, so the usual ``8-16`` is fine here.

    Returns:
        A ``DetailRegionSpec`` for the upper-garment region.

    Raises:
        ParserModelNotFoundError, GarmentParseError: Via ``parse_human()``
            when ``parsed`` is not given.
        GarmentAmbiguityError: If dress pixels dominate the selected mask.
        GarmentNotFoundError: If coverage is below ``min_coverage``.
        DegenerateRegionError: If the clamped box is a sliver.
    """
    return _derive_garment_region(
        image_path,
        text,
        denoise=denoise,
        class_names=profile.upper,
        kind="upper",
        check_dress_ambiguity=True,
        parsed=parsed,
        profile=profile,
        margin_x=margin_x,
        margin_top=margin_top,
        margin_bottom=margin_bottom,
        trim=trim,
        min_coverage=min_coverage,
        min_extent=min_extent,
        model_dir=model_dir,
        region_kwargs=region_kwargs,
    )


def derive_lower_garment_region(
    image_path: Path,
    text: str,
    *,
    denoise: float,
    parsed: ParseResult | None = None,
    profile: ParserProfile = _DEFAULT_PROFILE,
    margin_x: float = 0.10,
    margin_top: float = 0.08,
    margin_bottom: float = 0.20,
    trim: float = _DEFAULT_TRIM,
    min_coverage: float = _DEFAULT_MIN_COVERAGE,
    min_extent: float = _DEFAULT_MIN_EXTENT,
    model_dir: Path | None = None,
    **region_kwargs: Any,
) -> DetailRegionSpec:
    """Derive a lower-garment (skirt/pants/dress-bottom) DetailRegionSpec.

    Selects ``profile.lower`` (``{skirt, pants, dress}`` under FASHN,
    ``{Skirt, Pants, Dress}`` under ATR). Runs the DRESS-AMBIGUITY HAZARD
    guard first.

    Margin defaults (spec section 4.5): bottom is the largest number in
    the module and the one most in need of tuning -- a draping skirt's
    lower hem is the softest boundary the parser sees; under-covering it
    is the crop-and-stitch spec's still-open failure this document closes.
    Reduce it first if thigh smearing appears. Top is smallest: a
    waistband against a ``belt``/``torso`` boundary is the crispest edge
    here.

    Args:
        image_path: Local path to an image. Required even when ``parsed=``
            is given, for provenance.
        text: Region-local positive prompt, forwarded verbatim.
        denoise: Forwarded verbatim to ``DetailRegionSpec.denoise``.
        parsed: If given, ``parse_human()`` is NOT called and the image is
            never opened.
        profile: The parser profile. Default ``FASHN_PROFILE``.
        margin_x, margin_top, margin_bottom: Fractions of the mask's own
            normalized extent to expand each edge by.
        trim: Percentile trim fraction. Default 0.005.
        min_coverage: Minimum coverage fraction. Default 0.005.
        min_extent: Minimum post-clamp width/height. Default 0.02.
        model_dir: Forwarded to ``parse_human()`` when ``parsed`` is not
            given.
        **region_kwargs: Forwarded verbatim to ``DetailRegionSpec`` -- see
            ``derive_upper_garment_region()``'s docstring for the
            ``grow_mask_by`` note, which applies identically here.

    Returns:
        A ``DetailRegionSpec`` for the lower-garment region.

    Raises:
        ParserModelNotFoundError, GarmentParseError: Via ``parse_human()``
            when ``parsed`` is not given.
        GarmentAmbiguityError: If dress pixels dominate the selected mask.
        GarmentNotFoundError: If coverage is below ``min_coverage``.
        DegenerateRegionError: If the clamped box is a sliver.
    """
    return _derive_garment_region(
        image_path,
        text,
        denoise=denoise,
        class_names=profile.lower,
        kind="lower",
        check_dress_ambiguity=True,
        parsed=parsed,
        profile=profile,
        margin_x=margin_x,
        margin_top=margin_top,
        margin_bottom=margin_bottom,
        trim=trim,
        min_coverage=min_coverage,
        min_extent=min_extent,
        model_dir=model_dir,
        region_kwargs=region_kwargs,
    )


def derive_full_garment_region(
    image_path: Path,
    text: str,
    *,
    denoise: float,
    parsed: ParseResult | None = None,
    profile: ParserProfile = _DEFAULT_PROFILE,
    margin_x: float = 0.08,
    margin_top: float = 0.10,
    margin_bottom: float = 0.15,
    trim: float = _DEFAULT_TRIM,
    min_coverage: float = _DEFAULT_MIN_COVERAGE,
    min_extent: float = _DEFAULT_MIN_EXTENT,
    model_dir: Path | None = None,
    **region_kwargs: Any,
) -> DetailRegionSpec:
    """Derive a full-garment (one-piece dress) DetailRegionSpec.

    Selects ``profile.full`` (``{top, dress, skirt, pants}`` under FASHN,
    ``{Upper-clothes, Dress, Skirt, Pants}`` under ATR). Does NOT run the
    DRESS-AMBIGUITY HAZARD guard -- a full-length box is exactly what this
    wrapper is for.

    Margin defaults (spec section 4.5): same as
    ``derive_upper_garment_region()`` -- a full-length dress's hem sits
    against legs or background, both higher-contrast than skin-on-skin.

    Args:
        image_path: Local path to an image. Required even when ``parsed=``
            is given, for provenance.
        text: Region-local positive prompt, forwarded verbatim.
        denoise: Forwarded verbatim to ``DetailRegionSpec.denoise``.
        parsed: If given, ``parse_human()`` is NOT called and the image is
            never opened.
        profile: The parser profile. Default ``FASHN_PROFILE``.
        margin_x, margin_top, margin_bottom: Fractions of the mask's own
            normalized extent to expand each edge by.
        trim: Percentile trim fraction. Default 0.005.
        min_coverage: Minimum coverage fraction. Default 0.005.
        min_extent: Minimum post-clamp width/height. Default 0.02.
        model_dir: Forwarded to ``parse_human()`` when ``parsed`` is not
            given.
        **region_kwargs: Forwarded verbatim to ``DetailRegionSpec`` -- see
            ``derive_upper_garment_region()``'s docstring for the
            ``grow_mask_by`` note, which applies identically here.

    Returns:
        A ``DetailRegionSpec`` for the full-garment region.

    Raises:
        ParserModelNotFoundError, GarmentParseError: Via ``parse_human()``
            when ``parsed`` is not given.
        GarmentNotFoundError: If coverage is below ``min_coverage``.
        DegenerateRegionError: If the clamped box is a sliver.
    """
    return _derive_garment_region(
        image_path,
        text,
        denoise=denoise,
        class_names=profile.full,
        kind="full",
        check_dress_ambiguity=False,
        parsed=parsed,
        profile=profile,
        margin_x=margin_x,
        margin_top=margin_top,
        margin_bottom=margin_bottom,
        trim=trim,
        min_coverage=min_coverage,
        min_extent=min_extent,
        model_dir=model_dir,
        region_kwargs=region_kwargs,
    )
