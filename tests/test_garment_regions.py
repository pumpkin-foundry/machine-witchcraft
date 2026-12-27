"""Tests for agent/garment_regions.py.

Per docs/superpowers/specs/2026-09-16-clothing-segmentation-regions.md
section 9: the bulk of this suite (section 9.1) is pure geometry, run
against hand-built ``numpy`` arrays -- NO image, NO torch/torchvision/
transformers import, NO model file, microsecond runtime. Section 9.1's
``slow``-marked real-file test is a single guarded exception, skipped
cleanly when the model directory is absent.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from agent.garment_regions import (
    ATR_PROFILE,
    FASHN_PROFILE,
    DegenerateRegionError,
    GarmentAmbiguityError,
    GarmentNotFoundError,
    GarmentParseError,
    ParseResult,
    class_ids_for,
    class_mask,
    derive_full_garment_region,
    derive_lower_garment_region,
    derive_upper_garment_region,
    mask_to_bbox,
)

_NONEXISTENT_PATH = Path("/nonexistent/does-not-exist.png")

# The spec section 4.5 / rollout section 10.1 acceptance target -- the
# real bbox hand-corrected on the seated-leaning reference (spec section 1).
_REFERENCE_IMAGE = Path(
    "/Users/raygoel/machine-witchcraft/output/pose3_test/5cf4c3df-1726-419c-a80f-1c3686fc0fac.png"
)
_KNOWN_GOOD_UPPER_BBOX = (0.17, 0.27, 0.46, 0.26)
_ACCEPTANCE_TOLERANCE = 0.03


def _parse_result(labels: np.ndarray, id2label: dict[int, str]) -> ParseResult:
    return ParseResult(
        labels=labels.astype(np.uint8), id2label=id2label, image_path=_NONEXISTENT_PATH
    )


# --- module import discipline (spec section 9.1 / section 12 item 1) -----


def test_module_imports_without_torch_torchvision_transformers() -> None:
    """agent.garment_regions must be importable, and every layer-2 function
    callable, without torch, torchvision, or transformers ever being bound
    at module scope -- those imports are local to parse_human() (spec
    section 4.1). Asserting all three matters: asserting only `torch`
    would pass trivially on a machine where torchvision is absent anyway,
    which is exactly the machine CI runs on.
    """
    import agent.garment_regions as gr

    assert "torch" not in vars(gr)
    assert "torchvision" not in vars(gr)
    assert "transformers" not in vars(gr)


def test_layer_two_functions_need_only_numpy() -> None:
    mask = np.zeros((10, 10), dtype=bool)
    mask[2:8, 2:8] = True
    ids = class_ids_for({0: "background", 1: "top"}, ["top"])
    assert class_mask(np.array([[0, 1], [1, 0]], dtype=np.uint8), ids).tolist() == [
        [False, True],
        [True, False],
    ]
    bbox = mask_to_bbox(
        mask,
        trim=0.0,
        margin_x=0.0,
        margin_top=0.0,
        margin_bottom=0.0,
        min_coverage=0.0,
        min_extent=0.0,
        kind="upper",
        image_path=_NONEXISTENT_PATH,
    )
    assert bbox == pytest.approx((0.2, 0.2, 0.6, 0.6))


# --- mask_to_bbox() geometry -----------------------------------------------


def test_mask_to_bbox_fully_worked_known_case() -> None:
    """A 100x60 (H x W) array, True at rows 20-49, cols 10-39.

    Hand-computed (see docs/superpowers/specs/2026-09-16-clothing-
    segmentation-regions.md section 4.4):
        col_counts nonzero for cols 10-39 (30 rows each) -> x0_px=10, x1_px=39
        row_counts nonzero for rows 20-49 (30 cols each) -> y0_px=20, y1_px=49
        x0 = 10/60 = 0.16667, x1 = 40/60 = 0.66667  (mask_w = 0.5)
        y0 = 20/100 = 0.2,    y1 = 50/100 = 0.5     (mask_h = 0.3)
        margin_x=0.1  -> x0 -= 0.05 -> 0.11667; x1 += 0.05 -> 0.71667
        margin_top=0.1    -> y0 -= 0.03 -> 0.17
        margin_bottom=0.2 -> y1 += 0.06 -> 0.56
        w = 0.71667 - 0.11667 = 0.6
        h = 0.56 - 0.17 = 0.39
    """
    mask = np.zeros((100, 60), dtype=bool)
    mask[20:50, 10:40] = True

    bbox = mask_to_bbox(
        mask,
        trim=0.0,
        margin_x=0.1,
        margin_top=0.1,
        margin_bottom=0.2,
        min_coverage=0.0,
        min_extent=0.0,
        kind="upper",
        image_path=_NONEXISTENT_PATH,
    )
    assert bbox == pytest.approx((0.11666666666666665, 0.17, 0.6, 0.39))


def test_mask_to_bbox_axis_order_hazard_non_square() -> None:
    """AXIS-ORDER HAZARD pin: a non-square ARRAY with a non-square MASK.

    A 120 (H) x 40 (W) array, mask 10 wide (cols 5-14) x 60 tall
    (rows 30-89). A transposed implementation (swapping H/W or x/y) fails
    this test -- a square array/mask could let a transpose pass silently.

    Hand-computed with zero margin/trim:
        x0 = 5/40 = 0.125, x1 = 15/40 = 0.375  -> w = 0.25
        y0 = 30/120 = 0.25, y1 = 90/120 = 0.75 -> h = 0.5
    """
    mask = np.zeros((120, 40), dtype=bool)
    mask[30:90, 5:15] = True

    bbox = mask_to_bbox(
        mask,
        trim=0.0,
        margin_x=0.0,
        margin_top=0.0,
        margin_bottom=0.0,
        min_coverage=0.0,
        min_extent=0.0,
        kind="upper",
        image_path=_NONEXISTENT_PATH,
    )
    assert bbox == pytest.approx((0.125, 0.25, 0.25, 0.5))


def test_mask_to_bbox_margins_are_scale_invariant() -> None:
    """Margins are fractions of the mask's own extent, not of the canvas.

    A 10x10 canvas with a 6x6 mask and a 100x100 canvas with a 60x60 mask
    (both mask 60% of their own canvas, centered) produce IDENTICAL
    normalized boxes at the same margin -- proving margins scale with the
    mask's own normalized extent, not with a fixed pixel count.
    """
    small_mask = np.zeros((10, 10), dtype=bool)
    small_mask[2:8, 2:8] = True
    large_mask = np.zeros((100, 100), dtype=bool)
    large_mask[20:80, 20:80] = True

    # A local closure, not a **dict unpack, mirroring derive_regions.py's
    # documented mypy-strict workaround: a **dict[str, object] unpack can't
    # be narrowed against mask_to_bbox()'s mixed-type keyword parameters.
    def _bbox(mask: NDArray[np.bool_]) -> tuple[float, float, float, float]:
        return mask_to_bbox(
            mask,
            trim=0.0,
            margin_x=0.1,
            margin_top=0.0,
            margin_bottom=0.0,
            min_coverage=0.0,
            min_extent=0.0,
            kind="upper",
            image_path=_NONEXISTENT_PATH,
        )

    small_bbox = _bbox(small_mask)
    large_bbox = _bbox(large_mask)
    assert small_bbox == pytest.approx(large_bbox)
    assert small_bbox == pytest.approx((0.14, 0.2, 0.72, 0.6))


def test_mask_to_bbox_asymmetric_top_bottom_margins_differ() -> None:
    """margin_top=0.0, margin_bottom=0.5 moves only the bottom edge."""
    mask = np.zeros((10, 10), dtype=bool)
    mask[2:8, 2:8] = True

    bbox = mask_to_bbox(
        mask,
        trim=0.0,
        margin_x=0.0,
        margin_top=0.0,
        margin_bottom=0.5,
        min_coverage=0.0,
        min_extent=0.0,
        kind="upper",
        image_path=_NONEXISTENT_PATH,
    )
    x, y, w, h = bbox
    # y0 unmoved (0.2), y1 grown by 0.5 * mask_h(0.6) = 0.3 -> y1 = 1.0
    assert (x, y) == pytest.approx((0.2, 0.2))
    assert (w, h) == pytest.approx((0.6, 0.8))


def test_mask_to_bbox_percentile_trim_excludes_stray_corner_pixels() -> None:
    """A clean 30x30 block plus 3 stray True pixels at the far corner.

    At trim=0.0 the bbox reaches the corner; at trim=0.005 it does not --
    the only test that proves the trim does anything.
    """
    mask = np.zeros((100, 100), dtype=bool)
    mask[10:40, 10:40] = True
    mask[99, 99] = True
    mask[98, 99] = True
    mask[99, 98] = True

    def _bbox(trim: float) -> tuple[float, float, float, float]:
        return mask_to_bbox(
            mask,
            trim=trim,
            margin_x=0.0,
            margin_top=0.0,
            margin_bottom=0.0,
            min_coverage=0.0,
            min_extent=0.0,
            kind="upper",
            image_path=_NONEXISTENT_PATH,
        )

    untrimmed = _bbox(0.0)
    trimmed = _bbox(0.005)

    assert untrimmed == pytest.approx((0.1, 0.1, 0.9, 0.9))
    assert trimmed == pytest.approx((0.1, 0.1, 0.3, 0.3))


@pytest.mark.parametrize(
    ("rows", "cols", "margin"),
    [
        (slice(0, 5), slice(15, 20), 0.5),
        (slice(15, 20), slice(0, 5), 0.5),
        (slice(0, 20), slice(0, 20), 2.0),
    ],
)
def test_mask_to_bbox_clamping_never_exceeds_unit_canvas(
    rows: slice, cols: slice, margin: float
) -> None:
    """A mask flush against a canvas edge with generous margins never
    produces a box outside [0, 1] -- table-driven over positions/margins.
    """
    mask = np.zeros((20, 20), dtype=bool)
    mask[rows, cols] = True

    x, y, w, h = mask_to_bbox(
        mask,
        trim=0.0,
        margin_x=margin,
        margin_top=margin,
        margin_bottom=margin,
        min_coverage=0.0,
        min_extent=0.0,
        kind="upper",
        image_path=_NONEXISTENT_PATH,
    )
    assert 0.0 <= x
    assert x + w <= 1.0 + 1e-9
    assert 0.0 <= y
    assert y + h <= 1.0 + 1e-9


def test_mask_to_bbox_empty_mask_raises_garment_not_found() -> None:
    mask = np.zeros((10, 10), dtype=bool)
    with pytest.raises(GarmentNotFoundError, match="coverage=0.00000"):
        mask_to_bbox(
            mask,
            trim=0.0,
            margin_x=0.0,
            margin_top=0.0,
            margin_bottom=0.0,
            min_coverage=0.005,
            min_extent=0.0,
            kind="upper",
            image_path=_NONEXISTENT_PATH,
        )


def test_mask_to_bbox_below_min_coverage_raises_garment_not_found() -> None:
    mask = np.zeros((10, 10), dtype=bool)
    mask[0, 0] = True  # coverage = 0.01
    with pytest.raises(GarmentNotFoundError, match="min_coverage"):
        mask_to_bbox(
            mask,
            trim=0.0,
            margin_x=0.0,
            margin_top=0.0,
            margin_bottom=0.0,
            min_coverage=0.5,
            min_extent=0.0,
            kind="upper",
            image_path=_NONEXISTENT_PATH,
        )


def test_mask_to_bbox_post_clamp_sliver_raises_degenerate_region() -> None:
    mask = np.zeros((100, 100), dtype=bool)
    mask[0, 0] = True
    with pytest.raises(DegenerateRegionError, match="min_extent"):
        mask_to_bbox(
            mask,
            trim=0.0,
            margin_x=0.0,
            margin_top=0.0,
            margin_bottom=0.0,
            min_coverage=0.0,
            min_extent=0.5,
            kind="upper",
            image_path=_NONEXISTENT_PATH,
        )


# --- class_ids_for() / class_mask() ----------------------------------------


def test_class_ids_for_round_trips_both_profiles_full_vocabulary() -> None:
    for profile in (FASHN_PROFILE, ATR_PROFILE):
        names = list(profile.id2label.values())
        ids = class_ids_for(profile.id2label, names)
        assert ids == frozenset(profile.id2label.keys())


def test_class_ids_for_unknown_name_lists_vocabulary() -> None:
    with pytest.raises(GarmentParseError, match="not-a-real-class"):
        class_ids_for(FASHN_PROFILE.id2label, ["not-a-real-class"])


def test_label_vocab_hazard_class_7_differs_between_profiles() -> None:
    """The two supported profiles' integer vocabularies are incompatible
    and deceptively similar: 7 is "belt" in FASHN and "Dress" in ATR.
    Anyone who hardcodes a 7 sees this test (spec section 5, LABEL-VOCAB
    HAZARD).
    """
    assert FASHN_PROFILE.id2label[7] == "belt"
    assert ATR_PROFILE.id2label[7] == "Dress"


@pytest.mark.parametrize("profile", [FASHN_PROFILE, ATR_PROFILE])
def test_profile_self_consistency(profile) -> None:  # type: ignore[no-untyped-def]
    for names in (profile.upper, profile.lower, profile.full):
        assert names <= set(profile.id2label.values())
    assert len(profile.revision) == 40
    int(profile.revision, 16)  # raises ValueError if not hex
    assert len(profile.id2label) == 18


# --- layer 3 wrappers -------------------------------------------------------


def _fashn_labels_with_top_and_skirt() -> np.ndarray:
    """A hand-built 20x20 FASHN-vocab label array: top top-half, skirt bottom-half."""
    labels = np.zeros((20, 20), dtype=np.uint8)
    labels[2:8, 2:18] = 3  # "top"
    labels[12:18, 2:18] = 5  # "skirt"
    return labels


def test_derive_upper_garment_region_with_parsed_does_no_io() -> None:
    labels = _fashn_labels_with_top_and_skirt()
    parsed = _parse_result(labels, dict(FASHN_PROFILE.id2label))

    spec = derive_upper_garment_region(
        _NONEXISTENT_PATH,
        "text",
        denoise=0.75,
        parsed=parsed,
        margin_x=0.0,
        margin_top=0.0,
        margin_bottom=0.0,
        min_coverage=0.0,
        min_extent=0.0,
    )
    assert spec.bbox[1] < 0.5  # upper half


def test_derive_upper_and_lower_select_different_class_unions() -> None:
    labels = _fashn_labels_with_top_and_skirt()
    parsed = _parse_result(labels, dict(FASHN_PROFILE.id2label))

    upper = derive_upper_garment_region(
        _NONEXISTENT_PATH,
        "text",
        denoise=0.75,
        parsed=parsed,
        margin_x=0.0,
        margin_top=0.0,
        margin_bottom=0.0,
        min_coverage=0.0,
        min_extent=0.0,
    )
    lower = derive_lower_garment_region(
        _NONEXISTENT_PATH,
        "text",
        denoise=0.75,
        parsed=parsed,
        margin_x=0.0,
        margin_top=0.0,
        margin_bottom=0.0,
        min_coverage=0.0,
        min_extent=0.0,
    )
    assert upper.bbox != lower.bbox


def test_region_kwargs_pass_through_verbatim() -> None:
    labels = _fashn_labels_with_top_and_skirt()
    parsed = _parse_result(labels, dict(FASHN_PROFILE.id2label))

    spec = derive_upper_garment_region(
        _NONEXISTENT_PATH,
        "text",
        denoise=0.75,
        parsed=parsed,
        margin_x=0.0,
        margin_top=0.0,
        margin_bottom=0.0,
        min_coverage=0.0,
        min_extent=0.0,
        feather=32,
        grow_mask_by=12,
        cfg=4.0,
        steps=25,
    )
    assert spec.feather == 32
    assert spec.grow_mask_by == 12
    assert spec.cfg == 4.0
    assert spec.steps == 25


def test_dress_ambiguity_hazard_blocks_upper_but_full_succeeds() -> None:
    """A ParseResult that is 80% dress -> derive_upper_garment_region()
    raises GarmentAmbiguityError naming derive_full_garment_region(),
    while derive_full_garment_region() succeeds on the same input.
    """
    labels = np.zeros((20, 20), dtype=np.uint8)
    labels[0:16, :] = 4  # "dress" -- 80% of the frame
    labels[16:20, :] = 3  # "top" -- 20%, so upper's selected union is 100% present
    parsed = _parse_result(labels, dict(FASHN_PROFILE.id2label))

    with pytest.raises(GarmentAmbiguityError, match="derive_full_garment_region"):
        derive_upper_garment_region(
            _NONEXISTENT_PATH,
            "text",
            denoise=0.75,
            parsed=parsed,
            margin_x=0.0,
            margin_top=0.0,
            margin_bottom=0.0,
            min_coverage=0.0,
            min_extent=0.0,
        )

    full_spec = derive_full_garment_region(
        _NONEXISTENT_PATH,
        "text",
        denoise=0.75,
        parsed=parsed,
        margin_x=0.0,
        margin_top=0.0,
        margin_bottom=0.0,
        min_coverage=0.0,
        min_extent=0.0,
    )
    assert full_spec.bbox is not None


def test_both_profiles_produce_same_bbox_from_equivalent_label_arrays() -> None:
    """Proves the profile abstraction is genuinely a vocabulary swap and
    nothing else: FASHN's "top" (id 3) and ATR's "Upper-clothes" (id 4)
    label the same pixels, and both should derive the same bbox.
    """
    fashn_labels = np.zeros((20, 20), dtype=np.uint8)
    fashn_labels[2:8, 2:18] = 3  # "top"
    fashn_parsed = _parse_result(fashn_labels, dict(FASHN_PROFILE.id2label))

    atr_labels = np.zeros((20, 20), dtype=np.uint8)
    atr_labels[2:8, 2:18] = 4  # "Upper-clothes"
    atr_parsed = _parse_result(atr_labels, dict(ATR_PROFILE.id2label))

    fashn_spec = derive_upper_garment_region(
        _NONEXISTENT_PATH,
        "text",
        denoise=0.75,
        parsed=fashn_parsed,
        profile=FASHN_PROFILE,
        margin_x=0.0,
        margin_top=0.0,
        margin_bottom=0.0,
        min_coverage=0.0,
        min_extent=0.0,
    )
    atr_spec = derive_upper_garment_region(
        _NONEXISTENT_PATH,
        "text",
        denoise=0.75,
        parsed=atr_parsed,
        profile=ATR_PROFILE,
        margin_x=0.0,
        margin_top=0.0,
        margin_bottom=0.0,
        min_coverage=0.0,
        min_extent=0.0,
    )
    assert fashn_spec.bbox == pytest.approx(atr_spec.bbox)


# --- slow: real model inference ---------------------------------------------


@pytest.mark.slow
def test_derive_upper_garment_region_matches_known_good_bbox_on_reference_image() -> None:
    """The falsifiable acceptance check for the whole thesis (spec section
    4.5 / 10.1): on the seated-leaning reference image, the derived upper
    garment bbox must land within +/-0.03 per edge of the hand-corrected
    known-good box (0.17, 0.27, 0.46, 0.26). Skipped cleanly (not error)
    when the reference image or the model asset are absent.
    """
    # The parser needs the local-only torch stack: skip (not fail) in a clean environment.
    for module in ("torch", "torchvision", "transformers"):
        pytest.importorskip(module)
    if not _REFERENCE_IMAGE.exists():
        pytest.skip(f"reference image not present at {_REFERENCE_IMAGE}")

    from agent.garment_regions import GarmentParseError, ParserModelNotFoundError

    try:
        spec = derive_upper_garment_region(
            _REFERENCE_IMAGE,
            "text",
            denoise=0.75,
        )
    except ParserModelNotFoundError as e:
        pytest.skip(f"parser model asset not present: {e}")
    except GarmentParseError as e:
        if isinstance(e.__cause__, ImportError):
            pytest.skip(f"parser dependency missing: {e}")
        raise

    for actual, expected in zip(spec.bbox, _KNOWN_GOOD_UPPER_BBOX, strict=True):
        assert actual == pytest.approx(expected, abs=_ACCEPTANCE_TOLERANCE)
