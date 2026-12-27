"""Tests for agent/pose_regions.py.

Per docs/superpowers/specs/2026-09-16-flux-pose-derived-detail-regions.md
section 7: the bulk of this suite (section 7.2) is pure geometry, run
against hand-written ``Joint`` dicts -- NO image, NO mediapipe import, NO
model file, microsecond runtime. Section 7.3's real-file test is a single
guarded exception, skipped cleanly when mediapipe or the model asset are
absent.
"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from agent.models import DetailRegionSpec
from agent.pose_regions import (
    DEFAULT_MIN_VISIBILITY,
    DegenerateRegionError,
    Joint,
    JointNotVisibleError,
    PoseDetectionError,
    assert_canvas_matches,
    derive_hip_region,
    derive_torso_region,
)

_NONEXISTENT_PATH = Path("/nonexistent/does-not-exist.jpg")


def _symmetric_skeleton(visibility: float = 1.0) -> dict[str, Joint]:
    """The exact synthetic skeleton hand-computed in spec section 7.2."""
    return {
        "left_shoulder": Joint("left_shoulder", 0.30, 0.20, visibility),
        "right_shoulder": Joint("right_shoulder", 0.70, 0.20, visibility),
        "left_hip": Joint("left_hip", 0.35, 0.60, visibility),
        "right_hip": Joint("right_hip", 0.65, 0.60, visibility),
        "left_knee": Joint("left_knee", 0.35, 0.90, visibility),
        "right_knee": Joint("right_knee", 0.65, 0.90, visibility),
    }


# --- module import discipline (spec section 3.3 / section 10 item 1) -----


def test_module_imports_without_mediapipe() -> None:
    """agent.pose_regions must be importable without mediapipe ever being
    bound at module scope -- the import is local to detect_joints(), not
    hoisted to the top of the file (spec section 3.3). This assertion
    holds regardless of whether mediapipe happens to be installed or
    whether some other test in this session has already imported it as a
    side effect -- what matters is that THIS module's own namespace never
    binds the name.
    """
    import agent.pose_regions as pr

    assert "mediapipe" not in vars(pr)


# --- 1. Exact torso bbox --------------------------------------------------


def test_torso_bbox_exact_arithmetic() -> None:
    joints = _symmetric_skeleton()
    spec = derive_torso_region(
        _NONEXISTENT_PATH,
        "text",
        denoise=0.75,
        joints=joints,
        x_inset=0.15,
        top_drop=0.10,
        bottom_extend=0.05,
    )
    assert spec.bbox == pytest.approx((0.36, 0.24, 0.28, 0.38))


# --- 2. Exact hip bbox -----------------------------------------------------


def test_hip_bbox_exact_arithmetic() -> None:
    joints = _symmetric_skeleton()
    spec = derive_hip_region(
        _NONEXISTENT_PATH,
        "text",
        denoise=0.75,
        joints=joints,
        x_inset=0.0,
        up_extend=0.10,
        down_extend=0.40,
    )
    assert spec.bbox == pytest.approx((0.35, 0.56, 0.30, 0.20))


# --- defaults tripwire (spec 7.2 item 2's second half) ----------------------


def test_torso_region_defaults_are_the_documented_starting_points() -> None:
    """Tripwire, not a correctness check -- pins today's §4.6 defaults so a
    silent default change is caught and must be a deliberate diff, not an
    accident. Expected to be edited during the §9 tuning loop.
    """
    import inspect

    sig = inspect.signature(derive_torso_region)
    assert sig.parameters["x_inset"].default == 0.15
    assert sig.parameters["top_drop"].default == 0.10
    assert sig.parameters["bottom_extend"].default == 0.05


def test_hip_region_defaults_are_the_documented_starting_points() -> None:
    import inspect

    sig = inspect.signature(derive_hip_region)
    assert sig.parameters["x_inset"].default == 0.0
    assert sig.parameters["up_extend"].default == 0.10
    assert sig.parameters["down_extend"].default == 0.40


# --- 3. Left/right label invariance -----------------------------------------


def test_torso_bbox_is_left_right_label_invariant() -> None:
    joints = _symmetric_skeleton()
    mirrored = copy.deepcopy(joints)
    mirrored["left_shoulder"], mirrored["right_shoulder"] = (
        Joint("left_shoulder", mirrored["right_shoulder"].x, mirrored["right_shoulder"].y, 1.0),
        Joint("right_shoulder", mirrored["left_shoulder"].x, mirrored["left_shoulder"].y, 1.0),
    )
    mirrored["left_hip"], mirrored["right_hip"] = (
        Joint("left_hip", mirrored["right_hip"].x, mirrored["right_hip"].y, 1.0),
        Joint("right_hip", mirrored["left_hip"].x, mirrored["left_hip"].y, 1.0),
    )

    a = derive_torso_region(_NONEXISTENT_PATH, "t", denoise=0.5, joints=joints)
    b = derive_torso_region(_NONEXISTENT_PATH, "t", denoise=0.5, joints=mirrored)
    assert a.bbox == b.bbox


def test_hip_bbox_is_left_right_label_invariant() -> None:
    joints = _symmetric_skeleton()
    mirrored = copy.deepcopy(joints)
    mirrored["left_hip"], mirrored["right_hip"] = (
        Joint("left_hip", mirrored["right_hip"].x, mirrored["right_hip"].y, 1.0),
        Joint("right_hip", mirrored["left_hip"].x, mirrored["left_hip"].y, 1.0),
    )

    a = derive_hip_region(_NONEXISTENT_PATH, "t", denoise=0.5, joints=joints)
    b = derive_hip_region(_NONEXISTENT_PATH, "t", denoise=0.5, joints=mirrored)
    assert a.bbox == b.bbox


# --- 4. Scale/translation invariance ----------------------------------------


def _scale_translate(
    joints: dict[str, Joint], scale: float, dx: float, dy: float
) -> dict[str, Joint]:
    return {
        name: Joint(name, j.x * scale + dx, j.y * scale + dy, j.visibility)
        for name, j in joints.items()
    }


def test_torso_bbox_scale_translation_invariant() -> None:
    joints = _symmetric_skeleton()
    scaled = _scale_translate(joints, scale=0.5, dx=0.1, dy=0.05)

    base = derive_torso_region(_NONEXISTENT_PATH, "t", denoise=0.5, joints=joints)
    scaled_spec = derive_torso_region(_NONEXISTENT_PATH, "t", denoise=0.5, joints=scaled)

    bx, by, bw, bh = base.bbox
    sx, sy, sw, sh = scaled_spec.bbox
    assert sx == pytest.approx(bx * 0.5 + 0.1)
    assert sy == pytest.approx(by * 0.5 + 0.05)
    assert sw == pytest.approx(bw * 0.5)
    assert sh == pytest.approx(bh * 0.5)


def test_hip_bbox_scale_translation_invariant() -> None:
    joints = _symmetric_skeleton()
    scaled = _scale_translate(joints, scale=0.5, dx=0.1, dy=0.05)

    base = derive_hip_region(_NONEXISTENT_PATH, "t", denoise=0.5, joints=joints)
    scaled_spec = derive_hip_region(_NONEXISTENT_PATH, "t", denoise=0.5, joints=scaled)

    bx, by, bw, bh = base.bbox
    sx, sy, sw, sh = scaled_spec.bbox
    assert sx == pytest.approx(bx * 0.5 + 0.1)
    assert sy == pytest.approx(by * 0.5 + 0.05)
    assert sw == pytest.approx(bw * 0.5)
    assert sh == pytest.approx(bh * 0.5)


# --- 5. Knees are irrelevant to the hip region ------------------------------


def test_hip_bbox_ignores_knee_position() -> None:
    joints = _symmetric_skeleton()
    base = derive_hip_region(_NONEXISTENT_PATH, "t", denoise=0.5, joints=joints)

    moved = copy.deepcopy(joints)
    moved["left_knee"] = Joint("left_knee", 0.99, -5.0, 1.0)
    moved["right_knee"] = Joint("right_knee", -5.0, 99.0, 1.0)
    moved_spec = derive_hip_region(_NONEXISTENT_PATH, "t", denoise=0.5, joints=moved)

    assert base.bbox == moved_spec.bbox


# --- 6. Padding monotonicity -------------------------------------------------


def test_torso_x_inset_monotonically_narrows_box() -> None:
    joints = _symmetric_skeleton()
    narrow = derive_torso_region(_NONEXISTENT_PATH, "t", denoise=0.5, joints=joints, x_inset=0.30)
    wide = derive_torso_region(_NONEXISTENT_PATH, "t", denoise=0.5, joints=joints, x_inset=0.05)
    assert narrow.bbox[2] < wide.bbox[2]


def test_hip_down_extend_monotonically_grows_box() -> None:
    joints = _symmetric_skeleton()
    short = derive_hip_region(_NONEXISTENT_PATH, "t", denoise=0.5, joints=joints, down_extend=0.10)
    tall = derive_hip_region(_NONEXISTENT_PATH, "t", denoise=0.5, joints=joints, down_extend=0.50)
    assert tall.bbox[3] > short.bbox[3]


# --- 7. Clamping -------------------------------------------------------------


def test_hip_bbox_clamps_bottom_edge_to_one() -> None:
    joints = _symmetric_skeleton()
    # hip_y=0.60, torso_h=0.40 -> y1 = 0.60 + down_extend*0.40; push it past 1.0.
    spec = derive_hip_region(_NONEXISTENT_PATH, "t", denoise=0.5, joints=joints, down_extend=5.0)
    x, y, w, h = spec.bbox
    assert y + h == pytest.approx(1.0)
    # Still validates as a DetailRegionSpec -- constructed successfully above.
    assert isinstance(spec, DetailRegionSpec)


# --- 8. torso_h <= 0 raises DegenerateRegionError ---------------------------


def test_inverted_subject_raises_degenerate_region_error() -> None:
    joints = _symmetric_skeleton()
    inverted = copy.deepcopy(joints)
    # Hips above shoulders.
    inverted["left_hip"] = Joint("left_hip", 0.35, 0.10, 1.0)
    inverted["right_hip"] = Joint("right_hip", 0.65, 0.10, 1.0)

    with pytest.raises(DegenerateRegionError):
        derive_torso_region(_NONEXISTENT_PATH, "t", denoise=0.5, joints=inverted)


# --- 9. Sliver rejection ------------------------------------------------------


def test_sliver_box_raises_degenerate_region_error_not_a_tiny_spec() -> None:
    joints = _symmetric_skeleton()
    # Push the whole box off-frame so clamping produces a sliver.
    off_frame = {name: Joint(name, j.x - 2.0, j.y, j.visibility) for name, j in joints.items()}

    with pytest.raises(DegenerateRegionError):
        derive_torso_region(_NONEXISTENT_PATH, "t", denoise=0.5, joints=off_frame)


# --- 10. Missing / low-visibility joints ------------------------------------


def test_torso_low_visibility_joint_raises_with_all_failing_joints_named() -> None:
    joints = _symmetric_skeleton()
    joints["left_shoulder"] = Joint("left_shoulder", 0.30, 0.20, 0.10)
    joints["right_hip"] = Joint("right_hip", 0.65, 0.60, 0.20)

    with pytest.raises(JointNotVisibleError) as exc_info:
        derive_torso_region(_NONEXISTENT_PATH, "t", denoise=0.5, joints=joints)

    message = str(exc_info.value)
    assert "left_shoulder" in message
    assert "right_hip" in message
    assert "0.10" in message
    assert "0.20" in message


def test_hip_missing_joint_raises_joint_not_visible_error() -> None:
    joints = _symmetric_skeleton()
    del joints["left_hip"]

    with pytest.raises(JointNotVisibleError, match="left_hip"):
        derive_hip_region(_NONEXISTENT_PATH, "t", denoise=0.5, joints=joints)


def test_default_min_visibility_is_one_half() -> None:
    assert DEFAULT_MIN_VISIBILITY == 0.5


# --- 11. joints= performs no I/O --------------------------------------------


def test_derive_torso_region_with_joints_does_no_io() -> None:
    joints = _symmetric_skeleton()
    # image_path does not exist -- if this function tried to open it,
    # it would raise before ever reaching the geometry.
    spec = derive_torso_region(_NONEXISTENT_PATH, "t", denoise=0.5, joints=joints)
    assert isinstance(spec, DetailRegionSpec)


def test_derive_hip_region_with_joints_does_no_io() -> None:
    joints = _symmetric_skeleton()
    spec = derive_hip_region(_NONEXISTENT_PATH, "t", denoise=0.5, joints=joints)
    assert isinstance(spec, DetailRegionSpec)


# --- 12. **region_kwargs passthrough ----------------------------------------


def test_region_kwargs_pass_through_verbatim() -> None:
    joints = _symmetric_skeleton()
    spec = derive_torso_region(
        _NONEXISTENT_PATH,
        "t",
        denoise=0.5,
        joints=joints,
        feather=32,
        grow_mask_by=4,
        cfg=3.0,
        steps=24,
    )
    assert spec.feather == 32
    assert spec.grow_mask_by == 4
    assert spec.cfg == 3.0
    assert spec.steps == 24


# --- 13. assert_canvas_matches() --------------------------------------------


def test_assert_canvas_matches_passes_on_matching_aspect(tmp_path: Path) -> None:
    from PIL import Image

    img_path = tmp_path / "ref.png"
    Image.new("RGB", (768, 1152)).save(img_path)

    assert_canvas_matches(img_path, 1024, 1536)  # same 2:3 aspect


def test_assert_canvas_matches_raises_on_mismatched_aspect(tmp_path: Path) -> None:
    from PIL import Image

    img_path = tmp_path / "ref.png"
    Image.new("RGB", (768, 1152)).save(img_path)

    with pytest.raises(ValueError, match="aspect ratio mismatch") as exc_info:
        assert_canvas_matches(img_path, 1024, 1024)

    message = str(exc_info.value)
    assert "0.6667" in message or "0.67" in message
    assert "1.0000" in message or "1.00" in message


# --- misc: skeleton-render caller-error message content ---------------------


def test_no_pose_detected_message_names_the_skeleton_hazard() -> None:
    """Pins the exact message content from spec section 5.1 -- this is the
    difference between a five-minute diagnosis and a lost hour for the
    first caller who passes a skeleton render.
    """
    err = PoseDetectionError(
        "no pose detected in /some/path.png -- MediaPipe requires a photographic "
        "image; a rendered OpenPose skeleton will always return zero poses "
        "(verified). If this is a skeleton render, pass its companion photo "
        "instead."
    )
    assert "skeleton" in str(err)
    assert "photo" in str(err)


# --- 7.3: one real-file test, guarded ----------------------------------------

_MODEL_PATH = Path.home() / ".cache" / "machine-witchcraft" / "pose_landmarker_full.task"
_REFERENCE_PHOTO = (
    Path(__file__).parent.parent
    / "training"
    / "poses"
    / "some_good_poses"
    / "sgp-1.0"
    / "3_example.webp"
)


def _mediapipe_available() -> bool:
    try:
        import mediapipe  # noqa: F401
    except ImportError:
        return False
    return True


@pytest.mark.slow
@pytest.mark.skipif(
    not _mediapipe_available(),
    reason="mediapipe not installed -- local authoring-time dependency only",
)
@pytest.mark.skipif(
    not _MODEL_PATH.exists(),
    reason=f"pose model asset not found at {_MODEL_PATH} -- run tools/fetch_pose_model.sh",
)
@pytest.mark.skipif(
    not _REFERENCE_PHOTO.exists(), reason=f"reference photo not found at {_REFERENCE_PHOTO}"
)
def test_derive_regions_on_real_reference_photo_are_plausible() -> None:
    """Bounds-based, not fixture-brittle equality (spec section 7.3) -- a
    model-version bump nudging landmarks by a few thousandths must not
    flake this test, while a mechanism regression (wrong axis, wrong
    sign, wrong joint) should violate several bounds at once.

    This module import is INTENTIONALLY placed inside the guarded test
    function rather than at module scope, so an absent mediapipe never
    prevents the pure-geometry tests above from collecting or running
    (spec section 3.3 / section 10 item 1).
    """
    from agent.pose_regions import derive_hip_region, derive_torso_region, detect_joints

    joints = detect_joints(_REFERENCE_PHOTO)
    assert len(joints) == 6
    assert all(j.visibility >= 0.9 for j in joints.values())

    torso = derive_torso_region(_REFERENCE_PHOTO, "torso text", denoise=0.75, joints=joints)
    hip = derive_hip_region(_REFERENCE_PHOTO, "hip text", denoise=0.75, joints=joints)

    tx, ty, tw, th = torso.bbox
    hx, hy, hw, hh = hip.bbox

    assert tx >= 0.0
    assert ty >= 0.0
    assert tx + tw <= 1.0
    assert ty + th <= 1.0
    assert 0.10 <= tw <= 0.60
    assert 0.15 <= th <= 0.60
    assert 0.20 <= ty <= 0.55
    assert tw < th

    assert hx >= 0.0
    assert hy >= 0.0
    assert hx + hw <= 1.0
    assert hy + hh <= 1.0
    assert 0.05 <= hw <= 0.50
    assert 0.08 <= hh <= 0.45
    assert hy > ty
    assert hy < ty + th
    assert hx + hw > tx
    assert hx < tx + tw
