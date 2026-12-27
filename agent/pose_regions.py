"""Joint detection + bbox geometry for pose-derived detail regions (Phase 3).

This module is image analysis and coordinate geometry, not graph mutation:
it opens files, runs an inference engine (MediaPipe), and never sees a
ComfyUI workflow dict. Dependency direction is one-way and clean --
``agent.pose_regions`` imports ``DetailRegionSpec`` from ``agent.models``
and nothing else from this repo. It must not import ``agent.comfy``,
``agent.image``, or ``agent.workflow_graph`` -- no cycle is possible. See
docs/superpowers/specs/2026-09-16-flux-pose-derived-detail-regions.md
section 4.1.

THE THREE-LAYER SPLIT (load-bearing, do not collapse -- spec section 4.2):

    detect_joints()      I/O + mediapipe.  Untestable without the model asset.
           v  dict[str, Joint]
    joints_to_bbox()     pure math.        Fully unit-testable, zero dependencies.
           v  tuple[float,float,float,float]
    derive_*_region()    thin composition. Returns DetailRegionSpec.

The seam between layer 1 and layer 2 is ``dict[str, Joint]`` -- plain data.
Every geometry rule, every padding default, every clamp, every
degenerate-box rejection lives in layer 2 and is tested with hand-written
dicts, no model file, no ``mediapipe`` import, no image. This is what makes
the phase testable in CI.

IMPORT DISCIPLINE (spec section 3.3): ``mediapipe`` is imported LOCALLY,
inside ``detect_joints()``, not at module scope. This module -- and its
geometry half -- must be fully importable and testable on a machine with
no ``mediapipe`` installed. Do not hoist the import.

REJECTED MECHANISM (spec section 2.2): this module accepts a PHOTOGRAPHIC
image path, never a rendered OpenPose skeleton PNG. MediaPipe is trained
on photographs and returns zero poses on a stick figure over black --
measured, not assumed. Handing this module a skeleton render is a caller
error and surfaces as the message in ``PoseDetectionError`` (see
``detect_joints()``).

ASPECT-RATIO HAZARD (spec section 5.7): this module never sees a render's
target width/height, so it cannot check that a reference photo's aspect
ratio matches the canvas the derived bbox will be applied to. Normalized
coordinates derived from one aspect ratio are simply wrong on a canvas
ComfyUI center-crops to a different one (same hazard
``agent/workflow_graph.py``'s module docstring documents for the
ControlNet skeleton hint). The render's ``width:height`` MUST match the
reference image's aspect ratio for a derived region to land correctly.
Use ``assert_canvas_matches()`` to check this before an expensive
detection run. In the staged two-pass flow (spec section 6) this entire
failure class evaporates: regions are derived from the rendered PNG
itself, so the reference frame and the inpaint frame are the same pixels
by construction.

THE HONEST LIMITATION (spec section 5.8): MediaPipe is documented to
degrade specifically under overlapping limbs and extreme occlusion --
exactly the pose configuration where the mask edge must be placed most
carefully. ``visibility`` reports occlusion confidence, not positional
accuracy; a high-visibility landmark on a limb-overlapped shoulder can
still be positionally wrong, and nothing in this module can detect that.
This module narrows the odds of a bad bbox; it does not eliminate them.
The staged flow's human-review checkpoint is the actual safety net.

GARMENT REGIONS: USE agent/garment_regions.py. Per
docs/superpowers/specs/2026-09-16-clothing-segmentation-regions.md
section 1: the garment silhouette is not a function of the skeleton --
bust width exceeds the shoulder-hip x-span, strap height sits above the
shoulder line, and a hem's position depends on the garment, not on the
skeleton. ``derive_torso_region()`` and ``derive_hip_region()`` remain
correct for what they claim (e.g. resampling the pelvis at low denoise)
but are a known-wrong proxy for garment extent -- see each function's
docstring below for the measured numbers. Nothing in this module changes
for garment work; the fix lives in ``agent.garment_regions``, a sibling
module with zero coupling to this one.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from agent.models import DetailRegionSpec

logger = logging.getLogger(__name__)

# Our own frozen name -> BlazePose landmark index map. Six entries, because
# that is all the two regions need -- do not transcribe all 33 (spec 4.4).
# Defined locally rather than importing a MediaPipe enum: the enum moved
# packages between mediapipe 0.10 and 1.0, and this module's geometry layer
# must not import mediapipe at all.
#
# "left"/"right" are the SUBJECT's anatomical sides, mirrored relative to
# image space. This costs nothing: both derivations take min/max over an
# unordered set, so the resulting bbox is invariant to left/right labelling.
# Do not "fix" a mirror bug here -- there isn't one (spec 4.4, pinned by
# test_hip_bbox_is_left_right_label_invariant).
JOINTS: Final[dict[str, int]] = {
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
}

# Chosen against real data: the borderline case in the pack is pose 8's
# right_knee at 0.527 and pose 1's at 0.64 -- both genuinely uncertain.
# Since the hip region drops knees from its required set (spec 4.5), no
# pose in the current pack fails this gate at 0.5; it is the guard for a
# future pose behind a chair. Do not raise it to 0.9 "to be safe" -- that
# rejects valid three-quarter views (spec 5.2).
DEFAULT_MIN_VISIBILITY: Final[float] = 0.5

# 2% of canvas. Clamping an off-frame box to [0, 1] can turn it into a
# 1-pixel sliver -- an entire extra sampler pass that accomplishes nothing
# but still bills (spec 5.3).
_DEFAULT_MIN_EXTENT: Final[float] = 0.02

_TORSO_JOINT_NAMES: Final[tuple[str, ...]] = (
    "left_shoulder",
    "right_shoulder",
    "left_hip",
    "right_hip",
)
_HIP_JOINT_NAMES: Final[tuple[str, ...]] = ("left_hip", "right_hip")
_SCALE_JOINT_NAMES: Final[tuple[str, ...]] = (
    "left_shoulder",
    "right_shoulder",
    "left_hip",
    "right_hip",
)


@dataclass(frozen=True)
class Joint:
    """One detected (or hand-authored, for tests) body landmark.

    Attributes:
        name: Our own joint name (a key of ``JOINTS``), not a MediaPipe index.
        x: Normalized horizontal position, ``[0, 1]``, origin top-left.
        y: Normalized vertical position, ``[0, 1]``, origin top-left.
        visibility: MediaPipe's occlusion-confidence score, ``[0, 1]``.
            This is NOT a positional-accuracy score -- see the module
            docstring's "THE HONEST LIMITATION" section.
    """

    name: str
    x: float
    y: float
    visibility: float


class PoseDetectionError(Exception):
    """Base class for all pose-detection failures raised by this module."""


class PoseModelNotFoundError(PoseDetectionError):
    """The MediaPipe model asset (``pose_landmarker_full.task``) is absent.

    Never auto-downloaded -- a library call that silently fetches 9 MB
    over the network is a surprise in a test run and a hang on a plane
    (spec section 3.4). Run ``tools/fetch_pose_model.sh`` instead.
    """


class JointNotVisibleError(PoseDetectionError):
    """One or more required joints are missing or below ``min_visibility``."""


class DegenerateRegionError(PoseDetectionError):
    """The derived geometry is degenerate after clamping to ``[0, 1]``.

    Raised when ``torso_h <= 0`` (inverted subject / garbage detection) or
    when the clamped box's width or height falls below ``min_extent``
    (spec section 5.3).
    """


def _default_model_path() -> Path:
    """Resolve the pose model path per the §3.4 resolution order.

    Resolution order: an explicit ``model_path`` argument (handled by the
    caller, not here), else ``$MW_POSE_MODEL_PATH``, else
    ``~/.cache/machine-witchcraft/pose_landmarker_full.task``.

    Returns:
        The resolved model path (not guaranteed to exist -- callers must
        check and raise ``PoseModelNotFoundError`` themselves).
    """
    import os

    env_path = os.environ.get("MW_POSE_MODEL_PATH")
    if env_path:
        return Path(env_path)
    return Path.home() / ".cache" / "machine-witchcraft" / "pose_landmarker_full.task"


def detect_joints(
    image_path: Path,
    *,
    model_path: Path | None = None,
    min_visibility: float = DEFAULT_MIN_VISIBILITY,
) -> dict[str, Joint]:
    """Run MediaPipe PoseLandmarker on a photographic image and return joints.

    Only the six joints in ``JOINTS`` are returned. This function does no
    geometry -- callers pass the result to ``joints_to_bbox()`` (or the
    ``derive_*_region()`` wrappers) for that.

    ASPECT-RATIO HAZARD: this function has no idea what canvas the
    resulting bbox will eventually be applied to. See the module
    docstring and ``assert_canvas_matches()``.

    Args:
        image_path: Local path to a PHOTOGRAPHIC image. Passing a rendered
            OpenPose skeleton PNG is a caller error -- MediaPipe is trained
            on photographs and returns zero poses on a stick figure over
            black (measured, spec section 2.2); the resulting error message
            names this explicitly.
        model_path: Explicit override for the ``.task`` model bundle path.
            Takes precedence over ``$MW_POSE_MODEL_PATH`` and the default
            cache location (spec section 3.4).
        min_visibility: Minimum per-joint visibility score required for
            every joint in ``JOINTS``. Joints below this threshold are
            omitted from the required-joint check performed by
            ``derive_*_region()``, not filtered out of the returned dict
            silently -- this function itself does not raise
            ``JointNotVisibleError``; that check happens in
            ``joints_to_bbox()`` against the specific joint set a region
            needs, since a joint irrelevant to the requested region (e.g.
            a low-visibility knee for the hip region) must not block
            detection.

    Returns:
        A dict of joint name -> ``Joint``, covering every key in
        ``JOINTS`` that MediaPipe reported a landmark for (MediaPipe
        always reports all 33 landmarks per detected pose, with a
        visibility score per landmark, so in practice this is always all
        six keys when exactly one pose was detected).

    Raises:
        PoseModelNotFoundError: If the resolved model asset file does not
            exist. The message carries the resolved path and the exact
            curl command to fetch it.
        PoseDetectionError: If zero poses are detected (message names the
            skeleton-render hazard explicitly), if more than one pose is
            detected (message names the person count and tells the caller
            to crop), or if Pillow/MediaPipe raise on an unreadable or
            non-image file (wrapped via ``raise ... from e``, never
            swallowed).
    """
    resolved_model_path = model_path if model_path is not None else _default_model_path()
    if not resolved_model_path.exists():
        raise PoseModelNotFoundError(
            f"pose model not found at {resolved_model_path} -- fetch it with: "
            f"curl -L -o {resolved_model_path} "
            "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_full/float16/latest/pose_landmarker_full.task "
            "(or run tools/fetch_pose_model.sh)"
        )

    # Local import -- see module docstring's IMPORT DISCIPLINE section.
    # This module must remain importable, and its geometry half fully
    # testable, on a machine with no mediapipe installed (spec 3.3).
    try:
        import mediapipe as mp
        import numpy
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions
    except ImportError as e:
        raise PoseDetectionError(
            "mediapipe is not installed -- detect_joints() requires it "
            "(pip install 'mediapipe>=0.10.35,<0.11'); the rest of "
            "agent.pose_regions works without it"
        ) from e

    # Loaded via Pillow, not mp.Image.create_from_file() -- MediaPipe's
    # native loader does not handle WebP (the pose pack's companion-photo
    # format, training/poses/.../*_example.webp), and Pillow's own
    # exception is exactly what spec section 5.6 says should propagate for
    # an unreadable/non-image file, wrapped with the path via `from e`
    # rather than swallowed.
    from PIL import Image as PILImage

    try:
        with PILImage.open(image_path) as pil_image:
            rgb_array = numpy.asarray(pil_image.convert("RGB"))
    except Exception as e:
        raise PoseDetectionError(f"could not read image at {image_path}: {e}") from e

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_array)

    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(resolved_model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=2,
    )
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        result = landmarker.detect(mp_image)

    if not result.pose_landmarks:
        raise PoseDetectionError(
            f"no pose detected in {image_path} -- MediaPipe requires a photographic "
            "image; a rendered OpenPose skeleton will always return zero poses "
            "(verified). If this is a skeleton render, pass its companion photo "
            "instead."
        )

    if len(result.pose_landmarks) > 1:
        raise PoseDetectionError(
            f"{image_path} contains {len(result.pose_landmarks)} detected people; "
            "this module derives regions for a single subject only. Crop the "
            "reference to one person."
        )

    landmarks = result.pose_landmarks[0]
    joints: dict[str, Joint] = {}
    for name, index in JOINTS.items():
        lm = landmarks[index]
        joints[name] = Joint(
            name=name,
            x=lm.x,
            y=lm.y,
            visibility=lm.visibility,
        )

    logger.info(
        "detect_joints: source=%s joints=%s",
        image_path,
        {n: (round(j.x, 3), round(j.y, 3), round(j.visibility, 3)) for n, j in joints.items()},
    )

    return joints


def _require_visible(
    joints: dict[str, Joint],
    required_names: tuple[str, ...],
    min_visibility: float,
    region_kind: str,
    image_path: Path,
) -> None:
    """Raise JointNotVisibleError naming every failing joint, not just the first.

    Args:
        joints: The detected (or hand-authored) joint dict.
        required_names: The joint names this region's geometry needs.
        min_visibility: Minimum visibility threshold.
        region_kind: "torso" or "hip", for the error message.
        image_path: Source image path, for the error message (may be a
            nonexistent path when ``joints=`` was passed explicitly --
            still recorded for provenance, per spec 4.3).

    Raises:
        JointNotVisibleError: If any required joint is missing or below
            ``min_visibility``. Reports ALL failing joints with their
            actual scores in one message (spec 5.2).
    """
    failures: list[str] = []
    for name in required_names:
        joint = joints.get(name)
        if joint is None:
            failures.append(f"{name} (missing)")
        elif joint.visibility < min_visibility:
            failures.append(f"{name} ({joint.visibility:.2f})")

    if failures:
        raise JointNotVisibleError(
            f"cannot derive {region_kind} region from {image_path}: joint(s) below "
            f"min_visibility={min_visibility:.2f} -- {', '.join(failures)}. Pick a "
            "different pose reference or lower min_visibility explicitly, "
            "understanding that a low-confidence joint produces a "
            "confidently-wrong rectangle."
        )


def _shared_scale(joints: dict[str, Joint]) -> tuple[float, float, float]:
    """Compute shoulder_y, hip_y, torso_h -- the shared scale reference.

    ``torso_h`` is the only scale unit used by either region's geometry,
    so a derivation is invariant to subject size and framing (spec 4.5).

    Args:
        joints: Must contain left_shoulder, right_shoulder, left_hip,
            right_hip.

    Returns:
        ``(shoulder_y, hip_y, torso_h)``.
    """
    shoulder_y = (joints["left_shoulder"].y + joints["right_shoulder"].y) / 2.0
    hip_y = (joints["left_hip"].y + joints["right_hip"].y) / 2.0
    torso_h = hip_y - shoulder_y
    return shoulder_y, hip_y, torso_h


def _clamp_and_reject_degenerate(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    torso_h: float,
    min_extent: float,
    joints: dict[str, Joint],
    region_kind: str,
    image_path: Path,
) -> tuple[float, float, float, float]:
    """Clamp a pre-clamp box to [0, 1] and reject degenerate results.

    Args:
        x0, y0, x1, y1: Pre-clamp box edges.
        torso_h: The shared scale reference; ``<= 0`` means an inverted
            subject or garbage detection.
        min_extent: Minimum post-clamp width/height, as a fraction of canvas.
        joints: The joints that produced this box, for the error message.
        region_kind: "torso" or "hip", for the error message.
        image_path: Source image path, for the error message.

    Returns:
        ``(x, y, w, h)`` -- clamped, positive-area box.

    Raises:
        DegenerateRegionError: If ``torso_h <= 0`` or the clamped box's
            width or height is below ``min_extent``. The message includes
            the pre-clamp box, the post-clamp box, and the joint
            coordinates (spec 5.3).
    """
    if torso_h <= 0:
        raise DegenerateRegionError(
            f"cannot derive {region_kind} region from {image_path}: torso_h={torso_h:.4f} "
            "<= 0 (hips at or above shoulders -- inverted subject or garbage "
            f"detection). pre-clamp box=({x0:.4f}, {y0:.4f}, {x1:.4f}, {y1:.4f}). "
            f"joints={ {n: (round(j.x, 3), round(j.y, 3)) for n, j in joints.items()} }"
        )

    cx0 = max(0.0, min(x0, 1.0))
    cy0 = max(0.0, min(y0, 1.0))
    cx1 = max(0.0, min(x1, 1.0))
    cy1 = max(0.0, min(y1, 1.0))

    w = cx1 - cx0
    h = cy1 - cy0

    if w < min_extent or h < min_extent:
        raise DegenerateRegionError(
            f"cannot derive {region_kind} region from {image_path}: clamped box "
            f"w={w:.4f} h={h:.4f} falls below min_extent={min_extent} "
            f"(2% of canvas). pre-clamp box=({x0:.4f}, {y0:.4f}, {x1:.4f}, {y1:.4f}), "
            f"post-clamp box=({cx0:.4f}, {cy0:.4f}, {w:.4f}, {h:.4f}). "
            f"joints={ {n: (round(j.x, 3), round(j.y, 3)) for n, j in joints.items()} }"
        )

    return cx0, cy0, w, h


def joints_to_bbox(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    torso_h: float,
    joints: dict[str, Joint],
    kind: str,
    image_path: Path,
    min_extent: float = _DEFAULT_MIN_EXTENT,
) -> tuple[float, float, float, float]:
    """Pure geometry: clamp a pre-clamp box to ``[0, 1]`` and reject degenerate results.

    This is layer 2 of the spec's three-layer split (spec section 4.2) --
    zero dependencies, no image, no mediapipe, fully unit-testable with
    hand-written ``Joint`` dicts and hand-computed edge values. It is the
    single place the clamp and the two degenerate-box rejections
    (``torso_h <= 0``, sliver-after-clamp) live, shared by both
    ``derive_torso_region()`` and ``derive_hip_region()`` -- those two
    functions own the per-region JOINT-SELECTION policy (which joints
    define which axis, and by how much), per spec 4.3's "two named
    functions, not one generic derive_region_from_joints()" decision; this
    function owns everything downstream of "here are four pre-clamp
    edges" and does not know or care which region produced them.

    Args:
        x0, y0, x1, y1: Pre-clamp box edges, normalized ``[0, 1]``-ish
            (may fall outside that range before clamping).
        torso_h: The shared scale reference (``hip_y - shoulder_y``).
            ``<= 0`` means an inverted subject or garbage detection.
        joints: The joints that produced this box, for the error message
            only (not read for arithmetic here).
        kind: "torso" or "hip", for error messages.
        image_path: Source image path, for error messages.
        min_extent: Minimum post-clamp width/height, as a fraction of
            canvas. Default 0.02 (2% of canvas, spec 5.3).

    Returns:
        ``(x, y, w, h)`` -- clamped, positive-area, normalized bbox.

    Raises:
        DegenerateRegionError: If ``torso_h <= 0``, or if the clamped
            box's width or height falls below ``min_extent`` (spec 5.3).
            The message includes the pre-clamp box, the post-clamp box,
            and the joint coordinates.
    """
    return _clamp_and_reject_degenerate(
        x0,
        y0,
        x1,
        y1,
        torso_h=torso_h,
        min_extent=min_extent,
        joints=joints,
        region_kind=kind,
        image_path=image_path,
    )


def derive_torso_region(
    image_path: Path,
    text: str,
    *,
    denoise: float,
    joints: dict[str, Joint] | None = None,
    x_inset: float = 0.15,
    top_drop: float = 0.10,
    bottom_extend: float = 0.05,
    min_visibility: float = DEFAULT_MIN_VISIBILITY,
    min_extent: float = _DEFAULT_MIN_EXTENT,
    model_path: Path | None = None,
    **region_kwargs: Any,
) -> DetailRegionSpec:
    """Derive a torso (garment-removal) DetailRegionSpec from detected joints.

    Geometry (spec section 4.5), computed from ``left_shoulder``,
    ``right_shoulder``, ``left_hip``, ``right_hip``::

        shoulder_y = mean(left_shoulder.y, right_shoulder.y)
        hip_y      = mean(left_hip.y, right_hip.y)
        torso_h    = hip_y - shoulder_y          # the scale reference
        x_span     = max(xs) - min(xs)           # over all four joints
        x0 = min(xs) + x_inset * x_span
        x1 = max(xs) - x_inset * x_span
        y0 = shoulder_y + top_drop * torso_h
        y1 = hip_y      + bottom_extend * torso_h

    Then clamp all four edges to ``[0, 1]`` and reject degenerate results
    (``DegenerateRegionError``).

    KNOWN-WRONG FOR GARMENT EXTENT: on a real seated-leaning pose in a
    cropped bra top, this function's defaults produced ``bbox = (0.306,
    0.339, 0.215, 0.287)`` against a hand-corrected known-good box of
    ``(0.17, 0.27, 0.46, 0.26)`` -- 53% too narrow and both vertical edges
    too low. Use ``agent.garment_regions.derive_upper_garment_region()``
    for garment-extent work (see the module docstring's GARMENT REGIONS
    pointer and docs/superpowers/specs/2026-09-16-clothing-segmentation-
    regions.md section 1).

    ASPECT-RATIO REQUIREMENT: the render's ``width:height`` must match
    ``image_path``'s aspect ratio -- see the module docstring and
    ``assert_canvas_matches()``. This function cannot check that itself
    (it never sees the render's dimensions).

    "left"/"right" are the subject's anatomical sides; the bbox is
    invariant to which physical side is labelled "left" (spec 4.4).

    Args:
        image_path: Local path to a PHOTOGRAPHIC image (spec 2.2). Still
            required even when ``joints=`` is given, so it can be recorded
            in the provenance log line (spec 4.7).
        text: Region-local positive prompt, forwarded verbatim to
            ``DetailRegionSpec.text``.
        denoise: Forwarded verbatim to ``DetailRegionSpec.denoise``.
            Required, no default, mirroring ``DetailRegionSpec.denoise``.
        joints: If given, ``detect_joints()`` is NOT called at all and
            ``image_path`` is not opened -- this precedence lets a caller
            run detection once and derive both torso and hip regions from
            it (spec 4.3). If both ``joints`` and ``image_path`` resolve
            detection is possible, ``joints`` always wins.
        x_inset: Inward fraction of ``x_span`` to inset from both sides.
            Default 0.15 -- deliberately generous; the pixels just outside
            the shoulder/hip landmarks are arms (spec 4.6).
        top_drop: Downward fraction of ``torso_h`` to drop the top edge
            below the shoulder line. Default 0.10 -- clears the
            collarbone/neck/strap band (spec 4.6).
        bottom_extend: Outward fraction of ``torso_h`` to extend the
            bottom edge below the hip line. Default 0.05 -- small, since
            the hip landmark itself is ~0.045 uncertain (spec 4.6).
        min_visibility: Minimum required visibility for each of the four
            required joints. Default 0.5 (spec 5.2).
        min_extent: Minimum post-clamp width/height, as a fraction of
            canvas. Default 0.02 (spec 5.3).
        model_path: Forwarded to ``detect_joints()`` when ``joints`` is
            not given. Ignored when ``joints`` is given.
        **region_kwargs: Forwarded verbatim to ``DetailRegionSpec`` --
            typically ``feather``, ``grow_mask_by``, ``cfg``, ``steps``.
            This module has no opinion on them, with one exception:
            ``grow_mask_by`` re-inflates the derived rectangle by N pixels
            per side at apply time (``agent/workflow_graph.py``'s
            ``_region_rect()``) -- a box carefully inset off the arms and
            then grown by 16px is partly un-inset. For derived regions
            prefer ``grow_mask_by`` <= 4 and buy the soft edge with
            ``feather`` instead (spec 4.3).

    Returns:
        A ``DetailRegionSpec`` for the torso region.

    Raises:
        PoseModelNotFoundError, PoseDetectionError: Via ``detect_joints()``
            when ``joints`` is not given.
        JointNotVisibleError: If any of the four required joints is
            missing or below ``min_visibility``.
        DegenerateRegionError: If ``torso_h <= 0`` or the clamped box is a
            sliver.
    """
    resolved_joints = (
        joints
        if joints is not None
        else detect_joints(image_path, model_path=model_path, min_visibility=min_visibility)
    )

    _require_visible(resolved_joints, _TORSO_JOINT_NAMES, min_visibility, "torso", image_path)

    shoulder_y, hip_y, torso_h = _shared_scale(resolved_joints)

    xs = [resolved_joints[n].x for n in _TORSO_JOINT_NAMES]
    x_span = max(xs) - min(xs)
    x0 = min(xs) + x_inset * x_span
    x1 = max(xs) - x_inset * x_span
    y0 = shoulder_y + top_drop * torso_h
    y1 = hip_y + bottom_extend * torso_h

    bbox = joints_to_bbox(
        x0,
        y0,
        x1,
        y1,
        torso_h=torso_h,
        joints=resolved_joints,
        kind="torso",
        image_path=image_path,
        min_extent=min_extent,
    )

    logger.info(
        "derive_torso_region: source=%s kind=torso joints=%s bbox=%s",
        image_path,
        {
            n: (round(j.x, 3), round(j.y, 3), round(j.visibility, 3))
            for n, j in resolved_joints.items()
            if n in _TORSO_JOINT_NAMES
        },
        tuple(round(v, 4) for v in bbox),
    )

    return DetailRegionSpec(text=text, bbox=bbox, denoise=denoise, **region_kwargs)


def derive_hip_region(
    image_path: Path,
    text: str,
    *,
    denoise: float,
    joints: dict[str, Joint] | None = None,
    x_inset: float = 0.0,
    up_extend: float = 0.10,
    down_extend: float = 0.40,
    min_visibility: float = DEFAULT_MIN_VISIBILITY,
    min_extent: float = _DEFAULT_MIN_EXTENT,
    model_path: Path | None = None,
    **region_kwargs: Any,
) -> DetailRegionSpec:
    """Derive a hip/pelvis DetailRegionSpec from detected joints.

    Geometry (spec section 4.5), computed from ``left_hip``, ``right_hip``
    for position and ``left_shoulder``/``right_shoulder`` for scale only::

        shoulder_y = mean(left_shoulder.y, right_shoulder.y)
        hip_y      = mean(left_hip.y, right_hip.y)
        torso_h    = hip_y - shoulder_y          # the shared scale reference
        x_span = abs(right_hip.x - left_hip.x)
        x0 = min(hip xs) + x_inset * x_span
        x1 = max(hip xs) - x_inset * x_span
        y0 = hip_y - up_extend   * torso_h
        y1 = hip_y + down_extend * torso_h

    Then clamp all four edges to ``[0, 1]`` and reject degenerate results.

    **DEVIATION, stated loudly (spec section 4.5): this region does NOT
    use the knees.** The naive "hips+knees" bounding box sweeps across
    both thighs and any raised shin whenever a knee is not below its hip
    -- measured on pose 3, that naive box is 32% of frame width by 40% of
    frame height and reproduces the exact bug this phase exists to fix.
    Anchoring on the hip line and taking scale from ``torso_h`` instead
    yields a compact box on the pelvis, clear of a raised leg. Moving both
    knees anywhere (including off-frame) must not change this function's
    output -- do not "fix" this by re-adding knees to the required set;
    doing so is a regression, pinned by
    ``test_hip_bbox_ignores_knee_position`` in
    ``tests/test_pose_regions.py``.

    KNOWN-WRONG FOR GARMENT EXTENT: this is the same bug as
    ``derive_torso_region()``'s, on the lower body -- a draping skirt's
    hem depends on the garment, not the hip/knee joints, and this
    function measured a literal zero-change result on that case. Use
    ``agent.garment_regions.derive_lower_garment_region()`` for
    garment-extent work (see the module docstring's GARMENT REGIONS
    pointer and docs/superpowers/specs/2026-09-16-clothing-segmentation-
    regions.md section 1).

    ASPECT-RATIO REQUIREMENT: see ``derive_torso_region()``'s docstring
    and the module docstring.

    Args:
        image_path: Local path to a PHOTOGRAPHIC image. Required even
            when ``joints=`` is given (provenance, spec 4.7).
        text: Region-local positive prompt, forwarded verbatim.
        denoise: Forwarded verbatim to ``DetailRegionSpec.denoise``.
            Required, no default.
        joints: If given, ``detect_joints()`` is NOT called and
            ``image_path`` is not opened. ``joints`` wins over
            ``image_path`` if both could resolve detection (spec 4.3).
        x_inset: Inward fraction of hip ``x_span`` to inset from both
            sides. Default 0.0 -- neutral; hip landmarks are femur-head
            centres and the pelvis is genuinely wider (argues for
            expansion), but hands frequently rest at the hips (argues for
            inset); with the two cancelling, take the raw hip span and let
            the operator tune (spec 4.6). This is the least-confident
            dimension in the module -- it depends on two landmarks that
            are MediaPipe/OpenPose's worst-agreeing pair (spec 4.4).
        up_extend: Fraction of ``torso_h`` the top edge rises above the
            hip line. Default 0.10 -- small overlap into the lower belly
            so torso and hip regions abut rather than leaving an
            unprocessed band between them (spec 4.6).
        down_extend: Fraction of ``torso_h`` the bottom edge extends below
            the hip line. Default 0.40 -- the largest number in this
            module and the most in need of tuning; reduce it first if
            thigh smearing appears in rendered output (spec 4.6).
        min_visibility: Minimum required visibility for ``left_hip``,
            ``right_hip``, ``left_shoulder``, ``right_shoulder`` (the
            shoulders are required for scale even though they are not
            part of the position geometry). Default 0.5.
        min_extent: Minimum post-clamp width/height. Default 0.02.
        model_path: Forwarded to ``detect_joints()`` when ``joints`` is
            not given. Ignored when ``joints`` is given.
        **region_kwargs: Forwarded verbatim to ``DetailRegionSpec`` -- see
            ``derive_torso_region()``'s docstring for the ``grow_mask_by``
            caveat, which applies identically here.

    Returns:
        A ``DetailRegionSpec`` for the hip/pelvis region.

    Raises:
        PoseModelNotFoundError, PoseDetectionError: Via ``detect_joints()``
            when ``joints`` is not given.
        JointNotVisibleError: If any of the four required joints (both
            hips, both shoulders -- shoulders needed for ``torso_h``) is
            missing or below ``min_visibility``.
        DegenerateRegionError: If ``torso_h <= 0`` or the clamped box is a
            sliver.
    """
    resolved_joints = (
        joints
        if joints is not None
        else detect_joints(image_path, model_path=model_path, min_visibility=min_visibility)
    )

    # Shoulders are required too -- they supply torso_h, the scale unit
    # for up_extend/down_extend, even though they play no role in the
    # x/y position geometry (spec 4.5).
    _require_visible(resolved_joints, _SCALE_JOINT_NAMES, min_visibility, "hip", image_path)

    _, hip_y, torso_h = _shared_scale(resolved_joints)

    left_hip = resolved_joints["left_hip"]
    right_hip = resolved_joints["right_hip"]
    hip_xs = [left_hip.x, right_hip.x]
    x_span = abs(right_hip.x - left_hip.x)
    x0 = min(hip_xs) + x_inset * x_span
    x1 = max(hip_xs) - x_inset * x_span
    y0 = hip_y - up_extend * torso_h
    y1 = hip_y + down_extend * torso_h

    bbox = joints_to_bbox(
        x0,
        y0,
        x1,
        y1,
        torso_h=torso_h,
        joints=resolved_joints,
        kind="hip",
        image_path=image_path,
        min_extent=min_extent,
    )

    logger.info(
        "derive_hip_region: source=%s kind=hip joints=%s bbox=%s",
        image_path,
        {
            n: (round(j.x, 3), round(j.y, 3), round(j.visibility, 3))
            for n, j in resolved_joints.items()
            if n in _HIP_JOINT_NAMES
        },
        tuple(round(v, 4) for v in bbox),
    )

    return DetailRegionSpec(text=text, bbox=bbox, denoise=denoise, **region_kwargs)


def assert_canvas_matches(image_path: Path, width: int, height: int, *, tol: float = 0.01) -> None:
    """Guard against deriving a bbox from one aspect ratio and rendering another.

    This module never sees ``spec.width``/``spec.height`` when deriving a
    region, so it cannot check this itself (spec section 5.7) -- it is the
    caller's job to call this, ideally before running any expensive
    detection.

    Args:
        image_path: The reference image the bbox will be (or was) derived from.
        width: The render canvas width in pixels.
        height: The render canvas height in pixels.
        tol: Maximum allowed relative difference between the two aspect
            ratios. Default 0.01 (1%).

    Raises:
        ValueError: If ``|photo_aspect - canvas_aspect| / canvas_aspect > tol``.
            The message names both aspect ratios.
    """
    # Local import: Pillow is a direct dependency of this module (spec
    # 3.2), but keeping the import next to its one use here costs nothing
    # and matches the "only import what a given call path needs" spirit of
    # the mediapipe-locality rule, without being load-bearing the way that
    # one is.
    from PIL import Image

    with Image.open(image_path) as im:
        photo_w, photo_h = im.size

    photo_aspect = photo_w / photo_h
    canvas_aspect = width / height

    if abs(photo_aspect - canvas_aspect) / canvas_aspect > tol:
        raise ValueError(
            f"aspect ratio mismatch: reference {image_path} is {photo_w}x{photo_h} "
            f"(aspect {photo_aspect:.4f}), canvas is {width}x{height} "
            f"(aspect {canvas_aspect:.4f}) -- ComfyUI center-crops the mismatch away, "
            "so a bbox derived from this reference will land on the wrong pixels. "
            "Render at an aspect ratio matching the reference, or derive from the "
            "actual rendered output instead (the staged flow, spec section 6)."
        )
