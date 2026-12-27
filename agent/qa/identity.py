"""Face identity metric (Inc 4, spec 5.2, ID-01..ID-14).

Pure scoring/selection functions are fully typed and unit-testable with zero
heavy ML imports. InsightFace (``buffalo_l`` ONLY — never ``antelopev2``) is
imported lazily inside ``detect_faces_buffalo_l()``.
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from agent.qa.evaluator import DependencyMissingError
from agent.qa.models import MetricResult, MetricThresholdConfig, MetricVerdict

logger = logging.getLogger(__name__)

# Architecture invariant (ID-10): ONLY buffalo_l may be used for identity scoring.
IDENTITY_MODEL_NAME: Final[str] = "buffalo_l"


class NoFaceFoundError(RuntimeError):
    """Raised when the face detector returns zero faces (ID-02)."""


@dataclass(frozen=True)
class DetectedFace:
    """Single detected face from InsightFace (or a unit-test double)."""

    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2)
    det_score: float
    embedding: NDArray[np.floating[Any]]
    kps: tuple[tuple[float, float], ...] | None = None

    @property
    def width(self) -> float:
        return max(0.0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return max(0.0, self.bbox[3] - self.bbox[1])

    @property
    def area(self) -> float:
        return self.width * self.height


def select_primary_face(faces: list[DetectedFace]) -> DetectedFace:
    """Select the primary face deterministically (ID-03, ID-04).

    Rule: largest bbox area, tie-broken by highest ``det_score``, then lowest ``x1``,
    then lowest ``y1``. Order-independent across arbitrary shuffles.
    """
    if not faces:
        raise NoFaceFoundError("no face detected")
    return max(faces, key=lambda f: (f.area, f.det_score, -f.bbox[0], -f.bbox[1]))


def estimate_yaw_deg(kps: tuple[tuple[float, float], ...] | None) -> float | None:
    """Estimate approximate head yaw in degrees from 5-point InsightFace landmarks (ID-07).

    Landmarks order: ``(left_eye, right_eye, nose, left_mouth, right_mouth)``.
    Returns ``None`` if keypoints are absent or degenerate.
    """
    if kps is None or len(kps) < 3:
        return None
    left_eye, right_eye, nose = kps[0], kps[1], kps[2]
    eye_dist = math.hypot(right_eye[0] - left_eye[0], right_eye[1] - left_eye[1])
    if eye_dist < 1e-6:
        return None
    mid_x = 0.5 * (left_eye[0] + right_eye[0])
    offset = (nose[0] - mid_x) / (0.5 * eye_dist)
    clamped = max(-1.0, min(1.0, offset))
    return math.degrees(math.asin(clamped))


_MIN_EMBEDDING_NORM: Final[float] = 1e-12


def _unit(vec: NDArray[np.floating[Any]], what: str) -> NDArray[np.float64]:
    """Return ``vec`` as a finite, explicitly unit-normalised float64 vector."""
    arr = np.asarray(vec, dtype=np.float64).ravel()
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"non-finite {what} embedding (NaN/Inf)")
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm < _MIN_EMBEDDING_NORM:
        raise ValueError(f"zero-norm {what} embedding")
    unit: NDArray[np.float64] = arr / norm
    return unit


def cosine_similarity(
    a: NDArray[np.floating[Any]],
    b: NDArray[np.floating[Any]],
) -> float:
    """Cosine similarity computed in float64 to avoid float32 boundary flips (ID-01).

    Both vectors are explicitly normalised to unit norm first.

    Raises:
        ValueError: On NaN/Inf components or a (near-)zero-norm vector. A NaN must never be
            clamped into a valid score: ``min(1.0, nan)`` is ``1.0``, which would read as SAME.
    """
    ua = _unit(a, "face")
    ub = _unit(b, "reference")
    raw = float(np.dot(ua, ub))
    if not math.isfinite(raw):
        raise ValueError("non-finite cosine similarity")
    # Round to 7 decimal places so float32 round-trip noise never flips boundary edges.
    return round(max(-1.0, min(1.0, raw)), 7)


def _validate_face(face: DetectedFace) -> None:
    """Reject non-finite detector outputs: every comparison against NaN is False (silent pass)."""
    if not math.isfinite(face.det_score):
        raise ValueError(f"non-finite det_score {face.det_score!r}")
    if not all(math.isfinite(v) for v in face.bbox):
        raise ValueError(f"non-finite bbox {face.bbox!r}")
    if face.kps is not None and not all(math.isfinite(v) for pt in face.kps for v in pt):
        raise ValueError("non-finite landmark keypoints")


def evaluate_identity_from_faces(
    faces: list[DetectedFace],
    ref_embedding: NDArray[np.floating[Any]],
    config: MetricThresholdConfig,
    *,
    current_reference_sha256: str | None = None,
    image_path: str = "",
) -> MetricResult:
    """Score detected faces against ``ref_embedding`` (pure, ID-01..ID-14)."""
    if not faces:
        raise NoFaceFoundError(f"no face detected in {image_path or '<image>'}")

    same_min = float(config.params.get("same_min", 0.32))
    different_max = float(config.params.get("different_max", 0.20))
    min_face_px = float(config.params.get("min_face_px", 80))
    min_det_score = float(config.params.get("min_det_score", 0.50))
    max_yaw_deg = float(config.params.get("max_yaw_deg", 45.0))

    for face in faces:
        _validate_face(face)

    effective_calibrated = config.calibrated
    effective_gating = config.gating
    reasons: list[str] = []

    thr_ref_sha = config.provenance.reference_sha256 if config.provenance else None
    if effective_calibrated:
        # Fail closed: identity thresholds are only valid for the reference they were
        # calibrated against, so an unknown current reference (or a calibration with no
        # recorded one) is UNCALIBRATED, never gating.
        if current_reference_sha256 is None:
            effective_calibrated = False
            effective_gating = False
            reasons.append("reference_sha256_missing")
        elif thr_ref_sha != current_reference_sha256:
            effective_calibrated = False
            effective_gating = False
            reasons.append("reference_sha256_mismatch")

    primary = select_primary_face(faces)
    sim = cosine_similarity(primary.embedding, ref_embedding)
    face_px = primary.height
    yaw_deg = estimate_yaw_deg(primary.kps)
    face_count = len(faces)

    if sim >= same_min:
        classification = "SAME"
    elif sim <= different_max:
        classification = "DIFFERENT"
    else:
        classification = "UNCERTAIN"

    verdict: MetricVerdict = "pass"

    # ID-05: small face -> warn, never DIFFERENT/fail.
    if face_px < min_face_px:
        verdict = "warn"
        classification = "SMALL_FACE"
        reasons.append("small_face")
    # ID-08: low detection confidence -> warn, not DIFFERENT/fail.
    elif primary.det_score < min_det_score:
        verdict = "warn"
        classification = "LOW_DET_SCORE"
        reasons.append("low_det_score")
    # ID-07: extreme yaw -> warn, never fail.
    elif yaw_deg is not None and abs(yaw_deg) > max_yaw_deg:
        verdict = "warn"
        classification = "HIGH_YAW"
        reasons.append("high_yaw")
    elif classification == "DIFFERENT":
        verdict = "fail" if (effective_calibrated and effective_gating) else "warn"
        reasons.append("identity_different")
    elif classification == "UNCERTAIN":
        verdict = "warn"
        reasons.append("identity_uncertain")

    # ID-03: multiple faces caps verdict at warn (never pass, never fail).
    if face_count > 1:
        logger.warning(
            "Multiple faces (%d) detected in %s; capping identity verdict at warn",
            face_count,
            image_path or "<image>",
        )
        verdict = "warn"
        reasons.append("multiple_faces")

    return MetricResult(
        name="identity",
        verdict=verdict,
        value=sim,
        calibrated=effective_calibrated,
        gating=effective_gating,
        edges="inclusive",
        reasons=reasons,
        limitations=["blind_to_morph"],
        details={
            "model": IDENTITY_MODEL_NAME,
            "classification": classification,
            "face_count": face_count,
            "face_px": round(face_px, 2),
            "min_face_px": min_face_px,
            "det_score": round(primary.det_score, 4),
            "yaw_deg": round(yaw_deg, 2) if yaw_deg is not None else None,
            "thresholds_reference_sha256": thr_ref_sha,
        },
    )


def should_short_circuit_stage0(
    identity_result: MetricResult,
    *,
    current_reference_sha256: str | None,
    continue_on_identity_fail: bool = False,
) -> bool:
    """Return True iff all stage-0 short-circuit preconditions hold (spec 4.5, C3, ID-06)."""
    if continue_on_identity_fail:
        return False
    if not identity_result.calibrated:
        return False
    details = identity_result.details
    if details.get("face_count") != 1:
        return False
    face_px = details.get("face_px")
    min_face_px = details.get("min_face_px", 80)
    if not isinstance(face_px, (int, float)) or face_px < min_face_px:
        return False
    if details.get("classification") != "DIFFERENT":
        return False
    thr_ref_sha = details.get("thresholds_reference_sha256")
    if current_reference_sha256 is None or thr_ref_sha != current_reference_sha256:
        return False
    return True


def load_bgr_image(path: Path) -> NDArray[np.uint8]:
    """Load any PIL-supported image (L/LA/RGB/RGBA/I;16) as 3-channel uint8 BGR (ID-11/12)."""
    with Image.open(path) as img:
        if img.mode.startswith("I;16") or img.mode == "I":
            arr16 = np.asarray(img, dtype=np.float32)
            scaled = np.clip(arr16 / 257.0, 0.0, 255.0).astype(np.uint8)
            rgb = np.stack([scaled, scaled, scaled], axis=-1)
        else:
            rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    # Convert RGB -> BGR (cv2 / InsightFace convention, ID-12).
    return np.ascontiguousarray(rgb[:, :, ::-1])


_FACE_APP: Any = None
_FACE_APP_LOCK = threading.Lock()


def reset_face_analysis_cache() -> None:
    """Forget the cached FaceAnalysis (tests; or after a provider change)."""
    global _FACE_APP
    with _FACE_APP_LOCK:
        _FACE_APP = None


def _insightface_root() -> Path:
    return Path(os.environ.get("MW_INSIGHTFACE_ROOT", "~/.insightface")).expanduser()


def _get_face_analysis() -> Any:
    """Build ``buffalo_l`` FaceAnalysis once per process (loading the models takes seconds).

    Models must be PRE-PROVISIONED under ``MW_INSIGHTFACE_ROOT`` (default ~/.insightface): a
    first-use download would stall a billed pod, so without the files (and without
    ``MW_ALLOW_DOWNLOADS=1``) this raises ``DependencyMissingError``. insightface prints
    provider/model/download lines to stdout: constructed with stdout redirected to stderr.
    A failed construction is NOT cached, so a later call can retry.
    """
    global _FACE_APP
    with _FACE_APP_LOCK:
        if _FACE_APP is None:
            root = _insightface_root()
            model_dir = root / "models" / IDENTITY_MODEL_NAME
            have_models = model_dir.is_dir() and any(model_dir.glob("*.onnx"))
            if not have_models and os.environ.get("MW_ALLOW_DOWNLOADS") != "1":
                raise DependencyMissingError(
                    f"insightface {IDENTITY_MODEL_NAME} models not found under {model_dir}; "
                    "provision them (MW_INSIGHTFACE_ROOT) or set MW_ALLOW_DOWNLOADS=1 to allow "
                    "a download"
                )
            from insightface.app import FaceAnalysis

            with contextlib.redirect_stdout(sys.stderr):
                app: Any = FaceAnalysis(
                    name=IDENTITY_MODEL_NAME,
                    root=str(root),
                    providers=["CPUExecutionProvider"],
                )
                app.prepare(ctx_id=0, det_size=(640, 640))
            _FACE_APP = app
        return _FACE_APP


def detect_faces_buffalo_l(bgr: NDArray[np.uint8]) -> list[DetectedFace]:
    """Run InsightFace ``buffalo_l`` locally (lazy import; never installed in CI)."""
    app = _get_face_analysis()
    with contextlib.redirect_stdout(sys.stderr):
        raw_faces: list[Any] = app.get(bgr)
    out: list[DetectedFace] = []
    for f in raw_faces:
        bbox = tuple(float(x) for x in f.bbox[:4])
        kps_raw = getattr(f, "kps", None)
        kps = tuple((float(pt[0]), float(pt[1])) for pt in kps_raw) if kps_raw is not None else None
        out.append(
            DetectedFace(
                bbox=(bbox[0], bbox[1], bbox[2], bbox[3]),
                det_score=float(f.det_score),
                embedding=np.asarray(f.embedding, dtype=np.float64),
                kps=kps,
            )
        )
    return out
