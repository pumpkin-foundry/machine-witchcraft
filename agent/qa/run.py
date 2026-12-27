"""Production QA wiring: evaluate one rendered image with every metric (Inc 4 / C1, spec 5.7).

``evaluate_image`` wraps EACH metric (identity, masked skin HF, clothing leak, pose adherence) in
``run_metric_safely`` and assembles the ``QAReport``. Heavy / local-only dependencies
(insightface, mediapipe, the FASHN human parser and torch) are imported lazily, only inside the
default ``QABackends`` callables: a machine without them gets a metric verdict ``error`` with the
reason ``dependency_missing`` (overall ``incomplete``), never a pass and never a crash.

Tests inject fake backends at the model-call boundary only; every metric, the aggregation and the
report writer run for real.
"""

from __future__ import annotations

import asyncio
import importlib.util
import logging
import re
import sys
import threading
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from agent.qa.clothing_leak import class_ids_for, evaluate_clothing_leak
from agent.qa.evaluator import (
    DependencyMissingError,
    build_qa_report,
    run_metric_safely,
    sha256_file,
    write_versioned_qa_report,
)
from agent.qa.identity import (
    DetectedFace,
    detect_faces_buffalo_l,
    evaluate_identity_from_faces,
    load_bgr_image,
    select_primary_face,
)
from agent.qa.models import (
    MetricResult,
    MetricThresholdConfig,
    QAReport,
    QAThresholds,
    WardrobeMode,
)
from agent.qa.pose import SkeletonSpec, evaluate_pose_adherence
from agent.qa.skin_hf import SKIN_MASK_CLASSES, compute_skin_hf
from agent.qa.thresholds import DEFAULT_THRESHOLDS_PATH, load_thresholds, thresholds_sha256

logger = logging.getLogger(__name__)

FaceDetector = Callable[[NDArray[np.uint8]], list[DetectedFace]]
LabelParser = Callable[[Path], tuple[NDArray[np.integer[Any]], Mapping[int, str]]]
PoseDetector = Callable[[Path], Mapping[int, tuple[float, float] | None] | None]

# BlazePose (MediaPipe) landmark index -> OpenPose-18 index. Eyes/ears (14-17) are unmapped
# (spec 5.5). Neck (1) is the midpoint of the two shoulders.
_BLAZE_TO_OPENPOSE18: Final[dict[int, int]] = {
    0: 0,
    12: 2,
    14: 3,
    16: 4,
    11: 5,
    13: 6,
    15: 7,
    24: 8,
    26: 9,
    28: 10,
    23: 11,
    25: 12,
    27: 13,
}
_MIN_LANDMARK_VISIBILITY: Final[float] = 0.5


def detect_faces_default(bgr: NDArray[np.uint8]) -> list[DetectedFace]:
    """InsightFace ``buffalo_l`` detector; a missing package maps to ``dependency_missing``."""
    try:
        return detect_faces_buffalo_l(bgr)
    except ImportError as exc:
        raise DependencyMissingError(f"insightface/onnxruntime not installed: {exc}") from exc


def parse_labels_default(path: Path) -> tuple[NDArray[np.integer[Any]], Mapping[int, str]]:
    """FASHN human parser; missing torch/transformers/model asset -> ``dependency_missing``."""
    from agent.garment_regions import GarmentParseError, ParserModelNotFoundError, parse_human

    try:
        result = parse_human(path)
    except ParserModelNotFoundError as exc:
        raise DependencyMissingError(str(exc)) from exc
    except GarmentParseError as exc:
        if isinstance(exc.__cause__, ImportError):
            raise DependencyMissingError(str(exc)) from exc
        raise
    return result.labels, result.id2label


def detect_pose_default(path: Path) -> Mapping[int, tuple[float, float] | None] | None:
    """MediaPipe PoseLandmarker mapped to OpenPose-18 (normalised coords); None if no pose."""
    from agent.pose_regions import _default_model_path

    model_path = _default_model_path()
    if not model_path.exists():
        raise DependencyMissingError(f"pose model not found at {model_path}")
    try:
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions
    except ImportError as exc:
        raise DependencyMissingError(f"mediapipe not installed: {exc}") from exc

    with Image.open(path) as pil_image:
        rgb = np.asarray(pil_image.convert("RGB"))
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
    )
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        result = landmarker.detect(mp_image)
    if not result.pose_landmarks:
        return None
    lms = result.pose_landmarks[0]
    out: dict[int, tuple[float, float] | None] = {}
    for blaze_idx, op_idx in _BLAZE_TO_OPENPOSE18.items():
        lm = lms[blaze_idx]
        out[op_idx] = (
            (float(lm.x), float(lm.y)) if float(lm.visibility) >= _MIN_LANDMARK_VISIBILITY else None
        )
    ls, rs = out.get(5), out.get(2)
    out[1] = ((ls[0] + rs[0]) / 2.0, (ls[1] + rs[1]) / 2.0) if ls and rs else None
    return out


@dataclass(frozen=True)
class QABackends:
    """The model-call boundary. Defaults import heavy deps lazily; tests inject fakes."""

    detect_faces: FaceDetector = detect_faces_default
    parse_labels: LabelParser = parse_labels_default
    detect_pose: PoseDetector = detect_pose_default


def _cfg(thresholds: QAThresholds, name: str) -> MetricThresholdConfig:
    return thresholds.metrics.get(name) or MetricThresholdConfig()


def evaluate_image(
    path: Path,
    *,
    mode: WardrobeMode,
    thresholds: QAThresholds,
    reference: Path | None = None,
    skeleton: SkeletonSpec | None = None,
    thresholds_hash: str | None = None,
    current_reference_sha256: str | None = None,
    backends: QABackends | None = None,
) -> QAReport:
    """Run all four metrics on ``path`` (each isolated) and return the aggregated ``QAReport``.

    Never raises for a metric failure or a missing dependency (only KeyboardInterrupt /
    CancelledError propagate, per ``run_metric_safely``). ``reference`` is the identity
    reference image; without one the identity metric is a ``skip`` (reason ``no_reference``).
    """
    be = backends or QABackends()
    thr_hash = thresholds_hash or thresholds_sha256(thresholds)
    ref_sha = current_reference_sha256
    if ref_sha is None and reference is not None and reference.exists():
        ref_sha = sha256_file(reference)

    parse_cache: list[tuple[NDArray[np.integer[Any]], Mapping[int, str]]] = []

    def _parsed() -> tuple[NDArray[np.integer[Any]], Mapping[int, str]]:
        # Parse once; a failure is re-raised for each metric that needs it (never cached as ok).
        if not parse_cache:
            parse_cache.append(be.parse_labels(path))
        return parse_cache[0]

    def _identity() -> MetricResult:
        cfg = _cfg(thresholds, "identity")
        if reference is None:
            return MetricResult(
                name="identity",
                verdict="skip",
                calibrated=cfg.calibrated,
                gating=cfg.gating,
                reasons=["no_reference"],
            )
        ref_face = select_primary_face(be.detect_faces(load_bgr_image(reference)))
        faces = be.detect_faces(load_bgr_image(path))
        return evaluate_identity_from_faces(
            faces,
            ref_face.embedding,
            cfg,
            current_reference_sha256=ref_sha,
            image_path=str(path),
        )

    def _skin_hf() -> MetricResult:
        cfg = _cfg(thresholds, "skin_hf")
        labels, id2label = _parsed()
        skin_ids = class_ids_for(id2label, SKIN_MASK_CLASSES, strict=True)
        arr = np.asarray(labels)
        mask = np.isin(arr, list(skin_ids))
        class_px = {
            name: int((arr == cid).sum()) for cid, name in id2label.items() if cid in skin_ids
        }
        with Image.open(path) as img:
            fmt = img.format or path.suffix.lstrip(".") or "PNG"
            rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
        return compute_skin_hf(
            rgb,
            mask,
            source_format=fmt,
            wardrobe_mode=mode,
            config=cfg,
            class_px_pre=class_px,
        )

    def _clothing() -> MetricResult:
        labels, id2label = _parsed()
        return evaluate_clothing_leak(
            labels, id2label, wardrobe_mode=mode, config=_cfg(thresholds, "clothing_leak")
        )

    def _pose() -> MetricResult:
        cfg = _cfg(thresholds, "pose_adherence")
        if skeleton is None:
            return evaluate_pose_adherence(None, None, render_width=1, render_height=1, config=cfg)
        with Image.open(path) as img:
            width, height = img.size
        return evaluate_pose_adherence(
            skeleton,
            be.detect_pose(path),
            render_width=width,
            render_height=height,
            config=cfg,
        )

    metrics: dict[str, MetricResult] = {}
    errors: list[str] = []
    for name, fn in (
        ("identity", _identity),
        ("skin_hf", _skin_hf),
        ("clothing_leak", _clothing),
        ("pose_adherence", _pose),
    ):
        result, err = run_metric_safely(name, fn, config=_cfg(thresholds, name))
        metrics[name] = result
        if err is not None:
            errors.append(err)
            logger.warning("qa metric failed: %s", err)

    return build_qa_report(
        image_path=path,
        wardrobe_mode=mode,
        thresholds=thresholds,
        thresholds_hash=thr_hash,
        metrics=metrics,
        errors=errors,
        reference_sha256=ref_sha,
    )


_STAGE_PNG_RE: Final[re.Pattern[str]] = re.compile(r"^\d+_[A-Za-z0-9_-]+\.png$")


def stage_pngs(run_dir: Path) -> list[Path]:
    """Stage output PNGs of a run directory in stage order (``<idx>_<name>.png``)."""
    found = [p for p in run_dir.iterdir() if p.is_file() and _STAGE_PNG_RE.match(p.name)]
    return sorted(found, key=lambda p: (int(p.name.split("_", 1)[0]), p.name))


async def run_in_daemon_thread[T](fn: Callable[[], T]) -> T:
    """Run blocking ``fn`` in a daemon thread and await its result (cancellable, never joined)."""
    loop = asyncio.get_running_loop()
    fut: asyncio.Future[T] = loop.create_future()

    def _settle(result: T | None, exc: BaseException | None) -> None:
        if fut.done():  # cancelled / timed out while the thread was still running
            return
        if exc is not None:
            fut.set_exception(exc)
        else:
            fut.set_result(result)  # type: ignore[arg-type]

    def _target() -> None:
        try:
            value = fn()
        except BaseException as exc:  # noqa: BLE001
            outcome: tuple[T | None, BaseException | None] = (None, exc)
        else:
            outcome = (value, None)
        try:
            loop.call_soon_threadsafe(_settle, *outcome)
        except RuntimeError:
            logger.debug("qa worker finished after the event loop closed; result dropped")

    threading.Thread(target=_target, name="mw-qa-worker", daemon=True).start()
    return await fut


def identity_short_circuit_possible(thresholds_path: Path = DEFAULT_THRESHOLDS_PATH) -> bool:
    """True unless identity is NOT (calibrated and gating): then stage-0 QA can never abort a run.

    Fails safe: an unreadable thresholds file answers True (keep QA sequential).
    """
    try:
        thresholds, _ = load_thresholds(thresholds_path)
    except Exception:  # noqa: BLE001
        logger.warning(
            "could not read thresholds %s; assuming short-circuit possible", exc_info=True
        )
        return True
    cfg = thresholds.metrics.get("identity")
    return bool(cfg is not None and cfg.calibrated and cfg.gating)


# Optional, local-only packages each metric needs (probed with find_spec: nothing is imported).
_METRIC_DEPENDENCIES: Final[dict[str, tuple[str, ...]]] = {
    "identity": ("insightface", "onnxruntime"),
    "skin_hf": ("torch", "torchvision", "transformers"),
    "clothing_leak": ("torch", "torchvision", "transformers"),
    "pose_adherence": ("mediapipe",),
}


def qa_missing_dependencies(*, skeleton_present: bool = False) -> list[str]:
    """Optional packages needed by the requested metrics that are not importable here.

    ``pose_adherence`` only needs mediapipe when the recipe has a skeleton to compare against.
    Order is stable (first metric that needs it) and duplicates are removed.
    """
    missing: list[str] = []
    for metric, packages in _METRIC_DEPENDENCIES.items():
        if metric == "pose_adherence" and not skeleton_present:
            continue
        for pkg in packages:
            if pkg not in missing and importlib.util.find_spec(pkg) is None:
                missing.append(pkg)
    return missing


def summary_line(report: QAReport, latest_path: Path) -> str:
    """``[qa] overall=... identity=... skin_hf=... leak=... pose=... -> <qa json>``."""

    def _v(name: str) -> str:
        m = report.metrics.get(name)
        return m.verdict if m is not None else "missing"

    return (
        f"[qa] overall={report.overall} identity={_v('identity')} skin_hf={_v('skin_hf')} "
        f"leak={_v('clothing_leak')} pose={_v('pose_adherence')} -> {latest_path}"
    )


def make_qa_hook(
    *,
    mode: WardrobeMode,
    reference: Path | None,
    skeleton: SkeletonSpec | None,
    current_reference_sha256: str | None = None,
    thresholds_path: Path = DEFAULT_THRESHOLDS_PATH,
    backends: QABackends | None = None,
) -> Callable[[Path, int], Awaitable[QAReport | None]]:
    """Build the runner's ``qa_hook``: evaluate the stage PNG and write the versioned report.

    Thresholds are loaded inside the hook so an unreadable thresholds file is a QA failure the
    runner records and survives, never a render failure.
    """

    async def _hook(png_path: Path, stage_index: int) -> QAReport | None:
        thresholds, thr_hash = load_thresholds(thresholds_path)

        def _work() -> QAReport:
            report = evaluate_image(
                png_path,
                mode=mode,
                thresholds=thresholds,
                reference=reference,
                skeleton=skeleton,
                thresholds_hash=thr_hash,
                current_reference_sha256=current_reference_sha256,
                backends=backends,
            )
            _, latest = write_versioned_qa_report(report, png_path.with_suffix(""))
            sys.stderr.write(summary_line(report, latest) + "\n")
            sys.stderr.flush()
            return report

        # A DAEMON thread, not asyncio.to_thread: a stuck model call cannot be killed, and the
        # default executor would make asyncio.run() join it on Ctrl-C / timeout. A daemon thread
        # is abandoned (it keeps running until it returns) and never blocks interpreter exit.
        return await run_in_daemon_thread(_work)

    return _hook
