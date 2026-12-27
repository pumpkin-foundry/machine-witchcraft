"""QA report orchestration, error isolation, and atomic versioned persistence (Inc 4, spec 5.7)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from agent.qa.models import (
    EXPECTED_METRICS_BY_MODE,
    MetricResult,
    MetricThresholdConfig,
    QAReport,
    QAThresholds,
    WardrobeMode,
    aggregate_overall,
)


class DependencyMissingError(RuntimeError):
    """A heavy/local-only dependency or model asset needed by a metric is not available.

    Surfaces as a metric verdict ``error`` with reason ``dependency_missing`` (overall
    ``incomplete``): a missing dependency is never a pass and never a crash.
    """


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 of a file in 64 KiB chunks."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def run_metric_safely(
    name: str,
    fn: Callable[[], MetricResult],
    *,
    config: MetricThresholdConfig,
) -> tuple[MetricResult, str | None]:
    """Run one metric function, turning non-cancellation exceptions into ``error`` (spec 5.7).

    Only ``KeyboardInterrupt`` and ``asyncio.CancelledError`` propagate.
    """
    try:
        return fn(), None
    except KeyboardInterrupt, asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001
        err_type = type(exc).__name__
        err_msg = f"{name}: {err_type}: {exc}"
        reason = "dependency_missing" if isinstance(exc, DependencyMissingError) else err_type
        return (
            MetricResult(
                name=name,
                verdict="error",
                value=None,
                calibrated=config.calibrated,
                gating=config.gating,
                edges="inclusive",
                reasons=[reason],
                details={"error_type": err_type, "error_message": str(exc)},
            ),
            err_msg,
        )


def build_qa_report(
    *,
    image_path: Path,
    wardrobe_mode: WardrobeMode,
    thresholds: QAThresholds,
    thresholds_hash: str,
    metrics: dict[str, MetricResult],
    errors: list[str] | None = None,
    reference_sha256: str | None = None,
    image_sha256: str | None = None,
    vlm: dict[str, object] | None = None,
    computed_at: str | None = None,
) -> QAReport:
    """Assemble a validated ``QAReport`` with spec-compliant overall aggregation."""
    expected = list(EXPECTED_METRICS_BY_MODE[wardrobe_mode])
    img_sha = image_sha256 if image_sha256 is not None else sha256_file(image_path)
    overall = aggregate_overall(metrics, expected)
    return QAReport(
        evaluator_version=thresholds.evaluator_version,
        thresholds_sha256=thresholds_hash,
        image_path=str(image_path),
        image_sha256=img_sha,
        wardrobe_mode=wardrobe_mode,
        reference_sha256=reference_sha256,
        expected_metrics=expected,
        metrics=metrics,
        overall=overall,
        errors=list(errors or []),
        vlm=vlm,
        computed_at=computed_at or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )


def _atomic_write_json(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(payload, encoding="utf-8")
    os.replace(tmp, path)


def write_versioned_qa_report(report: QAReport, stage_prefix: Path) -> tuple[Path, Path]:
    """Write immutable ``<prefix>.qa.<ver>.<thr8>.json`` and latest ``<prefix>.qa.json`` (B2)."""
    thr8 = report.thresholds_sha256[:8]
    versioned_path = Path(f"{stage_prefix}.qa.{report.evaluator_version}.{thr8}.json")
    latest_path = Path(f"{stage_prefix}.qa.json")
    payload = json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
    _atomic_write_json(versioned_path, payload)
    _atomic_write_json(latest_path, payload)
    return versioned_path, latest_path
