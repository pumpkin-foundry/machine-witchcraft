"""Data models and aggregation rules for Machine Witchcraft QA (Inc 4, spec 5.7, AG-01..04)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

MetricVerdict = Literal["pass", "warn", "fail", "skip", "error"]
OverallVerdict = Literal["pass", "warn", "incomplete", "fail"]
WardrobeMode = Literal["clothed", "nude", "nude_draped"]

# Expected metrics per wardrobe_mode (spec 5.7 / AG-02).
EXPECTED_METRICS_BY_MODE: dict[WardrobeMode, tuple[str, ...]] = {
    "clothed": ("identity", "skin_hf", "clothing_leak", "pose_adherence"),
    "nude": ("identity", "skin_hf", "clothing_leak", "pose_adherence"),
    "nude_draped": ("identity", "skin_hf", "clothing_leak", "pose_adherence"),
}


class MetricResult(BaseModel):
    """Result emitted by a single QA metric."""

    model_config = ConfigDict(extra="forbid")

    name: str
    verdict: MetricVerdict
    value: float | None = None
    calibrated: bool = False
    gating: bool = False
    edges: Literal["inclusive"] = "inclusive"
    reasons: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)


class CalibrationProvenance(BaseModel):
    """Required provenance whenever ``calibrated=True`` in ``qa_thresholds.json`` (AG-04)."""

    model_config = ConfigDict(extra="forbid")

    n_labelled: int = Field(ge=1)
    n_pos: int = Field(ge=10)
    n_neg: int = Field(ge=10)
    false_fail: float = Field(ge=0.0, le=0.10)
    false_pass: float = Field(ge=0.0, le=0.10)
    holdout_agreement: float = Field(ge=0.80, le=1.0)
    ci: tuple[float, float]
    labelled_at: str = Field(min_length=1)
    reference_sha256: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> CalibrationProvenance:
        if self.n_labelled < self.n_pos + self.n_neg:
            raise ValueError(
                f"n_labelled={self.n_labelled} < n_pos+n_neg={self.n_pos + self.n_neg}"
            )
        lo, hi = self.ci
        if not (0.0 <= lo <= hi <= 1.0):
            raise ValueError(f"ci must satisfy 0 <= lo <= hi <= 1, got {self.ci}")
        return self


class MetricThresholdConfig(BaseModel):
    """Threshold configuration for one QA metric (spec 5.7, AG-04)."""

    model_config = ConfigDict(extra="forbid")

    calibrated: bool = False
    gating: bool = False
    edges: Literal["inclusive"] = "inclusive"
    params: dict[str, Any] = Field(default_factory=dict)
    provenance: CalibrationProvenance | None = None

    @model_validator(mode="after")
    def _validate_calibration_provenance(self) -> MetricThresholdConfig:
        if self.calibrated and self.provenance is None:
            raise ValueError("calibrated=True requires full CalibrationProvenance (AG-04)")
        if self.gating and not self.calibrated:
            raise ValueError("gating=True is forbidden while calibrated=False (spec 5.10)")
        return self


class QAThresholds(BaseModel):
    """Top-level ``configs/qa_thresholds.json`` schema."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    evaluator_version: str = Field(min_length=1)
    metrics: dict[str, MetricThresholdConfig]

    @model_validator(mode="after")
    def _identity_calibration_needs_reference(self) -> QAThresholds:
        cfg = self.metrics.get("identity")
        if (
            cfg is not None
            and cfg.calibrated
            and (cfg.provenance is None or not cfg.provenance.reference_sha256)
        ):
            raise ValueError(
                "calibrated identity thresholds require provenance.reference_sha256 "
                "(identity scores are only valid for the reference they were calibrated on)"
            )
        return self


class QAReport(BaseModel):
    """Versioned QA report written to ``<stage>.qa.<ver>.<thr8>.json`` (spec 5.7)."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    evaluator_version: str
    thresholds_sha256: str
    image_path: str
    image_sha256: str
    wardrobe_mode: WardrobeMode
    reference_sha256: str | None = None
    expected_metrics: list[str]
    metrics: dict[str, MetricResult]
    overall: OverallVerdict
    errors: list[str] = Field(default_factory=list)
    vlm: dict[str, Any] | None = None
    # When this report was COMPUTED (UTC, ``%Y-%m-%dT%H:%M:%SZ``). The ledger's v_qa_current picks
    # the most recently computed report, not the most recently ingested one. Optional so reports
    # written before this field existed still load.
    computed_at: str | None = None


def aggregate_overall(
    metrics: dict[str, MetricResult],
    expected_metrics: list[str] | tuple[str, ...],
) -> OverallVerdict:
    """Compute overall QA verdict per spec 5.7 (C8, AG-01/02/03).

    Precedence:
      1. ``fail`` if any metric is ``verdict == "fail"`` AND ``calibrated`` AND ``gating``.
      2. ``incomplete`` if any metric is ``verdict == "error"``, OR any expected metric
         is missing from ``metrics``, OR every gating metric is ``"skip"``, OR every
         expected metric is ``"skip"`` (extra non-expected metrics cannot mask this).
      3. ``warn`` if any metric is ``verdict == "warn"`` OR an uncalibrated/non-gating
         ``"fail"``.
      4. ``pass`` otherwise.

    Note: VLM advisory output is never passed into this function, guaranteeing
    ``overall(report_with_vlm) == overall(report_without_vlm)`` (VC-05).
    """
    present = list(metrics.values())
    has_gating_fail = any(m.verdict == "fail" and m.calibrated and m.gating for m in present)
    if has_gating_fail:
        return "fail"

    missing_expected = any(name not in metrics for name in expected_metrics)
    has_error = any(m.verdict == "error" for m in present)
    gating_present = [m for m in present if m.gating]
    all_gating_skipped = bool(gating_present) and all(m.verdict == "skip" for m in gating_present)
    expected_present = [metrics[name] for name in expected_metrics if name in metrics]
    all_expected_skipped = bool(expected_present) and all(
        m.verdict == "skip" for m in expected_present
    )
    all_skipped = bool(present) and all(m.verdict == "skip" for m in present)
    if (
        missing_expected
        or has_error
        or all_skipped
        or all_gating_skipped
        or all_expected_skipped
        or not present
    ):
        return "incomplete"

    has_warn = any(
        m.verdict == "warn" or (m.verdict == "fail" and not (m.calibrated and m.gating))
        for m in present
    )
    if has_warn:
        return "warn"

    return "pass"
