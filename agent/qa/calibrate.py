"""Human labelling store and normative threshold calibration proposal (Inc 4, spec 5.10).

``propose_calibration()`` NEVER writes ``configs/qa_thresholds.json`` — it
returns a structured proposal for human review and explicit promotion.
"""

from __future__ import annotations

import json
import logging
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from agent.qa.models import QAReport

logger = logging.getLogger(__name__)

TriLabel = Literal["y", "n", "unsure"]
SkinLabel = Literal["plastic", "good", "over-textured", "unsure"]


def default_state_dir() -> Path:
    """Resolve ``$MW_STATE_DIR`` (default ``~/Library/Application Support/machine-witchcraft``)."""
    env_dir = os.environ.get("MW_STATE_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / "Library" / "Application Support" / "machine-witchcraft"


class HumanLabel(BaseModel):
    """Single human QA label record stored in ``$MW_STATE_DIR/labels.jsonl`` (spec 5.10)."""

    model_config = ConfigDict(extra="forbid")

    image_sha256: str = Field(min_length=1)
    image_path: str = Field(min_length=1)
    labelled_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    identity_ok: TriLabel | None = None
    face_pasted: TriLabel | None = None
    skin: SkinLabel | None = None
    underwear_or_clothing_leak: TriLabel | None = None
    pose_followed: TriLabel | None = None
    mask_ok: TriLabel | None = None
    notes: str = ""


def ensure_private_dir(path: Path) -> None:
    """mkdir -p then chmod 0o700 even when the directory already existed (mkdir's mode is
    ignored for a pre-existing, possibly world-readable, directory)."""
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.chmod(0o700)


def read_text_nofollow(path: Path) -> str:
    """Read a state file but refuse a symlink (O_NOFOLLOW): a planted link must not redirect us."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "r", encoding="utf-8") as fh:
        return fh.read()


def append_label(label: HumanLabel, *, state_dir: Path | None = None) -> Path:
    """Append a ``HumanLabel`` as one JSONL line in ``<state_dir>/labels.jsonl``."""
    base = state_dir if state_dir is not None else default_state_dir()
    ensure_private_dir(base)
    path = base / "labels.jsonl"
    line = json.dumps(label.model_dump(mode="json"), sort_keys=True) + "\n"
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as f:
        f.write(line)
        # Labels are personal data: also tighten a file an earlier version left world-readable.
        os.fchmod(f.fileno(), 0o600)
    return path


_LABEL_FIELDS: tuple[str, ...] = (
    "identity_ok",
    "face_pasted",
    "skin",
    "underwear_or_clothing_leak",
    "pose_followed",
    "mask_ok",
)


@dataclass(frozen=True)
class LoadedLabels:
    """Merged labels plus the per-image record history and malformed-line accounting."""

    labels: list[HumanLabel]
    history: dict[str, list[HumanLabel]]
    malformed_lines: int
    malformed_line_numbers: list[int] = field(default_factory=list)


def _merge_records(records: list[HumanLabel]) -> HumanLabel:
    """Merge append-ordered records: per field the latest non-null value wins (LG-07)."""
    merged = records[0].model_copy()
    for rec in records[1:]:
        update: dict[str, Any] = {
            "image_path": rec.image_path,
            "labelled_at": rec.labelled_at,
        }
        for name in _LABEL_FIELDS:
            value = getattr(rec, name)
            if value is not None:
                update[name] = value
        if rec.notes:
            update["notes"] = rec.notes
        merged = merged.model_copy(update=update)
    return merged


def load_labels_detailed(*, state_dir: Path | None = None) -> LoadedLabels:
    """Load ``labels.jsonl``, skipping (and counting) blank-tolerant malformed lines.

    The file is append-only, so file order is chronological. Records for the same
    ``image_sha256`` are merged per field (latest non-null wins) and every raw record is
    kept in ``history``.
    """
    base = state_dir if state_dir is not None else default_state_dir()
    path = base / "labels.jsonl"
    if not path.exists():
        return LoadedLabels(labels=[], history={}, malformed_lines=0)
    history: dict[str, list[HumanLabel]] = {}
    bad: list[int] = []
    for lineno, raw in enumerate(read_text_nofollow(path).splitlines(), start=1):
        raw = raw.strip()
        if not raw:
            continue
        try:
            rec = HumanLabel.model_validate_json(raw)
        except ValueError:  # pydantic ValidationError and JSON errors both subclass ValueError
            bad.append(lineno)
            continue
        history.setdefault(rec.image_sha256, []).append(rec)
    if bad:
        logger.warning("labels.jsonl: skipped %d malformed line(s): %s", len(bad), bad)
    labels = [_merge_records(recs) for recs in history.values()]
    return LoadedLabels(
        labels=labels, history=history, malformed_lines=len(bad), malformed_line_numbers=bad
    )


def load_labels(*, state_dir: Path | None = None) -> list[HumanLabel]:
    """Load merged labels (one per image); malformed lines are skipped and logged."""
    return load_labels_detailed(state_dir=state_dir).labels


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Compute the Wilson score 95% confidence interval for ``k`` successes in ``n`` trials."""
    if n <= 0:
        return (0.0, 1.0)
    p = k / float(n)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4))


def _stratified_holdout_agreement(
    pos_vals: list[float],
    neg_vals: list[float],
    predict_pos: Any,
) -> float:
    """50/50 deterministic stratified split agreement rate (odd indices = holdout)."""
    hold_pos = pos_vals[1::2]
    hold_neg = neg_vals[1::2]
    total = len(hold_pos) + len(hold_neg)
    if total == 0:
        return 0.0
    correct = sum(1 for v in hold_pos if predict_pos(v)) + sum(
        1 for v in hold_neg if not predict_pos(v)
    )
    return round(correct / float(total), 4)


def _check_promotion(
    *,
    n_pos: int,
    n_neg: int,
    false_fail: float,
    false_pass: float,
    holdout_agreement: float,
    controls_ok: bool = True,
) -> tuple[bool, list[str]]:
    blockers: list[str] = []
    if n_pos < 10:
        blockers.append(f"n_pos={n_pos} < 10")
    if n_neg < 10:
        blockers.append(f"n_neg={n_neg} < 10")
    if false_fail > 0.10:
        blockers.append(f"false_fail={false_fail:.3f} > 0.10")
    if false_pass > 0.10:
        blockers.append(f"false_pass={false_pass:.3f} > 0.10")
    if not controls_ok:
        blockers.append("controls_not_separated")
    if holdout_agreement < 0.80:
        blockers.append(f"holdout_agreement={holdout_agreement:.3f} < 0.80")
    return (len(blockers) == 0), blockers


def _split(vals: list[float]) -> tuple[list[float], list[float]]:
    """Deterministic interleaved split of the SORTED values: even indices fit, odd indices hold out."""
    ordered = sorted(vals)
    return ordered[0::2], ordered[1::2]


def _rate(vals: list[float], is_error: Any) -> float:
    """Error rate over a holdout set; an empty holdout cannot verify anything -> 1.0 (blocks)."""
    return sum(1 for v in vals if is_error(v)) / float(len(vals)) if vals else 1.0


def _holdout(
    hold_pos: list[float], hold_neg: list[float], predict_pos: Any
) -> tuple[float, float, float]:
    """``(false_fail, false_pass, agreement)`` measured ONLY on the held-out odd indices."""
    ff = _rate(hold_pos, lambda v: not predict_pos(v))
    fp = _rate(hold_neg, predict_pos)
    total = len(hold_pos) + len(hold_neg)
    correct = sum(1 for v in hold_pos if predict_pos(v)) + sum(
        1 for v in hold_neg if not predict_pos(v)
    )
    return ff, fp, (round(correct / float(total), 4) if total else 0.0)


def _finish(
    *,
    params: dict[str, float],
    n_pos: int,
    n_neg: int,
    unsure: int,
    total: int,
    hold: tuple[float, float, float],
    ci_hits: int,
    ci_n: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ff, fp, agreement = hold
    promotable, blockers = _check_promotion(
        n_pos=n_pos, n_neg=n_neg, false_fail=ff, false_pass=fp, holdout_agreement=agreement
    )
    out: dict[str, Any] = {
        "proposed_params": params,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "unsure_rate": round(unsure / float(total), 4) if total else 0.0,
        "false_fail": round(ff, 4),
        "false_pass": round(fp, 4),
        "holdout_agreement": agreement,
        "fit": "even indices of sorted values; rates measured on the odd (held-out) indices",
        "ci": wilson_ci(ci_hits, ci_n),
        "promotable": promotable,
        "blockers": blockers,
    }
    out.update(extra or {})
    return out


def propose_calibration(
    labels: list[HumanLabel],
    reports_by_sha: Mapping[str, QAReport],
    *,
    reference_sha256: str | None = None,
) -> dict[str, Any]:
    """Derive proposed QA thresholds from human labels + QA reports (spec 5.10).

    Pure function: returns a proposal dict and NEVER mutates any config file. Thresholds are
    FIT on the even-indexed (sorted) values of each class and the error rates / agreement are
    MEASURED on the odd-indexed ones (a true holdout, not the fitting data). Identity scores are
    only comparable for one reference: only reports computed against ``reference_sha256`` are
    used (when omitted, mixed references make the proposal non-promotable).
    """
    proposals: dict[str, Any] = {}

    # 1. Identity: SAME = 5th pct of y (>=95% of y above); DIFFERENT = just below min(y).
    id_pos: list[float] = []
    id_neg: list[float] = []
    id_unsure = 0
    id_refs: set[str | None] = set()
    for lbl in labels:
        if lbl.identity_ok is None:
            continue
        rep = reports_by_sha.get(lbl.image_sha256)
        if reference_sha256 is not None and (
            rep is None or rep.reference_sha256 != reference_sha256
        ):
            continue  # a score against another reference says nothing about this one
        if lbl.identity_ok == "unsure":
            id_unsure += 1
            continue
        if rep is None or "identity" not in rep.metrics or rep.metrics["identity"].value is None:
            continue
        id_refs.add(rep.reference_sha256)
        val = float(rep.metrics["identity"].value)
        if lbl.identity_ok == "y":
            id_pos.append(val)
        else:
            id_neg.append(val)

    id_total = len(id_pos) + len(id_neg) + id_unsure
    if id_pos and id_neg:
        fit_pos, hold_pos = _split(id_pos)
        fit_neg, hold_neg = _split(id_neg)
        same_min = round(float(np.percentile(fit_pos, 5)), 4)
        min_pos = min(fit_pos)
        neg_below = [v for v in fit_neg if v < min_pos]
        diff_max = round(max(neg_below), 4) if neg_below else round(min_pos - 0.01, 4)
        prop = _finish(
            params={"same_min": same_min, "different_max": diff_max},
            n_pos=len(id_pos),
            n_neg=len(id_neg),
            unsure=id_unsure,
            total=id_total,
            hold=_holdout(hold_pos, hold_neg, lambda v: v >= same_min),
            ci_hits=sum(1 for v in hold_pos if v >= same_min),
            ci_n=len(hold_pos),
            extra={"reference_sha256": reference_sha256},
        )
        if reference_sha256 is None and len(id_refs) > 1:
            prop["promotable"] = False
            prop["blockers"] = [*prop["blockers"], "mixed_references"]
        elif reference_sha256 is None and None in id_refs:
            prop["promotable"] = False
            prop["blockers"] = [*prop["blockers"], "reference_sha256_unknown"]
        proposals["identity"] = prop
    else:
        proposals["identity"] = {
            "promotable": False,
            "n_pos": len(id_pos),
            "n_neg": len(id_neg),
            "unsure_rate": round(id_unsure / float(id_total), 4) if id_total else 0.0,
            "blockers": ["insufficient_labelled_pairs"],
        }

    # 2. Skin HF: interval [lo, hi] holding `good` labels; excludes lossy sources.
    hf_good: list[float] = []
    hf_bad: list[float] = []
    hf_unsure = 0
    for lbl in labels:
        if lbl.skin is None:
            continue
        if lbl.skin == "unsure":
            hf_unsure += 1
            continue
        rep = reports_by_sha.get(lbl.image_sha256)
        if rep is None or "skin_hf" not in rep.metrics:
            continue
        m = rep.metrics["skin_hf"]
        if m.value is None or m.details.get("exclude_from_calibration"):
            continue
        if lbl.skin == "good":
            hf_good.append(float(m.value))
        else:
            hf_bad.append(float(m.value))

    hf_total = len(hf_good) + len(hf_bad) + hf_unsure
    if hf_good and hf_bad:
        fit_good, hold_good = _split(hf_good)
        _, hold_bad = _split(hf_bad)
        lo = round(min(fit_good), 4)
        hi = round(max(fit_good), 4)
        proposals["skin_hf"] = _finish(
            params={"lo": lo, "hi": hi},
            n_pos=len(hf_good),
            n_neg=len(hf_bad),
            unsure=hf_unsure,
            total=hf_total,
            hold=_holdout(hold_good, hold_bad, lambda v: lo <= v <= hi),
            ci_hits=sum(1 for v in hold_good if lo <= v <= hi),
            ci_n=len(hold_good),
        )
    else:
        proposals["skin_hf"] = {
            "promotable": False,
            "n_pos": len(hf_good),
            "n_neg": len(hf_bad),
            "unsure_rate": round(hf_unsure / float(hf_total), 4) if hf_total else 0.0,
            "blockers": ["insufficient_labelled_pairs"],
        }

    # 3. Clothing leak: midpoint of largest gap between clean (n) and leaking (y).
    lk_clean: list[float] = []
    lk_leak: list[float] = []
    lk_unsure = 0
    for lbl in labels:
        if lbl.underwear_or_clothing_leak is None:
            continue
        if lbl.underwear_or_clothing_leak == "unsure":
            lk_unsure += 1
            continue
        rep = reports_by_sha.get(lbl.image_sha256)
        if rep is None or "clothing_leak" not in rep.metrics:
            continue
        val_opt = rep.metrics["clothing_leak"].value
        if val_opt is None:
            continue
        if lbl.underwear_or_clothing_leak == "y":
            lk_leak.append(float(val_opt))
        else:
            lk_clean.append(float(val_opt))

    lk_total = len(lk_clean) + len(lk_leak) + lk_unsure
    fit_clean, hold_clean = _split(lk_clean)
    fit_leak, hold_leak = _split(lk_leak)
    if fit_clean and fit_leak and max(fit_clean) < min(fit_leak):
        thr = round(0.5 * (max(fit_clean) + min(fit_leak)), 4)
        proposals["clothing_leak"] = _finish(
            params={"max_leak_ratio": thr},
            n_pos=len(lk_clean),
            n_neg=len(lk_leak),
            unsure=lk_unsure,
            total=lk_total,
            hold=_holdout(hold_clean, hold_leak, lambda v: v <= thr),
            ci_hits=sum(1 for v in hold_clean if v <= thr),
            ci_n=len(hold_clean),
        )
    else:
        proposals["clothing_leak"] = {
            "promotable": False,
            "n_pos": len(lk_clean),
            "n_neg": len(lk_leak),
            "unsure_rate": round(lk_unsure / float(lk_total), 4) if lk_total else 0.0,
            "blockers": ["no_clean_separation_gap"],
        }

    # 4. Pose adherence: midpoint between followed (y) and not-followed (n).
    ps_ok: list[float] = []
    ps_bad: list[float] = []
    ps_unsure = 0
    for lbl in labels:
        if lbl.pose_followed is None:
            continue
        if lbl.pose_followed == "unsure":
            ps_unsure += 1
            continue
        rep = reports_by_sha.get(lbl.image_sha256)
        if rep is None or "pose_adherence" not in rep.metrics:
            continue
        val_opt = rep.metrics["pose_adherence"].value
        if val_opt is None:
            continue
        if lbl.pose_followed == "y":
            ps_ok.append(float(val_opt))
        else:
            ps_bad.append(float(val_opt))

    ps_total = len(ps_ok) + len(ps_bad) + ps_unsure
    if ps_ok and ps_bad:
        fit_ok, hold_ok = _split(ps_ok)
        fit_bad, hold_bad_ps = _split(ps_bad)
        thr = round(0.5 * (float(np.median(fit_ok)) + float(np.median(fit_bad))), 4)
        proposals["pose_adherence"] = _finish(
            params={"max_median_error": thr},
            n_pos=len(ps_ok),
            n_neg=len(ps_bad),
            unsure=ps_unsure,
            total=ps_total,
            hold=_holdout(hold_ok, hold_bad_ps, lambda v: v <= thr),
            ci_hits=sum(1 for v in hold_ok if v <= thr),
            ci_n=len(hold_ok),
        )
    else:
        proposals["pose_adherence"] = {
            "promotable": False,
            "n_pos": len(ps_ok),
            "n_neg": len(ps_bad),
            "unsure_rate": round(ps_unsure / float(ps_total), 4) if ps_total else 0.0,
            "blockers": ["insufficient_labelled_pairs"],
        }

    return proposals
