"""Loading, hashing, and validating ``configs/qa_thresholds.json`` (spec 5.7, AG-04)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from agent.qa.models import QAThresholds

DEFAULT_THRESHOLDS_PATH = (
    Path(__file__).resolve().parent.parent.parent / "configs" / "qa_thresholds.json"
)


def thresholds_sha256(thresholds: QAThresholds) -> str:
    """Deterministic SHA-256 of canonical threshold JSON."""
    payload = json.dumps(
        thresholds.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_thresholds(path: Path = DEFAULT_THRESHOLDS_PATH) -> tuple[QAThresholds, str]:
    """Load and validate ``qa_thresholds.json``, returning ``(thresholds, sha256)``."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    thresholds = QAThresholds.model_validate(raw)
    return thresholds, thresholds_sha256(thresholds)
