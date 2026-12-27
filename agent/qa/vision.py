"""Advisory local VLM vision critic (Inc 6, spec 5.6, VC-05, VC-08).

The vision critic is strictly ADVISORY for all of Phase 1:
  - Its schema intentionally omits any identity score (buffalo_l owns identity).
  - ``aggregate_overall()`` never reads VLM output, guaranteeing
    ``overall(report_with_vlm) == overall(report_without_vlm)`` (VC-05).
  - ``VisionConfig.enabled`` defaults to ``False`` (GR-20).
  - Display on contact sheets requires >= 30 labelled images, >= 10 positives
    per boolean field, and Cohen's kappa lower 95% CI >= 0.30 (VC-08).
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

logger = logging.getLogger(__name__)

NOTES_MAX_CHARS: Final[int] = 500
MIN_PER_CLASS: Final[int] = 10
MAX_DEGENERATE_PE: Final[float] = 0.99
_REFUSAL_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(can'?t|cannot|can not|unable|sorry|won'?t|not able|refuse)\b", re.IGNORECASE
)

VISION_CRITIC_PROMPT: Final[str] = (
    "Inspect this photograph objectively as a technical QA reviewer. "
    "Evaluate only visual artifacts: whether the face looks pasted or mismatched "
    "to the body/lighting, skin plasticity on a 1-10 scale (1=natural matte pores, "
    "10=airbrushed plastic), whether hands are defective, whether body proportions "
    "look natural and coherent, whether clothing has painted-on or seam artifacts, "
    "and brief technical notes. Do NOT score identity."
)

VISION_PROMPT_SHA256: Final[str] = hashlib.sha256(VISION_CRITIC_PROMPT.encode("utf-8")).hexdigest()


class VisionConfig(BaseModel):
    """Configuration for the local Ollama vision critic (default OFF per GR-20)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    model: str = "huihui_ai/gemma-4-abliterated:26b"
    ollama_url: str = "http://127.0.0.1:11434"
    timeout_s: float = Field(default=60.0, gt=0.0)


class VisionCritique(BaseModel):
    """Structured VLM critique schema — deliberately has NO identity score (spec 5.6)."""

    model_config = ConfigDict(extra="forbid")

    face_looks_pasted_or_mismatched: bool
    skin_plastic_1_to_10: int = Field(ge=1, le=10)
    hands_defective: bool
    body_matches_brief: bool
    clothing_artifact: bool = False
    notes: str = Field(default="", max_length=NOTES_MAX_CHARS)


class VisionResult(BaseModel):
    """Outcome of one critique call: every field None and ``errors`` non-empty on failure."""

    model_config = ConfigDict(extra="forbid")

    face_looks_pasted_or_mismatched: bool | None = None
    skin_plastic_1_to_10: int | None = None
    hands_defective: bool | None = None
    body_matches_brief: bool | None = None
    clothing_artifact: bool | None = None
    notes: str | None = None
    errors: list[str] = Field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _chance_agreement(y_true: Sequence[bool], y_pred: Sequence[bool]) -> float:
    n = len(y_true)
    if n == 0:
        return 1.0
    p_t = sum(1 for v in y_true if v) / float(n)
    p_p = sum(1 for v in y_pred if v) / float(n)
    return p_t * p_p + (1.0 - p_t) * (1.0 - p_p)


def cohens_kappa_with_ci(
    y_true: Sequence[bool],
    y_pred: Sequence[bool],
    *,
    z: float = 1.959963984540054,
) -> tuple[float, float, float]:
    """Compute Cohen's kappa and its asymptotic 95% confidence interval ``(kappa, lo, hi)``."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    n = len(y_true)
    if n == 0:
        return (0.0, -1.0, 1.0)

    tp = sum(1 for a, b in zip(y_true, y_pred, strict=True) if a and b)
    tn = sum(1 for a, b in zip(y_true, y_pred, strict=True) if not a and not b)
    fp = sum(1 for a, b in zip(y_true, y_pred, strict=True) if not a and b)
    fn = sum(1 for a, b in zip(y_true, y_pred, strict=True) if a and not b)

    po = (tp + tn) / float(n)
    p_true_pos = (tp + fn) / float(n)
    p_pred_pos = (tp + fp) / float(n)
    pe = p_true_pos * p_pred_pos + (1.0 - p_true_pos) * (1.0 - p_pred_pos)

    if abs(1.0 - pe) < 1e-12:
        # Chance agreement ~1 (single-class sample): kappa is undefined, not perfect.
        return (0.0, -1.0, 1.0)

    kappa = (po - pe) / (1.0 - pe)
    se = math.sqrt(max(0.0, po * (1.0 - po)) / (n * (1.0 - pe) ** 2))
    lo = max(-1.0, kappa - z * se)
    hi = min(1.0, kappa + z * se)
    return (round(kappa, 4), round(lo, 4), round(hi, 4))


def check_display_reliability(
    y_true: Sequence[bool],
    y_pred: Sequence[bool],
) -> dict[str, Any]:
    """Evaluate VC-08 display-reliability bar: n >= 30, n_pos >= 10, kappa lower 95% CI >= 0.3."""
    n = len(y_true)
    n_pos = sum(1 for v in y_true if v)
    n_neg = n - n_pos
    pe = _chance_agreement(y_true, y_pred)
    kappa, ci_lo, ci_hi = cohens_kappa_with_ci(y_true, y_pred)

    blockers: list[str] = []
    if n < 30:
        blockers.append(f"n={n} < 30")
    if n_pos < MIN_PER_CLASS:
        blockers.append(f"n_pos={n_pos} < {MIN_PER_CLASS}")
    if n_neg < MIN_PER_CLASS:
        blockers.append(f"n_neg={n_neg} < {MIN_PER_CLASS}")
    if pe >= MAX_DEGENERATE_PE:
        blockers.append(f"chance_agreement_degenerate pe={pe:.4f}")
    if ci_lo < 0.30:
        blockers.append(f"kappa_ci_low={ci_lo:.4f} < 0.30")

    return {
        "displayable": len(blockers) == 0,
        "n": n,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "kappa": kappa,
        "ci": [ci_lo, ci_hi],
        "blockers": blockers,
    }


def _fail(code: str) -> VisionResult:
    return VisionResult(errors=[code])


def _parse_critique(content: Any, done_reason: Any) -> VisionResult:
    """Turn model text into a result; error strings never echo raw model output."""
    if not isinstance(content, str) or not content.strip() or done_reason == "length":
        return _fail("vlm_refusal: empty or length-truncated response")
    try:
        obj = json.loads(content)
    except ValueError:
        if _REFUSAL_RE.search(content) and "{" not in content:
            return _fail("vlm_refusal: model declined")
        return _fail("vlm_malformed_json: response is not a single JSON document")
    try:
        crit = VisionCritique.model_validate(obj)
    except ValidationError as exc:
        locs = sorted({".".join(str(p) for p in e["loc"]) or "<root>" for e in exc.errors()})
        return _fail(f"vlm_schema_invalid: fields {locs}")
    return VisionResult(**crit.model_dump())


async def critique_image_ollama(
    image_path: Path,
    *,
    config: VisionConfig,
    client: httpx.AsyncClient | None = None,
) -> VisionResult:
    """Call local Ollama with ``think: false`` and strict JSON schema output.

    Never raises for model/transport/data problems (VC-01..04): returns a result with all
    fields None and an ``errors`` entry. Cancellation and MemoryError still propagate.
    """
    if not config.enabled:
        return _fail("vlm_disabled: VisionConfig.enabled is False")
    try:
        raw_bytes = await asyncio.to_thread(image_path.read_bytes)
    except OSError as exc:
        logger.exception("vision critic cannot read %s", image_path)
        return _fail(f"vlm_image_unreadable: {type(exc).__name__}")
    img_b64 = base64.b64encode(raw_bytes).decode("ascii")
    payload: dict[str, Any] = {
        "model": config.model,
        "stream": False,
        "think": False,
        "format": VisionCritique.model_json_schema(),
        "messages": [{"role": "user", "content": VISION_CRITIC_PROMPT, "images": [img_b64]}],
    }

    owns_client = client is None
    http = client if client is not None else httpx.AsyncClient(timeout=config.timeout_s)
    try:
        resp = await http.post(
            f"{config.ollama_url.rstrip('/')}/api/chat", json=payload, timeout=config.timeout_s
        )
        resp.raise_for_status()
        data = resp.json()
    except httpx.TimeoutException:
        logger.exception("vision critic timed out")
        return _fail("vlm_timeout")
    except httpx.HTTPStatusError as exc:
        logger.exception("vision critic HTTP error")
        return _fail(f"vlm_http_{exc.response.status_code}")
    except httpx.HTTPError as exc:
        logger.exception("vision critic transport error")
        return _fail(f"vlm_unreachable: {type(exc).__name__}")
    except (httpx.InvalidURL, RecursionError) as exc:
        # A malformed ollama_url, or a pathological JSON body: an error critique, never a raise.
        logger.exception("vision critic request/body unusable")
        return _fail(f"vlm_invalid_request: {type(exc).__name__}")
    except ValueError:
        logger.exception("vision critic non-JSON HTTP body")
        return _fail("vlm_malformed_json: HTTP body is not JSON")
    finally:
        if owns_client:
            await http.aclose()
    message = data.get("message") if isinstance(data, dict) else None
    if not isinstance(message, dict):
        return _fail("vlm_malformed_json: response has no message")
    try:
        return _parse_critique(message.get("content"), data.get("done_reason"))
    except RecursionError:
        logger.exception("vision critic response too deeply nested")
        return _fail("vlm_malformed_json: nesting too deep")
