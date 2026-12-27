"""Vision critic never raises (VC-01..04) and kappa display bar needs both classes (M9)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image

from agent.qa import (
    VisionConfig,
    check_display_reliability,
    cohens_kappa_with_ci,
    critique_image_ollama,
)
from agent.qa.vision import NOTES_MAX_CHARS

GOOD: dict[str, Any] = {
    "face_looks_pasted_or_mismatched": False,
    "skin_plastic_1_to_10": 3,
    "hands_defective": False,
    "body_matches_brief": True,
    "clothing_artifact": False,
    "notes": "ok",
}
FIELDS = (
    "face_looks_pasted_or_mismatched",
    "skin_plastic_1_to_10",
    "hands_defective",
    "body_matches_brief",
    "clothing_artifact",
    "notes",
)


@pytest.fixture
def img(tmp_path: Path) -> Path:
    p = tmp_path / "a.png"
    Image.new("RGB", (8, 8), (10, 20, 30)).save(p)
    return p


async def _run(img: Path, handler: Any, *, enabled: bool = True) -> Any:  # returns the VisionResult
    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        return await critique_image_ollama(img, config=VisionConfig(enabled=enabled), client=client)


def _reply(content: Any, **extra: Any) -> httpx.Response:
    return httpx.Response(200, json={"message": {"content": content}, **extra})


def _assert_null_with_error(res: Any, code: str) -> None:
    for f in FIELDS:
        assert getattr(res, f) is None, f
    assert any(code in e for e in res.errors), res.errors
    assert res.ok is False


async def test_success_result_has_no_errors_and_ok(img: Path) -> None:
    res = await _run(img, lambda r: _reply(json.dumps(GOOD)))
    assert res.errors == []
    assert res.ok is True
    assert res.skin_plastic_1_to_10 == 3


@pytest.mark.parametrize(
    "content",
    [
        json.dumps(GOOD)[:-10],  # truncated
        json.dumps(GOOD) + " trailing prose",  # trailing prose
        json.dumps(GOOD) + json.dumps(GOOD),  # double JSON
        "not json at all, just a plain observation",
    ],
)
async def test_malformed_json_returns_null_critique_with_error(img: Path, content: str) -> None:
    res = await _run(img, lambda r: _reply(content))
    _assert_null_with_error(res, "vlm_malformed_json")


@pytest.mark.parametrize(
    "mutation",
    [
        {"skin_plastic_1_to_10": 11},
        {"notes": "x" * (NOTES_MAX_CHARS + 1)},
        {"skin_plastic_1_to_10": "high"},
        {"identity_score": 9},
    ],
)
async def test_schema_invalid_payload_is_null_with_error_never_clamped(
    img: Path, mutation: dict[str, Any]
) -> None:
    payload = {**GOOD, **mutation}
    res = await _run(img, lambda r: _reply(json.dumps(payload)))
    _assert_null_with_error(res, "vlm_schema_invalid")


async def test_missing_required_field_is_schema_invalid(img: Path) -> None:
    payload = {k: v for k, v in GOOD.items() if k != "hands_defective"}
    res = await _run(img, lambda r: _reply(json.dumps(payload)))
    _assert_null_with_error(res, "vlm_schema_invalid")


async def test_notes_at_cap_is_accepted(img: Path) -> None:
    payload = {**GOOD, "notes": "n" * NOTES_MAX_CHARS}
    res = await _run(img, lambda r: _reply(json.dumps(payload)))
    assert res.ok is True
    assert len(res.notes or "") == NOTES_MAX_CHARS


@pytest.mark.parametrize("content", ["I can't help with that", "", "Sorry, I cannot assist."])
async def test_refusal_or_empty_content_is_vlm_refusal(img: Path, content: str) -> None:
    res = await _run(img, lambda r: _reply(content))
    _assert_null_with_error(res, "vlm_refusal")


async def test_done_reason_length_is_refusal_class_without_retry(img: Path) -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return _reply(json.dumps(GOOD)[:20], done_reason="length")

    res = await _run(img, handler)
    _assert_null_with_error(res, "vlm_refusal")
    assert len(calls) == 1


@pytest.mark.parametrize(
    "body",
    [{}, {"message": {}}, {"message": None}, {"message": {"content": None}}, ["not", "a", "dict"]],
)
async def test_missing_message_or_content_never_raises(img: Path, body: Any) -> None:
    res = await _run(img, lambda r: httpx.Response(200, json=body))
    assert res.ok is False
    assert res.errors


async def test_non_json_http_body_never_raises(img: Path) -> None:
    res = await _run(img, lambda r: httpx.Response(200, content=b"<html>proxy</html>"))
    assert res.ok is False
    assert res.errors


async def test_http_500_never_raises(img: Path) -> None:
    res = await _run(
        img, lambda r: httpx.Response(500, json={"error": "insufficient memory to load model"})
    )
    _assert_null_with_error(res, "vlm_http_500")


async def test_timeout_never_raises(img: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    res = await _run(img, handler)
    _assert_null_with_error(res, "vlm_timeout")


async def test_connect_error_never_raises(img: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    res = await _run(img, handler)
    _assert_null_with_error(res, "vlm_unreachable")


async def test_missing_image_file_never_raises(tmp_path: Path) -> None:
    res = await _run(tmp_path / "missing.png", lambda r: _reply(json.dumps(GOOD)))
    _assert_null_with_error(res, "vlm_image_unreadable")


async def test_disabled_config_returns_error_result_not_exception(img: Path) -> None:
    res = await _run(img, lambda r: _reply(json.dumps(GOOD)), enabled=False)
    _assert_null_with_error(res, "vlm_disabled")


async def test_errors_never_echo_raw_model_text(img: Path) -> None:
    secret_text = "UNIQUE_MODEL_PROSE_TOKEN"
    res = await _run(img, lambda r: _reply(f"observation: {secret_text}"))
    assert all(secret_text not in e for e in res.errors)


# --- kappa display bar ---------------------------------------------------------


def test_kappa_all_positive_sample_is_not_displayable_at_n30() -> None:
    y = [True] * 30
    out = check_display_reliability(y, y)
    assert out["displayable"] is False
    assert out["n_neg"] == 0
    assert any("n_neg" in b for b in out["blockers"])


def test_kappa_all_negative_sample_is_not_displayable() -> None:
    y = [False] * 40
    out = check_display_reliability(y, y)
    assert out["displayable"] is False


def test_kappa_degenerate_chance_agreement_returns_undefined_not_perfect() -> None:
    y = [True] * 30
    kappa, lo, hi = cohens_kappa_with_ci(y, y)
    assert (kappa, lo, hi) == (0.0, -1.0, 1.0)


def test_kappa_requires_ten_negatives_and_ten_positives() -> None:
    # 9 negatives, 21 positives, perfect agreement: n=30 and n_pos ok, n_neg=9 -> blocked.
    y = [True] * 21 + [False] * 9
    out = check_display_reliability(y, y)
    assert out["displayable"] is False
    assert any("n_neg=9" in b for b in out["blockers"])
    y2 = [True] * 20 + [False] * 10
    ok = check_display_reliability(y2, y2)
    assert ok["displayable"] is True
