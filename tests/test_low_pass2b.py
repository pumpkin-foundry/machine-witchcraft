"""LOW items: numeric canonicalisation, cached FaceAnalysis, unknown session caps on the sheet."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from agent.graph import canonicalize
from agent.ledger import ingest, render_contact_sheet
from agent.qa import identity


def _graph(value: Any) -> dict[str, Any]:
    return {
        "1": {"class_type": "Knob", "inputs": {"strength": value, "seed": 920001}},
        "2": {"class_type": "SaveImage", "inputs": {"images": ["1", 0]}},
    }


def test_canonicalize_int_and_float_literals_hash_identically() -> None:
    as_int = json.dumps(canonicalize(_graph(1)), sort_keys=True)
    as_float = json.dumps(canonicalize(_graph(1.0)), sort_keys=True)
    assert as_int == as_float


def test_canonicalize_keeps_bools_and_distinct_values_distinct() -> None:
    assert json.dumps(canonicalize(_graph(True)), sort_keys=True) != json.dumps(
        canonicalize(_graph(1)), sort_keys=True
    )
    assert canonicalize(_graph(1)) != canonicalize(_graph(2))
    assert canonicalize(_graph(0.5)) != canonicalize(_graph(1))


def test_canonicalize_relabel_invariant_with_mixed_int_and_float_twins() -> None:
    def _twins(first: Any, second: Any) -> dict[str, Any]:
        return {
            "1": {"class_type": "Lora", "inputs": {"strength": first}},
            "2": {"class_type": "Lora", "inputs": {"strength": second}},
            "3": {"class_type": "SaveImage", "inputs": {"a": ["1", 0], "b": ["2", 0]}},
        }

    assert json.dumps(canonicalize(_twins(1, 1.0)), sort_keys=True) == json.dumps(
        canonicalize(_twins(1.0, 1)), sort_keys=True
    )


def _install_fake_insightface(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    built: list[int] = []

    class _Face:
        bbox = np.array([0.0, 0.0, 10.0, 10.0])
        det_score = 0.9
        embedding = np.ones(4)
        kps = None

    class FaceAnalysis:
        def __init__(self, name: str, providers: list[str], root: str = "") -> None:
            built.append(1)

        def prepare(self, ctx_id: int, det_size: tuple[int, int]) -> None:
            return None

        def get(self, _bgr: Any) -> list[_Face]:
            return [_Face()]

    pkg = types.ModuleType("insightface")
    app = types.ModuleType("insightface.app")
    app.FaceAnalysis = FaceAnalysis  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "insightface", pkg)
    monkeypatch.setitem(sys.modules, "insightface.app", app)
    monkeypatch.setenv("MW_ALLOW_DOWNLOADS", "1")
    identity.reset_face_analysis_cache()
    return built


def test_detect_faces_builds_face_analysis_once_across_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built = _install_fake_insightface(monkeypatch)
    bgr = np.zeros((16, 16, 3), dtype=np.uint8)
    try:
        for _ in range(3):
            assert len(identity.detect_faces_buffalo_l(bgr)) == 1
        assert built == [1]
    finally:
        identity.reset_face_analysis_cache()


def test_detect_faces_failed_construction_is_not_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    identity.reset_face_analysis_cache()
    monkeypatch.setenv("MW_ALLOW_DOWNLOADS", "1")
    pkg = types.ModuleType("insightface")
    app = types.ModuleType("insightface.app")
    calls: list[int] = []

    def _boom(**_kw: Any) -> None:
        calls.append(1)
        raise RuntimeError("model download failed")

    app.FaceAnalysis = _boom  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "insightface", pkg)
    monkeypatch.setitem(sys.modules, "insightface.app", app)
    bgr = np.zeros((16, 16, 3), dtype=np.uint8)
    for _ in range(2):
        with pytest.raises(RuntimeError):
            identity.detect_faces_buffalo_l(bgr)
    assert len(calls) == 2


def test_sheet_treats_a_missing_session_cap_as_unknown_not_zero(tmp_path: Path) -> None:
    out = tmp_path / "output"
    state = tmp_path / "state"
    out.mkdir()
    state.mkdir()
    rows = [
        {
            "seq": 1,
            "session_id": "11111111-1111-4111-8111-111111111111",
            "pod_name": "mw-pod-capless",
            "state": "ready",
            "created_at": "2026-12-14T10:00:00Z",
            "ended_at_source": "unknown",
            "ts": "2026-12-14T10:00:00Z",
        },
        {
            "seq": 2,
            "session_id": "22222222-2222-4222-8222-222222222222",
            "pod_name": "mw-pod-capped",
            "state": "ready",
            "cap_usd": 3.0,
            "created_at": "2026-12-14T11:00:00Z",
            "ended_at_source": "unknown",
            "ts": "2026-12-14T11:00:00Z",
        },
    ]
    (state / "pod_sessions.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    db = tmp_path / "ledger.db"
    ingest(db, output_root=out, state_dir=state)
    sheet = tmp_path / "sheet.html"
    render_contact_sheet(db, out_path=sheet)
    text = sheet.read_text(encoding="utf-8")
    assert "worst-case cap total: unknown" in text
    assert "$3.00" not in text.split("worst-case cap total:")[1].split(")")[0]
    assert "<td>unknown</td>" in text  # the capless row
    assert "<td>3.0</td>" in text
