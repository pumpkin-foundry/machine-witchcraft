"""M5-E: same-second label corrections must not be lost; ledger and qa_cli must agree."""

from __future__ import annotations

import json
from pathlib import Path

from agent.ledger import ingest, open_ledger_reader
from agent.qa import HumanLabel, load_labels

SHA = "a" * 64


def _ingest(tmp_path: Path, lines: list[str]) -> Path:
    state = tmp_path / "state"
    state.mkdir()
    (state / "labels.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    db = tmp_path / "l.db"
    ingest(db, output_root=tmp_path / "output", state_dir=state)
    return db


def _current(db: Path) -> str | None:
    conn = open_ledger_reader(db)
    try:
        row = conn.execute(
            "SELECT value FROM v_labels_current WHERE field='identity_ok'"
        ).fetchone()
        return None if row is None else str(row[0])
    finally:
        conn.close()


def _eav(value: str, ts: str | None) -> str:
    rec = {"image_sha256": SHA, "rater": "ray", "field": "identity_ok", "value": value}
    if ts is not None:
        rec["ts"] = ts
    return json.dumps(rec)


def _human(value: str, at: str) -> str:
    return HumanLabel(
        image_sha256=SHA,
        image_path="x.png",
        labelled_at=at,
        identity_ok=value,  # type: ignore[arg-type]
    ).model_dump_json()


def test_eav_same_second_correction_wins_in_ledger(tmp_path: Path) -> None:
    db = _ingest(
        tmp_path,
        [_eav("y", "2026-12-14T10:00:00.100000Z"), _eav("n", "2026-12-14T10:00:00.900000Z")],
    )
    assert _current(db) == "n"


def test_humanlabel_same_second_correction_wins_in_ledger_and_qa_cli_agree(
    tmp_path: Path,
) -> None:
    lines = [
        _human("y", "2026-12-14T10:00:00.100000+00:00"),
        _human("n", "2026-12-14T10:00:00.900000+00:00"),
    ]
    db = _ingest(tmp_path, lines)
    assert _current(db) == "n"
    loaded = load_labels(state_dir=tmp_path / "state")
    assert [lbl.identity_ok for lbl in loaded] == ["n"]


def test_identical_timestamps_last_line_in_file_order_wins(tmp_path: Path) -> None:
    ts = "2026-12-14T10:00:00Z"
    db = _ingest(tmp_path, [_eav("y", ts), _eav("n", ts)])
    assert _current(db) == "n"
    (tmp_path / "b").mkdir()
    db2 = _ingest(tmp_path / "b", [_eav("n", ts), _eav("y", ts)])
    assert _current(db2) == "y"


def test_lines_without_ts_are_ordered_by_file_position_not_content_hash(tmp_path: Path) -> None:
    # Try both orders: with a content-hash fallback one of them would pick the wrong winner.
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    assert _current(_ingest(tmp_path / "a", [_eav("y", None), _eav("n", None)])) == "n"
    assert _current(_ingest(tmp_path / "b", [_eav("n", None), _eav("y", None)])) == "y"


def test_a_real_timestamp_beats_a_missing_one_regardless_of_position(tmp_path: Path) -> None:
    db = _ingest(tmp_path, [_eav("y", "2026-12-14T10:00:00Z"), _eav("n", None)])
    assert _current(db) == "y"
