"""Ledger pass 2b: per-file isolation, run_id slugs, real H6 meta shape, determinism, sheet flags."""

from __future__ import annotations

import importlib
import json
import shutil
import sqlite3
import uuid
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from agent.ledger import (
    NAMESPACE_MW_LEDGER,
    ingest,
    open_ledger_reader,
    render_contact_sheet,
    verify,
)
from agent.qa import (
    DEFAULT_THRESHOLDS_PATH,
    MetricResult,
    build_qa_report,
    load_thresholds,
    write_versioned_qa_report,
)

# agent.ledger re-exports the ``ingest`` function, which shadows the submodule attribute.
ingest_mod = importlib.import_module("agent.ledger.ingest")
H6_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "ledger" / "H6_legacy.meta.json"
TABLES = (
    "images",
    "pod_sessions",
    "pod_events",
    "runs",
    "stages",
    "stage_loras",
    "experiments",
    "experiment_arms",
    "qa_reports",
    "qa_metrics",
    "labels",
    "vision_critiques",
    "ingest_issues",
)


def _dump(db_path: Path) -> dict[str, list[tuple[Any, ...]]]:
    conn = open_ledger_reader(db_path)
    try:
        out: dict[str, list[tuple[Any, ...]]] = {}
        for t in TABLES:
            cols = [
                r[1]
                for r in conn.execute(f"PRAGMA table_info({t})").fetchall()
                if r[1] not in ("qa_id", "event_id", "issue_id")
            ]
            sql_cols = ", ".join(cols)
            rows = conn.execute(f"SELECT {sql_cols} FROM {t} ORDER BY {sql_cols}").fetchall()
            out[t] = [tuple(r) for r in rows]
        return out
    finally:
        conn.close()


def _rows(db_path: Path, sql: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
    conn = open_ledger_reader(db_path)
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


def _paths(tmp_path: Path) -> tuple[Path, Path, Path]:
    out = tmp_path / "output"
    state = tmp_path / "state"
    out.mkdir()
    state.mkdir()
    return out, state, tmp_path / "ledger.db"


def _legacy_h6(output_root: Path, color: int = 90) -> Path:
    d = output_root / "scenes"
    d.mkdir(exist_ok=True)
    shutil.copyfile(H6_FIXTURE, d / "H6_scene.meta.json")
    Image.new("RGB", (64, 96), (color, 80, 70)).save(d / "H6_scene.png")
    return d


def _recipe_stage(
    output_root: Path, run_id: str, *, extra_meta: dict[str, Any] | None = None
) -> Path:
    run_dir = output_root / "runs" / run_id
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "recipe_name": "r",
                "recipe_sha256": "a" * 64,
                "character_id": "c",
                "wardrobe_mode": "nude",
                "created_at": "2026-12-14T10:00:00Z",
                "status": "completed",
            }
        ),
        encoding="utf-8",
    )
    Image.new("RGB", (64, 96), (10, 20, 30)).save(run_dir / "0_pose_lock.png")
    meta = {
        "schema_version": 1,
        "run_id": run_id,
        "stage_index": 0,
        "stage_name": "pose_lock",
        "kind": "txt2img",
        "character_id": "c",
        "wardrobe_mode": "nude",
        "seed": 1,
        "stage_spec": {"unet": "u.safetensors", "sampler": {"steps": 20, "guidance": 3.5}},
    }
    meta.update(extra_meta or {})
    (run_dir / "0_pose_lock.meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return run_dir


def test_legacy_adapter_maps_real_h6_meta_keys_and_writes_all_lora_rows(tmp_path: Path) -> None:
    out, state, db = _paths(tmp_path)
    _legacy_h6(out)
    ingest(db, output_root=out, state_dir=state)
    row = _rows(db, "SELECT unet, steps, guidance, denoise, face_detailer_denoise FROM stages")[0]
    assert row["unet"] == "flux1-krea-dev_fp8_scaled.safetensors"
    assert row["steps"] == 20
    assert row["guidance"] == 2.5
    assert row["denoise"] == 0.19
    assert row["face_detailer_denoise"] == 0.22
    loras = _rows(
        db, "SELECT path_kind, position, lora_name, strength FROM stage_loras ORDER BY 1, 2"
    )
    assert [r["path_kind"] for r in loras].count("body") == 4
    assert [r["path_kind"] for r in loras].count("face") == 3
    assert loras[0]["lora_name"].endswith(".safetensors")
    assert {r["strength"] for r in loras} >= {0.6, 0.5, 0.9}


def test_one_bad_run_json_does_not_abort_the_whole_ingest(tmp_path: Path) -> None:
    out, state, db = _paths(tmp_path)
    _legacy_h6(out)
    bad = out / "runs" / "zz"
    bad.mkdir(parents=True)
    (bad / "run.json").write_text(
        json.dumps({"run_id": "../../not a slug", "recipe_name": "x"}), encoding="utf-8"
    )
    ingest(db, output_root=out, state_dir=state)
    assert _rows(db, "SELECT count(*) AS n FROM stages")[0]["n"] == 1  # the good file survived
    codes = {r["code"] for r in _rows(db, "SELECT code FROM ingest_issues")}
    assert "bad_run_id" in codes


def test_a_file_that_raises_after_its_stage_insert_leaves_no_rows_and_others_survive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The failure is injected AFTER the stages INSERT (while writing stage_loras), so the file
    has already written a stages row: only the SAVEPOINT rollback can remove it."""
    out, state, db = _paths(tmp_path)
    _legacy_h6(out)  # legacy H5/H6 sidecar: 4 body + 3 face LoRAs
    _recipe_stage(out, str(uuid.uuid4()))
    real = ingest_mod._coerce_loras

    def _boom(raw: object) -> Any:
        coerced = real(raw)
        # The legacy adapter calls this BEFORE the INSERT with [name, strength] pairs; the
        # stage_loras phase (AFTER the INSERT) sees the normalised dicts.
        if coerced and isinstance(raw, list) and isinstance(raw[0], dict):
            if coerced[0]["lora_name"] == "saree_lora.safetensors":
                raise sqlite3.OperationalError("simulated failure after the stages INSERT")
        return coerced

    monkeypatch.setattr(ingest_mod, "_coerce_loras", _boom)
    ingest(db, output_root=out, state_dir=state)
    assert [r["spec_origin"] for r in _rows(db, "SELECT spec_origin FROM stages")] == ["recipe"]
    assert _rows(db, "SELECT count(*) AS n FROM stage_loras")[0]["n"] == 0  # no half-written LoRAs
    assert _rows(db, "SELECT count(*) AS n FROM stages WHERE spec_origin='legacy'")[0]["n"] == 0
    issues = _rows(db, "SELECT detail FROM ingest_issues WHERE code = 'ingest_error'")
    assert len(issues) == 1
    assert "simulated failure after the stages INSERT" in issues[0]["detail"]


def test_named_run_id_gets_a_deterministic_uuid5_and_keeps_the_slug(tmp_path: Path) -> None:
    out, state, db = _paths(tmp_path)
    _recipe_stage(out, "agy-batch_1.v2")
    ingest(db, output_root=out, state_dir=state)
    expected = str(uuid.uuid5(NAMESPACE_MW_LEDGER, "run:agy-batch_1.v2"))
    assert [r["run_id"] for r in _rows(db, "SELECT run_id FROM runs")] == [expected]
    st = _rows(db, "SELECT run_id, stage_spec_json FROM stages")[0]
    assert st["run_id"] == expected
    assert json.loads(st["stage_spec_json"])["run_slug"] == "agy-batch_1.v2"
    assert _rows(db, "SELECT count(*) AS n FROM ingest_issues")[0]["n"] == 0


def test_canonical_uuid_run_id_is_kept_verbatim(tmp_path: Path) -> None:
    out, state, db = _paths(tmp_path)
    rid = str(uuid.uuid4())
    _recipe_stage(out, rid)
    ingest(db, output_root=out, state_dir=state)
    assert [r["run_id"] for r in _rows(db, "SELECT run_id FROM runs")] == [rid]
    assert "run_slug" not in json.loads(_rows(db, "SELECT stage_spec_json FROM stages")[0][0])


def test_waived_invariants_and_overrides_are_kept_in_the_stage_spec(tmp_path: Path) -> None:
    out, state, db = _paths(tmp_path)
    _recipe_stage(
        out,
        str(uuid.uuid4()),
        extra_meta={"waived_invariants": ["single_pulid"], "overrides": ["single_pulid"]},
    )
    ingest(db, output_root=out, state_dir=state)
    spec = json.loads(_rows(db, "SELECT stage_spec_json FROM stages")[0][0])
    assert spec["waived_invariants"] == ["single_pulid"]


def _messy_tree(tmp_path: Path) -> tuple[Path, Path, Path]:
    out, state, db = _paths(tmp_path)
    _legacy_h6(out)
    run_dir = _recipe_stage(out, "named-run")
    # run.json / label / qa file with NO timestamps, plus a corrupt sidecar (an ingest issue).
    data = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    del data["created_at"]
    (run_dir / "run.json").write_text(json.dumps(data), encoding="utf-8")
    (out / "bad").mkdir()
    (out / "bad" / "broken.meta.json").write_text("{not json", encoding="utf-8")
    thresholds, thr = load_thresholds(DEFAULT_THRESHOLDS_PATH)
    rep = build_qa_report(
        image_path=run_dir / "0_pose_lock.png",
        wardrobe_mode="nude",
        thresholds=thresholds,
        thresholds_hash=thr,
        metrics={"identity": MetricResult(name="identity", verdict="skip")},
    )
    payload = rep.model_dump(mode="json")
    payload.pop("computed_at")
    (run_dir / "0_pose_lock.qa.json").write_text(json.dumps(payload), encoding="utf-8")
    from agent.qa import sha256_file

    (state / "labels.jsonl").write_text(
        json.dumps(
            {
                "image_sha256": sha256_file(run_dir / "0_pose_lock.png"),
                "rater": "ray",
                "field": "identity_ok",
                "value": "y",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return out, state, db


def test_ingest_twice_across_a_forced_clock_change_yields_identical_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out, state, db = _messy_tree(tmp_path)
    monkeypatch.setattr(ingest_mod, "_now_utc_z", lambda: "2031-01-01T00:00:00Z")
    ingest(db, output_root=out, state_dir=state)
    first = _dump(db)
    monkeypatch.setattr(ingest_mod, "_now_utc_z", lambda: "2032-02-02T00:00:00Z")
    ingest(db, output_root=out, state_dir=state)
    second = _dump(db)
    assert first == second
    assert first["ingest_issues"]  # the corrupt sidecar really is in the dump
    # seen_at is derived from the issue itself, never the wall clock.
    assert all(not str(r[-1]).startswith(("2031", "2032")) for r in first["ingest_issues"])


def test_missing_timestamps_never_use_the_wall_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out, state, db = _messy_tree(tmp_path)
    monkeypatch.setattr(ingest_mod, "_now_utc_z", lambda: "2031-01-01T00:00:00Z")
    ingest(db, output_root=out, state_dir=state)
    for sql in (
        "SELECT created_at AS ts FROM runs",
        "SELECT ts FROM labels",
        "SELECT computed_at AS ts FROM qa_reports",
    ):
        for r in _rows(db, sql):
            assert not str(r["ts"]).startswith("2031"), sql


def test_fixed_sidecar_clears_its_ingest_issue_so_verify_is_ok_again(tmp_path: Path) -> None:
    out, state, db = _paths(tmp_path)
    _legacy_h6(out)
    bad = out / "bad" / "x.meta.json"
    bad.parent.mkdir()
    bad.write_text("{nope", encoding="utf-8")
    ingest(db, output_root=out, state_dir=state)
    ingest(db, output_root=out, state_dir=state)  # second ingest must not duplicate the issue
    assert _rows(db, "SELECT count(*) AS n FROM ingest_issues")[0]["n"] == 1
    assert not verify(db, output_root=out).ok
    bad.unlink()
    ingest(db, output_root=out, state_dir=state)
    assert verify(db, output_root=out).ok


def test_v_qa_current_prefers_most_recently_computed_not_most_recently_ingested(
    tmp_path: Path,
) -> None:
    out, state, db = _paths(tmp_path)
    run_dir = _recipe_stage(out, str(uuid.uuid4()))
    png = run_dir / "0_pose_lock.png"
    thresholds, thr = load_thresholds(DEFAULT_THRESHOLDS_PATH)

    def _report(overall_metric: MetricResult, thr_hash: str, at: str, stem: str) -> None:
        rep = build_qa_report(
            image_path=png,
            wardrobe_mode="nude",
            thresholds=thresholds,
            thresholds_hash=thr_hash,
            metrics={"identity": overall_metric},
            computed_at=at,
        )
        write_versioned_qa_report(rep, run_dir / stem)

    # Newer computation sorts FIRST by filename (ingested first); older sorts last.
    _report(
        MetricResult(name="identity", verdict="pass", value=0.9),
        "a" * 64,
        "2026-12-14T12:00:00Z",
        "0_a",
    )
    _report(
        MetricResult(name="identity", verdict="warn", value=0.1),
        "b" * 64,
        "2026-12-14T08:00:00Z",
        "0_b",
    )
    ingest(db, output_root=out, state_dir=state)
    cur = _rows(db, "SELECT thresholds_sha256, computed_at FROM v_qa_current")
    assert [(r["thresholds_sha256"][0], r["computed_at"]) for r in cur] == [
        ("a", "2026-12-14T12:00:00Z")
    ]


def test_vision_critiques_are_ingested_from_qa_vlm(tmp_path: Path) -> None:
    out, state, db = _paths(tmp_path)
    run_dir = _recipe_stage(out, str(uuid.uuid4()))
    thresholds, thr = load_thresholds(DEFAULT_THRESHOLDS_PATH)
    rep = build_qa_report(
        image_path=run_dir / "0_pose_lock.png",
        wardrobe_mode="nude",
        thresholds=thresholds,
        thresholds_hash=thr,
        metrics={"identity": MetricResult(name="identity", verdict="skip")},
        vlm={
            "model": "gemma-test",
            "prompt_sha256": "c" * 64,
            "face_looks_pasted_or_mismatched": True,
            "skin_plastic_1_to_10": 7,
            "hands_defective": False,
            "body_matches_brief": True,
            "notes": "ok",
        },
        computed_at="2026-12-14T12:00:00Z",
    )
    write_versioned_qa_report(rep, run_dir / "0_pose_lock")
    ingest(db, output_root=out, state_dir=state)
    row = _rows(
        db,
        "SELECT model, prompt_sha256, calibrated, face_pasted, plastic_1_10, hands_bad, body_ok, "
        "created_at FROM vision_critiques",
    )[0]
    assert row["model"] == "gemma-test"
    assert row["calibrated"] == 0
    assert row["face_pasted"] == 1
    assert row["plastic_1_10"] == 7
    assert row["created_at"] == "2026-12-14T12:00:00Z"


def _sheet(tmp_path: Path, db: Path) -> str:
    p = tmp_path / "sheet.html"
    render_contact_sheet(db, out_path=p, last_n=20)
    return p.read_text(encoding="utf-8")


def test_sheet_flags_waived_invariants_uncalibrated_metrics_and_escapes_model_text(
    tmp_path: Path,
) -> None:
    out, state, db = _paths(tmp_path)
    run_dir = _recipe_stage(
        out,
        str(uuid.uuid4()),
        extra_meta={"waived_invariants": ["single_pulid"], "overrides": ["single_pulid"]},
    )
    thresholds, thr = load_thresholds(DEFAULT_THRESHOLDS_PATH)
    rep = build_qa_report(
        image_path=run_dir / "0_pose_lock.png",
        wardrobe_mode="nude",
        thresholds=thresholds,
        thresholds_hash=thr,
        metrics={
            "identity": MetricResult(name="identity", verdict="pass", value=0.5, calibrated=False),
        },
        vlm={
            "model": "<img src=x onerror=alert(1)>",
            "prompt_sha256": "d" * 64,
            "face_looks_pasted_or_mismatched": False,
            "skin_plastic_1_to_10": 2,
            "hands_defective": False,
            "body_matches_brief": True,
            "notes": "<script>boom</script>",
        },
        computed_at="2026-12-14T12:00:00Z",
    )
    write_versioned_qa_report(rep, run_dir / "0_pose_lock")
    ingest(db, output_root=out, state_dir=state)
    html_text = _sheet(tmp_path, db)
    assert "waived" in html_text
    assert "single_pulid" in html_text
    assert "uncalibrated" in html_text
    assert "<script>" not in html_text
    assert "<img src=x" not in html_text
    assert "pre-screen not run" not in html_text


H6_STAGE1_FIXTURE = H6_FIXTURE.parent / "H6_stage1_legacy.meta.json"


def _legacy_pair(out: Path) -> None:
    d = out / "scenes"
    d.mkdir()
    for name, src in (("H6_stage1", H6_STAGE1_FIXTURE), ("H6_stage2", H6_FIXTURE)):
        shutil.copyfile(src, d / f"{name}.meta.json")
        Image.new("RGB", (64, 96), (len(name) * 9, 80, 70)).save(d / f"{name}.png")


def test_real_stage1_is_txt2img_and_real_stage2_is_img2img_regardless_of_source(
    tmp_path: Path,
) -> None:
    out, state, db = _paths(tmp_path)
    _legacy_pair(out)
    # Both real sidecars carry prompt provenance in 'source'; that must not decide the kind.
    assert json.loads(H6_STAGE1_FIXTURE.read_text(encoding="utf-8"))["source"]
    ingest(db, output_root=out, state_dir=state)
    kinds = {
        r["meta_path"].split("/")[-1]: r["kind"]
        for r in _rows(db, "SELECT meta_path, kind FROM stages")
    }
    assert kinds == {"H6_stage1.meta.json": "txt2img", "H6_stage2.meta.json": "img2img"}


def test_real_stage1_fixture_still_has_unet_steps_guidance(tmp_path: Path) -> None:
    out, state, db = _paths(tmp_path)
    _legacy_pair(out)
    ingest(db, output_root=out, state_dir=state)
    row = _rows(db, "SELECT unet, steps, guidance FROM stages WHERE kind='txt2img'")[0]
    assert row["unet"] == "flux1-dev-fp8.safetensors"
    assert row["steps"] == 26
    assert row["guidance"] == 2.5


def test_skipped_facedetailer_string_drops_face_lora_rows(tmp_path: Path) -> None:
    out, state, db = _paths(tmp_path)
    _legacy_pair(out)
    ingest(db, output_root=out, state_dir=state)
    rows = _rows(
        db,
        "SELECT s.kind, l.path_kind, count(*) AS n FROM stage_loras l "
        "JOIN stages s USING (stage_id) GROUP BY 1, 2 ORDER BY 1, 2",
    )
    got = {(r["kind"], r["path_kind"]): r["n"] for r in rows}
    assert ("txt2img", "face") not in got  # facedetailer SKIPPED: face LoRAs were never applied
    assert got[("txt2img", "body")] == 4
    assert got[("img2img", "face")] == 3  # the real stage-2 FaceDetailer ran
    assert got[("img2img", "body")] == 4


def test_fixtures_keep_the_real_mode_and_source_values() -> None:
    s2 = json.loads(H6_FIXTURE.read_text(encoding="utf-8"))
    assert s2["mode"].startswith("img2img from ")
    assert "prompt_studio.json" in s2["source"]
    assert s2["prompt"].startswith("<scrubbed")
