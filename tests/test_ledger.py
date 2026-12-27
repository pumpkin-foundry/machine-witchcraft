"""Comprehensive tests for SQLite experiment ledger & contact sheets (Inc 5, LG-01..LG-13)."""

from __future__ import annotations

import json
import shutil
import sqlite3
import tarfile
import uuid
from pathlib import Path
from typing import Any

from PIL import Image

import ledger_cli
from agent.ledger import (
    SCHEMA_VERSION,
    backup_state_dir,
    ingest,
    open_ledger_reader,
    open_ledger_writer,
    rebuild,
    render_contact_sheet,
    verify,
    write_transaction,
)
from agent.qa import (
    DEFAULT_THRESHOLDS_PATH,
    MetricResult,
    build_qa_report,
    load_thresholds,
    sha256_file,
    write_versioned_qa_report,
)

H6_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "ledger" / "H6_legacy.meta.json"
EXPERIMENTS_PATH = Path(__file__).resolve().parent.parent / "configs" / "experiments.json"


def _dump_tables(db_path: Path) -> dict[str, list[tuple[Any, ...]]]:
    conn = open_ledger_reader(db_path)
    try:
        tables = (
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
        )
        out: dict[str, list[tuple[Any, ...]]] = {}
        for t in tables:
            cols = [r[1] for r in conn.execute(f"PRAGMA table_info({t})").fetchall()]
            # Skip non-deterministic autoincrement ids when comparing rebuilds.
            keep = [c for c in cols if c not in ("qa_id", "event_id", "issue_id")]
            col_sql = ", ".join(keep)
            rows = conn.execute(f"SELECT {col_sql} FROM {t} ORDER BY {col_sql}").fetchall()
            out[t] = [tuple(r) for r in rows]
        return out
    finally:
        conn.close()


def _make_sample_tree(tmp_path: Path) -> tuple[Path, Path, Path]:
    output_root = tmp_path / "output"
    state_dir = tmp_path / "state"
    db_path = tmp_path / "ledger.db"
    output_root.mkdir()
    state_dir.mkdir()

    # Phase 1 run + stage + QA
    run_id = str(uuid.uuid4())
    run_dir = output_root / "runs" / run_id
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "recipe_name": "persona1_two_stage_v1",
                "recipe_sha256": "a" * 64,
                "character_id": "persona_1",
                "wardrobe_mode": "nude_draped",
                "git_commit": "8dfefee",
                "git_dirty": False,
                "created_at": "2026-12-14T10:00:00Z",
                "status": "completed",
            }
        ),
        encoding="utf-8",
    )

    img1 = run_dir / "0_pose_lock.png"
    Image.new("RGB", (64, 96), (120, 90, 80)).save(img1)
    (run_dir / "0_pose_lock.meta.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "run_id": run_id,
                "stage_index": 0,
                "stage_name": "pose_lock",
                "character_id": "persona_1",
                "wardrobe_mode": "nude_draped",
                "pose_id": "pose_h6",
                "seed": 920001,
                "gpu_seconds": 42.5,
                "started_at": "2026-12-14T10:00:05Z",
                "finished_at": "2026-12-14T10:00:48Z",
                "stage_spec": {
                    "unet": "flux1-krea-dev_fp8_scaled.safetensors",
                    "denoise": 0.19,
                    "sampler": {"steps": 20, "guidance": 3.5},
                    "pulid": {"weight": 0.9},
                    "controlnet": {"strength": 0.55},
                    "face_detailer": {"denoise": 0.22},
                    "patch_model_sampling_dims": 0,
                    "body_loras": [{"lora_name": "skin.safetensors", "lora_strength": 0.6}],
                    "face_loras": [{"lora_name": "saree_lora.safetensors", "lora_strength": 0.8}],
                },
            }
        ),
        encoding="utf-8",
    )

    thresholds, thr_sha = load_thresholds(DEFAULT_THRESHOLDS_PATH)
    rep = build_qa_report(
        image_path=img1,
        wardrobe_mode="nude_draped",
        thresholds=thresholds,
        thresholds_hash=thr_sha,
        metrics={
            "identity": MetricResult(name="identity", verdict="pass", value=0.48),
            "skin_hf": MetricResult(
                name="skin_hf",
                verdict="pass",
                value=52.0,
                details={"scale_factor": 1.0},
            ),
            "clothing_leak": MetricResult(name="clothing_leak", verdict="skip", value=None),
            "pose_adherence": MetricResult(name="pose_adherence", verdict="pass", value=0.11),
        },
    )
    write_versioned_qa_report(rep, run_dir / "0_pose_lock")

    # Legacy H6-style sidecar (LG-03: no schema_version, no run_id, name/facedetailer/source)
    legacy_dir = output_root / "hero_h6"
    legacy_dir.mkdir()
    h6_img = legacy_dir / "H6_outdoor.png"
    Image.new("RGB", (64, 96), (90, 80, 70)).save(h6_img)
    # SCRUBBED copy of a real H6 sidecar (real keys: checkpoint_unet, sampler.*, [name, strength]
    # LoRA pairs, facedetailer dict); prompt/mode/source text replaced by placeholders.
    shutil.copyfile(H6_FIXTURE, legacy_dir / "H6_outdoor.meta.json")

    # labels.jsonl (LG-07: duplicate with newer ts, unknown field, truncated line)
    sha1 = sha256_file(img1)
    (state_dir / "labels.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "image_sha256": sha1,
                        "rater": "ray",
                        "field": "identity_ok",
                        "ts": "2026-12-14T10:05:00Z",
                        "value": "n",
                    }
                ),
                json.dumps(
                    {
                        "image_sha256": sha1,
                        "rater": "ray",
                        "field": "identity_ok",
                        "ts": "2026-12-14T10:06:00Z",
                        "value": "y",
                    }
                ),
                json.dumps(
                    {
                        "image_sha256": sha1,
                        "rater": "ray",
                        "field": "custom_future_field",
                        "ts": "2026-12-14T10:06:30Z",
                        "value": "great",
                    }
                ),
                '{"truncated_line": ',
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # pod_sessions.jsonl (LG-08: out-of-order + terminal sticky + unknown_end session)
    sid1 = str(uuid.uuid4())
    sid2 = str(uuid.uuid4())
    (state_dir / "pod_sessions.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "seq": 2,
                        "session_id": sid1,
                        "pod_name": "mw-pod-1",
                        "state": "terminated",
                        "price_per_hr": 0.69,
                        "cap_usd": 5.0,
                        "created_at": "2026-12-14T09:00:00Z",
                        "ended_at": "2026-12-14T09:30:00Z",
                        "ended_at_source": "mac",
                        "ts": "2026-12-14T09:30:00Z",
                    }
                ),
                # Later out-of-order "ready" event after terminal must NOT overwrite terminated!
                json.dumps(
                    {
                        "seq": 3,
                        "session_id": sid1,
                        "pod_name": "mw-pod-1",
                        "state": "ready",
                        "ts": "2026-12-14T09:31:00Z",
                    }
                ),
                # Unknown-end session for contact sheet cost reporting
                json.dumps(
                    {
                        "seq": 1,
                        "session_id": sid2,
                        "pod_name": "mw-pod-unknown",
                        "state": "ready",
                        "price_per_hr": 0.79,
                        "cap_usd": 4.25,
                        "created_at": "2026-12-14T10:00:00Z",
                        "ended_at_source": "unknown",
                        "ts": "2026-12-14T10:00:00Z",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    return output_root, state_dir, db_path


# --- LG-01 & LG-02 & LG-11: Idempotency & Rebuild parity -------------------


def test_ingest_is_idempotent_and_rebuild_matches_incremental(tmp_path: Path) -> None:
    output_root, state_dir, db_path = _make_sample_tree(tmp_path)

    ingest(db_path, output_root=output_root, state_dir=state_dir, experiments_path=EXPERIMENTS_PATH)
    dump1 = _dump_tables(db_path)

    # Second ingest produces identical tables (LG-01).
    ingest(db_path, output_root=output_root, state_dir=state_dir, experiments_path=EXPERIMENTS_PATH)
    dump2 = _dump_tables(db_path)
    assert dump1 == dump2

    # Rebuild drops DB, preserves labels.jsonl & pod_sessions.jsonl, and produces identical dump (LG-02/07/11).
    labels_before = (state_dir / "labels.jsonl").read_text(encoding="utf-8")
    sessions_before = (state_dir / "pod_sessions.jsonl").read_text(encoding="utf-8")
    rebuild(
        db_path, output_root=output_root, state_dir=state_dir, experiments_path=EXPERIMENTS_PATH
    )
    dump3 = _dump_tables(db_path)
    assert dump1 == dump3
    assert (state_dir / "labels.jsonl").read_text(encoding="utf-8") == labels_before
    assert (state_dir / "pod_sessions.jsonl").read_text(encoding="utf-8") == sessions_before


# --- Generated columns non-NULL on H6 meta + user_version ------------------


def test_generated_columns_populated_on_h6_meta_and_user_version_set(tmp_path: Path) -> None:
    output_root, state_dir, db_path = _make_sample_tree(tmp_path)
    ingest(db_path, output_root=output_root, state_dir=state_dir, experiments_path=EXPERIMENTS_PATH)

    conn = open_ledger_reader(db_path)
    try:
        ver = conn.execute("PRAGMA user_version").fetchone()[0]
        assert ver == SCHEMA_VERSION

        # Every virtual generated column is non-NULL on the recipe row. The REAL H6 sidecar has
        # pulid 'OFF in Stage 2' and controlnet None, so those two are honestly NULL there.
        rows = conn.execute(
            "SELECT spec_origin, unet, denoise, steps, guidance, pulid_weight, "
            "controlnet_strength, face_detailer_denoise, patch_msd FROM stages"
        ).fetchall()
        assert len(rows) == 2
        by_origin = {r["spec_origin"]: r for r in rows}
        for col in (
            "unet",
            "denoise",
            "steps",
            "guidance",
            "pulid_weight",
            "controlnet_strength",
            "face_detailer_denoise",
            "patch_msd",
        ):
            assert by_origin["recipe"][col] is not None, f"{col} was NULL on the recipe row"
        legacy = by_origin["legacy"]
        for col in ("unet", "denoise", "steps", "guidance", "face_detailer_denoise", "patch_msd"):
            assert legacy[col] is not None, f"{col} was NULL on the real-shape H6 row"
        assert legacy["unet"] == "flux1-krea-dev_fp8_scaled.safetensors"
        assert legacy["steps"] == 20
        assert legacy["guidance"] == 2.5
        assert legacy["pulid_weight"] is None
        assert legacy["controlnet_strength"] is None

        # LG-07: v_labels_current picks latest ts ('y', not 'n').
        lbl = conn.execute(
            "SELECT value FROM v_labels_current WHERE field = 'identity_ok'"
        ).fetchone()
        assert lbl["value"] == "y"

        # LG-08: terminal state 'terminated' is sticky despite later 'ready' event.
        pod = conn.execute(
            "SELECT state, est_cost_usd FROM pod_sessions WHERE pod_name = 'mw-pod-1'"
        ).fetchone()
        assert pod["state"] == "terminated"
        assert pod["est_cost_usd"] is not None
    finally:
        conn.close()


# --- LG-04, LG-05, LG-10: Partial/corrupt sidecars, future schema, verify --


def test_partial_corrupt_sidecars_future_schema_and_verify(tmp_path: Path) -> None:
    output_root, state_dir, db_path = _make_sample_tree(tmp_path)

    # Corrupt/partial sidecars (LG-04) + future schema_version 2 (LG-05)
    bad_dir = output_root / "bad"
    bad_dir.mkdir()
    (bad_dir / "zero.meta.json").write_text("", encoding="utf-8")
    (bad_dir / "broken.meta.json").write_text("{not json", encoding="utf-8")
    (bad_dir / "list.meta.json").write_text("[1, 2, 3]", encoding="utf-8")
    (bad_dir / "future.meta.json").write_text(json.dumps({"schema_version": 2}), encoding="utf-8")

    ingest(db_path, output_root=output_root, state_dir=state_dir, experiments_path=EXPERIMENTS_PATH)
    rep = verify(db_path, output_root=output_root)
    codes = {iss["code"] for iss in rep.ingest_issues}
    assert "empty_json" in codes
    assert "bad_json" in codes
    assert "bad_json_type" in codes
    assert "unknown_schema_version" in codes

    # Modify a PNG after ingest -> verify detects hash mismatch (LG-10).
    h6_img = output_root / "hero_h6" / "H6_outdoor.png"
    Image.new("RGB", (64, 96), (255, 0, 0)).save(h6_img)
    rep2 = verify(db_path, output_root=output_root)
    assert not rep2.ok
    assert any("H6_outdoor.png" in m for m in rep2.hash_mismatches)

    # Delete a PNG -> verify detects missing file (LG-10).
    h6_img.unlink()
    rep3 = verify(db_path, output_root=output_root)
    assert any("H6_outdoor.png" in m for m in rep3.missing_files)


# --- Contact sheet: HTML escaping, HF grouping, pre-screen, unknown_end ----


def test_contact_sheet_escapes_vlm_notes_groups_hf_and_shows_unknown_end(tmp_path: Path) -> None:
    output_root, state_dir, db_path = _make_sample_tree(tmp_path)
    ingest(db_path, output_root=output_root, state_dir=state_dir, experiments_path=EXPERIMENTS_PATH)

    # Insert an adversarial XSS VLM note to verify HTML escaping (spec 5.6 / 5.8).
    conn = open_ledger_writer(db_path)
    try:
        sha = conn.execute(
            "SELECT image_sha256 FROM stages WHERE image_sha256 IS NOT NULL LIMIT 1"
        ).fetchone()[0]
        with write_transaction(conn):
            conn.execute(
                "INSERT INTO vision_critiques (image_sha256, model, prompt_sha256, created_at, result_json) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    sha,
                    "gemma4",
                    "b" * 64,
                    "2026-12-14T10:10:00Z",
                    json.dumps({"notes": "<script>alert('xss')</script>"}),
                ),
            )
    finally:
        conn.close()

    sheet_path = tmp_path / "sheet.html"
    render_contact_sheet(db_path, out_path=sheet_path, last_n=10)
    html_text = sheet_path.read_text(encoding="utf-8")

    assert "<script>" not in html_text
    assert "&lt;script&gt;alert(&#x27;xss&#x27;)&lt;/script&gt;" in html_text
    assert "scale_factor=1.0" in html_text
    assert "pre-screen not run" not in html_text  # a null pose_id is not "pre-screen not run"
    assert "mw-pod-unknown" in html_text
    assert "$4.25" in html_text


# --- Backup & CLI smoke ----------------------------------------------------


def test_backup_state_dir_and_ledger_cli(tmp_path: Path) -> None:
    output_root, state_dir, db_path = _make_sample_tree(tmp_path)
    archive = backup_state_dir(state_dir=state_dir)
    assert archive.exists()
    with tarfile.open(archive, "r:gz") as tar:
        names = set(tar.getnames())
    assert names == {"labels.jsonl", "pod_sessions.jsonl"}

    assert (
        ledger_cli.main(
            [
                "ingest",
                "--db",
                str(db_path),
                "--output-root",
                str(output_root),
                "--state-dir",
                str(state_dir),
                "--experiments",
                str(EXPERIMENTS_PATH),
            ]
        )
        == 0
    )
    assert (
        ledger_cli.main(["sheet", "--db", str(db_path), "--out", str(tmp_path / "cli_sheet.html")])
        == 0
    )
    assert (tmp_path / "cli_sheet.html").exists()

    # Read-only reader enforces query_only (cannot write).
    ro = open_ledger_reader(db_path)
    try:
        try:
            ro.execute("DELETE FROM images")
            raise AssertionError("read-only connection allowed DELETE")
        except sqlite3.OperationalError:
            pass
    finally:
        ro.close()
