"""Idempotent ledger ingest, legacy adapter, rebuild, verify, and state backup (Inc 5, LG-01..13)."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import tarfile
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any

from PIL import Image

from agent.ledger.db import open_ledger_writer, write_transaction
from agent.qa.calibrate import default_state_dir, ensure_private_dir, read_text_nofollow
from agent.qa.evaluator import sha256_file
from agent.qa.vision import VISION_PROMPT_SHA256

logger = logging.getLogger(__name__)

NAMESPACE_MW_LEDGER = uuid.UUID("c1b9e8d2-5a41-4c2b-9f11-8e52a1b4c001")
_TERMINAL_POD_STATES = frozenset({"terminated", "failed"})
_VALID_MODES = frozenset({"clothed", "nude", "nude_draped"})
_CANONICAL_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
_RUN_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


@dataclass
class IngestStats:
    runs: int = 0
    stages: int = 0
    qa_reports: int = 0
    labels: int = 0
    pod_sessions: int = 0
    pod_events: int = 0
    experiments: int = 0
    issues: int = 0


@dataclass
class VerifyReport:
    ok: bool
    missing_files: list[str] = field(default_factory=list)
    hash_mismatches: list[str] = field(default_factory=list)
    ingest_issues: list[dict[str, Any]] = field(default_factory=list)


def _now_utc_z() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _line_ts(line_no: int) -> str:
    """Stand-in for a label with no timestamp: 1970 + line number microseconds, so file order
    decides (later line = later), never a content hash."""
    return (_EPOCH + timedelta(microseconds=line_no)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _fallback_ts(seed: str) -> str:
    """Deterministic stand-in for a MISSING timestamp: 1970 + (hash of ``seed`` mod ~31 years).

    Never the wall clock, so re-ingesting an unchanged file is byte-identical whatever the clock
    says; always far older than any real timestamp, so a real one always wins ``max(ts)``.
    """
    offset = int(hashlib.sha256(seed.encode("utf-8")).hexdigest()[:8], 16) % 1_000_000_000
    return (_EPOCH + timedelta(seconds=offset)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _normalize_ts(
    raw: str | None,
    *,
    conn: sqlite3.Connection,
    source_path: str,
    seed: str | None = None,
    micros: bool = False,
    fallback: str | None = None,
) -> str:
    """Normalise to UTC ``...Z``. ``micros`` keeps microseconds (label ordering); ``fallback``
    replaces the hash-derived stand-in for a missing/unparseable timestamp."""
    fallback_seed = seed if seed is not None else f"{source_path}|{raw}"
    fmt = "%Y-%m-%dT%H:%M:%S.%fZ" if micros else "%Y-%m-%dT%H:%M:%SZ"
    if not raw:
        return fallback if fallback is not None else _fallback_ts(fallback_seed)
    s = raw.strip()
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        _record_issue(conn, source_path, None, "bad_timestamp", f"unparseable ts: {raw!r}")
        return fallback if fallback is not None else _fallback_ts(fallback_seed)
    if dt.tzinfo is None:
        _record_issue(
            conn, source_path, None, "naive_timestamp", f"naive ts treated as UTC: {raw!r}"
        )
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).strftime(fmt)


_ISSUES_SEEN_SQL = (
    "CREATE TEMP TABLE IF NOT EXISTS _issues_seen ("
    "source_path TEXT NOT NULL, line_key INTEGER NOT NULL, code TEXT NOT NULL, "
    "PRIMARY KEY (source_path, line_key, code))"
)


def _record_issue(
    conn: sqlite3.Connection,
    source_path: str,
    line_no: int | None,
    code: str,
    detail: str,
) -> None:
    """Record an issue once per (path, line, code); the first-seen row (and time) is kept."""
    line_key = -1 if line_no is None else line_no
    conn.execute(_ISSUES_SEEN_SQL)
    conn.execute(
        "INSERT OR IGNORE INTO _issues_seen (source_path, line_key, code) VALUES (?, ?, ?)",
        (source_path, line_key, code),
    )
    conn.execute(
        "INSERT INTO ingest_issues (source_path, line_no, code, detail, seen_at) "
        "SELECT ?, ?, ?, ?, ? WHERE NOT EXISTS ("
        "SELECT 1 FROM ingest_issues WHERE source_path = ? AND COALESCE(line_no, -1) = ? "
        "AND code = ?)",
        (
            source_path,
            line_no,
            code,
            detail,
            # Deterministic: derived from the issue's identity, never the wall clock, so a
            # rebuild under a different clock is byte-identical.
            _fallback_ts(f"issue:{source_path}|{line_key}|{code}"),
            source_path,
            line_key,
            code,
        ),
    )


def _prune_resolved_issues(conn: sqlite3.Connection) -> None:
    """Drop issues this ingest did not reproduce (the file was fixed or removed)."""
    conn.execute(_ISSUES_SEEN_SQL)
    conn.execute(
        "DELETE FROM ingest_issues WHERE NOT EXISTS (SELECT 1 FROM _issues_seen s "
        "WHERE s.source_path = ingest_issues.source_path "
        "AND s.line_key = COALESCE(ingest_issues.line_no, -1) AND s.code = ingest_issues.code)"
    )


def _isolated(conn: sqlite3.Connection, source_path: str, fn: Callable[[], bool]) -> bool:
    """Run ``fn`` in a SAVEPOINT: one bad file rolls back alone and becomes an ingest_issue."""
    conn.execute("SAVEPOINT mw_file")
    try:
        ok = fn()
    except Exception as exc:  # noqa: BLE001
        conn.execute("ROLLBACK TO mw_file")
        conn.execute("RELEASE mw_file")
        logger.exception("ledger ingest: %s failed; rolled back this file only", source_path)
        _record_issue(conn, source_path, None, "ingest_error", f"{type(exc).__name__}: {exc}")
        return False
    conn.execute("RELEASE mw_file")
    return ok


def _ledger_run_id(raw: object) -> tuple[str, str | None] | None:
    """Map a sidecar run_id to the ledger key: ``(run_id, original_slug_or_None)``.

    A canonical lowercase UUID is kept verbatim. A safe slug (a named run) gets a deterministic
    uuid5 so the ``length(run_id) = 36`` CHECK holds; the slug is kept by the caller in the
    stored spec JSON. Anything else is rejected (None).
    """
    if not isinstance(raw, str):
        return None
    low = raw.strip().lower()
    if _CANONICAL_UUID_RE.match(low):
        return low, None
    if _RUN_SLUG_RE.match(raw.strip()) and ".." not in raw:
        return str(uuid.uuid5(NAMESPACE_MW_LEDGER, f"run:{low}")), raw.strip()
    return None


def _safe_rel_path(path: Path, root: Path) -> str | None:
    """Resolve ``path`` and verify it stays strictly inside ``root`` (LG-13)."""
    try:
        resolved_root = root.resolve()
        resolved = path.resolve()
        rel = resolved.relative_to(resolved_root)
    except ValueError:
        return None
    if ".." in rel.parts:
        return None
    return rel.as_posix()


def _ensure_image_row(
    conn: sqlite3.Connection,
    image_sha256: str,
    *,
    image_path: Path | None = None,
    path_hint: str | None = None,
) -> None:
    width: int | None = None
    height: int | None = None
    byte_size: int | None = None
    if image_path is not None and image_path.exists():
        byte_size = image_path.stat().st_size
        try:
            with Image.open(image_path) as im:
                width, height = im.size
        except OSError:
            width, height = None, None
    conn.execute(
        "INSERT INTO images (image_sha256, width, height, byte_size, path_hint) "
        "VALUES (?, ?, ?, ?, ?) "
        "ON CONFLICT(image_sha256) DO UPDATE SET "
        "width = COALESCE(excluded.width, images.width), "
        "height = COALESCE(excluded.height, images.height), "
        "byte_size = COALESCE(excluded.byte_size, images.byte_size), "
        "path_hint = COALESCE(excluded.path_hint, images.path_hint)",
        (image_sha256, width, height, byte_size, path_hint),
    )


def _ingest_experiments(conn: sqlite3.Connection, experiments_path: Path | None) -> int:
    if experiments_path is None or not experiments_path.exists():
        return 0
    raw = json.loads(experiments_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return 0
    count = 0
    for exp_id, exp in raw.items():
        if not isinstance(exp, dict):
            continue
        conn.execute(
            "INSERT INTO experiments (experiment_id, title, knob, hypothesis, status, decision) "
            "VALUES (?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(experiment_id) DO UPDATE SET "
            "title=excluded.title, knob=excluded.knob, hypothesis=excluded.hypothesis, "
            "status=excluded.status, decision=excluded.decision",
            (
                str(exp_id),
                str(exp.get("title", exp_id)),
                str(exp.get("knob", "")),
                exp.get("hypothesis"),
                str(exp.get("status", "open")),
                exp.get("decision"),
            ),
        )
        arms = exp.get("arms", {})
        if isinstance(arms, dict):
            for arm_name, arm_cfg in arms.items():
                desc = arm_cfg.get("description") if isinstance(arm_cfg, dict) else str(arm_cfg)
                is_base = 1 if (isinstance(arm_cfg, dict) and arm_cfg.get("is_baseline")) else 0
                conn.execute(
                    "INSERT INTO experiment_arms (experiment_id, arm, description, is_baseline) "
                    "VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(experiment_id, arm) DO UPDATE SET "
                    "description=excluded.description, is_baseline=excluded.is_baseline",
                    (str(exp_id), str(arm_name), desc, is_base),
                )
        count += 1
    return count


def _ingest_pod_sessions(conn: sqlite3.Connection, state_dir: Path) -> tuple[int, int]:
    """Fold ``pod_sessions.jsonl`` in timestamp order; terminal states are sticky (LG-08)."""
    jsonl_path = state_dir / "pod_sessions.jsonl"
    if not jsonl_path.exists() and not jsonl_path.is_symlink():
        return 0, 0
    pod_src = f"state/{jsonl_path.name}"
    try:
        pod_text = read_text_nofollow(jsonl_path)
    except OSError as exc:
        _record_issue(conn, pod_src, None, "unreadable_state_file", type(exc).__name__)
        return 0, 0

    parsed_events: list[tuple[str, int, str, dict[str, Any]]] = []
    for line_no, raw in enumerate(pod_text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            _record_issue(conn, pod_src, line_no, "bad_json", str(exc))
            continue
        if not isinstance(obj, dict) or "session_id" not in obj:
            _record_issue(conn, pod_src, line_no, "bad_pod_event", "missing session_id")
            continue
        canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"))
        ts = _normalize_ts(
            obj.get("ts") or obj.get("created_at"),
            conn=conn,
            source_path=pod_src,
            seed=f"pod:{canonical}",
        )
        parsed_events.append((ts, int(obj.get("seq", line_no)), _sha256_text(canonical), obj))

    parsed_events.sort(key=lambda item: (item[0], item[1]))
    sessions_seen: set[str] = set()
    events_inserted = 0

    for ts, _seq, event_key, obj in parsed_events:
        sid = str(obj["session_id"]).lower()
        if len(sid) != 36:
            _record_issue(conn, pod_src, None, "bad_session_id", f"non-uuid: {sid!r}")
            continue
        pod_name = str(obj.get("pod_name") or f"pod-{sid[:8]}")
        new_state = str(obj.get("state") or "creating")

        existing = conn.execute(
            "SELECT state, created_at, ready_at, ended_at, ended_at_source, billed_usd "
            "FROM pod_sessions WHERE session_id = ?",
            (sid,),
        ).fetchone()

        if existing is None:
            created_at = _normalize_ts(obj.get("created_at") or ts, conn=conn, source_path=pod_src)
            ended_at = (
                _normalize_ts(obj.get("ended_at"), conn=conn, source_path=pod_src)
                if obj.get("ended_at")
                else None
            )
            if ended_at is not None and ended_at < created_at:
                ended_at = created_at
            conn.execute(
                "INSERT INTO pod_sessions (session_id, pod_name, pod_id, state, gpu_type_id, "
                "datacenter_id, image_ref, price_per_hr, cap_usd, created_at, ready_at, "
                "ended_at, end_reason, ended_at_source, billed_usd) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    sid,
                    pod_name,
                    obj.get("pod_id"),
                    new_state,
                    obj.get("gpu_type_id"),
                    obj.get("datacenter_id"),
                    obj.get("image_ref"),
                    obj.get("price_per_hr"),
                    obj.get("cap_usd"),
                    created_at,
                    obj.get("ready_at"),
                    ended_at,
                    obj.get("end_reason"),
                    str(obj.get("ended_at_source") or "unknown"),
                    obj.get("billed_usd"),
                ),
            )
        else:
            # Terminal state is sticky (LG-08).
            final_state = (
                existing["state"] if existing["state"] in _TERMINAL_POD_STATES else new_state
            )
            ended_at = (
                _normalize_ts(obj.get("ended_at"), conn=conn, source_path=pod_src)
                if obj.get("ended_at")
                else existing["ended_at"]
            )
            if ended_at is not None and ended_at < existing["created_at"]:
                ended_at = existing["created_at"]
            conn.execute(
                "UPDATE pod_sessions SET state = ?, pod_id = COALESCE(?, pod_id), "
                "ready_at = COALESCE(?, ready_at), ended_at = COALESCE(?, ended_at), "
                "end_reason = COALESCE(?, end_reason), "
                "ended_at_source = COALESCE(?, ended_at_source), "
                "billed_usd = COALESCE(?, billed_usd) WHERE session_id = ?",
                (
                    final_state,
                    obj.get("pod_id"),
                    obj.get("ready_at"),
                    ended_at,
                    obj.get("end_reason"),
                    obj.get("ended_at_source"),
                    obj.get("billed_usd"),
                    sid,
                ),
            )
        sessions_seen.add(sid)

        kind = str(obj.get("kind") or new_state)
        cur = conn.execute(
            "INSERT OR IGNORE INTO pod_events (event_key, session_id, ts, kind, detail_json) "
            "VALUES (?, ?, ?, ?, ?)",
            (event_key, sid, ts, kind, json.dumps(obj, sort_keys=True)),
        )
        if cur.rowcount:
            events_inserted += 1

    return len(sessions_seen), events_inserted


# Lines are processed in file order, so on an exact (image, rater, field, ts) collision the
# LAST line wins - the same rule qa_cli's load_labels uses (append-only file = chronological).
_LABEL_UPSERT_SQL = (
    "INSERT INTO labels (image_sha256, rater, field, ts, value, path_hint) "
    "VALUES (?, ?, ?, ?, ?, ?) "
    "ON CONFLICT(image_sha256, rater, field, ts) DO UPDATE SET "
    "value=excluded.value, path_hint=excluded.path_hint"
)


def _ingest_labels(conn: sqlite3.Connection, state_dir: Path) -> int:
    """Ingest ``labels.jsonl`` read-only; skips truncated lines, stores unknown fields (LG-07)."""
    jsonl_path = state_dir / "labels.jsonl"
    if not jsonl_path.exists() and not jsonl_path.is_symlink():
        return 0
    lbl_src = f"state/{jsonl_path.name}"
    try:
        labels_text = read_text_nofollow(jsonl_path)
    except OSError as exc:  # includes ELOOP: a symlinked labels file is refused
        _record_issue(conn, lbl_src, None, "unreadable_state_file", type(exc).__name__)
        return 0

    inserted = 0
    known_label_fields = (
        "identity_ok",
        "face_pasted",
        "skin",
        "underwear_or_clothing_leak",
        "pose_followed",
        "mask_ok",
        "preset_winner",
    )
    for line_no, raw in enumerate(labels_text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            _record_issue(conn, lbl_src, line_no, "bad_json", str(exc))
            continue
        if not isinstance(obj, dict):
            _record_issue(conn, lbl_src, line_no, "bad_label_type", "expected JSON object")
            continue

        sha = obj.get("image_sha256")
        if not isinstance(sha, str) or len(sha) != 64:
            _record_issue(conn, lbl_src, line_no, "bad_image_sha256", f"sha={sha!r}")
            continue
        _ensure_image_row(conn, sha, path_hint=obj.get("image_path") or obj.get("path_hint"))

        rater = str(obj.get("rater") or "ray")
        ts = _normalize_ts(
            obj.get("ts") or obj.get("labelled_at"),
            conn=conn,
            source_path=lbl_src,
            seed=f"label:{json.dumps(obj, sort_keys=True, separators=(',', ':'))}",
            micros=True,
            fallback=_line_ts(line_no),
        )
        path_hint = obj.get("image_path") or obj.get("path_hint")

        # Format A: explicit EAV row {image_sha256, rater, field, ts, value}
        if "field" in obj:
            fld = str(obj["field"])
            if fld not in known_label_fields:
                _record_issue(conn, lbl_src, line_no, "unknown_label_field", fld)
            val = None if obj.get("value") is None else str(obj["value"])
            cur = conn.execute(_LABEL_UPSERT_SQL, (sha, rater, fld, ts, val, path_hint))
            inserted += cur.rowcount
            continue

        # Format B: HumanLabel record from qa_cli.py
        meta_keys = {
            "image_sha256",
            "image_path",
            "path_hint",
            "labelled_at",
            "ts",
            "rater",
            "notes",
        }
        for key, val in obj.items():
            if key in meta_keys or val is None:
                continue
            if key not in known_label_fields:
                _record_issue(conn, lbl_src, line_no, "unknown_label_field", key)
            cur = conn.execute(_LABEL_UPSERT_SQL, (sha, rater, str(key), ts, str(val), path_hint))
            inserted += cur.rowcount

    return inserted


def _normalize_legacy_stage_spec(meta: dict[str, Any]) -> dict[str, Any]:
    """Normalize legacy H5/H6 ad-hoc meta dicts into StageSpec-compatible JSON (LG-03)."""
    fd_raw = meta.get("facedetailer") or meta.get("face_detailer")
    fd: dict[str, Any] | None = None
    if isinstance(fd_raw, dict):
        fd = fd_raw
    elif isinstance(fd_raw, (int, float)):
        fd = {"denoise": float(fd_raw)}

    pulid_raw = meta.get("pulid")
    pulid: dict[str, Any] | None = None
    if isinstance(pulid_raw, dict):
        pulid = pulid_raw
    elif isinstance(pulid_raw, (int, float)):
        pulid = {"weight": float(pulid_raw)}

    cn_raw = meta.get("controlnet")
    cn: dict[str, Any] | None = None
    if isinstance(cn_raw, dict):
        cn = cn_raw
    elif isinstance(cn_raw, (int, float)):
        cn = {"strength": float(cn_raw)}

    sampler_raw = meta.get("sampler")
    sampler_in: dict[str, Any] = sampler_raw if isinstance(sampler_raw, dict) else {}
    steps = sampler_in.get("steps", meta.get("steps"))
    guidance = next(
        (
            v
            for v in (
                sampler_in.get("flux_guidance"),
                sampler_in.get("guidance"),
                meta.get("cfg"),
                meta.get("guidance"),
            )
            if v is not None
        ),
        None,
    )
    sampler: dict[str, Any] = {"steps": steps, "guidance": guidance}
    if sampler_in.get("name") is not None:
        sampler["sampler_name"] = sampler_in["name"]
    if sampler_in.get("scheduler") is not None:
        sampler["scheduler"] = sampler_in["scheduler"]

    return {
        # Real H5/H6 sidecars use 'checkpoint_unet'; older/hand-written ones 'unet' or 'model'.
        "unet": meta.get("checkpoint_unet") or meta.get("unet") or meta.get("model"),
        "denoise": meta.get("denoise"),
        "sampler": sampler,
        "pulid": pulid,
        "controlnet": cn,
        "face_detailer": fd,
        "patch_model_sampling_dims": 1 if meta.get("patch_model_sampling_dims") else 0,
        "body_loras": _coerce_loras(meta.get("body_loras")),
        # A FaceDetailer recorded as 'SKIPPED ...' never ran: its LoRAs were not applied.
        "face_loras": []
        if _facedetailer_skipped(fd_raw)
        else _coerce_loras(meta.get("face_loras")),
    }


def _facedetailer_skipped(raw: object) -> bool:
    return isinstance(raw, str) and raw.strip().upper().startswith("SKIPPED")


def _coerce_loras(raw: object) -> list[dict[str, Any]]:
    """Normalise LoRA entries: ``{lora_name, lora_strength}`` dicts or real ``[name, strength]`` pairs."""
    out: list[dict[str, Any]] = []
    if not isinstance(raw, list):
        return out
    for entry in raw:
        name: object = None
        strength: object = None
        if isinstance(entry, dict):
            name = entry.get("lora_name") or entry.get("name")
            strength = entry.get("lora_strength", entry.get("strength"))
        elif isinstance(entry, (list, tuple)) and entry and isinstance(entry[0], str):
            name = entry[0]
            strength = entry[1] if len(entry) > 1 else None
        if not name:
            continue
        numeric = isinstance(strength, (int, float)) and not isinstance(strength, bool)
        out.append({"lora_name": str(name), "lora_strength": float(strength) if numeric else 1.0})  # type: ignore[arg-type]
    return out


def _ingest_meta_file(
    conn: sqlite3.Connection,
    meta_path: Path,
    output_root: Path,
    legacy_map: dict[str, dict[str, Any]],
) -> bool:
    rel_meta = _safe_rel_path(meta_path, output_root)
    if rel_meta is None:
        _record_issue(
            conn, f"outside/{meta_path.name}", None, "path_traversal", "meta outside output_root"
        )
        return False

    raw_bytes = meta_path.read_bytes()
    if not raw_bytes.strip():
        _record_issue(conn, rel_meta, None, "empty_json", "zero-byte meta.json")
        return False
    source_meta_sha = hashlib.sha256(raw_bytes).hexdigest()

    try:
        meta = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        _record_issue(conn, rel_meta, None, "bad_json", str(exc))
        return False
    if not isinstance(meta, dict):
        _record_issue(
            conn, rel_meta, None, "bad_json_type", f"expected dict, got {type(meta).__name__}"
        )
        return False

    schema_ver = meta.get("schema_version")
    if schema_ver is not None and (not isinstance(schema_ver, int) or schema_ver > 1):
        _record_issue(
            conn, rel_meta, None, "unknown_schema_version", f"schema_version={schema_ver!r}"
        )
        return False

    # Locate paired PNG if present.
    stem = meta_path.name.removesuffix(".meta.json")
    png_path = meta_path.parent / f"{stem}.png"
    img_sha: str | None = None
    rel_img: str | None = None
    if png_path.exists():
        rel_img = _safe_rel_path(png_path, output_root)
        if rel_img is not None:
            img_sha = sha256_file(png_path)
            _ensure_image_row(conn, img_sha, image_path=png_path, path_hint=rel_img)
    else:
        _record_issue(conn, rel_meta, None, "missing_png", f"expected {png_path.name}")

    is_legacy = schema_ver is None or "run_id" not in meta
    if is_legacy:
        spec_origin = "legacy"
        stage_spec = _normalize_legacy_stage_spec(meta)
        seed_key = f"{rel_meta}:{img_sha or source_meta_sha}"
        stage_id = str(uuid.uuid5(NAMESPACE_MW_LEDGER, seed_key))
        run_id = None
        stage_index = int(meta.get("stage_index", meta.get("stage", 0)) or 0)
        stage_name = str(meta.get("stage_name") or ("pose_lock" if stage_index <= 1 else "refine"))
        # 'source' is prompt provenance on real stage-1 sidecars too; the kind comes from the
        # recorded mode ('img2img from ...' / 'fresh txt2img ...') or a partial denoise.
        legacy_mode = meta.get("mode")
        legacy_denoise = meta.get("denoise")
        is_img2img = (isinstance(legacy_mode, str) and legacy_mode.startswith("img2img")) or (
            isinstance(legacy_denoise, (int, float))
            and not isinstance(legacy_denoise, bool)
            and legacy_denoise < 1.0
        )
        kind = "img2img" if is_img2img else "txt2img"
        mapped = legacy_map.get(rel_meta) or (legacy_map.get(rel_img) if rel_img else None) or {}
        wardrobe_mode = mapped.get("wardrobe_mode")
        if wardrobe_mode not in _VALID_MODES:
            wardrobe_mode = None
        pose_id = mapped.get("pose_id")
        character_id = meta.get("character_id") or mapped.get("character_id")
    else:
        spec_origin = "recipe"
        raw_spec = meta.get("stage_spec")
        stage_spec = raw_spec if isinstance(raw_spec, dict) else {}
        stage_id = str(
            meta.get("stage_id") or uuid.uuid5(NAMESPACE_MW_LEDGER, f"{rel_meta}:{source_meta_sha}")
        ).lower()
        run_id = None
        if meta.get("run_id"):
            mapped_run = _ledger_run_id(meta["run_id"])
            if mapped_run is None:
                _record_issue(
                    conn, rel_meta, None, "bad_run_id", f"unusable run_id {meta['run_id']!r}"
                )
                return False
            run_id, run_slug = mapped_run
            stage_spec = dict(stage_spec)
            if run_slug is not None:
                stage_spec["run_slug"] = run_slug
            for extra_key in ("waived_invariants", "overrides"):
                if meta.get(extra_key):
                    stage_spec[extra_key] = meta[extra_key]
        stage_index = int(meta.get("stage_index", 0))
        stage_name = str(meta.get("stage_name") or "base")
        kind = str(
            meta.get("kind")
            or ("img2img" if stage_spec.get("denoise") not in (None, 1.0) else "txt2img")
        )
        wardrobe_mode = (
            meta.get("wardrobe_mode") if meta.get("wardrobe_mode") in _VALID_MODES else None
        )
        pose_id = meta.get("pose_id")
        character_id = meta.get("character_id")

    state = "downloaded" if img_sha is not None else str(meta.get("state") or "failed")
    if state in ("downloaded", "qa_done") and img_sha is None:
        state = "failed"

    started_at = (
        _normalize_ts(meta.get("started_at"), conn=conn, source_path=rel_meta)
        if meta.get("started_at")
        else None
    )
    finished_at = (
        _normalize_ts(meta.get("finished_at"), conn=conn, source_path=rel_meta)
        if meta.get("finished_at")
        else None
    )
    if started_at and finished_at and finished_at < started_at:
        finished_at = started_at

    conn.execute(
        "INSERT INTO stages (stage_id, run_id, stage_index, stage_name, attempt, kind, "
        "state, seed, character_id, wardrobe_mode, pose_id, scene_group, image_sha256, "
        "image_path, meta_path, stage_spec_json, spec_origin, meta_schema_version, "
        "gpu_seconds, started_at, finished_at, source_meta_sha256) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(stage_id) DO UPDATE SET "
        "image_sha256=excluded.image_sha256, image_path=excluded.image_path, "
        "stage_spec_json=excluded.stage_spec_json, source_meta_sha256=excluded.source_meta_sha256, "
        "wardrobe_mode=excluded.wardrobe_mode, pose_id=excluded.pose_id",
        (
            stage_id,
            run_id,
            stage_index,
            stage_name,
            int(meta.get("attempt", 1)),
            kind,
            state,
            meta.get("seed"),
            character_id,
            wardrobe_mode,
            pose_id,
            meta_path.parent.name,
            img_sha,
            rel_img,
            rel_meta,
            json.dumps(stage_spec, sort_keys=True),
            spec_origin,
            schema_ver,
            meta.get("gpu_seconds"),
            started_at,
            finished_at,
            source_meta_sha,
        ),
    )

    # Ingest LoRA rows cleanly (dict entries or the real H5/H6 [name, strength] pairs).
    conn.execute("DELETE FROM stage_loras WHERE stage_id = ?", (stage_id,))
    fd_spec = stage_spec.get("face_detailer")
    face_raw = stage_spec.get("face_loras") or (
        fd_spec.get("loras") if isinstance(fd_spec, dict) else None
    )
    for path_kind, raw_loras in (("body", stage_spec.get("body_loras")), ("face", face_raw)):
        for pos, entry in enumerate(_coerce_loras(raw_loras)):
            conn.execute(
                "INSERT INTO stage_loras (stage_id, path_kind, position, lora_name, strength) "
                "VALUES (?, ?, ?, ?, ?)",
                (stage_id, path_kind, pos, entry["lora_name"], entry["lora_strength"]),
            )
    return True


def _ingest_qa_file(conn: sqlite3.Connection, qa_path: Path, output_root: Path) -> bool:
    rel_qa = _safe_rel_path(qa_path, output_root)
    if rel_qa is None:
        return False
    raw_bytes = qa_path.read_bytes()
    if not raw_bytes.strip():
        _record_issue(conn, rel_qa, None, "empty_json", "zero-byte qa.json")
        return False
    try:
        obj = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        _record_issue(conn, rel_qa, None, "bad_json", str(exc))
        return False
    if not isinstance(obj, dict):
        _record_issue(conn, rel_qa, None, "bad_json_type", "expected dict")
        return False

    img_sha = obj.get("image_sha256")
    thr_sha = obj.get("thresholds_sha256")
    ev_ver = obj.get("evaluator_version")
    overall = obj.get("overall")
    if (
        not isinstance(img_sha, str)
        or len(img_sha) != 64
        or not isinstance(thr_sha, str)
        or len(thr_sha) != 64
        or not isinstance(ev_ver, str)
        or overall not in ("pass", "warn", "fail", "incomplete")
    ):
        _record_issue(conn, rel_qa, None, "bad_qa_schema", "missing required qa fields")
        return False

    _ensure_image_row(conn, img_sha, path_hint=obj.get("image_path"))
    mode = obj.get("wardrobe_mode") if obj.get("wardrobe_mode") in _VALID_MODES else None
    computed_at = _normalize_ts(
        obj.get("computed_at"),
        conn=conn,
        source_path=rel_qa,
        seed=f"qa:{img_sha}:{ev_ver}:{thr_sha}",
    )
    errors_json = json.dumps(obj.get("errors") or [])

    conn.execute(
        "INSERT INTO qa_reports (image_sha256, evaluator_version, thresholds_sha256, "
        "wardrobe_mode, overall, computed_at, errors_json, source_path) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(image_sha256, evaluator_version, thresholds_sha256) DO UPDATE SET "
        "overall=excluded.overall, errors_json=excluded.errors_json, "
        "computed_at=excluded.computed_at, source_path=excluded.source_path",
        (img_sha, ev_ver, thr_sha, mode, overall, computed_at, errors_json, rel_qa),
    )
    row = conn.execute(
        "SELECT qa_id FROM qa_reports WHERE image_sha256=? AND evaluator_version=? AND thresholds_sha256=?",
        (img_sha, ev_ver, thr_sha),
    ).fetchone()
    assert row is not None
    qa_id = int(row["qa_id"])

    metrics = obj.get("metrics") or {}
    if isinstance(metrics, dict):
        for metric_name, m in metrics.items():
            if not isinstance(m, dict):
                continue
            verdict = str(m.get("verdict", "error"))
            gating = 1 if m.get("gating") else 0
            calibrated = 1 if m.get("calibrated") else 0
            val = m.get("value")
            # Enforce DB CHECK: only calibrated+gating may carry 'fail', and non-skip/error must have value.
            if verdict == "fail" and not (gating and calibrated):
                verdict = "warn"
            if verdict not in ("skip", "error") and val is None:
                verdict = "error"
            details_raw = m.get("details")
            details: dict[str, Any] = details_raw if isinstance(details_raw, dict) else {}
            band = details.get("band")
            conn.execute(
                "INSERT INTO qa_metrics (qa_id, metric, value, verdict, gating, calibrated, "
                "band_json, details_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(qa_id, metric) DO UPDATE SET "
                "value=excluded.value, verdict=excluded.verdict, gating=excluded.gating, "
                "calibrated=excluded.calibrated, details_json=excluded.details_json",
                (
                    qa_id,
                    str(metric_name),
                    float(val) if val is not None else None,
                    verdict,
                    gating,
                    calibrated,
                    json.dumps(band) if band is not None else None,
                    json.dumps(details, sort_keys=True),
                ),
            )
    _ingest_vlm(conn, obj.get("vlm"), img_sha=img_sha, computed_at=computed_at, rel_qa=rel_qa)
    return True


_VLM_RESULT_KEYS = (
    "face_looks_pasted_or_mismatched",
    "skin_plastic_1_to_10",
    "hands_defective",
    "body_matches_brief",
    "clothing_artifact",
    "notes",
)


def _ingest_vlm(
    conn: sqlite3.Connection,
    vlm: object,
    *,
    img_sha: str,
    computed_at: str,
    rel_qa: str,
) -> None:
    """Fold a report's advisory ``vlm`` block into ``vision_critiques`` (never calibrated)."""
    if vlm is None:
        return
    if not isinstance(vlm, dict):
        _record_issue(conn, rel_qa, None, "bad_vlm", "vlm block is not an object")
        return
    model = vlm.get("model")
    if vlm.get("errors") or not isinstance(model, str) or not model:
        return  # a failed critique, or one with no model id, has nothing to record
    prompt_sha = vlm.get("prompt_sha256")
    if not isinstance(prompt_sha, str) or len(prompt_sha) != 64:
        prompt_sha = VISION_PROMPT_SHA256
    result = {k: vlm[k] for k in _VLM_RESULT_KEYS if k in vlm}
    conn.execute(
        "INSERT INTO vision_critiques (image_sha256, model, prompt_sha256, created_at, "
        "calibrated, result_json) VALUES (?, ?, ?, ?, 0, ?) "
        "ON CONFLICT(image_sha256, model, prompt_sha256) DO UPDATE SET "
        "created_at=excluded.created_at, result_json=excluded.result_json",
        (img_sha, model, prompt_sha, computed_at, json.dumps(result, sort_keys=True)),
    )


def ingest(
    db_path: Path,
    *,
    output_root: Path,
    state_dir: Path | None = None,
    experiments_path: Path | None = None,
    legacy_map_path: Path | None = None,
) -> IngestStats:
    """Idempotently ingest sidecars, experiments, labels.jsonl, and pod_sessions.jsonl."""
    s_dir = state_dir if state_dir is not None else default_state_dir()
    legacy_map: dict[str, dict[str, Any]] = {}
    if legacy_map_path is not None and legacy_map_path.exists():
        raw_map = json.loads(legacy_map_path.read_text(encoding="utf-8"))
        if isinstance(raw_map, dict) and isinstance(raw_map.get("entries"), dict):
            legacy_map = raw_map["entries"]

    stats = IngestStats()
    conn = open_ledger_writer(db_path)
    try:
        with write_transaction(conn):
            conn.execute(_ISSUES_SEEN_SQL)
            conn.execute("DELETE FROM _issues_seen")
            exp_ok = [0]

            def _experiments() -> bool:
                exp_ok[0] = _ingest_experiments(conn, experiments_path)
                return True

            _isolated(
                conn,
                f"config/{experiments_path.name if experiments_path else 'experiments'}",
                _experiments,
            )
            stats.experiments = exp_ok[0]

            pod_counts = [(0, 0)]

            def _pods() -> bool:
                pod_counts[0] = _ingest_pod_sessions(conn, s_dir)
                return True

            _isolated(conn, "state/pod_sessions.jsonl", _pods)
            stats.pod_sessions, stats.pod_events = pod_counts[0]

            label_count = [0]

            def _labels() -> bool:
                label_count[0] = _ingest_labels(conn, s_dir)
                return True

            _isolated(conn, "state/labels.jsonl", _labels)
            stats.labels = label_count[0]

            if output_root.exists():
                for run_file in sorted(output_root.rglob("run.json")):
                    rel_run = _safe_rel_path(run_file, output_root)
                    if rel_run is None:
                        continue
                    if _isolated(conn, rel_run, partial(_ingest_run_file, conn, run_file, rel_run)):
                        stats.runs += 1

                for meta_file in sorted(output_root.rglob("*.meta.json")):
                    rel_meta = _safe_rel_path(meta_file, output_root) or f"outside/{meta_file.name}"
                    if _isolated(
                        conn,
                        rel_meta,
                        partial(_ingest_meta_file, conn, meta_file, output_root, legacy_map),
                    ):
                        stats.stages += 1

                for qa_file in sorted(output_root.rglob("*.qa*.json")):
                    rel_qa = _safe_rel_path(qa_file, output_root) or f"outside/{qa_file.name}"
                    if _isolated(
                        conn, rel_qa, partial(_ingest_qa_file, conn, qa_file, output_root)
                    ):
                        stats.qa_reports += 1

                # Register orphan PNGs (LG-04) without crashing.
                for png_file in sorted(output_root.rglob("*.png")):
                    rel_png = _safe_rel_path(png_file, output_root)
                    if rel_png is None:
                        continue
                    _isolated(conn, rel_png, partial(_register_png, conn, png_file, rel_png))

            _prune_resolved_issues(conn)
            issue_row = conn.execute("SELECT count(*) FROM ingest_issues").fetchone()
            stats.issues = int(issue_row[0]) if issue_row else 0
    finally:
        conn.close()
    return stats


def _register_png(conn: sqlite3.Connection, png_file: Path, rel_png: str) -> bool:
    _ensure_image_row(conn, sha256_file(png_file), image_path=png_file, path_hint=rel_png)
    return True


def _ingest_run_file(conn: sqlite3.Connection, run_file: Path, rel_run: str) -> bool:
    """Ingest one ``run.json``; True when a ``runs`` row was written."""
    try:
        obj = json.loads(run_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        _record_issue(conn, rel_run, None, "bad_json", str(exc))
        return False
    if not isinstance(obj, dict) or not obj.get("run_id"):
        _record_issue(conn, rel_run, None, "bad_run_json", "missing run_id")
        return False
    mapped = _ledger_run_id(obj["run_id"])
    if mapped is None:
        _record_issue(conn, rel_run, None, "bad_run_id", f"unusable run_id {obj['run_id']!r}")
        return False
    run_id, _slug = mapped
    mode = obj.get("wardrobe_mode", "clothed")
    if mode not in _VALID_MODES:
        mode = "clothed"
    conn.execute(
        "INSERT INTO runs (run_id, recipe_name, recipe_sha256, character_id, "
        "wardrobe_mode, git_commit, git_dirty, created_at, status, overrides_json) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(run_id) DO UPDATE SET status=excluded.status",
        (
            run_id,
            str(obj.get("recipe_name", "unknown")),
            str(obj.get("recipe_sha256", "0" * 64)),
            str(obj.get("character_id", "unknown")),
            mode,
            obj.get("git_commit"),
            1 if obj.get("git_dirty") else 0,
            _normalize_ts(
                obj.get("created_at"), conn=conn, source_path=rel_run, seed=f"run:{rel_run}"
            ),
            "aborted"
            if obj.get("status") == "interrupted"  # the ledger CHECK has no 'interrupted'
            else str(obj.get("status", "completed")),
            json.dumps(obj.get("overrides") or []),
        ),
    )
    return True


def rebuild(
    db_path: Path,
    *,
    output_root: Path,
    state_dir: Path | None = None,
    experiments_path: Path | None = None,
    legacy_map_path: Path | None = None,
) -> IngestStats:
    """Drop ``ledger.db`` (and WAL/SHM) and rebuild from files. Never touches state JSONLs (LG-07)."""
    for suffix in ("", "-wal", "-shm"):
        p = Path(f"{db_path}{suffix}")
        if p.exists():
            p.unlink()
    return ingest(
        db_path,
        output_root=output_root,
        state_dir=state_dir,
        experiments_path=experiments_path,
        legacy_map_path=legacy_map_path,
    )


def verify(db_path: Path, *, output_root: Path) -> VerifyReport:
    """Verify ledger image hashes on disk and report any recorded ingest issues (LG-10)."""
    conn = open_ledger_writer(db_path)
    try:
        missing: list[str] = []
        mismatches: list[str] = []

        rows = conn.execute(
            "SELECT image_sha256, image_path FROM stages WHERE image_path IS NOT NULL"
        ).fetchall()
        for row in rows:
            rel = str(row["image_path"])
            full = output_root / rel
            if not full.exists():
                missing.append(rel)
            else:
                actual = sha256_file(full)
                if actual != row["image_sha256"]:
                    mismatches.append(
                        f"{rel}: expected {row['image_sha256'][:12]}, got {actual[:12]}"
                    )

        issues = [
            dict(r)
            for r in conn.execute(
                "SELECT source_path, line_no, code, detail, seen_at FROM ingest_issues ORDER BY issue_id"
            ).fetchall()
        ]
    finally:
        conn.close()

    ok = not missing and not mismatches and not issues
    return VerifyReport(
        ok=ok,
        missing_files=missing,
        hash_mismatches=mismatches,
        ingest_issues=issues,
    )


def backup_state_dir(*, state_dir: Path | None = None) -> Path:
    """Copy non-derivable state files to ``<state_dir>/backups/mw_state_<ts>.tar.gz`` (B4).

    The archive is UNENCRYPTED, so it is created 0600 inside a 0700 directory. This function
    only writes locally; it never uploads anything (an encrypted off-machine copy is a
    deliberate manual step).
    """
    base = state_dir if state_dir is not None else default_state_dir()
    backups_dir = base / "backups"
    ensure_private_dir(backups_dir)
    for fname in ("labels.jsonl", "pod_sessions.jsonl"):
        if (base / fname).is_symlink():
            raise OSError(f"refusing to archive symlinked state file {base / fname}")
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_path = backups_dir / f"mw_state_{ts}.tar.gz"
    fd = -1
    for attempt in range(1, 1000):
        try:
            fd = os.open(out_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            break
        except FileExistsError:
            out_path = backups_dir / f"mw_state_{ts}_{attempt}.tar.gz"
    if fd < 0:
        raise FileExistsError(f"could not allocate a unique backup name for {ts}")
    with os.fdopen(fd, "wb") as raw, tarfile.open(fileobj=raw, mode="w:gz") as tar:
        for fname in ("labels.jsonl", "pod_sessions.jsonl"):
            fp = base / fname
            if fp.exists():
                tar.add(fp, arcname=fname)
    return out_path
