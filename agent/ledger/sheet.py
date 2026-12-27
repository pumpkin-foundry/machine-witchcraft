"""HTML contact sheet renderer over the read-only experiment ledger (Inc 5, spec 5.8)."""

from __future__ import annotations

import html
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from agent.ledger.db import open_ledger_reader


def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _waived_invariants(stage_spec_json: object) -> list[str]:
    """Invariants waived by recipe overrides (GR-33), recorded in the stage spec JSON."""
    if not isinstance(stage_spec_json, str):
        return []
    try:
        spec = json.loads(stage_spec_json)
    except ValueError:
        return []
    waived = spec.get("waived_invariants") if isinstance(spec, dict) else None
    return [str(w) for w in waived] if isinstance(waived, list) else []


def _overall_cell(overall: object, metrics: dict[str, dict[str, Any]]) -> str:
    """A bare 'pass' built on uncalibrated metrics is advisory, not a verdict (VC-10)."""
    text = _esc(overall)
    if overall == "pass" and any(not m.get("calibrated") for m in metrics.values()):
        return f"{text} <span class='badge'>advisory/uncalibrated</span>"
    return text


def _metric_cell(metric: dict[str, Any]) -> str:
    """``value (verdict)``; uncalibrated metrics are greyed and badged (VC-10: advisory only)."""
    if not metric:
        return ""
    text = f"{_esc(metric.get('value'))} ({_esc(metric.get('verdict'))})"
    if metric.get("calibrated"):
        return text
    return f"<span class='uncal'>{text}</span> <span class='badge'>uncalibrated</span>"


def render_contact_sheet(
    db_path: Path,
    *,
    out_path: Path,
    last_n: int = 40,
    title: str = "Machine Witchcraft Contact Sheet",
) -> Path:
    """Snapshot recent stages, QA metrics, and unknown-end session costs; render escaped HTML."""
    conn = open_ledger_reader(db_path)
    try:
        stage_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT s.stage_id, s.run_id, s.stage_name, s.character_id, s.wardrobe_mode, "
                "s.pose_id, s.image_sha256, s.image_path, s.gpu_seconds, s.finished_at, "
                "s.stage_spec_json, "
                "em.experiment_id, em.arm, em.pair_key, "
                "q.qa_id, q.overall AS qa_overall "
                "FROM stages s "
                "LEFT JOIN experiment_members em ON em.stage_id = s.stage_id "
                "LEFT JOIN v_qa_current q ON q.image_sha256 = s.image_sha256 "
                "ORDER BY COALESCE(s.finished_at, '') DESC, s.stage_id DESC "
                "LIMIT ?",
                (last_n,),
            ).fetchall()
        ]

        qa_ids = [r["qa_id"] for r in stage_rows if r["qa_id"] is not None]
        metrics_by_qa: dict[int, dict[str, dict[str, Any]]] = defaultdict(dict)
        if qa_ids:
            placeholders = ",".join("?" for _ in qa_ids)
            for mr in conn.execute(
                f"SELECT qa_id, metric, value, verdict, calibrated, details_json FROM qa_metrics "  # noqa: S608
                f"WHERE qa_id IN ({placeholders})",
                qa_ids,
            ).fetchall():
                metrics_by_qa[int(mr["qa_id"])][str(mr["metric"])] = {
                    "value": mr["value"],
                    "verdict": mr["verdict"],
                    "calibrated": bool(mr["calibrated"]),
                    "details": json.loads(mr["details_json"]) if mr["details_json"] else {},
                }

        vlm_by_sha: dict[str, tuple[str, str, bool]] = {}
        shas = [r["image_sha256"] for r in stage_rows if r["image_sha256"] is not None]
        if shas:
            placeholders = ",".join("?" for _ in shas)
            for vr in conn.execute(
                f"SELECT image_sha256, model, calibrated, result_json FROM vision_critiques "  # noqa: S608
                f"WHERE image_sha256 IN ({placeholders})",
                shas,
            ).fetchall():
                res = json.loads(vr["result_json"])
                vlm_by_sha[str(vr["image_sha256"])] = (
                    str(vr["model"]),
                    str(res.get("notes", "")),
                    bool(vr["calibrated"]),
                )

        unknown_end_sessions = [
            dict(r)
            for r in conn.execute(
                "SELECT session_id, pod_name, state, created_at, cap_usd, ended_at_source "
                "FROM pod_sessions "
                "WHERE ended_at IS NULL OR ended_at_source = 'unknown' "
                "ORDER BY created_at DESC"
            ).fetchall()
        ]
    finally:
        # Close reader BEFORE rendering HTML so WAL checkpoints are never pinned (spec 5.8).
        conn.close()

    # Group rows by HF scale_factor bucket (spec 5.8).
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in stage_rows:
        qa_id = row["qa_id"]
        hf_info = metrics_by_qa.get(qa_id, {}).get("skin_hf") if qa_id is not None else None
        scale_val = (
            hf_info["details"].get("scale_factor") if hf_info and hf_info.get("details") else None
        )
        bucket_key = (
            f"scale_factor={scale_val}" if scale_val is not None else "scale_factor=unmeasured"
        )
        buckets[bucket_key].append(row)

    has_experiments = any(r.get("experiment_id") for r in stage_rows)

    parts: list[str] = [
        "<!doctype html>",
        "<html lang='en'><head><meta charset='utf-8'>",
        f"<title>{_esc(title)}</title>",
        "<style>"
        "body{font-family:system-ui,sans-serif;margin:20px;background:#111;color:#eee}"
        "table{border-collapse:collapse;width:100%;margin-bottom:24px}"
        "th,td{border:1px solid #333;padding:6px 8px;text-align:left;font-size:13px}"
        "th{background:#222}.warn{color:#f5c542}.fail{color:#ff6b6b}.pass{color:#51cf66}"
        ".uncal{color:#888;font-style:italic}"
        ".badge{display:inline-block;border:1px solid #666;border-radius:3px;padding:0 4px;"
        "margin-left:4px;font-size:11px;color:#aaa}"
        ".badge.waived{border-color:#f5c542;color:#f5c542}"
        "</style></head><body>",
        f"<h1>{_esc(title)}</h1>",
    ]

    for bucket_name in sorted(buckets.keys()):
        rows = buckets[bucket_name]
        parts.append(f"<h2>HF Group: {_esc(bucket_name)} ({len(rows)} renders)</h2>")
        parts.append("<table><thead><tr>")
        parts.append("<th>Stage</th><th>Mode</th><th>Pose</th>")
        if has_experiments:
            parts.append("<th>Experiment</th><th>Arm</th>")
        parts.append("<th>QA Overall</th><th>Identity</th><th>Skin HF</th><th>VLM Notes</th>")
        parts.append("</tr></thead><tbody>")

        for r in rows:
            qa_id = r["qa_id"]
            m_map = metrics_by_qa.get(qa_id, {}) if qa_id is not None else {}
            id_m = m_map.get("identity", {})
            hf_m = m_map.get("skin_hf", {})
            pose_m = m_map.get("pose_adherence", {})
            pose_cell = _esc(r["pose_id"]) if r.get("pose_id") else "&ndash;"
            if pose_m:
                pose_cell += f" <small>adherence: {_esc(pose_m.get('verdict'))}</small>"
            vlm = vlm_by_sha.get(r["image_sha256"] or "")
            vlm_note = ""
            if vlm is not None:
                vlm_model, vlm_text, vlm_calibrated = vlm
                badge = "" if vlm_calibrated else " <span class='badge'>uncalibrated</span>"
                css = "" if vlm_calibrated else " class='uncal'"
                vlm_note = f"<span{css}>{_esc(vlm_model)}: {_esc(vlm_text)}</span>{badge}"
            waived = _waived_invariants(r.get("stage_spec_json"))
            waived_badge = (
                f" <span class='badge waived'>waived: {_esc(', '.join(waived))}</span>"
                if waived
                else ""
            )

            parts.append("<tr>")
            parts.append(
                f"<td>{_esc(r['stage_name'])}{waived_badge}<br>"
                f"<small>{_esc(r['image_path'])}</small></td>"
            )
            parts.append(f"<td>{_esc(r['wardrobe_mode'])}</td>")
            parts.append(f"<td>{pose_cell}</td>")
            if has_experiments:
                parts.append(f"<td>{_esc(r.get('experiment_id'))}</td>")
                parts.append(f"<td>{_esc(r.get('arm'))}</td>")
            parts.append(f"<td>{_overall_cell(r.get('qa_overall'), m_map)}</td>")
            parts.append(f"<td>{_metric_cell(id_m)}</td>")
            parts.append(f"<td>{_metric_cell(hf_m)}</td>")
            parts.append(f"<td>{vlm_note}</td>")
            parts.append("</tr>")

        parts.append("</tbody></table>")

    if unknown_end_sessions:
        # A session with no recorded cap has an UNKNOWN worst case, never $0.
        caps = [s["cap_usd"] for s in unknown_end_sessions]
        worst_case = (
            "unknown" if any(c is None for c in caps) else f"${sum(float(c) for c in caps):.2f}"
        )
        parts.append(
            f"<h2>Unknown-End Pod Sessions ({len(unknown_end_sessions)}; "
            f"worst-case cap total: {worst_case})</h2>"
        )
        parts.append(
            "<table><thead><tr><th>Pod Name</th><th>State</th><th>Created</th>"
            "<th>Ended Source</th><th>Worst-Case Cap USD</th></tr></thead><tbody>"
        )
        for s in unknown_end_sessions:
            parts.append(
                f"<tr><td>{_esc(s['pod_name'])}</td><td>{_esc(s['state'])}</td>"
                f"<td>{_esc(s['created_at'])}</td><td>{_esc(s['ended_at_source'])}</td>"
                f"<td>{_esc(s['cap_usd']) if s['cap_usd'] is not None else 'unknown'}</td></tr>"
            )
        parts.append("</tbody></table>")

    parts.append("</body></html>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return out_path
