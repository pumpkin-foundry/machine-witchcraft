"""CLI for Machine Witchcraft QA: ``evaluate``, ``label``, and ``calibrate`` (Inc 4)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from agent.qa import (
    DEFAULT_THRESHOLDS_PATH,
    HumanLabel,
    QAReport,
    SkeletonSpec,
    append_label,
    load_labels,
    load_thresholds,
    propose_calibration,
    screen_skeleton,
    sha256_file,
    write_versioned_qa_report,
)
from agent.qa.run import evaluate_image, stage_pngs
from agent.runner import resolve_repo_path


def _cmd_label(args: argparse.Namespace) -> int:
    img_path = Path(args.image)
    if not img_path.exists():
        print(f"ERROR: image not found: {img_path}", file=sys.stderr)
        return 2
    lbl = HumanLabel(
        image_sha256=sha256_file(img_path),
        image_path=str(img_path),
        identity_ok=args.identity_ok,
        face_pasted=args.face_pasted,
        skin=args.skin,
        underwear_or_clothing_leak=args.leak,
        pose_followed=args.pose_followed,
        mask_ok=args.mask_ok,
        notes=args.notes or "",
    )
    out = append_label(lbl, state_dir=Path(args.state_dir) if args.state_dir else None)
    print(f"Recorded label for {img_path.name} ({lbl.image_sha256[:12]}) -> {out}")
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    state_dir = Path(args.state_dir) if args.state_dir else None
    labels = load_labels(state_dir=state_dir)
    reports_by_sha: dict[str, QAReport] = {}
    reports_dir = Path(args.reports_dir)
    if reports_dir.exists():
        for p in sorted(reports_dir.rglob("*.qa.json")):
            rep = QAReport.model_validate_json(p.read_text(encoding="utf-8"))
            reports_by_sha[rep.image_sha256] = rep
    proposal = propose_calibration(labels, reports_by_sha, reference_sha256=args.reference_sha256)
    print(json.dumps(proposal, indent=2, sort_keys=True))
    return 0


def _run_dir_defaults(run_dir: Path) -> tuple[str | None, Path | None]:
    """Wardrobe mode (run.json) and identity reference (stage-0 meta) of a render run directory."""
    mode: str | None = None
    reference: Path | None = None
    try:
        mode = json.loads((run_dir / "run.json").read_text(encoding="utf-8")).get("wardrobe_mode")
    except OSError, ValueError:
        mode = None
    for meta_path in sorted(run_dir.glob("0_*.meta.json")):
        try:
            spec = json.loads(meta_path.read_text(encoding="utf-8")).get("stage_spec", {})
        except OSError, ValueError:
            continue
        pulid = spec.get("pulid") if isinstance(spec, dict) else None
        if isinstance(pulid, dict) and pulid.get("reference_image"):
            reference = Path(str(pulid["reference_image"]))
        break
    return mode, reference


def _cmd_evaluate(args: argparse.Namespace) -> int:
    target = Path(args.target)
    if not target.exists():
        print(f"ERROR: not found: {target}", file=sys.stderr)
        return 2
    if target.is_dir():
        pngs = stage_pngs(target)
        mode_default, ref_default = _run_dir_defaults(target)
    else:
        pngs = [target]
        mode_default, ref_default = None, None
    if not pngs:
        print(f"ERROR: no stage PNGs in {target}", file=sys.stderr)
        return 2
    mode = args.mode or mode_default
    if mode is None:
        print(
            "ERROR: --mode is required for a single PNG (clothed | nude | nude_draped): a wrong "
            "default would silently skip clothing_leak on a nude render",
            file=sys.stderr,
        )
        return 2
    if mode not in ("clothed", "nude", "nude_draped"):
        print(f"ERROR: invalid wardrobe mode {mode!r}", file=sys.stderr)
        return 2
    reference: Path | None = None
    raw_reference = Path(args.reference) if args.reference else ref_default
    if raw_reference is not None and not args.no_reference:
        # Same rule as the runner: absolute as-is, relative against the repo root (never cwd).
        reference = resolve_repo_path(raw_reference)
        if not reference.is_file():
            print(
                f"ERROR: identity reference not found: {reference} (pass --reference, or "
                "--no-reference to skip the identity metric explicitly)",
                file=sys.stderr,
            )
            return 2
    skeleton: SkeletonSpec | None = None
    if args.skeleton:
        skeleton = SkeletonSpec.model_validate_json(Path(args.skeleton).read_text(encoding="utf-8"))
    thresholds, thr_sha = load_thresholds(Path(args.thresholds))
    out: list[dict[str, object]] = []
    for png in pngs:
        report = evaluate_image(
            png,
            mode=mode,  # type: ignore[arg-type]  # validated against the Literal above
            thresholds=thresholds,
            reference=reference,
            skeleton=skeleton,
            thresholds_hash=thr_sha,
        )
        versioned, latest = write_versioned_qa_report(report, png.with_suffix(""))
        out.append(
            {
                "image": str(png),
                "overall": report.overall,
                "metrics": {n: m.verdict for n, m in report.metrics.items()},
                "advisory": sorted(n for n, m in report.metrics.items() if not m.calibrated),
                "report": str(versioned),
                "latest": str(latest),
            }
        )
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


def _cmd_screen_pose(args: argparse.Namespace) -> int:
    spec: SkeletonSpec | None = None
    if args.skeleton:
        spec = SkeletonSpec.model_validate_json(Path(args.skeleton).read_text(encoding="utf-8"))
    report = screen_skeleton(spec, render_width=args.width, render_height=args.height)
    print(json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True))
    return 1 if report.blocking_failed else 0


def _cmd_check_thresholds(args: argparse.Namespace) -> int:
    path = Path(args.thresholds)
    thresholds, thr_sha = load_thresholds(path)
    out = {
        "path": str(path),
        "evaluator_version": thresholds.evaluator_version,
        "thresholds_sha256": thr_sha,
        "metrics": {
            name: {"calibrated": cfg.calibrated, "gating": cfg.gating}
            for name, cfg in thresholds.metrics.items()
        },
    }
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qa_cli.py",
        description="Machine Witchcraft QA tools (label, calibrate, screen-pose, check-thresholds).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_label = sub.add_parser("label", help="Record a human QA label into labels.jsonl")
    p_label.add_argument("image", help="Path to rendered image")
    p_label.add_argument("--identity-ok", choices=["y", "n", "unsure"], default=None)
    p_label.add_argument("--face-pasted", choices=["y", "n", "unsure"], default=None)
    p_label.add_argument(
        "--skin", choices=["plastic", "good", "over-textured", "unsure"], default=None
    )
    p_label.add_argument("--leak", choices=["y", "n", "unsure"], default=None)
    p_label.add_argument("--pose-followed", choices=["y", "n", "unsure"], default=None)
    p_label.add_argument("--mask-ok", choices=["y", "n", "unsure"], default=None)
    p_label.add_argument("--notes", default="")
    p_label.add_argument("--state-dir", default=None, help="Override $MW_STATE_DIR")

    p_cal = sub.add_parser(
        "calibrate", help="Propose thresholds from labels.jsonl + *.qa.json (never writes config)"
    )
    p_cal.add_argument("--reports-dir", required=True, help="Directory containing *.qa.json files")
    p_cal.add_argument("--state-dir", default=None, help="Override $MW_STATE_DIR")
    p_cal.add_argument(
        "--reference-sha256",
        default=None,
        help="Only reports scored against this identity reference feed the identity proposal",
    )

    p_eval = sub.add_parser(
        "evaluate", help="Run every QA metric on a PNG or a render run directory"
    )
    p_eval.add_argument("target", help="Stage PNG or run directory (runs/<run_id>)")
    p_eval.add_argument("--mode", default=None, help="clothed | nude | nude_draped")
    p_eval.add_argument("--reference", default=None, help="Identity reference image")
    p_eval.add_argument(
        "--no-reference", action="store_true", help="Explicitly skip the identity metric"
    )
    p_eval.add_argument("--skeleton", default=None, help="SkeletonSpec JSON for pose adherence")
    p_eval.add_argument("--thresholds", default=str(DEFAULT_THRESHOLDS_PATH))

    p_pose = sub.add_parser("screen-pose", help="Run pre-render skeleton screen")
    p_pose.add_argument(
        "--skeleton", default=None, help="Path to SkeletonSpec JSON (omit for PNG-only)"
    )
    p_pose.add_argument("--width", type=int, required=True)
    p_pose.add_argument("--height", type=int, required=True)

    p_thr = sub.add_parser("check-thresholds", help="Validate configs/qa_thresholds.json")
    p_thr.add_argument("--thresholds", default=str(DEFAULT_THRESHOLDS_PATH))

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "label":
        return _cmd_label(args)
    if args.command == "calibrate":
        return _cmd_calibrate(args)
    if args.command == "evaluate":
        return _cmd_evaluate(args)
    if args.command == "screen-pose":
        return _cmd_screen_pose(args)
    if args.command == "check-thresholds":
        return _cmd_check_thresholds(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
