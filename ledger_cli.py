"""CLI for Machine Witchcraft ledger & contact sheets: ingest, rebuild, verify, backup, sheet."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from agent.ledger import backup_state_dir, ingest, rebuild, render_contact_sheet, verify

_REPO_ROOT = Path(__file__).resolve().parent
_DEFAULT_DB = _REPO_ROOT / "output" / "ledger.db"
_DEFAULT_OUTPUT = _REPO_ROOT / "output"
_DEFAULT_EXPERIMENTS = _REPO_ROOT / "configs" / "experiments.json"
_DEFAULT_LEGACY_MAP = _REPO_ROOT / "configs" / "legacy_render_map.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ledger_cli.py",
        description="Manage the derived SQLite experiment ledger and HTML contact sheets.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for cmd_name, help_text in (
        ("ingest", "Idempotently ingest sidecars, labels.jsonl, and pod_sessions.jsonl"),
        ("rebuild", "Drop ledger.db and rebuild from files (never touches state JSONLs)"),
    ):
        p = sub.add_parser(cmd_name, help=help_text)
        p.add_argument("--db", default=str(_DEFAULT_DB))
        p.add_argument("--output-root", default=str(_DEFAULT_OUTPUT))
        p.add_argument("--state-dir", default=None)
        p.add_argument("--experiments", default=str(_DEFAULT_EXPERIMENTS))
        p.add_argument("--legacy-map", default=str(_DEFAULT_LEGACY_MAP))

    p_ver = sub.add_parser("verify", help="Verify image hashes on disk and report ingest issues")
    p_ver.add_argument("--db", default=str(_DEFAULT_DB))
    p_ver.add_argument("--output-root", default=str(_DEFAULT_OUTPUT))

    p_bak = sub.add_parser("backup", help="Archive state JSONLs to $MW_STATE_DIR/backups/")
    p_bak.add_argument("--state-dir", default=None)

    p_sheet = sub.add_parser("sheet", help="Render an HTML contact sheet from ledger.db")
    p_sheet.add_argument("--db", default=str(_DEFAULT_DB))
    p_sheet.add_argument("--out", default=str(_DEFAULT_OUTPUT / "contact_sheet.html"))
    p_sheet.add_argument("--last", type=int, default=40)
    p_sheet.add_argument("--title", default="Machine Witchcraft Contact Sheet")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command in ("ingest", "rebuild"):
        fn = ingest if args.command == "ingest" else rebuild
        stats = fn(
            Path(args.db),
            output_root=Path(args.output_root),
            state_dir=Path(args.state_dir) if args.state_dir else None,
            experiments_path=Path(args.experiments),
            legacy_map_path=Path(args.legacy_map),
        )
        print(json.dumps(asdict(stats), indent=2, sort_keys=True))
        return 0

    if args.command == "verify":
        rep = verify(Path(args.db), output_root=Path(args.output_root))
        print(json.dumps(asdict(rep), indent=2, sort_keys=True))
        return 0 if rep.ok else 1

    if args.command == "backup":
        out = backup_state_dir(state_dir=Path(args.state_dir) if args.state_dir else None)
        print(f"Backed up state dir -> {out}")
        return 0

    if args.command == "sheet":
        out = render_contact_sheet(
            Path(args.db),
            out_path=Path(args.out),
            last_n=args.last,
            title=args.title,
        )
        print(f"Rendered contact sheet -> {out}")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
