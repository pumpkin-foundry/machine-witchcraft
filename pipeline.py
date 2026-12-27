"""Single dispatcher CLI for the Machine Witchcraft generation pipeline.

Wraps the four standalone, already-tested pipeline scripts
(generate_from_json.py, refine_skin_from_json.py, upscale_from_json.py,
garment_swap_from_json.py) behind memorable verb subcommands, so an
operator does not need to remember four separate script filenames.

This module intentionally does NOT import or refactor any of those
scripts. Each verb is dispatched via `subprocess.run([sys.executable,
<script path>, *passthrough_args])`, forwarding all CLI arguments given
after the verb verbatim to the target script's own argparse parser. This
guarantees zero behavior change to the underlying scripts: no import-time
side effects, no argument-parsing collisions between this dispatcher's
parser and the target script's parser, and no risk of accidentally
changing what already works.

Script paths are resolved relative to this file's own location
(`Path(__file__).parent`), not the caller's CWD, so `pipeline.py` behaves
identically regardless of where it is invoked from.

Exit code contract: pipeline.py exits with the exact return code of the
subprocess it launched. These are billable GPU-pod jobs; a caller or CI
script must be able to see a real failure, not a swallowed one.
"""

import argparse
import subprocess
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).parent

# verb -> (target script filename, one-line help description)
_VERBS: dict[str, tuple[str, str]] = {
    "generate": (
        "generate_from_json.py",
        "generate: Phase 1 base generation or Phase 3 content-addition pass",
    ),
    "refine-skin": (
        "refine_skin_from_json.py",
        "refine-skin: Phase 2, face-protected skin/garment-texture refine pass",
    ),
    "upscale": (
        "upscale_from_json.py",
        "upscale: Phase 4, hi-res upscale/finishing pass",
    ),
    "swap-garment": (
        "garment_swap_from_json.py",
        "swap-garment: FASHN-VTON alternate outfit-replacement path",
    ),
    "qa": (
        "qa_cli.py",
        "qa: run QA tools (label, calibrate, screen-pose, check-thresholds)",
    ),
    "ledger": (
        "ledger_cli.py",
        "ledger: manage derived SQLite ledger (ingest, rebuild, verify, backup, sheet)",
    ),
    "pod": (
        "pod_cli.py",
        "pod: manage RunPod ComfyUI pods (status, up, reap kill switch)",
    ),
    "render": (
        "render_cli.py",
        "render: execute a Phase 1 RenderRecipe with atomic state and --resume",
    ),
}


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level argparse parser with one subparser per verb.

    This parser is used ONLY for verb validation and for rendering
    `pipeline.py --help` / `pipeline.py <verb> --help`-at-the-dispatcher-
    level output. It is deliberately never handed the passthrough
    arguments meant for the underlying script (see `main()`): argparse's
    subparsers machinery intercepts long options like `--help` at the
    top-level parser before they reach a child subparser, even when the
    child subparser has `add_help=False` and uses `nargs=REMAINDER` --
    this was verified empirically (`pipeline.py generate --help` raised
    "unrecognized arguments: --help" from the *top-level* parser instead
    of forwarding to generate_from_json.py's own --help). Splitting verb
    selection from passthrough forwarding manually in `main()` avoids
    that failure mode entirely.
    """
    parser = argparse.ArgumentParser(
        prog="pipeline.py",
        description="Dispatch a Machine Witchcraft pipeline phase by verb.",
    )
    subparsers = parser.add_subparsers(dest="verb", required=True, metavar="verb")

    for verb, (_, help_text) in _VERBS.items():
        subparsers.add_parser(verb, help=help_text, add_help=False)

    return parser


def resolve_script_path(verb: str) -> Path:
    """Return the absolute path to the target script for a given verb.

    Raises KeyError if the verb is unknown (should be unreachable in
    practice since `main()` validates the verb via argparse first).
    """
    script_name, _ = _VERBS[verb]
    return _SCRIPT_DIR / script_name


def dispatch(verb: str, passthrough_args: list[str]) -> int:
    """Run the target script for `verb` with `passthrough_args` and return
    its exit code.
    """
    script_path = resolve_script_path(verb)
    command = [sys.executable, str(script_path), *passthrough_args]
    result = subprocess.run(command)
    return result.returncode


def main(argv: list[str] | None = None) -> int:
    raw_argv = sys.argv[1:] if argv is None else argv
    parser = build_parser()

    # Validate only the verb through argparse (this naturally handles
    # `pipeline.py --help`, `pipeline.py` with no args, and unknown verbs
    # with a clean SystemExit + usage message). Everything after the verb
    # is forwarded to the target script untouched, without ever being
    # seen by this dispatcher's own argparse parser -- see build_parser()
    # docstring for why that split is required for --help passthrough to
    # work.
    if not raw_argv:
        parser.parse_args([])  # raises SystemExit: verb is required
    verb = raw_argv[0]
    if verb not in _VERBS:
        parser.parse_args([verb])  # raises SystemExit with usage error,
        # unless verb is -h/--help, in which case this prints top-level
        # help and exits 0.

    passthrough_args = raw_argv[1:]
    return dispatch(verb, passthrough_args)


if __name__ == "__main__":
    raise SystemExit(main())
