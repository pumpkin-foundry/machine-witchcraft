"""Meta-test: `slow` is audited, not a free exit from the gate (review finding M2)."""

import subprocess
import sys
from pathlib import Path

from tests.skip_policy import parse_allowed_skips

ROOT = Path(__file__).parent.parent
ALLOWED_SLOW_FILE = Path(__file__).parent / "allowed_slow.txt"


def _collected_slow_node_ids() -> set[str]:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-m",
            "slow",
            "-p",
            "no:cacheprovider",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return {line.strip() for line in proc.stdout.splitlines() if "::" in line}


def test_allowed_slow_file_entries_all_have_reasons() -> None:
    allowed = parse_allowed_skips(ALLOWED_SLOW_FILE.read_text(encoding="utf-8"))
    assert allowed


def test_every_slow_marked_test_is_in_the_allowlist() -> None:
    allowed = parse_allowed_skips(ALLOWED_SLOW_FILE.read_text(encoding="utf-8"))
    unlisted = sorted(_collected_slow_node_ids() - set(allowed))
    assert unlisted == [], f"slow-marked tests missing from tests/allowed_slow.txt: {unlisted}"


def test_allowlist_has_no_stale_entries() -> None:
    allowed = parse_allowed_skips(ALLOWED_SLOW_FILE.read_text(encoding="utf-8"))
    stale = sorted(set(allowed) - _collected_slow_node_ids())
    assert stale == [], f"allowed_slow.txt lists tests that are not slow-marked: {stale}"
