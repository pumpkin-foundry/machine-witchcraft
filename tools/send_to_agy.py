#!/usr/bin/env python3
# Usage: python tools/send_to_agy.py <doc_path> [focus]
# Called by CC after committing a doc to trigger agy review
"""Send a design-doc review request from Claude Code (CC) to the agy tmux pane.

This script is invoked by CC immediately after it commits a design document.
It captures the latest commit metadata plus the doc contents, writes a
structured request to ``/tmp/mw_request.json``, then nudges agy's tmux pane
(``witchcraft:0``) to read and act on that request.

The request JSON schema is shared with ``review_loop.py`` (which writes the
same file inline) and consumed by agy, who responds via ``send_to_cc.sh``.

Exit codes:
    0 — request written and tmux pane notified.
    1 — fatal error (missing doc, git failure, tmux failure).
"""

import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

REQUEST_PATH: str = "/tmp/mw_request.json"
AGY_PANE: str = "witchcraft:0"
SEND_TO_CC_PATH: str = "/Users/raygoel/machine-witchcraft/tools/send_to_cc.sh"
DEFAULT_FOCUS: str = "full critical review"
GIT_TIMEOUT_S: int = 30
TMUX_TIMEOUT_S: int = 10

# Standing instruction sent to agy describing what to review and how to respond.
REVIEW_REQUEST_TEXT: str = (
    "IMPORTANT: You are only permitted to write files within the "
    "allowed_write_directories listed in this request. Any write operation "
    "outside those directories requires you to STOP and explicitly ask the "
    "user for confirmation before proceeding. Do not assume permission.\n"
    "Please review what changed in this commit. Focus on whether the changes "
    "address previous findings, introduce new issues, or have gaps. Be "
    "critical and specific."
)


# ---------------------------------------------------------------------------
# Git helpers
# ---------------------------------------------------------------------------


def _run_git(args: list[str]) -> str:
    """Run a git command and return its stripped stdout.

    Args:
        args: Git subcommand and flags (without the leading ``git``).

    Returns:
        The command's stdout with surrounding whitespace stripped.

    Raises:
        SystemExit: Prints to stderr and exits 1 if git is missing, times out,
            or returns a non-zero exit code.
    """
    try:
        result = subprocess.run(
            ["git", *args],
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_S,
        )
    except FileNotFoundError:
        print("ERROR: git not found on PATH.", file=sys.stderr)
        sys.exit(1)
    except subprocess.TimeoutExpired:
        print(f"ERROR: git {' '.join(args)} timed out.", file=sys.stderr)
        sys.exit(1)

    if result.returncode != 0:
        stderr_snippet = (result.stderr or "").strip()[:300]
        print(
            f"ERROR: git {' '.join(args)} exited {result.returncode}: {stderr_snippet}",
            file=sys.stderr,
        )
        sys.exit(1)

    return result.stdout.strip()


def get_commit_hash() -> str:
    """Return the full hash of the latest (HEAD) commit."""
    return _run_git(["log", "-1", "--pretty=%H"])


def get_commit_message() -> str:
    """Return the full commit message body of the latest (HEAD) commit."""
    return _run_git(["log", "-1", "--pretty=%B"])


def get_changed_files() -> list[str]:
    """Return the list of files changed in the latest commit.

    Compares ``HEAD`` against ``HEAD~1``.  If HEAD is the repository's first
    commit (no parent), there is nothing to diff against, so an empty list is
    returned rather than failing.

    Returns:
        A list of changed file paths, possibly empty.
    """
    # Detect whether HEAD has a parent; the root commit has none.
    has_parent = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", "HEAD~1"],
        capture_output=True,
        text=True,
        timeout=GIT_TIMEOUT_S,
    )
    if has_parent.returncode != 0:
        return []

    output = _run_git(["diff", "HEAD~1", "--name-only"])
    return [line for line in output.splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# Request building / I/O
# ---------------------------------------------------------------------------


def read_doc(doc_path: str) -> str:
    """Read and return the full UTF-8 text of a document.

    Args:
        doc_path: Filesystem path to the document.

    Returns:
        The decoded text content.

    Raises:
        SystemExit: Prints to stderr and exits 1 if the file is missing or
            unreadable.
    """
    path = Path(doc_path)
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        print(f"ERROR: Document not found: {doc_path}", file=sys.stderr)
        sys.exit(1)
    except OSError as exc:
        print(f"ERROR: Cannot read document {doc_path}: {exc}", file=sys.stderr)
        sys.exit(1)


def build_request(doc_path: str, focus: str) -> dict[str, object]:
    """Assemble the review-request payload for agy.

    Args:
        doc_path: Path to the committed document under review.
        focus: Specific review focus, or the default full-review label.

    Returns:
        A JSON-serialisable dict matching the shared request schema.
    """
    # Reading the doc validates it exists and is readable before we notify agy.
    read_doc(doc_path)

    return {
        "commit_hash": get_commit_hash(),
        "commit_message": get_commit_message(),
        "doc_path": doc_path,
        "changed_files": get_changed_files(),
        "focus": focus,
        "review_request": REVIEW_REQUEST_TEXT,
        "timestamp": datetime.now(tz=UTC).isoformat(),
        "respond_via": f"bash {SEND_TO_CC_PATH}",
        "allowed_write_directories": [str(Path(__file__).parent.parent.resolve())],
    }


def write_request(request: dict[str, object]) -> None:
    """Write the request payload to ``/tmp/mw_request.json``.

    Args:
        request: The review-request dict to serialise.

    Raises:
        SystemExit: Prints to stderr and exits 1 if the file cannot be written.
    """
    try:
        Path(REQUEST_PATH).write_text(
            json.dumps(request, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    except OSError as exc:
        print(f"ERROR: Cannot write {REQUEST_PATH}: {exc}", file=sys.stderr)
        sys.exit(1)


def notify_agy_pane() -> None:
    """Send a tmux keystroke to agy's pane instructing it to read the request.

    Raises:
        SystemExit: Prints to stderr and exits 1 if tmux is missing or the
            send-keys command fails.
    """
    message = f"Please read {REQUEST_PATH} and review the design doc as instructed"
    try:
        result = subprocess.run(
            ["tmux", "send-keys", "-t", AGY_PANE, message, "Enter"],
            capture_output=True,
            text=True,
            timeout=TMUX_TIMEOUT_S,
        )
    except FileNotFoundError:
        print("ERROR: tmux not found on PATH.", file=sys.stderr)
        sys.exit(1)
    except subprocess.TimeoutExpired:
        print("ERROR: tmux send-keys timed out.", file=sys.stderr)
        sys.exit(1)

    if result.returncode != 0:
        stderr_snippet = (result.stderr or "").strip()[:300]
        print(
            f"ERROR: tmux send-keys to {AGY_PANE} failed "
            f"(exit {result.returncode}): {stderr_snippet}",
            file=sys.stderr,
        )
        sys.exit(1)


# ---------------------------------------------------------------------------
# Public API (importable by review_loop.py)
# ---------------------------------------------------------------------------


def send_to_agy(doc_path: str, focus: str = DEFAULT_FOCUS) -> None:
    """Build the request, write it to disk, and notify agy's tmux pane.

    This is the importable entry point used both by ``main`` and inline by
    ``review_loop.py`` so the request-building logic is never duplicated.

    Args:
        doc_path: Path to the committed document under review.
        focus: Specific review focus, defaulting to a full critical review.
    """
    request = build_request(doc_path, focus)
    write_request(request)
    notify_agy_pane()


def main() -> None:
    """Parse CLI args and dispatch the review request to agy."""
    if len(sys.argv) < 2:
        print(
            "Usage: python tools/send_to_agy.py <doc_path> [focus]",
            file=sys.stderr,
        )
        sys.exit(1)

    doc_path = sys.argv[1]
    focus = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_FOCUS

    send_to_agy(doc_path, focus)

    print(f"Review request sent to agy ({AGY_PANE}). Switch to agy window to watch.")


if __name__ == "__main__":
    main()
