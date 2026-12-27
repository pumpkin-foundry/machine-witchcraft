#!/usr/bin/env python3
# Usage: python tools/review_loop.py <doc_path> [--focus "specific focus"]
# Full review loop: sends to agy via tmux + calls Mistral API + cross-analyzes
"""End-to-end multi-agent design-doc review loop (CC + agy + Mistral).

Invoked by Claude Code (CC) after committing a doc. It runs two independent
reviewers in parallel:

    * Mistral (``mistral-large-latest``) via the HTTP API.
    * agy (Gemini) via its tmux pane, triggered through ``send_to_agy``.

Once Mistral returns, it polls ``/tmp/mw_response.json`` for agy's approved
review (written by ``send_to_cc.py``). When both are in hand, a third Mistral
call cross-analyses them and the synthesised report is printed and saved to
``tools/judge_reports/<doc_stem>_<timestamp>.md``.

Only the stdlib is used (``urllib.request`` for HTTP). ``MISTRAL_API_KEY``
must be set in the environment.

Exit codes:
    0 — report produced (agy may be noted as timed out).
    1 — fatal error (missing doc, missing API key, Mistral failure).
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

# Reuse the agy-dispatch logic inline (no subprocess) to avoid duplication.
import send_to_agy

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MISTRAL_API_URL: str = "https://api.mistral.ai/v1/chat/completions"
MISTRAL_MODEL: str = "mistral-large-latest"
MISTRAL_TIMEOUT_S: int = 180
REPORT_DIR_NAME: str = "judge_reports"

RESPONSE_PATH: str = "/tmp/mw_response.json"
POLL_INTERVAL_S: int = 5
POLL_TIMEOUT_S: int = 600  # 10 minutes.

REVIEW_PROMPT_TEMPLATE: str = """\
You are a senior software architect doing a critical design document review. Be direct, specific, and critical. Do not be diplomatic — flag real problems.

Review this design doc for:
1. Technical gaps or missing considerations
2. Flawed assumptions
3. Risks not addressed
4. Missing components needed for implementation
5. What is well thought out

Group findings: CRITICAL (blocks implementation), HIGH (significant risk), MEDIUM (should address), LOW (minor).
For each finding: name the section, describe the problem specifically, suggest a fix.

Context: solo developer project, Apple M5 Pro 48GB no NVIDIA GPU, local Ollama inference, cloud GPU rental for image generation, Python stack.

Design doc:

{doc_content}"""

CROSS_ANALYSIS_PROMPT_TEMPLATE: str = """\
You are a technical lead synthesizing two independent design document reviews.

Review A (Mistral):
{mistral_review}

Review B (Gemini):
{gemini_review}

Produce a cross-analysis with these sections:

## Issues Both Reviewers Flagged (Highest Confidence — Must Fix)
List issues where both reviewers independently identified the same problem. These are the highest-priority fixes.

## Critical/High from Mistral Only
Issues Gemini missed.

## Critical/High from Gemini Only
Issues Mistral missed.

## Consensus on What's Well Designed
What both reviewers praised.

## Priority Fix List
Ranked ordered list of must-fix items before implementation begins. Number them 1-N."""


# ---------------------------------------------------------------------------
# I/O helpers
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


def save_report(report: str, doc_path: str) -> Path:
    """Persist the report to ``tools/judge_reports/``.

    Args:
        report: Full markdown report text.
        doc_path: Original document path (used to derive the filename stem).

    Returns:
        The ``Path`` of the saved report file.

    Raises:
        OSError: If the directory or file cannot be written.
    """
    report_dir = Path(__file__).parent / REPORT_DIR_NAME
    report_dir.mkdir(parents=True, exist_ok=True)

    stem = Path(doc_path).stem
    timestamp = datetime.now(tz=UTC).strftime("%Y%m%d_%H%M%SZ")
    report_path = report_dir / f"{stem}_{timestamp}.md"
    report_path.write_text(report, encoding="utf-8")
    return report_path


# ---------------------------------------------------------------------------
# Mistral API
# ---------------------------------------------------------------------------


def call_mistral(prompt: str, api_key: str) -> str:
    """Call the Mistral chat-completions API and return the assistant message.

    Uses ``urllib.request`` only — no third-party HTTP library.

    Args:
        prompt: The user-turn prompt to send.
        api_key: Mistral API key for Bearer auth.

    Returns:
        The assistant's reply text.

    Raises:
        urllib.error.HTTPError: On a non-2xx HTTP response.
        urllib.error.URLError: On a network-level failure.
        KeyError: If the response JSON lacks the expected shape.
        json.JSONDecodeError: If the response body is not valid JSON.
    """
    payload = {
        "model": MISTRAL_MODEL,
        "messages": [{"role": "user", "content": prompt}],
    }
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        MISTRAL_API_URL,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=MISTRAL_TIMEOUT_S) as response:
        raw = response.read()

    data: dict = json.loads(raw)
    return data["choices"][0]["message"]["content"]


def call_mistral_or_exit(prompt: str, api_key: str, stage: str) -> str:
    """Call Mistral, converting any failure into a fatal ``SystemExit``.

    Centralises the error-to-exit translation so the orchestration flow stays
    readable. Mistral is required for both the primary review and the
    cross-analysis, so any failure is fatal.

    Args:
        prompt: The prompt to send.
        api_key: Mistral API key.
        stage: Human-readable stage label for error messages (e.g. "review").

    Returns:
        The assistant's reply text.

    Raises:
        SystemExit: On any HTTP, network, or parse error from Mistral.
    """
    try:
        return call_mistral(prompt, api_key)
    except urllib.error.HTTPError as exc:
        print(
            f"ERROR: Mistral {stage} returned HTTP {exc.code}: {exc.reason}",
            file=sys.stderr,
        )
        sys.exit(1)
    except urllib.error.URLError as exc:
        print(f"ERROR: Mistral {stage} network error: {exc.reason}", file=sys.stderr)
        sys.exit(1)
    except (KeyError, json.JSONDecodeError) as exc:
        print(
            f"ERROR: Unexpected Mistral {stage} response format: {exc}",
            file=sys.stderr,
        )
        sys.exit(1)


# ---------------------------------------------------------------------------
# Parallel dispatch + polling
# ---------------------------------------------------------------------------


def dispatch_reviewers(
    review_prompt: str,
    api_key: str,
    doc_path: str,
    focus: str,
) -> str:
    """Run the Mistral review and the agy dispatch concurrently.

    Thread A calls Mistral (network-bound). Thread B writes the agy request
    and pings its tmux pane. Both overlap so the agy human-review wall-clock
    starts as early as possible.

    Args:
        review_prompt: The shared review prompt (sent to Mistral).
        api_key: Mistral API key.
        doc_path: Path to the committed document under review.
        focus: Review focus passed through to agy.

    Returns:
        The Mistral review text.

    Raises:
        SystemExit: If the Mistral review fails (fatal) or the agy dispatch
            fails (fatal — agy cannot review without being notified).
    """
    with ThreadPoolExecutor(max_workers=2) as executor:
        mistral_future: Future[str] = executor.submit(call_mistral, review_prompt, api_key)
        agy_future: Future[None] = executor.submit(send_to_agy.send_to_agy, doc_path, focus)

        # Surface the agy dispatch result first; send_to_agy calls sys.exit on
        # failure, which propagates here as SystemExit when we read the future.
        agy_future.result()

        try:
            mistral_review = mistral_future.result()
        except urllib.error.HTTPError as exc:
            print(
                f"ERROR: Mistral review returned HTTP {exc.code}: {exc.reason}",
                file=sys.stderr,
            )
            sys.exit(1)
        except urllib.error.URLError as exc:
            print(
                f"ERROR: Mistral review network error: {exc.reason}",
                file=sys.stderr,
            )
            sys.exit(1)
        except (KeyError, json.JSONDecodeError) as exc:
            print(
                f"ERROR: Unexpected Mistral review response format: {exc}",
                file=sys.stderr,
            )
            sys.exit(1)

    return mistral_review


def clear_stale_response() -> None:
    """Remove any pre-existing ``/tmp/mw_response.json`` before polling.

    A leftover response from a prior run would otherwise be picked up
    immediately, short-circuiting the wait for agy's fresh review.
    """
    stale = Path(RESPONSE_PATH)
    try:
        stale.unlink(missing_ok=True)
    except OSError as exc:
        # Non-fatal: warn but continue. Worst case we read a stale file.
        print(
            f"WARNING: Could not remove stale {RESPONSE_PATH}: {exc}",
            file=sys.stderr,
        )


def poll_for_agy_response() -> dict[str, object] | None:
    """Poll for agy's response file until it appears or the timeout elapses.

    Prints a dot per poll to give a visible progress heartbeat. The file is
    only accepted once it parses as a JSON object with non-empty ``findings``,
    which guards against reading a half-written file mid-flush.

    Note on CC wakeup: ``review_loop.py`` is the foreground process in the CC
    tmux pane and advances entirely via this poll loop detecting the file.  The
    tmux ping emitted by ``send_to_cc.sh`` ("AGY_REVIEW_READY: …") lands as
    stray terminal text while this process is alive — it does not influence
    control flow.  CC is therefore always woken by file detection here, never
    by the tmux ping.  Removing the ping from ``send_to_cc.sh`` is safe.

    Returns:
        The parsed response dict, or ``None`` if the timeout elapsed.
    """
    response_file = Path(RESPONSE_PATH)
    deadline = time.monotonic() + POLL_TIMEOUT_S

    while time.monotonic() < deadline:
        if response_file.exists():
            parsed = _try_parse_response(response_file)
            if parsed is not None:
                print()  # Terminate the dotted progress line.
                return parsed

        print(".", end="", flush=True)
        time.sleep(POLL_INTERVAL_S)

    print()  # Terminate the dotted progress line on timeout.
    return None


def _try_parse_response(response_file: Path) -> dict[str, object] | None:
    """Attempt to parse the response file, tolerating transient read states.

    Args:
        response_file: Path to ``/tmp/mw_response.json``.

    Returns:
        The parsed dict if it is valid and has non-empty ``findings``,
        otherwise ``None`` (caller keeps polling).
    """
    try:
        raw = response_file.read_text(encoding="utf-8")
    except OSError:
        return None

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        # File may be mid-write; try again next poll.
        return None

    if not isinstance(data, dict):
        return None
    if not str(data.get("findings", "")).strip():
        return None

    return data


# ---------------------------------------------------------------------------
# Out-of-bounds change approval
# ---------------------------------------------------------------------------


def surface_out_of_bounds(response: dict) -> None:
    """Present any out-of-bounds file change requests from agy for user approval.

    agy operates within the project sandbox but may request writes to files
    outside it (e.g. ~/.claude/agent-memory/ or system configs). Those requests
    arrive as a list under the ``out_of_bounds_requests`` key. This function
    surfaces each one interactively, applies approved changes via pathlib, and
    prints a summary.

    Each request dict is expected to have:
        path   (str)  — absolute path to the file to modify
        reason (str)  — why the change is needed
        diff   (str)  — the content to write (full replacement) or append
        action (str, optional) — "write" (default) or "append"

    Args:
        response: The parsed agy response dict from ``/tmp/mw_response.json``.
    """
    requests: list = response.get("out_of_bounds_requests", [])
    if not requests:
        return

    border = "╔" + "═" * 46 + "╗"
    title = "║  AGY OUT-OF-BOUNDS REQUESTS — REVIEW NEEDED ║"
    bottom = "╚" + "═" * 46 + "╝"
    print(f"\n{border}\n{title}\n{bottom}\n")
    print("agy wants to modify files OUTSIDE the project sandbox.")
    print("Review each request and approve or reject.\n")

    applied = 0
    total = len(requests)

    for idx, req in enumerate(requests, start=1):
        target_path = str(req.get("path", "")).strip()
        reason = str(req.get("reason", "(no reason given)")).strip()
        diff_content = str(req.get("content", req.get("diff", ""))).strip()
        action = str(req.get("action", "write")).strip().lower()

        print(f"[{idx}] PATH: {target_path}")
        print(f"    REASON: {reason}")
        print("    DIFF:")
        for line in diff_content.splitlines():
            print(f"      {line}")
        print()

        if not target_path:
            print(f"    SKIPPED: request {idx} has no path field.\n")
            continue
        if action not in ("write", "append"):
            print(f"    SKIPPED: unknown action '{action}' (expected 'write' or 'append').\n")
            continue

        try:
            answer = input("    Approve this change? (y/n): ").strip().lower()
        except EOFError, KeyboardInterrupt:
            # EOFError   — non-interactive environment (stdin closed).
            # KeyboardInterrupt — user pressed Ctrl+C during the prompt.
            # In both cases stop here; the cross-analysis and report will still
            # run because control returns normally to main() via break.
            print("\nApproval interrupted — skipping remaining out-of-bounds requests.")
            break

        if answer != "y":
            print("    Rejected.\n")
            continue

        # Apply the change.
        dest = Path(target_path)
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            if action == "append":
                with dest.open("a", encoding="utf-8") as fh:
                    fh.write(diff_content)
                    if not diff_content.endswith("\n"):
                        fh.write("\n")
            else:
                dest.write_text(diff_content, encoding="utf-8")
            applied += 1
            print(f"    Applied ({action}).\n")
        except OSError as exc:
            print(
                f"    ERROR: Could not {action} {target_path}: {exc}\n",
                file=sys.stderr,
            )

    print(f"Applied {applied}/{total} out-of-bounds changes.\n")


# ---------------------------------------------------------------------------
# Report assembly
# ---------------------------------------------------------------------------


def build_report(
    doc_path: str,
    mistral_review: str,
    agy_findings: str,
    agy_note: str | None,
    cross_analysis: str,
) -> str:
    """Assemble the full markdown report from all review sections.

    Args:
        doc_path: Original document path (shown in the header).
        mistral_review: Full Mistral review text.
        agy_findings: agy's findings text (empty if it timed out).
        agy_note: Note string if agy was unavailable, else ``None``.
        cross_analysis: The Mistral cross-analysis synthesis.

    Returns:
        The assembled markdown report.
    """
    timestamp = datetime.now(tz=UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    doc_name = Path(doc_path).name
    agy_section = f"*{agy_note}*" if agy_note else agy_findings

    return f"""\
# Review Loop Report: {doc_name}

**Generated:** {timestamp}
**Document:** `{doc_path}`

---

## Review A — Mistral ({MISTRAL_MODEL})

{mistral_review}

---

## Review B — agy (Gemini)

{agy_section}

---

## Cross-Analysis (Mistral synthesis)

{cross_analysis}
"""


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Run the full CC + agy + Mistral review loop and emit the report."""
    parser = argparse.ArgumentParser(
        description="Run the multi-agent (CC + agy + Mistral) review loop.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Requires MISTRAL_API_KEY env var and agy on tmux pane witchcraft:0.",
    )
    parser.add_argument("doc_path", help="Path to the design document to review.")
    parser.add_argument(
        "--focus",
        default=send_to_agy.DEFAULT_FOCUS,
        help="Specific review focus (default: full critical review).",
    )
    args = parser.parse_args()

    # --- Validate prerequisites ---
    api_key = os.environ.get("MISTRAL_API_KEY", "")
    if not api_key:
        print(
            "ERROR: MISTRAL_API_KEY environment variable is not set.",
            file=sys.stderr,
        )
        sys.exit(1)

    # --- Read document ---
    doc_content = read_doc(args.doc_path)
    review_prompt = REVIEW_PROMPT_TEMPLATE.format(doc_content=doc_content)

    print("Starting review loop...")

    # Avoid picking up a leftover response from a previous run.
    clear_stale_response()

    # --- Parallel: Mistral review + agy dispatch ---
    mistral_review = dispatch_reviewers(review_prompt, api_key, args.doc_path, args.focus)
    print("Mistral review complete. Waiting for agy...")

    # --- Poll for agy's response ---
    agy_response = poll_for_agy_response()
    if agy_response is None:
        agy_findings = ""
        agy_note = (
            f"agy did not respond within {POLL_TIMEOUT_S // 60} minutes (no {RESPONSE_PATH})."
        )
        print(f"WARNING: {agy_note}", file=sys.stderr)
    else:
        agy_findings = str(agy_response["findings"])
        agy_note = None
        print("agy review received.")
        surface_out_of_bounds(agy_response)

    # --- Cross-analysis via Mistral ---
    print("Running cross-analysis via Mistral...")
    agy_for_cross = agy_findings if agy_note is None else agy_note
    cross_prompt = CROSS_ANALYSIS_PROMPT_TEMPLATE.format(
        mistral_review=mistral_review,
        gemini_review=agy_for_cross,
    )
    cross_analysis = call_mistral_or_exit(cross_prompt, api_key, "cross-analysis")

    # --- Assemble, print, save ---
    report = build_report(
        doc_path=args.doc_path,
        mistral_review=mistral_review,
        agy_findings=agy_findings,
        agy_note=agy_note,
        cross_analysis=cross_analysis,
    )
    print(report)

    try:
        saved_path = save_report(report, args.doc_path)
        print(f"Review complete. Report saved to {saved_path}")
    except OSError as exc:
        print(f"WARNING: Could not save report to disk: {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
