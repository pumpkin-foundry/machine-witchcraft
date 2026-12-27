#!/usr/bin/env python3
# Usage: python tools/judge.py <path_to_doc.md>
# Requires: MISTRAL_API_KEY env var, agy CLI authenticated
"""LLM judge workflow: parallel Mistral + Gemini design-doc review with cross-analysis.

Sends a design document to both Mistral (via API) and Gemini (via the `agy` CLI)
in parallel, then runs a third Mistral call to synthesise both reviews into a
prioritised cross-analysis report.

The report is written to stdout and saved to
``tools/judge_reports/<doc_stem>_<YYYYMMDD_HHMMSSZ>.md (UTC)``.

Exit codes:
    0 — report produced successfully (Gemini may be noted as unavailable).
    1 — fatal error (missing doc, missing API key, Mistral call failed).
"""

import argparse
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MISTRAL_API_URL: str = "https://api.mistral.ai/v1/chat/completions"
MISTRAL_MODEL: str = "mistral-large-latest"
MISTRAL_TIMEOUT_S: int = 180
GEMINI_TIMEOUT_S: int = 120
REPORT_DIR_NAME: str = "judge_reports"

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
    """Read and return the full text content of a document file.

    Args:
        doc_path: Absolute or relative filesystem path to the document.

    Returns:
        The decoded UTF-8 text content of the file.

    Raises:
        SystemExit: Prints to stderr and exits with code 1 if the file is
            missing, unreadable, or cannot be decoded.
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
    """Persist the final report to the judge_reports directory.

    The output directory is ``tools/judge_reports/`` relative to the parent of
    the ``tools/`` directory containing this script.  It is created if it does
    not already exist.

    Args:
        report: Full markdown report text to write.
        doc_path: Path to the original document (used to derive the stem).

    Returns:
        The ``Path`` of the saved report file.

    Raises:
        OSError: If the directory cannot be created or the file cannot be written.
    """
    tools_dir = Path(__file__).parent
    report_dir = tools_dir / REPORT_DIR_NAME
    report_dir.mkdir(parents=True, exist_ok=True)

    stem = Path(doc_path).stem
    timestamp = datetime.now(tz=UTC).strftime("%Y%m%d_%H%M%SZ")
    report_path = report_dir / f"{stem}_{timestamp}.md"
    report_path.write_text(report, encoding="utf-8")
    return report_path


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------


def build_review_prompt(doc_content: str) -> str:
    """Construct the review prompt with the document content substituted in.

    Args:
        doc_content: Full text of the design document.

    Returns:
        The fully interpolated review prompt string.
    """
    return REVIEW_PROMPT_TEMPLATE.format(doc_content=doc_content)


def build_cross_analysis_prompt(mistral_review: str, gemini_review: str) -> str:
    """Construct the cross-analysis prompt with both reviews substituted in.

    Args:
        mistral_review: Full text of the Mistral review (or an unavailability note).
        gemini_review: Full text of the Gemini review (or an unavailability note).

    Returns:
        The fully interpolated cross-analysis prompt string.
    """
    return CROSS_ANALYSIS_PROMPT_TEMPLATE.format(
        mistral_review=mistral_review,
        gemini_review=gemini_review,
    )


# ---------------------------------------------------------------------------
# LLM callers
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


def call_gemini(prompt: str) -> tuple[str, str | None]:
    """Call Gemini via the ``agy`` CLI subprocess.

    Args:
        prompt: The review prompt (with doc content substituted).

    Returns:
        A two-tuple ``(review_text, error_note)``.  On success,
        ``review_text`` is the stdout output and ``error_note`` is ``None``.
        On failure, ``review_text`` is ``""`` and ``error_note`` is a
        human-readable description of the failure reason.
    """
    try:
        result = subprocess.run(
            ["agy", "--print", prompt],
            capture_output=True,
            text=True,
            timeout=GEMINI_TIMEOUT_S,
        )
    except FileNotFoundError:
        return (
            "",
            "Gemini unavailable: agy CLI not found (not installed or not on PATH)",
        )
    except subprocess.TimeoutExpired:
        return "", f"Gemini unavailable: agy timed out after {GEMINI_TIMEOUT_S}s"

    if result.returncode != 0:
        stderr_snippet = (result.stderr or "").strip()[:300]
        return (
            "",
            f"Gemini unavailable: agy exited {result.returncode} — {stderr_snippet}",
        )

    return result.stdout.strip(), None


# ---------------------------------------------------------------------------
# Parallel orchestration
# ---------------------------------------------------------------------------


def run_reviews_parallel(prompt: str, api_key: str) -> tuple[str, str, str | None]:
    """Run Mistral and Gemini review calls concurrently.

    Submits both calls to a ``ThreadPoolExecutor`` so that network I/O and the
    subprocess wait overlap.  Mistral failure is fatal (raises); Gemini failure
    returns an error note and allows the caller to continue.

    Args:
        prompt: The review prompt (identical text sent to both models).
        api_key: Mistral API key.

    Returns:
        A three-tuple ``(mistral_review, gemini_review_or_empty, gemini_error_note)``.
        ``gemini_error_note`` is ``None`` on success.

    Raises:
        urllib.error.HTTPError: Propagated from ``call_mistral`` on HTTP error.
        urllib.error.URLError: Propagated from ``call_mistral`` on network error.
        KeyError: Propagated from ``call_mistral`` on unexpected response shape.
        json.JSONDecodeError: Propagated from ``call_mistral`` on bad JSON.
    """
    with ThreadPoolExecutor(max_workers=2) as executor:
        mistral_future: Future[str] = executor.submit(call_mistral, prompt, api_key)
        gemini_future: Future[tuple[str, str | None]] = executor.submit(call_gemini, prompt)

        # Mistral is required — let exceptions propagate.
        mistral_review = mistral_future.result()
        gemini_text, gemini_error = gemini_future.result()

    return mistral_review, gemini_text, gemini_error


# ---------------------------------------------------------------------------
# Report assembly
# ---------------------------------------------------------------------------


def build_report(
    doc_path: str,
    mistral_review: str,
    gemini_review: str,
    gemini_error: str | None,
    cross_analysis: str,
) -> str:
    """Assemble the full markdown report from all review sections.

    Args:
        doc_path: Original document path (displayed in the report header).
        mistral_review: Full text of the Mistral review.
        gemini_review: Full text of the Gemini review (may be empty on error).
        gemini_error: Error note string, or ``None`` if Gemini succeeded.
        cross_analysis: Full text of the cross-analysis synthesis.

    Returns:
        The assembled markdown report as a single string.
    """
    timestamp = datetime.now(tz=UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    doc_name = Path(doc_path).name

    gemini_section: str
    if gemini_error:
        gemini_section = f"*{gemini_error}*"
    else:
        gemini_section = gemini_review

    return f"""\
# Judge Report: {doc_name}

**Generated:** {timestamp}
**Document:** `{doc_path}`

---

## Review A — Mistral ({MISTRAL_MODEL})

{mistral_review}

---

## Review B — Gemini (agy)

{gemini_section}

---

## Cross-Analysis (Mistral synthesis)

{cross_analysis}
"""


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Parse CLI arguments, orchestrate the full judge workflow, and emit the report.

    Exits with code 1 on any fatal error (missing doc, missing API key, or
    Mistral API failure).  Gemini failures are non-fatal and noted in the report.
    """
    parser = argparse.ArgumentParser(
        description="Run an LLM judge review on a design document.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Requires MISTRAL_API_KEY env var and agy CLI for Gemini.\n"
            "Gemini failure is non-fatal; a Mistral-only report is produced."
        ),
    )
    parser.add_argument("doc_path", help="Path to the design document to review.")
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
    print(f"Reading document: {args.doc_path}", file=sys.stderr)
    doc_content = read_doc(args.doc_path)

    # --- Build shared review prompt ---
    review_prompt = build_review_prompt(doc_content)

    # --- Run Mistral + Gemini in parallel ---
    print(
        "Sending review prompt to Mistral and Gemini in parallel...",
        file=sys.stderr,
    )
    try:
        mistral_review, gemini_text, gemini_error = run_reviews_parallel(review_prompt, api_key)
    except urllib.error.HTTPError as exc:
        print(
            f"ERROR: Mistral API returned HTTP {exc.code}: {exc.reason}",
            file=sys.stderr,
        )
        sys.exit(1)
    except urllib.error.URLError as exc:
        print(f"ERROR: Mistral network error: {exc.reason}", file=sys.stderr)
        sys.exit(1)
    except (KeyError, json.JSONDecodeError) as exc:
        print(
            f"ERROR: Unexpected Mistral response format: {exc}",
            file=sys.stderr,
        )
        sys.exit(1)

    print("Mistral review received.", file=sys.stderr)

    if gemini_error:
        print(f"WARNING: {gemini_error}", file=sys.stderr)
    else:
        print("Gemini review received.", file=sys.stderr)

    # --- Cross-analysis ---
    gemini_for_cross = gemini_text if not gemini_error else gemini_error
    cross_prompt = build_cross_analysis_prompt(mistral_review, gemini_for_cross)

    print("Running cross-analysis via Mistral...", file=sys.stderr)
    try:
        cross_analysis = call_mistral(cross_prompt, api_key)
    except urllib.error.HTTPError as exc:
        print(
            f"ERROR: Mistral cross-analysis returned HTTP {exc.code}: {exc.reason}",
            file=sys.stderr,
        )
        sys.exit(1)
    except urllib.error.URLError as exc:
        print(
            f"ERROR: Mistral cross-analysis network error: {exc.reason}",
            file=sys.stderr,
        )
        sys.exit(1)
    except (KeyError, json.JSONDecodeError) as exc:
        print(
            f"ERROR: Unexpected Mistral cross-analysis response: {exc}",
            file=sys.stderr,
        )
        sys.exit(1)

    print("Cross-analysis complete.", file=sys.stderr)

    # --- Assemble and emit report ---
    report = build_report(
        doc_path=args.doc_path,
        mistral_review=mistral_review,
        gemini_review=gemini_text,
        gemini_error=gemini_error,
        cross_analysis=cross_analysis,
    )

    print(report)

    # --- Save to disk ---
    try:
        saved_path = save_report(report, args.doc_path)
        print(f"Report saved to: {saved_path}", file=sys.stderr)
    except OSError as exc:
        print(f"WARNING: Could not save report to disk: {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
