#!/bin/bash
# Usage: bash tools/send_to_cc.sh
# Called by agy after the user approves its review findings.
# Expects /tmp/mw_agy_review.json to already exist (written by agy).
#
# Transforms agy's review into the response envelope at /tmp/mw_response.json
# (the file review_loop.py polls for), then pings the CC tmux pane.
#
# The response envelope schema (see CLAUDE.md "JSON Handshake Format"):
#   reviewer, commit_hash, timestamp, findings, critical_count, approved_by_user,
#   out_of_bounds_requests

set -euo pipefail

AGY_REVIEW="/tmp/mw_agy_review.json"
RESPONSE="/tmp/mw_response.json"
CC_PANE="witchcraft:1"
REVIEWER="agy (Gemini 3.1 Pro)"

if [[ ! -f "$AGY_REVIEW" ]]; then
  echo "ERROR: $AGY_REVIEW not found. Write your review there first." >&2
  exit 1
fi

if ! jq -e '.findings | select(. != null and . != "")' "$AGY_REVIEW" >/dev/null 2>&1; then
  echo "ERROR: $AGY_REVIEW must be valid JSON with a non-empty 'findings' field." >&2
  exit 1
fi

TIMESTAMP="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

# Build the response envelope: echo through commit_hash/critical_count/findings
# from agy's review, and stamp reviewer/timestamp/approved_by_user here.
jq \
  --arg reviewer "$REVIEWER" \
  --arg timestamp "$TIMESTAMP" \
  '{
    reviewer: $reviewer,
    commit_hash: (.commit_hash // ""),
    timestamp: $timestamp,
    findings: .findings,
    critical_count: (.critical_count // 0),
    approved_by_user: true,
    out_of_bounds_requests: (.out_of_bounds_requests // [])
  }' "$AGY_REVIEW" > "$RESPONSE"

echo "Review written to $RESPONSE — review_loop.py will detect it via polling."
