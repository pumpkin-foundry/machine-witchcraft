#!/bin/bash
# fetch_pose_model.sh — fetches the MediaPipe PoseLandmarker model bundle
# into the local cache directory, idempotently.
#
# See docs/superpowers/specs/2026-09-16-flux-pose-derived-detail-regions.md
# section 3.4. This is a ONE-TIME LOCAL SETUP STEP, not something that
# runs as part of any test invocation or generation job. agent/pose_regions.py
# deliberately never auto-downloads this file -- a library call that
# silently fetches 9 MB over the network is a surprise in a test run and a
# hang on a plane. Run this script (or fetch the same URL by hand) once
# per machine.
#
# Usage: ./tools/fetch_pose_model.sh
#   Resolution order matches agent/pose_regions.py's detect_joints():
#   $MW_POSE_MODEL_PATH if set, else ~/.cache/machine-witchcraft/pose_landmarker_full.task

set -euo pipefail

MODEL_URL="https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
DEST="${MW_POSE_MODEL_PATH:-$HOME/.cache/machine-witchcraft/pose_landmarker_full.task}"

if [ -f "$DEST" ]; then
  echo "Already present: $DEST ($(du -h "$DEST" | cut -f1))"
  exit 0
fi

mkdir -p "$(dirname "$DEST")"
echo "Fetching pose_landmarker_full.task (~9.0 MB) -> $DEST"
curl -L --fail -o "$DEST" "$MODEL_URL"
echo "Done: $DEST ($(du -h "$DEST" | cut -f1))"
