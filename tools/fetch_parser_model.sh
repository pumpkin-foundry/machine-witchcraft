#!/bin/bash
# fetch_parser_model.sh — fetches a pinned-revision human-parsing model
# snapshot into the local cache directory, idempotently.
#
# See docs/superpowers/specs/2026-09-16-clothing-segmentation-regions.md
# section 8.3. This is a ONE-TIME LOCAL SETUP STEP, not something that
# runs as part of any test invocation or generation job. agent/garment_regions.py
# deliberately never auto-downloads model files (AUTODOWNLOAD HAZARD) -- a
# library call that silently fetches a quarter-gigabyte over the network is
# a surprise in a test run and a hang on a plane. Run this script (or fetch
# the same revision by hand) once per machine, per profile.
#
# Usage: ./tools/fetch_parser_model.sh {fashn|atr}
#   fashn -> fashn-ai/fashn-human-parser (default profile, ~256 MB)
#   atr   -> mattmdjaga/segformer_b2_clothes (pinned alternate, ~110 MB)
#
#   Resolution order matches agent/garment_regions.py's parse_human():
#   $MW_PARSER_MODEL_DIR if set (used verbatim as the destination), else
#   ~/.cache/machine-witchcraft/human-parser/<repo_id with "/" -> "--">
#
# Requires the huggingface_hub CLI's Python API (already an installed
# transitive dependency of transformers -- no new top-level requirement,
# per spec section 4.3 / 11.1). Uses snapshot_download(revision=...) so the
# fetched files are pinned to the exact SHA agent/garment_regions.py's
# ParserProfile expects -- never "main".

set -euo pipefail

if [ "$#" -ne 1 ] || { [ "$1" != "fashn" ] && [ "$1" != "atr" ]; }; then
  echo "Usage: $0 {fashn|atr}" >&2
  exit 1
fi

PROFILE="$1"

if [ "$PROFILE" = "fashn" ]; then
  REPO_ID="fashn-ai/fashn-human-parser"
  REVISION="1f80c34dbab321c5730dda5c3fea279fd3e97498"
else
  REPO_ID="mattmdjaga/segformer_b2_clothes"
  REVISION="584abc1e1d260e23c0fc627c5217a09b2b461046"
fi

DEST_BASE="${MW_PARSER_MODEL_DIR:-$HOME/.cache/machine-witchcraft/human-parser}"
if [ -n "${MW_PARSER_MODEL_DIR:-}" ]; then
  DEST="$MW_PARSER_MODEL_DIR"
else
  DEST="$DEST_BASE/${REPO_ID//\//--}"
fi

if [ -f "$DEST/config.json" ]; then
  echo "Already present: $DEST ($(du -sh "$DEST" | cut -f1))"
  exit 0
fi

mkdir -p "$DEST"
echo "Fetching $REPO_ID @ $REVISION -> $DEST"
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download(repo_id='$REPO_ID', revision='$REVISION', local_dir='$DEST')
"
echo "Done: $DEST ($(du -sh "$DEST" | cut -f1))"
