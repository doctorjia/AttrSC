#!/usr/bin/env bash
# Compatibility entry point.
#
# The canonical large-scale CRAG Repeat v2 / VLDB run now lives in
# scripts/run_vldb_main.sh.  Keep this wrapper so old notes and muscle memory
# do not launch the deprecated 200-warmup pilot by accident.
set -euo pipefail

cd "$(dirname "$0")/.."
exec scripts/run_vldb_main.sh "$@"
