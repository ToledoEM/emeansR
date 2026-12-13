#!/usr/bin/env bash
# Inside the container: export the data, then the smoke and/or full run, then collect.
# Outputs go to the mounted out/ (out/smoke, out/full).
# Usage: run-all.sh [smoke|full|all]   (default all)
set -euo pipefail
cd /work/scripts_vignettes/impl-benchmark
stage="${1:-all}"
R() { pixi run --frozen -e collect Rscript "$@"; }
mkdir -p out
log() { echo "$(date '+%F %T') [run-all] $*" | tee -a out/run-all.log; }
log "stage=$stage cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs) nproc=$(nproc)"
R prepare.R
if [ "$stage" != "full" ]; then
  log "smoke"
  R driver.R --smoke --out out/smoke
  R collect.R --smoke --out out/smoke
fi
if [ "$stage" != "smoke" ]; then
  log "full"
  R driver.R --out out/full
  R collect.R --out out/full
fi
chown -R "${HOST_UID:-0}:${HOST_GID:-0}" out
log "done"
