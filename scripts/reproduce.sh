#!/bin/sh
# Rebuild the benchmark entry ens2 from the competition data and compare it with
# results/uploads/ens2.zip (rows and sha256). See REPRODUCE.md.
#
# usage: scripts/reproduce.sh [--data DIR] [--data-v1 DIR] [--weights FILE] [--nets-only]
#                             [--workers N]
#   --data     FOR-wood v2 folder (train/laz, train/*.csv, test/laz); linked as ./dataset
#   --data-v1  FOR-wood v1 folder (train/*.csv); linked as ./dataset_v0
#   --weights  the trained nets bundle (ens2_weights.tar): placed in the cache first, so no net is
#              trained (the weights path); without it every net is trained (the full path)
#   --nets-only  with --weights: place only the nets, not their shipped predictions, so every
#              prediction is recomputed by inference; fails if a net would be trained (the
#              inference path)
#   --workers  parallel processes for the per tree caches (default 8)
# Environment: PYTHON (default python).
set -eu
cd "$(dirname "$0")/.."
data=""; data1=""; weights=""; workers=8; netsonly=""
while [ $# -gt 0 ]; do
  case "$1" in
    --data) data=$2; shift 2 ;;
    --data-v1) data1=$2; shift 2 ;;
    --weights) weights=$2; shift 2 ;;
    --workers) workers=$2; shift 2 ;;
    --nets-only) netsonly=1; shift ;;
    *) echo "unknown argument $1"; exit 2 ;;
  esac
done
if [ -n "$netsonly" ] && [ -z "$weights" ]; then echo "--nets-only needs --weights"; exit 2; fi
link() {  # link $1 as $2 unless $2 already exists
  if [ -n "$1" ]; then
    if [ -e "$2" ] || [ -L "$2" ]; then
      echo "$2 exists already; remove it or leave out the option"; exit 2
    fi
    ln -s "$(cd "$1" && pwd)" "$2"
  fi
  [ -d "$2" ] || { echo "missing data folder $2 (see REPRODUCE.md)"; exit 2; }
}
link "$data" dataset
link "$data1" dataset_v0
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PCW_STRICT_DETERMINISM=1
PY=${PYTHON:-python}
mkdir -p results/review
if [ -n "$netsonly" ]; then
  export CACHED_NETS_ONLY=1
  "$PY" scripts/reproduce.py weights unpack-nets --file "$weights"
elif [ -n "$weights" ]; then
  "$PY" scripts/reproduce.py weights unpack --file "$weights"
fi
"$PY" scripts/reproduce.py env
"$PY" scripts/reproduce.py run --workers "$workers"
if [ -n "$netsonly" ]; then  # before compare, which exits 1 when the rows differ
  "$PY" scripts/reproduce.py weights diff --file "$weights"
fi
"$PY" scripts/reproduce.py compare
