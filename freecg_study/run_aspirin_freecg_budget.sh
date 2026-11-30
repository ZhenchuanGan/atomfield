#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ $# -gt 1 || ! "${1:-1}" =~ ^[0-9]+$ ]]; then echo "用法：${0##*/} [GPU，默认1]" >&2; exit 2; fi
budget_dir=results/freecg_paper/budget256_aspirin_full_freecg
mkdir -p -- "$budget_dir"
exec 9>>"$budget_dir/job.lock"
if ! flock -n 9; then echo '对照正在运行。' >&2; exit 1; fi
if [[ -f "$budget_dir/result.json" ]]; then echo "$budget_dir/result.json"; exit 0; fi
runtime_dir="$PWD/data/freecg_paper/runtime"
export CUDA_VISIBLE_DEVICES="${1:-1}" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export ATOMFIELD_FREECG_SOURCE="$runtime_dir/freecg-source"
export PYTHONPATH="$PWD:$ATOMFIELD_FREECG_SOURCE${PYTHONPATH:+:$PYTHONPATH}"
PYTHONWARNINGS=ignore "$runtime_dir/freecg/bin/python" -u -m freecg_study.aspirin_freecg_budget 2>&1 | tee -a "$budget_dir/run.log"
