#!/usr/bin/env bash
set -euo pipefail
usage() { echo "用法：${0##*/} [GPU，默认 1] [通道数 8 或 16，默认 8] [种子，默认 43]"; }
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then usage; exit 0; fi
gpu="${1:-1}"
channels="${2:-8}"
seed="${3:-43}"
if [[ $# -gt 3 || ! "$gpu" =~ ^[0-9]+$ || ! "$channels" =~ ^(8|16)$ || ! "$seed" =~ ^4[345]$ ]]; then usage >&2; exit 2; fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES="$gpu" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
source_dir="results/freecg_paper/rMD17/aspirin/atomfield_varpro/channels$channels"
if [[ "$channels" == 16 ]]; then source_dir="$source_dir/frozen"; fi
folder="$source_dir/seed$seed/mixed_varpro"
mkdir -p -- "$folder"
exec 9>>"$folder/job.lock"
if ! flock -n 9; then
    echo '该实验正在运行。' >&2
    exit 1
fi
"${ATOMFIELD_PYTHON:-$HOME/miniconda3/envs/yolov5/bin/python}" -u -m freecg_study.aspirin_mixed_varpro --channels "$channels" --seed "$seed" 2>&1 | tee -a "$folder/run.log"
