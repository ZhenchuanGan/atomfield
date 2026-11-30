#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf '用法：%s [GPU，默认 0] [种子 43、44 或 45，默认 43] [步数 8 或 32，默认 8] [--fit-only]，环境变量 ATOMFIELD_CHANNELS 可设为 4 或 8\n' "${0##*/}"
}
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    usage
    exit 0
fi
gpu="${1:-0}"
seed="${2:-43}"
steps="${3:-8}"
mode="${4:-}"
channels="${ATOMFIELD_CHANNELS:-4}"
if [[ ! "$channels" =~ ^(4|8)$ || $# -gt 4 || ! "$gpu" =~ ^[0-9]+$ || ! "$seed" =~ ^4[345]$ ||
      ( "$steps" != 8 && "$steps" != 32 ) || ( -n "$mode" && "$mode" != --fit-only ) ]]; then
    usage >&2
    exit 2
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python_bin="${ATOMFIELD_PYTHON:-$HOME/miniconda3/envs/yolov5/bin/python}"
result_root="results/freecg_paper/rMD17/aspirin/atomfield_varpro"
if [[ "$channels" == 8 ]]; then
    result_root="$result_root/channels8"
fi
if [[ "$steps" == 32 ]]; then
    result_root="$result_root/steps32"
fi
result_dir="$result_root/seed$seed"
result_file="$result_dir/test.json"
extra_args=()
if [[ "$mode" == --fit-only ]]; then
    result_file="$result_dir/fit.json"
    extra_args+=(--fit-only)
    if [[ "$channels" == 8 ]]; then
        result_file="$result_dir/width_comparison.json"
    fi
fi
if [[ ! -x "$python_bin" ]]; then
    printf '找不到 Python：%s\n' "$python_bin" >&2
    exit 1
fi
mkdir -p -- "$result_dir"
exec 9>>"$result_dir/job.lock"
if ! flock -n 9; then
    printf '该种子的变量投影实验正在运行。\n' >&2
    exit 1
fi

if [[ ! -f "$result_file" ]]; then
    export CUDA_VISIBLE_DEVICES="$gpu" CUBLAS_WORKSPACE_CONFIG=:4096:8
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    "$python_bin" -u -m freecg_study.aspirin_varpro --seed "$seed" --device cuda:0 \
        --channels "$channels" --steps "$steps" "${extra_args[@]}" 2>&1 | tee -a "$result_dir/run.log"
fi
if [[ "$mode" == --fit-only && -f "$result_dir/validation_comparison.json" ]]; then
    result_file="$result_dir/validation_comparison.json"
fi
cat -- "$result_file"
