#!/usr/bin/env bash
set -euo pipefail
usage() { echo "用法：${0##*/} [GPU，默认 1] [种子 43、44 或 45，默认 43] [--paired 或 --cutoff4 或 --fast-cutoff4]"; }
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then usage; exit 0; fi
gpu="${1:-1}"
seed="${2:-43}"
if [[ $# -gt 3 || ( $# -eq 3 && "$3" != --paired && "$3" != --cutoff4 && "$3" != --fast-cutoff4 ) || ! "$gpu" =~ ^[0-9]+$ || ! "$seed" =~ ^4[345]$ ]]; then usage >&2; exit 2; fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
variant=frozen
if [[ "${3:-}" == --fast-cutoff4 ]]; then variant=frozen_fast; fi
folder="results/freecg_paper/rMD17/aspirin/atomfield_varpro/channels16/$variant/seed$seed"
mkdir -p -- "$folder"
exec 9>>"$folder/job.lock"
if ! flock -n 9; then echo "该种子的 16 通道实验正在运行。" >&2; exit 1; fi
if [[ "${3:-}" == --cutoff4 || "${3:-}" == --fast-cutoff4 ]]; then
    folder="$folder/cutoff4"
    mkdir -p -- "$folder"
fi
export CUDA_VISIBLE_DEVICES="$gpu" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"${ATOMFIELD_PYTHON:-$HOME/miniconda3/envs/yolov5/bin/python}" -u -m freecg_study.aspirin_frozen16 --seed "$seed" "${@:3}" 2>&1 | tee -a "$folder/run.log"
