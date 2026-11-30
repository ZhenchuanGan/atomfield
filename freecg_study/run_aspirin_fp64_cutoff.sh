#!/usr/bin/env bash
set -euo pipefail
usage() { echo "用法：${0##*/} [GPU，默认 1] [--oracle-only | --pilot]"; }
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then usage; exit 0; fi
gpu="${1:-1}"
if [[ $# -gt 2 || ! "$gpu" =~ ^[0-9]+$ || ( $# -eq 2 && "$2" != --oracle-only && "$2" != --pilot ) ]]; then usage >&2; exit 2; fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
folder=results/freecg_paper/rMD17/aspirin/atomfield_varpro/channels16/dense_fp64/seed43/cutoff4
if [[ "${2:-}" == --pilot ]]; then folder+="/pilot64"; fi
mkdir -p "$folder"
exec 9>>"$folder/job.lock"
if ! flock -n 9; then echo '该 FP64 实验正在运行。' >&2; exit 1; fi
export CUDA_VISIBLE_DEVICES="$gpu" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=2
"${ATOMFIELD_PYTHON:-$HOME/miniconda3/envs/yolov5/bin/python}" -u -m freecg_study.aspirin_fp64_cutoff "${@:2}" 2>&1 | tee -a "$folder/run.log"
