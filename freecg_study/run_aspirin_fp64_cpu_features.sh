#!/usr/bin/env bash
set -euo pipefail
usage() { echo "用法：${0##*/} [CPU进程数，默认6] [缓存目录]"; }
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then usage; exit 0; fi
if [[ $# -gt 2 || ! "${1:-6}" =~ ^[1-9][0-9]*$ ]]; then usage >&2; exit 2; fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
cache="${2:-results/freecg_paper/rMD17/aspirin/atomfield_varpro/channels16/cache_fp64/seed43/cutoff4}"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py="${ATOMFIELD_PYTHON:-$HOME/miniconda3/envs/yolov5/bin/python}"
"$py" -u -m freecg_study.aspirin_fp64_cpu_features "$cache" --workers "${1:-6}"
OPENBLAS_NUM_THREADS="${1:-6}" "$py" -u -m freecg_study.aspirin_fp64_cutoff --device cpu --cache "$cache"
