#!/usr/bin/env bash
set -euo pipefail
usage() { printf '用法：%s 已锁定的16或32通道归档目录 [GPU，默认1]\n' "${0##*/}"; }
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then usage; exit 0; fi
if [[ $# -lt 1 || $# -gt 2 || ! "${2:-1}" =~ ^[0-9]+$ ]]; then usage >&2; exit 2; fi
archive=$(realpath -e -- "$1")
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES="${2:-1}" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"${ATOMFIELD_PYTHON:-$HOME/miniconda3/envs/yolov5/bin/python}" -u -m freecg_study.aspirin_frozen_test "$archive"
