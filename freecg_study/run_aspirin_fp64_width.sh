#!/usr/bin/env bash
# Linux CPU replica of the frozen 4 Å width comparison.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS="${ATOMFIELD_BLAS_THREADS:-3}"
"${ATOMFIELD_PYTHON:-$HOME/miniconda3/envs/yolov5/bin/python}" -u -m freecg_study.aspirin_fp64_width "$@"
