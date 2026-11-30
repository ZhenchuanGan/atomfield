#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "${ATOMFIELD_PYTHON:-$HOME/miniconda3/envs/yolov5/bin/python}" -u -m freecg_study.aspirin_fp64_learn "$@"
