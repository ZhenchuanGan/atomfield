#!/usr/bin/env bash
# Reproduce the aspirin small-data check, then run the validated 512-channel configuration.
set -euo pipefail
if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    echo "用法: ${0##*/} [GPU编号，默认0] [--small-only]"
    exit 0
fi
gpu="${1:-0}"
if [[ ! "$gpu" =~ ^[0-9]+$ || $# -gt 2 || ( $# -eq 2 && "$2" != "--small-only" ) ]]; then
    echo "用法: ${0##*/} [GPU编号，默认0] [--small-only]" >&2
    exit 2
fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
py="${ATOMFIELD_PYTHON:-$HOME/miniconda3/envs/yolov5/bin/python}"
export CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
root="results/freecg_paper/rMD17/aspirin/atomfield_scaled"
mkdir -p "$root"
exec 9>>"$root/launch.lock"
if ! flock -n 9; then echo '同一组实验正在运行。' >&2; exit 1; fi
"$py" -m freecg_study.validate_aspirin_scaled --channels 512
for width in 16 128 512; do
    case "$width" in
        16) field_lr=.0004; head_lr=.0016 ;;
        128) field_lr=.00005; head_lr=.000064 ;;
        512) field_lr=.0000125; head_lr=.000004 ;;
    esac
    small="$root/c${width}_seed43/small32/profiled"
    mkdir -p "$small"
    "$py" -u -m freecg_study.aspirin_scaled_train --stage small --channels "$width" --batch 16 \
        --profile-intercept --field-lr "$field_lr" --readout-lr "$head_lr" --trial profiled 2>&1 | tee -a "$small/run.log"
done
"$py" -m freecg_study.validate_aspirin_scaled --trained-pilots "$root"
if [[ "${2:-}" == "--small-only" ]]; then exit 0; fi
full="$root/c512_seed43/full500"
mkdir -p "$full"
"$py" -u -m freecg_study.aspirin_scaled_train --stage full --channels 512 --batch 16 \
    --profile-intercept --field-lr .0000125 --readout-lr .000004 2>&1 | tee -a "$full/run.log"
MPLBACKEND=Agg "$py" -m freecg_study.aspirin_scaled_report "$full"
