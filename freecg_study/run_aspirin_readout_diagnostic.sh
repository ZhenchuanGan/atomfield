#!/usr/bin/env bash
# Replay the epoch-88 frozen-field comparison with an internal training-only ridge selection.
set -euo pipefail
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    echo "用法: ${0##*/} [CPU进程数，默认8]"; exit 0
fi
workers="${1:-8}"
if [[ $# -gt 1 || ! "$workers" =~ ^[1-9][0-9]*$ ]]; then echo "CPU进程数需要为正整数" >&2; exit 2; fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
out=results/freecg_paper/rMD17/aspirin/atomfield_scaled/c512_seed43/full500/readout_diagnostic_epoch88
ck="$out/field_and_adam_head.pt"
[[ -f "$ck" ]] || { echo "缺少第 88 轮的锁定检查点: $ck" >&2; exit 1; }
exec 9>>"$out/diagnostic.lock"
flock -n 9 || { echo "已有一个诊断在运行" >&2; exit 1; }
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py="${ATOMFIELD_PYTHON:-$HOME/miniconda3/envs/yolov5/bin/python}"
"$py" -u -m freecg_study.aspirin_scaled_predictions "$ck" "$out/adam_predictions.npz" --workers "$workers" \
    --expect-sha 87fdb92d7d7c14dc833f4a23e3558077f407b07bd9d847682896b54eedcbb4a4
for mode in subset all-linear; do
    if [[ "$mode" == subset ]]; then
        width=32; cache="$out/features32"; extract=(); fit=(); replay=()
        summary=fit_summary.json
    else
        width=512; cache="$out/features512linear"; extract=(--linear-only); fit=(--pooled-linear); replay=(--all-linear)
        summary=fit_all_linear.json
    fi
    "$py" -u -m freecg_study.frozen_scaled_features "$ck" "$cache" --workers "$workers" --channels "$width" "${extract[@]}"
    if [[ ! -f "$out/fit32/$summary" || ( "$mode" == subset && ! -f "$out/fit32/mixed.npz" ) ]]; then
        OPENBLAS_NUM_THREADS="$workers" MKL_NUM_THREADS="$workers" "$py" -u -m freecg_study.aspirin_scaled_fit_readout "$ck" "$cache" "${fit[@]}"
    fi
    "$py" -u -m freecg_study.aspirin_scaled_verify_refit "$ck" "$out/fit32" --workers "$workers" "${replay[@]}"
done
