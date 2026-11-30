#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    printf '用法：%s [GPU 编号，默认 1] [--max-epochs 500 | --smoke]\n' "${0##*/}"
    exit 0
fi
gpu=1
if [[ "${1:-}" =~ ^[0-9]+$ ]]; then
    gpu=$1
    shift
fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
runtime="$PWD/data/freecg_paper/runtime"
python_bin="$runtime/freecg/bin/python"
source_dir="$runtime/visnet-source"
commit=497efaa190ee6f6cbc6030710c44208a01ece52d
if [[ ! -d "$source_dir" ]]; then
    source_tmp=$(mktemp -d "$runtime/visnet-source.XXXXXXXX")
    trap 'rm -rf -- "$source_tmp"' EXIT
    git -C "$source_tmp" init -q
    git -C "$source_tmp" remote add origin https://github.com/microsoft/AI2BMD.git
    git -C "$source_tmp" fetch -q --depth 1 --filter=blob:none origin "$commit"
    git -C "$source_tmp" sparse-checkout init --cone
    git -C "$source_tmp" sparse-checkout set visnet examples
    git -C "$source_tmp" checkout -q --detach FETCH_HEAD
    mv -T "$source_tmp" "$source_dir"
    trap - EXIT
fi
if [[ ! -d "$runtime/visnet-deps/pyg_lib" ]]; then
    "$python_bin" -m pip install --no-input --no-deps --only-binary=:all: --no-index \
        --find-links 'https://data.pyg.org/whl/torch-2.12.0+cu130.html' \
        --target "$runtime/visnet-deps" 'pyg_lib==0.7.0+pt212cu130'
fi
export CUDA_VISIBLE_DEVICES="$gpu"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$runtime/visnet-deps${PYTHONPATH:+:$PYTHONPATH}"
exec "$python_bin" -u -m freecg_study.aspirin_visnet --device cuda:0 "$@"
