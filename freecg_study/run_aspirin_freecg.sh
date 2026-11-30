#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    printf '用法：%s [GPU 编号，默认 0]\n' "${0##*/}"
    exit 0
fi
if [[ $# -gt 1 || ! "${1:-0}" =~ ^[0-9]+$ ]]; then
    printf '用法：%s [GPU 编号，默认 0]\n' "${0##*/}" >&2
    exit 2
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
runtime="$PWD/data/freecg_paper/runtime"
python_bin="$runtime/freecg/bin/python"
source_dir="$runtime/freecg-source"
result_dir="results/freecg_paper/rMD17/aspirin/freecg"

if [[ ! -x "$python_bin" || ! -f "$source_dir/configs/default_configs.yml" ]]; then
    printf '找不到 FreeCG 环境或源码：%s\n' "$runtime" >&2
    exit 1
fi
if [[ ! -s "$result_dir/resume.pt" || ! -s "$result_dir/best.pt" || ! -s data/freecg_paper/rmd17_aspirin.npz ]]; then
    printf '缺少阿司匹林数据或 FreeCG 续训检查点。\n' >&2
    exit 1
fi

exec 9>>"$result_dir/job.lock"
if ! flock -n 9; then
    printf '阿司匹林 FreeCG 任务正在运行。\n' >&2
    exit 1
fi

if [[ ! -f "$result_dir/test.json" ]]; then
    export CUDA_VISIBLE_DEVICES="${1:-0}"
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    export ATOMFIELD_FREECG_SOURCE="$source_dir"
    export PYTHONPATH="$PWD:$source_dir${PYTHONPATH:+:$PYTHONPATH}"
    "$python_bin" -u -m freecg_study.train rMD17 aspirin freecg --device cuda:0 \
        2>&1 | tee -a "$result_dir/run.log"
fi
printf '\n正式测试结果：%s/test.json\n' "$result_dir"
cat -- "$result_dir/test.json"
