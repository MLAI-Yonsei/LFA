#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
work="$(realpath -m -- "${LFA_EFFICIENCY_WORK_DIR:-$repo/work/table3}")"
assets="$(realpath -m -- "${LFA_EFFICIENCY_ASSETS_DIR:-$work/assets}")"
python="$(command -v "${LFA_PYTHON:-python3}")"
python="$(realpath -s -- "$python")"
action="${1:-run}"
if (( $# > 0 )); then shift; fi

export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH="$repo:$repo/domain_generalization"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HOME="$work/cache/huggingface" TORCH_HOME="$work/cache/torch"
export TRITON_CACHE_DIR="$work/cache/triton" CUDA_CACHE_PATH="$work/cache/cuda"
export XDG_CACHE_HOME="$work/cache" TMPDIR="$work/tmp"
mkdir -p "$work" "$TMPDIR"
cd "$repo"

case "$action" in
    prepare)
        if (( $# == 0 )); then set -- PACS domain_net weights; fi
        mkdir -p "$assets"
        flock -n "$assets/.prepare.lock" "$python" -m experiments.table3.prepare --assets-dir "$assets" "$@" 2>&1 |
            tee -a "$work/prepare.log"
        ;;
    run)
        flock -n "$work/.run.lock" "$python" -m experiments.table3.benchmark --assets-dir "$assets" --work-dir "$work" "$@" 2>&1 |
            tee -a "$work/queue.log"
        ;;
    summarize)
        "$python" -m experiments.table3.summarize --work-dir "$work" "$@"
        ;;
    *)
        echo "Usage: bash experiments/table3/run.sh {prepare|run|summarize} [arguments]" >&2
        exit 2
        ;;
esac
