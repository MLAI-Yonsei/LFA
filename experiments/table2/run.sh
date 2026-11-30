#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="$repo/reproductions/third_party/Dassl.pytorch${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$repo/work/table2/cache}"
export LFA_CLIP_CACHE_DIR="${LFA_CLIP_CACHE_DIR:-$XDG_CACHE_HOME/clip}"
exec "${LFA_PYTHON:-python3}" "$repo/few_shot/train.py" "$@"
