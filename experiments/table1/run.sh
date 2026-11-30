#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
python="$(realpath -s -- "$(command -v "${LFA_PYTHON:-python3}")")"
action="${1:-}"
case "$action" in
    reproduce|train|sweep|list_top_hparams|collect_results) shift ;;
    *)
        echo "Usage: bash experiments/table1/run.sh {reproduce|train|sweep|list_top_hparams|collect_results} [arguments]" >&2
        exit 2
        ;;
esac

export PATH="$(dirname "$python"):$PATH"
export PYTHONPATH="$repo/domain_generalization${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$repo/work/table1/cache}"
if [[ "$action" == reproduce ]]; then
    exec "$python" "$repo/experiments/table1/reproduce.py" "$@"
fi
exec "$python" -m "domainbed.scripts.$action" "$@"
