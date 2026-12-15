#!/usr/bin/env bash
# Install the locked MolmoAct2 serving runtime and prepare its release checkpoint.
set -euo pipefail
project=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$project/../../.." && pwd)
if (( $# > 1 )) || [[ -n "${1:-}" && "$1" != --skip-models ]]; then
    echo "Usage: $0 [--skip-models]" >&2
    exit 2
fi
env -u VIRTUAL_ENV -u UV_PROJECT_ENVIRONMENT -u UV_NO_CONFIG \
    uv sync --project "$project" --python 3.12 --frozen
if [[ "${1:-}" != --skip-models ]]; then
    "$project/.venv/bin/python" "$project/prepare.py" "${MODELS_DIR:-$repo/.cache/models}/molmoact2"
fi
