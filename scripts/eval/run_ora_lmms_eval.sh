#!/usr/bin/env bash
# Start the image benchmark launcher with the release checkout's configuration.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ -f "${PLAYGROUND_ENV:-playground.env}" ]]; then
  set -a
  source "${PLAYGROUND_ENV:-playground.env}"
  set +a
fi
exec python3 -m scripts.eval.run_image_lmms "$@"
