#!/usr/bin/env bash
# run.sh [serve.py options]: one FlashRT model server on one GPU (serve.py in this directory), in the envs/flashrt
# environment. Needs the setup of this node: scripts/playground_setup.sh --server-only --flashrt.
# Every TCP listener of the process is on loopback (serving/loopback.sh, as in the other engines' launchers).
# Env: FLASHRT_PYTHON (envs/flashrt/.venv/bin/python), FLASHRT_SOURCES (.cache/flashrt), MODELS_DIR (.cache/models).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
ENV_FILE=${PLAYGROUND_ENV:-$ROOT/playground.env}
declare -A resolved=()
switches() {  # Drop CUDA settings and engine switches the playground did not send, even after rereading the file.
  local name
  for name in LD_LIBRARY_PATH CUDA_DEVICE_ORDER "${!FRT_@}" "${!FLASHRT_HYBRID_@}" "${!FLASHRT_THOR_@}" "${!FVK_@}"; do
    [[ ! -v $name || " ${FLASHRT_SWITCHES:-} " == *" $name "* ]] || unset "$name"
  done
}
if [[ ${FLASHRT_ENV_LOADED:-0} == 1 ]]; then
  # FLASHRT_SWITCHES lists the CUDA settings and engine switches resolved by the playground.
  switches
  for frt_key in MODELS_DIR FLASHRT_SOURCES FLASHRT_PYTHON ${FLASHRT_SWITCHES:-}; do
    [[ -v $frt_key ]] && resolved[$frt_key]=${!frt_key}
  done
fi
if [[ -f $ENV_FILE ]]; then
  # The file is still read for its other settings, then the resolved values are put back: here the file may expand
  # against an older tmux server's variables.
  set -a +u; source "$ENV_FILE"; set +a -u
  for frt_key in "${!resolved[@]}"; do
    # The file may have made the same value readonly. Only assign if it changed or was unset.
    [[ -v $frt_key && ${!frt_key} == "${resolved[$frt_key]}" ]] || printf -v "$frt_key" '%s' "${resolved[$frt_key]}"
    export "$frt_key"
  done
  [[ ${FLASHRT_ENV_LOADED:-0} != 1 ]] || switches
fi
PYTHON=${FLASHRT_PYTHON:-$ROOT/envs/flashrt/.venv/bin/python}
[ -x "$PYTHON" ] || { echo "serve_flashrt: FLASHRT_PYTHON=$PYTHON not found. Run scripts/playground_setup.sh --server-only --flashrt on this node." >&2; exit 1; }
printing=0  # --print among the launcher's own options (before --): no server is started
for argument in "$@"; do
  [[ $argument != -- ]] || break
  [[ $argument != --print ]] || printing=1
done
if ((!printing)); then  # a server: its listeners on loopback whatever an option says
  # shellcheck source=/dev/null
  source "$HERE/../loopback.sh"
  enable_loopback
fi
exec env -u VIRTUAL_ENV "$PYTHON" "$HERE/serve.py" "$@"
