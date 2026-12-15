#!/usr/bin/env bash
# cluster.sh <checkpoint> <gpus, e.g. 0,1> <ws-port> <yam-ports|-> [serve.py args]
# One node, data-parallel: engine i (GPU gpus[i]) on ws port WS+1+i and $TMPDIR/omni-engine-<port>.sock, then ONE
# front (omni_yam.front) serving every robot port and the client WebSocket on WS. Everything binds to 127.0.0.1.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
CKPT=$1; GPUS=$2; WS=$3; YAM=$4; shift 4
[ "$YAM" = - ] && YAM=
R=${ONE_MODEL_ROOT:-$(cd "$HERE/../.." && pwd)}
export SGLANG_PYTHON=${SGLANG_PYTHON:-$R/envs/sglang/.venv/bin/python}
[ -x "$SGLANG_PYTHON" ] || { echo "SGLANG_PYTHON=$SGLANG_PYTHON is not executable" >&2; exit 1; }
LOG=${OMNI_LOG_DIR:-$HERE/logs}; mkdir -p "$LOG"
pids=(); eng=(); i=0
trap 'kill "${pids[@]}" 2>/dev/null || true' EXIT
trap 'exit 143' INT TERM
for g in ${GPUS//,/ }; do
  p=$((WS + 1 + i)); s=${TMPDIR:-/tmp}/omni-engine-$p.sock
  "$HERE/run.sh" "$CKPT" "$g" "$p" --backend-socket "$s" "$@" > "$LOG/engine-$p.log" 2>&1 &
  pids+=($!); eng+=(--engine "$s@$p"); i=$((i + 1))
done
for k in $(seq 0 $((i - 1))); do
  until grep -qx OMNI_READY "$LOG/engine-$((WS + 1 + k)).log"; do
    kill -0 "${pids[$k]}" 2>/dev/null || { echo "engine $((WS + 1 + k)) died, see $LOG"; exit 1; }; sleep 2
  done
done
echo "engines ready: ${eng[*]}"
cd "$R"
env -u VIRTUAL_ENV PYTHONPATH="$HERE:$R:${YAM_DEPS:-$HERE/deps}" \
  "$SGLANG_PYTHON" -m omni_yam.front "${eng[@]}" --yam-ports "$YAM" --host 127.0.0.1 --ws-port "$WS" \
  ${FRONT_ARGS:-} &
pids+=($!); wait -n
