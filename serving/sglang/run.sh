#!/usr/bin/env bash
# run.sh <checkpoint> <gpu> <port> [serve.py args]   (serve.py defaults: 64k context per session, 10 clients)
# Needs an Ora checkout (ONE_MODEL_ROOT) with its envs/sglang environment built (SGLANG_PYTHON).
# Everything binds to 127.0.0.1; expose it off-node only through your own tunnel or proxy.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
CKPT=$1; GPU=$2; PORT=$3; shift 3
R=${ONE_MODEL_ROOT:-$(cd "$HERE/../.." && pwd)}
PY=${SGLANG_PYTHON:-$R/envs/sglang/.venv/bin/python}
source "$HERE/../loopback.sh"
enable_loopback
# One process, one GPU: rendezvous through a local file so torch.distributed opens no TCP listener.
INIT=${TMPDIR:-/tmp}/omni-sglang-dist-$PORT; rm -f "$INIT"
cd "$R"
if [[ -z ${CUDA_HOME:-} ]]; then
  unset CUDA_HOME
  for toolkit in /usr/local/cuda-13.4 /usr/local/cuda-13.0 /usr/local/cuda; do
    if [[ -f $toolkit/bin/nvcc && -x $toolkit/bin/nvcc ]]; then
      export CUDA_HOME=$toolkit
      break
    fi
  done
fi
exec env -u VIRTUAL_ENV PATH="${CUDA_HOME:+$CUDA_HOME/bin:}${SGLANG_VENV_BIN:-$(dirname "$PY")}:$PATH" SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE=file://$INIT SGLANG_HOST_IP=127.0.0.1 HOST_IP=127.0.0.1 \
  MASTER_ADDR=127.0.0.1 GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo TP_SOCKET_IFNAME=lo CUDA_VISIBLE_DEVICES=$GPU \
  ${HF_HOME:+HF_HOME=$HF_HOME} TORCHINDUCTOR_COMPILE_THREADS=${TORCHINDUCTOR_COMPILE_THREADS:-1} \
  PYTHONPATH="$HERE:$R:${YAM_DEPS:-$HERE/deps}" \
  "$PY" "$HERE/serve.py" --checkpoint "$CKPT" --host 127.0.0.1 --port "$PORT" "$@"
