#!/usr/bin/env bash
# One-time setup of a fresh GPU node for scripts/playground.sh. Idempotent; every step that is already done is
# skipped, and the independent steps run in parallel (each logs to $AGENT_UI_LOGS/setup-<step>.log):
#   models   the selected Amazon-FAR Ora policy and optional DFlash2 drafter
#            from Hugging Face, or models supplied via a local directory or S3 prefix
#   sglang   the frozen envs/sglang lockfile, playground dependencies and verified streaming patch
#   ora  the abc-rigor submodule, then `uv sync` envs/abc-sim (MuJoCo, abc_sim, mink, viser)
#   assets   the sim scene meshes every task loads (abc-rigor prepare.py, one package per process, in parallel), from
#            SIM_ASSETS_URI (playground.env: a directory or an s3:// prefix of the package tarballs) or else the
#            public mirror in the abc-rigor asset manifest; each tarball is sha256-checked
#   mjshare  build the shared-scene helper once (stations/mjshare, gcc) into the scene cache dir
#   tools    apt: tmux gcc git, EGL (libegl1 libgl1 libopengl0), libglib2.0-0 (cv2), libvulkan1 (3D view) (if missing) · uv
#   trt      (--trt) `uv sync` envs/trtllm (TensorRT-LLM, for playground.sh --engine trt)
#   real     (--real) `uv sync` envs/yam-hardware (i2rt arms, RealSense, the C control stack) for the yam_real station,
#            then a window (the terminal without a display) to pick this station's 2 CAN adapters and 3 cameras into
#            its gitignored playground.env (YAM_CAMERA_*, YAM_CAN_*; ora/robot/devices.py). Alone it sets up only
#            that: a robot station needs neither the sim env nor the model server.
#   voice    (--voice) `uv sync` envs/voice (faster-whisper + Kokoro: live dictation and the spoken replies; playground.sh
#            then starts one voice worker for every tab)
#
#   scripts/playground_setup.sh               # models + SGLang runtime + the sim stations + UI
#   scripts/playground_setup.sh --models-only --precision mixed # mixed policy and drafter
#   scripts/playground_setup.sh --skip-models # use existing exports (also --skip-policy or --skip-drafter)
#   scripts/playground_setup.sh --station-only # simulation and UI with a remote model
#   scripts/playground_setup.sh --server-only --trt # standalone TRT model and runtime
#   scripts/playground_setup.sh --trt                  # TRT playground
#   scripts/playground_setup.sh --lmms                 # image evaluator and Ora SGLang
#   scripts/playground_setup.sh --lmms --sglang --trt  # image evaluator and both Ora backends
#   scripts/playground_setup.sh --lmms --molmoact2     # image evaluator and MolmoAct2 vLLM
#   scripts/playground_setup.sh --real                 # the YAM box: the real station's venv (the model runs elsewhere)
#   scripts/playground_setup.sh --real --sglang        # also serve SGLang on the YAM machine
# Env (or playground.env): CHECKPOINT_URI · DRAFTER_URI · MODELS_DIR (.cache/models) · SIM_ASSETS_URI · AWS credentials for s3:// sources · AGENT_UI_LOGS.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
ENV_FILE=${PLAYGROUND_ENV:-$ROOT/playground.env}  # storage locations and credentials (playground.env.example)
# shellcheck source=/dev/null
if [ -f "$ENV_FILE" ]; then set -a; . "$ENV_FILE"; set +a; fi
MDIR=${MODELS_DIR:-$ROOT/.cache/models}
OM=$ROOT
TRT=0 REAL=0 VOICE=0 SGLANG=0 LMMS=0 MOLMO=0 MODELS_ONLY=0 SKIP_MODELS=0
STATION_ONLY=0 SERVER_ONLY=0 SKIP_POLICY=0 SKIP_DRAFTER=0
unset PRECISION
while (($#)); do
  case $1 in
    --sglang) SGLANG=1; shift ;; --trt) TRT=1; shift ;; --real) REAL=1; shift ;; --voice) VOICE=1; shift ;;
    --models-only) MODELS_ONLY=1; shift ;; --skip-models) SKIP_MODELS=1; shift ;;
    --station-only) STATION_ONLY=1; shift ;; --server-only) SERVER_ONLY=1; shift ;;
    --precision) PRECISION=$2; shift 2 ;;
    --skip-policy) SKIP_POLICY=1; shift ;; --skip-drafter) SKIP_DRAFTER=1; shift ;;
    --lmms) LMMS=1; shift ;; --molmoact2) MOLMO=1; shift ;;
    -h | --help) sed -n '2,/^set -e/{/^set -e/!p}' "$0"; exit 0 ;; *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
export PATH=$HOME/.local/bin:$PATH
t0=$(date +%s)
fetch_dir() (
  local source=$1 dest=$2 parent staging
  parent=$(dirname "$dest")
  mkdir -p "$parent"
  exec 9>"$dest.install.lock"
  flock -x 9
  if [[ -L $dest ]]; then fail "$dest is a symlink. Choose a separate MODELS_DIR for these weights."; fi
  if [[ -f $dest/.complete && -s $dest/model.safetensors && -s $dest/config.json ]]; then echo "$dest: present"; return; fi
  if [[ -d $dest ]]; then
    staging=$dest  # Resume older installs that wrote directly to their destination.
  else
    staging=$(mktemp -d "$parent/.model-XXXXXXXX")
    trap 'rm -rf -- "$staging"' EXIT
  fi
  case $source in
    s3://*) aws s3 sync --only-show-errors --exclude "eval/*" "$source" "$staging" ;;
    *) if [[ $(realpath "$source") != "$(realpath "$staging")" ]]; then cp -a "${source%/}/." "$staging/"; fi ;;
  esac
  [[ -s $staging/model.safetensors && -s $staging/config.json ]] || fail "missing weights or config in $source"
  if [[ -f $staging/SHA256SUMS ]]; then (cd "$staging" && sha256sum -c --quiet --ignore-missing SHA256SUMS); fi
  touch "$staging/.complete"
  if [[ $staging != "$dest" ]]; then mv -T "$staging" "$dest"; fi
  echo "$dest: done"
)
models() {
  local policy=policy draft=dflash2 policy_uri=${CHECKPOINT_URI:-} name uri
  if [[ $PRECISION == fp8 ]]; then policy=policy-fp8; draft=dflash2-fp8; fi
  if [[ $PRECISION == mixed ]]; then policy=policy-nvfp4; draft=dflash2-nvfp4; policy_uri=${MIXED_CHECKPOINT_URI:-}; fi
  # Keep explicitly installed local sources usable in an existing cache.
  if ((!LMMS)) && [[ $policy == policy-fp8 && -z $policy_uri && ! -e $MDIR/$policy && ! -L $MDIR/policy && -s $MDIR/policy/model.safetensors ]]; then policy=policy; fi
  if [[ $draft != dflash2 && -z ${DRAFTER_URI:-} && ! -e $MDIR/$draft && ! -L $MDIR/dflash2 && -s $MDIR/dflash2/model.safetensors ]]; then draft=dflash2; fi
  local names=() hub=()
  ((SKIP_POLICY)) || names+=("$policy")
  ((SKIP_DRAFTER || LMMS)) || names+=("$draft")
  for name in "${names[@]}"; do
    uri=$policy_uri
    [[ $name != "$draft" ]] || uri=${DRAFTER_URI:-}
    if [[ -n $uri ]]; then
      if [[ $(readlink "$MDIR/$name" 2>/dev/null || true) == ".current/$name" ]]; then
        fail "$MDIR/$name points into the Hugging Face snapshot. Use a separate MODELS_DIR for local or S3 exports."
      fi
      fetch_dir "$uri" "$MDIR/$name"
    elif [[ ! -L "$MDIR/$name" && -s "$MDIR/$name/model.safetensors" && -s "$MDIR/$name/config.json" ]]; then
      echo "Using local $MDIR/$name"
    else
      hub+=("$name")
    fi
  done
  if ((${#hub[@]})); then
    local args=(--models-dir "$MDIR" --components "${hub[@]}")
    [ -z "${PLAYGROUND_HF_REPO:-}" ] || args+=(--repo "$PLAYGROUND_HF_REPO")
    [ -z "${PLAYGROUND_HF_REVISION:-}" ] || args+=(--revision "$PLAYGROUND_HF_REVISION")
    env -u UV_PROJECT_ENVIRONMENT -u VIRTUAL_ENV uv run --no-config --script "$ROOT/scripts/playground_models.py" "${args[@]}"
  fi
}
ora() { uv_env envs/abc-sim "import mujoco, abc_sim; print('mujoco', mujoco.__version__)"; }

lmms_eval() { uv_env envs/lmms-eval "import lmms_eval, ora_lmms_eval"; }
molmoact2() {
  local args=()
  ((SKIP_MODELS)) && args+=(--skip-models)
  MODELS_DIR="$MDIR" bash "$ROOT/scripts/eval/molmoact2_vllm/setup.sh" "${args[@]}"
}

uv_env() {  # uv_env <envs/NAME> <import check>: exactly its uv.lock, the interpreter next to the checkouts (as ora)
  export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$(dirname "$OM")/.uv-python}
  local venv=$OM/$1/.venv
  env -u VIRTUAL_ENV -u UV_PROJECT_ENVIRONMENT -u UV_NO_CONFIG uv sync --project "$OM/$1" --python 3.12 --frozen --no-dev "${@:3}"
  "$venv/bin/python" -c "$2"
}
sglang() {
  local args=(--extra playground)
  # An LMMS setup in an existing playground venv must retain its optional packages.
  ((LMMS)) && args=(--inexact)
  uv_env envs/sglang "import sglang, torch; print('sglang', sglang.__version__, 'torch', torch.__version__)" "${args[@]}"
  local python=$OM/envs/sglang/.venv/bin/python
  "$python" "$OM/envs/sglang/apply_patch.py"
  PYTHONPATH="$OM" "$python" -c 'from ora.rl.rollout.sglang_serving import validate_serving_runtime; validate_serving_runtime(audit_files=True)'
  if ((!LMMS)); then PYTHONPATH="$OM:$OM/serving/sglang" "$python" -c 'import omni_yam.front'; fi
}
trtllm() {  # the venv's own OpenMPI (the openmpi wheel, in .venv/lib) serves tensorrt_llm's libmpi.so.40
  # Importing the TRT module initializes MPI, including its local control transport.
  . "$OM/serving/loopback.sh"
  enable_loopback
  export OMPI_MCA_ess_singleton_isolated=1 OMPI_MCA_oob_tcp_if_include=lo OMPI_MCA_btl_tcp_if_include=lo
  export OMPI_MCA_btl=self,vader OMPI_MCA_pml=ob1 UCX_TLS=self,sm PMIX_MCA_ptl_tcp_if_include=lo
  LD_LIBRARY_PATH=$OM/envs/trtllm/.venv/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} uv_env envs/trtllm \
    "import tensorrt_llm; print('tensorrt_llm', tensorrt_llm.__version__)"
}
yam() { uv_env envs/yam-hardware "import i2rt, mujoco; print('i2rt ok, mujoco', mujoco.__version__)"; }
voice() { uv_env envs/voice "import faster_whisper, kokoro; print('faster-whisper', faster_whisper.__version__, '+ kokoro')"; }

assets() {  # every package a scene loads; already-installed ones are skipped by prepare.py
  local py=$OM/envs/abc-sim/.venv/bin/python src=() dir=$ROOT/.cache/sim-assets u=${SIM_ASSETS_URI:-}
  case $u in
    "") ;;
    s3://*) aws s3 sync --only-show-errors "${u%/}/" "$dir/"; src=(--sim-source "$dir") ;;
    *) src=(--sim-source "$u") ;;
  esac
  cd "$OM" && PYTHONPATH=$OM "$py" -m ora.sim.abc.assets --all | sed 's/.*--sim-package //' | tr ' ' '\n' |
    xargs -P "${ASSET_JOBS:-8}" -I{} "$py" "$OM/ora/external/abc-rigor/prepare.py" --sim-package {} "${src[@]}"
  PYTHONPATH=$OM "$py" -m ora.sim.abc.assets --all --check | { ! grep MISSING; }
}

mjshare() {  # needs ora's venv (its MuJoCo headers + library)
  command -v gcc >/dev/null || fail "gcc missing (apt-get install -y gcc)"
  cd "$OM" && PYTHONPATH=$OM "$OM/envs/abc-sim/.venv/bin/python" -c "import sys; sys.path.insert(0, '$ROOT/ora/playground/stations')
import scene_cache; print(scene_cache._share()._name)"
}

install_uv() {
  command -v uv >/dev/null || { curl -fsSL https://astral.sh/uv/0.13.12/install.sh | sh; }
  command -v uv >/dev/null || fail "uv installation failed"
}
tools() {
  local need=() elevate=() commands=(gcc git) c
  ((EUID == 0)) || elevate=(sudo -n)
  ((LMMS)) || commands+=(tmux)
  for c in "${commands[@]}"; do command -v "$c" >/dev/null || need+=("$c"); done
  local libs; libs=$(ldconfig -p)
  if ((SIM || REAL)); then
    [[ $libs == *"libEGL.so.1 "* ]] || need+=(libegl1 libgl1 libopengl0)
    [[ $libs == *"libvulkan.so.1 "* ]] || need+=(libvulkan1)
  fi
  [[ $libs == *"libglib-2.0.so.0 "* ]] || need+=(libglib2.0-0)
  { command -v ffmpeg >/dev/null && [[ $libs == *"libavutil.so"* ]]; } || need+=(ffmpeg)
  ((${#need[@]} == 0)) || { "${elevate[@]}" apt-get update -qq && "${elevate[@]}" env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${need[@]}"; }
  install_uv
  command -v uv "${commands[@]}"
}

fail() { echo "playground_setup: $*" >&2; exit 1; }
step() {  # step <name> <fn>: run in the background, log, remember the pid
  "$2" >"$LOGS/setup-$1.log" 2>&1 &
  PIDS+=($!) NAMES+=("$1"); echo "setup $1 ... (log $LOGS/setup-$1.log)"
}
PIDS=() NAMES=() SUB=()
(( !MOLMO || LMMS )) || fail "--molmoact2 requires --lmms"
(( !LMMS || !(REAL || VOICE || MODELS_ONLY || STATION_ONLY || SERVER_ONLY) )) || fail "--lmms needs an evaluation backend"
(( !STATION_ONLY || !(SERVER_ONLY || SGLANG || TRT || MODELS_ONLY) )) || fail "--station-only cannot install a local model server"
(( !SERVER_ONLY || !(REAL || VOICE || MODELS_ONLY) )) || fail "--server-only installs a model server and its weights"
if ((LMMS)); then PRECISION=${PRECISION-bf16}; fi
PRECISION=${PRECISION-fp8}
[[ $PRECISION =~ ^(bf16|fp8|mixed)$ ]] || fail "--precision must be bf16, fp8 or mixed"
SIM=$(( !LMMS && !REAL && !SERVER_ONLY ))
if ((!REAL && !TRT && !STATION_ONLY && !MOLMO)); then SGLANG=1; fi
if ((MODELS_ONLY)); then
  (( ! SKIP_MODELS )) || fail "--models-only and --skip-models conflict"
  install_uv
  models
  exit
fi
LOGS=$(mkdir -p "${AGENT_UI_LOGS:-$ROOT/logs}" && cd "${AGENT_UI_LOGS:-$ROOT/logs}" && pwd)
tools >"$LOGS/setup-tools.log" 2>&1 || { echo "  tools: FAILED ($LOGS/setup-tools.log)" >&2; exit 1; }  # gcc/git first
if ((SIM)); then
  [ -f "$OM/ora/external/abc-rigor/prepare.py" ] || git -C "$OM" submodule update --init ora/external/abc-rigor
  submodule=ora/external/abc-rigor
  [ "$(git -C "$OM/$submodule" rev-parse HEAD)" = "$(git -C "$OM" rev-parse "HEAD:$submodule")" ] ||
    fail "simulation needs the pinned abc-rigor revision. Check local changes, then run git submodule update $submodule."
fi
if ((TRT || SGLANG)); then
  ((SKIP_MODELS)) || step models models
fi
if ((SGLANG)); then
  if [ -z "${SGLANG_PYTHON:-}" ]; then step sglang sglang
  elif [ ! -x "$SGLANG_PYTHON" ]; then fail "SGLANG_PYTHON=$SGLANG_PYTHON is not executable"; fi
fi
((SIM)) && step ora ora
((LMMS)) && step lmms-eval lmms_eval
((MOLMO)) && step molmoact2 molmoact2
if ((TRT)); then
  if [ -z "${TRT_PYTHON:-}" ]; then step trt trtllm
  elif [ ! -x "$TRT_PYTHON" ]; then fail "TRT_PYTHON=$TRT_PYTHON is not executable"; fi
fi
((REAL)) && step real yam
((VOICE)) && step voice voice
rc=0
for i in "${!PIDS[@]}"; do
  if wait "${PIDS[$i]}"; then echo "  ${NAMES[$i]}: ok"; else echo "  ${NAMES[$i]}: FAILED, see $LOGS/setup-${NAMES[$i]}.log" >&2; rc=1; fi
  if [ "${NAMES[$i]}" = ora ] && ((rc == 0)); then  # both need its venv; they run beside the other steps
    for f in assets mjshare; do
      ($f >"$LOGS/setup-$f.log" 2>&1 && echo "  $f: ok" || { echo "  $f: FAILED ($LOGS/setup-$f.log)" >&2; exit 1; }) &
      SUB+=($!)
    done
  fi
done
for p in ${SUB[@]+"${SUB[@]}"}; do wait "$p" || rc=1; done
if ((REAL && rc == 0)); then  # in the foreground: the operator picks the devices (prefilled from the last pick)
  echo "devices: pick the CAN adapter of each arm and the head / wrist cameras"
  (cd "$OM" && PYTHONPATH=$OM "$OM/envs/yam-hardware/.venv/bin/python" -m ora.robot.devices) ||
    { echo "  devices: not saved; again: PYTHONPATH=$OM $OM/envs/yam-hardware/.venv/bin/python -m ora.robot.devices" >&2; rc=1; }
fi
((rc == 0)) && echo "AGENT_UI_SETUP_DONE in $(($(date +%s) - t0)) s" || exit 1
