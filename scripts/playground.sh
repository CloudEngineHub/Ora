#!/usr/bin/env bash
# One-click playground on one GPU node: model servers (SGLang: the BF16 policy + DFlash2 drafter, loaded as FP8 online,
# data parallel over --gpus, one front; or --engine trt: TRT-LLM servers as the reference eval's), N ABC sim
# stations on the shared scene cache, the web UI, optionally a link command. --preset (ora/playground/presets.py)
# sets the stations' cameras and sim clock (and a TRT server's camera contract); the UI and the suite send its frames
# and decode. Every piece runs in its own named tmux session (<prefix>-model / -trt-<i> / -flashrt-<i> / -station-<i> / -prewarm / -web
# / -link), starts in parallel and is gated on readiness; every listener is verified to be 127.0.0.1 only. See
# docs/playground-quickstart.md and docs/playground.md.
#
#   M="--checkpoint /path/to/your/policy-bf16 --drafter /path/to/your/dflash2-bf16"  # or playground.env (setup fetches)
#   scripts/playground.sh --setup $M --gpus 0,1 --stations 6 --station-gpus 2,3  # fresh node: setup first
#   scripts/playground.sh $M --gpus 2,3 --stations 6 --station-gpus 6
#   scripts/playground.sh $M --engine trt --gpus 0,1,2,3 --trt-per-gpu 3 --stations 12 --station-gpus 0,1,2,3  # 12 TRT
#   scripts/playground.sh --engine flashrt --gpus 0 --stations 2 --station-gpus 0  # FlashRT: one server, both stations
#   scripts/playground.sh --model ws://127.0.0.1:18371 --stations 4      # UI + stations on a running model server
#   scripts/playground.sh --preset real --station-adapter yam_real --model ws://127.0.0.1:18371  # the YAM box (model tunneled)
#   scripts/playground.sh --stop [--prefix demo]                          # by session name (never tmux kill-server)
#
# Model: the policy and optional drafter installed for --precision bf16, fp8 or mixed. Use --checkpoint DIR
# and --drafter DIR to override the selected files, or --drafter none to serve a policy alone. --trt-checkpoint DIR
# selects a separate local policy for TRT. --draft-calibration FILE supplies scales for a custom BF16 drafter in mixed mode.
# Options: --setup (run scripts/playground_setup.sh first: the venvs this launch needs, in parallel)
#   · --preset abc-sim · --sim-clock lockstep|realtime (default the preset's: abc-sim lockstep; realtime = the
#   reference's streaming eval) · --engine sglang|trt|flashrt · --gpus LIST (model GPUs; SGLang: one engine each;
#   FlashRT: one server each, serving/flashrt/serve.py with the card's checkpoints unless --precision /
#   --checkpoint / --drafter name others; the suite spreads its stations over the servers, the UI's tabs start on
#   the first: --flashrt-robots N episodes per server)
#   · --model-port 18371 (SGLang front, engines on +1..; TRT and FlashRT: server i on +i) · --model URL [--model-headers FILE: JSON handshake headers, e.g. a gateway token] (use a running server
#   instead; repeatable, first = preferred) · --max-clients 6 (per SGLang engine) · --context N (default the preset's serving context, 131072)
#   · --trt-per-gpu 3 (one session each, ~36 GB) · --stations N (default 4) · --station-gpus LIST (EGL, round-robin)
#   · --no-view (headless sim stations for scoring) · --station-port 8790 (station i: +2i, its 3D view for the browser's WebGL +2i+1) · --task put_plastic_bottles_in_bin
#   · --variant abc_crank · --prewarm [SEEDS] (sim default on, seeds 0: compile task x variant x seeds into the scene
#   cache in the background; --no-prewarm turns it off) · --port 8770 (web) · --diagnostics JSONL (repeatable)
#   · --link-cmd CMD (expose the UI: CMD runs in a restart loop with PORT set, e.g. your tunnel or proxy CLI)
#   · --voice URL (a running voice_worker.py; default: started here as <prefix>-voice when envs/voice is set up:
#     live dictation and a neural voice for every tab, ~2.5 GB on --voice-gpu G, default the last station GPU)
#   · --prefix demo · -- [extra serve.py args]
#   · environment: PLAYGROUND_LOCK_SETUP=1 (a shared public deployment: the stations refuse camera, preset and sim-clock
#     changes and the page shows them read-only) · PLAYGROUND_ENGINE_JSON / PLAYGROUND_ENGINE_ENV (more engine settings)
#     · PLAYGROUND_ENGINE_PROFILE=fast (Blackwell only: FlashInfer attention, FA4 vision attention, CUDA graphs and the
#       drafter shortcuts, about a quarter of the model time per action chunk; default reference: the eager settings)
#     · PLAYGROUND_TASK_DISPLAY=0 (the task menu lists task ids in the catalog's own order: no display names, no
#       postponed tasks last)
#     · PLAYGROUND_USAGE_FILE (the web server keeps its visitor / session / token totals there; not shown to clients)
#     · PLAYGROUND_PLAY_SECONDS (a visit's time at a station, then it is taken back and the page says the server is
#       busy; 0 = no limit) · PLAYGROUND_COOLDOWN_SECONDS (60: before that address gets another) · PLAYGROUND_MAX_PER_IP
#   · --station-adapter abc_da|yam_real (yam_real: one real YAM station, no EGL, in YAM_PYTHON; --preset real)
#   · --rig yam_box|yam (default yam_box; its camera pipeline sets TRT's camera contract) · --rest-pose JSON (Home)
#   · --no-gripper-modes (keep the SDK's MIT gripper; default the rig's: yam_box MIT / FORCE_POS drives, starting FORCE_POS at 3 N·m)
#   · --record-dir DIR (default $AGENT_UI_LOGS/recordings): the stations' episode MCAPs from the UI's record button, kept
#   here on the node and downloaded by the browser (docs/playground.md "Episode recording"); the suite's --record is separate
# Env: CHECKPOINT, DRAFTER, TRT_CHECKPOINT (as the flags; FlashRT takes only the flags), FLASHRT_PYTHON
#   (envs/flashrt/.venv/bin/python), FLASHRT_SOURCES (.cache/flashrt), SGLANG_PYTHON (envs/sglang/.venv/bin/python), TRT_PYTHON
#   (envs/trtllm/.venv/bin/python), ABC_PYTHON (envs/abc-sim/.venv/bin/python), YAM_PYTHON
#   (envs/yam-hardware/.venv/bin/python; the real station and, without SGLang, the web UI), YAM_DEPS, AGENT_UI_LOGS (./logs), ABC_MJB_CACHE,
#   PLAYGROUND_VULKAN_LIB (a directory with libvulkan.so.1, when the node has no system Vulkan loader: the 3D view)
#   (/dev/shm/abc-mjb), ABC_MJB_MAX_GB (450), ABC_PREFETCH / ABC_PREFETCH_SLOTS / ABC_PREFETCH_JOBS (the stations' scene prefetch),
#   YAM_WHISPER_CLI / YAM_WHISPER_MODEL (dictation).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
ENV_FILE=${PLAYGROUND_ENV:-$ROOT/playground.env}  # storage locations and credentials (playground.env.example)
# shellcheck source=/dev/null
if [ -f "$ENV_FILE" ]; then set -a; . "$ENV_FILE"; set +a; fi
MDIR=${MODELS_DIR:-$ROOT/.cache/models}
UI=$ROOT/ora/playground OM=$ROOT
PREFIX=demo PORT=8770 MPORT=18371 GPUS="" MAXC=6 CTX="" NST=4 SGPUS=0 SPORT=8790 TASK=put_plastic_bottles_in_bin VARIANT=abc_crank
RECDIR="" CLOCK="" PRESET=abc-sim ADAPTER=abc_da RIG=yam_box REST="" GMODES=1 ENGINE=sglang TPG=3 MODELS=() DIAGS=() SERVE_ARGS=() SETUP=0 PREWARM="" LINK="" STOP=0
CKPT=${CHECKPOINT:-} DRAFT=${DRAFTER:-} TCKPT=${TRT_CHECKPOINT:-} PREC="" CALIBRATION=${MIXED_DRAFT_CALIBRATION:-} VIEW=1
FCKPT="" FDRAFT="" FPREC="" FROBOTS=""  # --engine flashrt: what the command line names (else the card's own)
VOICE=${VOICE_URL:-} VPY=${VOICE_PYTHON:-$ROOT/envs/voice/.venv/bin/python} VGPU=${VOICE_GPU:-} VPORT=${VOICE_PORT:-8779}
while (($#)); do
  case $1 in
    --gpus) GPUS=$2; shift 2 ;;
    --model-port) MPORT=$2; shift 2 ;;
    --model) MODELS+=("$2"); shift 2 ;;
    --model-headers) MODEL_HEADERS=$2; shift 2 ;;
    --max-clients) MAXC=$2; shift 2 ;;
    --context) CTX=$2; shift 2 ;;
    --stations) NST=$2; shift 2 ;;
    --station-gpus) SGPUS=$2; shift 2 ;;
    --station-port) SPORT=$2; shift 2 ;;
    --task) TASK=$2 TASK_SET=1; shift 2 ;;
    --variant) VARIANT=$2; shift 2 ;;
    --prewarm) if [[ ${2:-} =~ ^[0-9,-]+$ ]]; then PREWARM=$2; shift 2; else PREWARM=0; shift; fi ;;
    --no-prewarm) PREWARM=off; shift ;;
    --port) PORT=$2; shift 2 ;;
    --voice) VOICE=$2; shift 2 ;;
    --voice-gpu) VGPU=$2; shift 2 ;;
    --diagnostics) DIAGS+=("$(realpath "$2")"); shift 2 ;;
    --setup) SETUP=1; shift ;;
    --preset) PRESET=$2; shift 2 ;;
    --sim-clock) CLOCK=$2; shift 2 ;;
    --station-adapter) ADAPTER=$2; shift 2 ;;
    --rig) RIG=$2; shift 2 ;;
    --rest-pose) REST=$(realpath "$2"); shift 2 ;;
    --no-gripper-modes) GMODES=0; shift ;;
    --record-dir) RECDIR=$2; shift 2 ;;
    --engine) ENGINE=$2; shift 2 ;;
    --trt-per-gpu) TPG=$2; shift 2 ;;
    --flashrt-robots) FROBOTS=$2; shift 2 ;;
    --checkpoint) CKPT=$2 FCKPT=$2; shift 2 ;;
    --drafter) DRAFT=$2 FDRAFT=$2; shift 2 ;;
    --trt-checkpoint) TCKPT=$2; shift 2 ;;
    --precision) PREC=$2 FPREC=$2; shift 2 ;;
    --draft-calibration) CALIBRATION=$2; shift 2 ;;
    --no-view) VIEW=0; shift ;;
    --link-cmd) LINK=$2; shift 2 ;;
    --prefix) PREFIX=$2; shift 2 ;;
    --stop) STOP=1; shift ;;
    --) shift; SERVE_ARGS+=("$@"); break ;;
    -h | --help) sed -n '2,/^set -e/{/^set -e/!p}' "$0"; exit 0 ;;
    *) echo "unknown option $1 (see --help)" >&2; exit 2 ;;
  esac
done

sessions() { tmux ls -F '#S' 2>/dev/null | grep -E "^$PREFIX-(model|web|link|prewarm|voice|(trt|flashrt|station)-[0-9]+)$" || true; }
if ((STOP)); then  # Ctrl-C first (model servers release their GPUs cleanly), then the session by name; all at once
  ss=$(sessions | sort -r); pids=$(for s in $ss; do tmux list-panes -t "$s" -F '#{pane_pid}' 2>/dev/null; done)
  for s in $ss; do tmux send-keys -t "$s" C-c; done
  for ((i = 0; i < 30; i++)); do [ -z "$(sessions)" ] && break; sleep 1; done
  for s in $(sessions); do tmux kill-session -t "$s" 2>/dev/null || true; done
  for p in $pids; do pkill -TERM -s "$p" 2>/dev/null || true; done  # what a pane left behind (its processes share the pane shell's session id)
  for s in $ss; do echo "stopped $s"; done
  exit 0
fi

fail() { echo "playground: $*" >&2; exit 1; }
[[ $ADAPTER =~ ^(abc_da|yam_real)$ ]] || fail "--station-adapter is abc_da or yam_real"
[[ $ENGINE =~ ^(sglang|trt|flashrt)$ ]] || fail "--engine is sglang, trt or flashrt"
[[ ${PREC:-fp8} =~ ^(bf16|fp8|mixed)$ ]] || fail "--precision is fp8, bf16 or mixed"
[[ $ENGINE != flashrt || ${FPREC:-fp8} != bf16 ]] || fail "--engine flashrt serves --precision fp8 or mixed (pre-quantized weights)"
[ -n "$GPUS" ] || ((${#MODELS[@]})) || fail "give --gpus LIST (serve the model) or --model URL (use a running one)"
if ((SETUP)); then
  sargs=()
  [ "$ADAPTER" != yam_real ] || sargs+=(--real)
  if [ -n "$GPUS" ]; then
    sargs+=("--$ENGINE")
    [ -z "$PREC" ] || sargs+=(--precision "$PREC")
    if [[ $ADAPTER == abc_da && $NST == 0 ]]; then sargs+=(--server-only); fi
    if [[ $ENGINE == flashrt ]]; then
      [ -z "$FCKPT" ] || sargs+=(--skip-policy)
      [ -z "$FDRAFT" ] || sargs+=(--skip-drafter)
      # the setup reads the given policy's pair as the launcher will: the drafter it installs is that pair's
      [ -z "$FCKPT" ] || sargs+=(--given-policy "$FCKPT")
    else
      if [[ -n $CKPT || ( $ENGINE == trt && -n $TCKPT ) ]]; then sargs+=(--skip-policy); fi
      [ -z "$DRAFT" ] || sargs+=(--skip-drafter)
    fi
  else
    sargs+=(--station-only)
  fi
  "$ROOT/scripts/playground_setup.sh" ${sargs[@]+"${sargs[@]}"} || exit 1
fi
SPY=${SGLANG_PYTHON:-$OM/envs/sglang/.venv/bin/python}
APY=${ABC_PYTHON:-$OM/envs/abc-sim/.venv/bin/python}
YPY=${YAM_PYTHON:-$OM/envs/yam-hardware/.venv/bin/python}
TPY=${TRT_PYTHON:-$OM/envs/trtllm/.venv/bin/python}
FPY=${FLASHRT_PYTHON:-$OM/envs/flashrt/.venv/bin/python}
TLIB=$(dirname "$(dirname "$TPY")")/lib  # the venv's OpenMPI (the openmpi wheel): libmpi.so.40 for tensorrt_llm
LOGS=$(mkdir -p "${AGENT_UI_LOGS:-$ROOT/logs}" && cd "${AGENT_UI_LOGS:-$ROOT/logs}" && pwd)
RECDIR=$(mkdir -p "${RECDIR:-$LOGS/recordings}" && cd "${RECDIR:-$LOGS/recordings}" && pwd)
# the pinned submodules ahead of the venv's editable installs (which may point at another checkout)
PP=$OM:$OM/ora/external/abc-rigor
# the scene cache's place and size cap, given to each session's command: a tmux session takes its environment from the
# tmux server, which may be older than this script, so an export here would not reach the stations (cap back at its default)
MJB="ABC_MJB_CACHE=$(printf %q "${ABC_MJB_CACHE:-/dev/shm/abc-mjb}") ABC_MJB_MAX_GB=${ABC_MJB_MAX_GB:-450}"
for v in ABC_PREFETCH ABC_PREFETCH_SLOTS ABC_PREFETCH_JOBS; do [ -n "${!v:-}" ] && MJB+=" $v=$(printf %q "${!v}")"; done
# glibc: transparent huge pages for the big model buffers, and a fixed mmap threshold so freed scene memory goes
# back to the OS (C + N x c: the scene cache is shared, each client keeps ~0.5 GB)
TUNE=glibc.malloc.hugetlb=1:glibc.malloc.mmap_threshold=4194304

if [ "$ADAPTER" = yam_real ]; then  # one real station: the rig's own venv runs it (and the UI, if no SGLang here)
  [ -x "$YPY" ] || fail "YAM_PYTHON=$YPY not found (ora envs/yam-hardware venv)"
  APY=$YPY NST=1 PREWARM=off PRESET=real
elif [[ $NST == 0 && -n $GPUS ]]; then
  APY=$SPY
  [ "$ENGINE" != trt ] || APY=$TPY
  [ "$ENGINE" != flashrt ] || APY=$FPY
  PREWARM=off
fi
if [ "$ENGINE" != sglang ] || [ -z "$GPUS" ]; then SPY=$APY; fi
[ -x "$SPY" ] || fail "playground Python not found at $SPY (run with --setup)"
# CPU layout: each station its own K cores (PLAYGROUND_STATION_CORES, default 6, at least 4; PLAYGROUND_NCPU = the cores
# to lay out, default nproc) at the top (server, physics, cameras, 3D view x K-3: PLAYGROUND_CPUS_*), the
# model and web below them, so rendering, physics and inference never share a core (too few cores: no pinning).
# A station's cores are all on one NUMA node: a 3D view whose cores sit on two sockets draws a quarter slower.
NCPU=${PLAYGROUND_NCPU:-$(nproc)} K=${PLAYGROUND_STATION_CORES:-6}; SCPU=0; MPIN=""; SBASE=()
if ((NCPU - K * NST >= 8)); then
  EDGES=$(cat /sys/devices/system/node/node*/cpulist 2>/dev/null | sed -n 's/^\([0-9]*\)[-,].*/\1/p'); top=$NCPU
  for ((i = NST - 1; i >= 0; i--)); do  # blocks from the top down; one that would cross a node's first core starts below it
    for e in $EDGES; do ((e > top - K && e < top)) && top=$e; done
    SBASE[i]=$((top - K)); top=$((top - K))
  done
  ((top >= 8)) && { SCPU=$top; MPIN="taskset -c 0-$((SCPU - 1))"; }
fi
# a station's background scene compiles (its prefetch children, at nice 10) run on the model's cores, off every station's
pins() { ((SCPU)) || return 0; local c=${SBASE[$1]}; echo "PLAYGROUND_CPUS_SERVER=$c PLAYGROUND_CPUS_PHYSICS=$((c + 1)) \
PLAYGROUND_CPUS_CAMERA=$((c + 2)) PLAYGROUND_CPUS_VIEW=$(seq -s, $((c + 3)) $((c + K - 1))) PLAYGROUND_CPUS_COMPILE=$(seq -s, 0 $((SCPU - 1)))"; }
VK=${PLAYGROUND_VULKAN_LIB:+LD_LIBRARY_PATH=$PLAYGROUND_VULKAN_LIB}  # the 3D view's Vulkan loader, if not the system's
[ -x "$APY" ] || fail "ABC_PYTHON=$APY not found (ora envs/abc-sim venv)"
if ((NST)) && [[ $ADAPTER == abc_da ]]; then
  command -v gcc >/dev/null || fail "gcc is needed once per node to build the shared-scene helper (stations/mjshare)"
fi
# the preset's model frames (TRT's fixed camera contract; a real station: its rig's camera pipeline) and decode: presets.py
preset_values=$(PYTHONPATH=$PP "$APY" -c "import sys; from ora.playground.presets import PRESETS as P
p, cams = P[sys.argv[1]], P[sys.argv[1]]['camera_shapes']; sv = p['serving']
if sys.argv[2] == 'yam_real':
    from ora.playground.stations.yam_real import camera_pipeline, pipeline_out
    cams = ['%dx%d' % pipeline_out(c) for c in camera_pipeline(sys.argv[3])]
print(','.join(cams), ','.join(map(str, p['decode'].values())), sv['precision'], sv['context'], sv['max_text_tokens'])" "$PRESET" "$ADAPTER" "$RIG") || fail "unknown --preset $PRESET / --rig $RIG"
read -r PCAMS PDEC PPREC PCTX PTXT <<<"$preset_values"
PREC=${PREC:-$PPREC} CTX=${CTX:-$PCTX}  # the preset's serving setup unless given
policy_dir=$MDIR/policy; draft_dir=$MDIR/dflash2
if [[ $PREC == mixed ]]; then policy_dir=$MDIR/policy-nvfp4; fi
if [[ $PREC == fp8 && -f $MDIR/policy-fp8/model.safetensors ]]; then policy_dir=$MDIR/policy-fp8; fi
suffix=$PREC; [[ $PREC != mixed ]] || suffix=nvfp4
if [[ -f $MDIR/dflash2-$suffix/model.safetensors ]]; then draft_dir=$MDIR/dflash2-$suffix; fi
[ -n "$CKPT" ] || [ ! -f "$policy_dir/model.safetensors" ] || CKPT=$policy_dir
[ -n "$DRAFT" ] || [ ! -f "$draft_dir/model.safetensors" ] || DRAFT=$draft_dir
TCKPT=${TCKPT:-$CKPT}
BLACKWELL=0
if [ -n "$GPUS" ] && [ "$ENGINE" != flashrt ]; then  # validate the selected policy and drafter (FlashRT: its launcher does)
  c=$CKPT; [ "$ENGINE" = trt ] && c=$TCKPT
  [ -f "$c/model.safetensors" ] || fail "give --checkpoint /path/to/your/policy-bf16 or CHECKPOINT_URI in playground.env (no model.safetensors in '$c')"
  [ "$DRAFT" = none ] || [ -f "$DRAFT/draft_vocab.safetensors" ] || fail "give --drafter /path/to/your/dflash2-bf16 or DRAFTER_URI in playground.env (the DFlash2 drafter with its draft_vocab.safetensors; '$DRAFT')"
  c=$(realpath "$c")
  if [ "$ENGINE" = trt ]; then TCKPT=$c; else CKPT=$c; fi
  [ "$DRAFT" = none ] || DRAFT=$(realpath "$DRAFT")
  [ "$ENGINE" = sglang ] || [ -x "$TPY" ] || fail "TRT_PYTHON=$TPY not found (ora envs/trtllm venv: playground_setup.sh --trt)"
  capabilities=$(nvidia-smi -i "$GPUS" --query-gpu=compute_cap --format=csv,noheader) || fail "unable to identify model GPUs $GPUS"
  if ! grep -qvE '^(10|11|12)\.[0-9]+$' <<<"$capabilities"; then BLACKWELL=1; fi
  if [ "$PREC" = mixed ]; then
    ((BLACKWELL)) || fail "mixed NVFP4/FP8 requires a Blackwell GPU for every model server (got $capabilities)"
    [ -f "$c/hf_quant_config.json" ] || fail "mixed precision requires a calibrated NVFP4 policy (use $MDIR/policy-nvfp4)"
    [[ $DRAFT == none ]] || CALIBRATION=$("$APY" "$OM/scripts/export/nvfp4/draft_calibration.py" "$c" "$DRAFT" ${CALIBRATION:+"$CALIBRATION"}) || fail "invalid draft calibration"
  elif [ -f "$c/hf_quant_config.json" ]; then
    fail "--precision $PREC needs BF16 source weights; $c is a quantized policy"
  fi
fi
# FlashRT: its launcher validates (the environment, the engine's checkout and library, the card, the checkpoints).
# It is asked here, with each server's own command line, so that a mistake stops the launch before a session starts.
G=() fargs=() fenv=() fr=0
if [ -n "$GPUS" ] && [ "$ENGINE" = flashrt ]; then
  IFS=, read -ra G <<<"$GPUS"
  fr=${FROBOTS:-$(((NST + ${#G[@]} - 1) / ${#G[@]}))}; ((fr > 0)) || fr=1
  fargs=(--preset "$PRESET" --cameras "$PCAMS" --context "$CTX" --robots "$fr")
  [ -z "$FPREC" ] || fargs+=(--precision "$FPREC"); [ -z "$FCKPT" ] || fargs+=(--checkpoint "$FCKPT")
  [ -z "$FDRAFT" ] || fargs+=(--drafter "$FDRAFT")
  # A long-lived tmux server may have different paths, CUDA settings and engine switches. Pass the resolved
  # values (including explicit empty strings). run.sh drops any stale settings absent from this launch.
  switches=()
  for v in LD_LIBRARY_PATH CUDA_DEVICE_ORDER; do [[ -v $v ]] && switches+=("$v"); done
  for v in "${!FRT_@}" "${!FLASHRT_HYBRID_@}" "${!FLASHRT_THOR_@}" "${!FVK_@}"; do switches+=("$v"); done
  fenv=(env FLASHRT_ENV_LOADED=1 "MODELS_DIR=$MDIR" "FLASHRT_SOURCES=${FLASHRT_SOURCES:-$OM/.cache/flashrt}"
        "FLASHRT_PYTHON=$FPY" "PLAYGROUND_ENV=$ENV_FILE" "FLASHRT_SWITCHES=${switches[*]-}")
  for v in ${switches[@]+"${switches[@]}"}; do fenv+=("$v=${!v}"); done
  ((${#SERVE_ARGS[@]} == 0)) || fargs+=(-- "${SERVE_ARGS[@]}")
  for ((i = 0; i < ${#G[@]}; i++)); do  # (the command line of each server below, with --print)
    "${fenv[@]}" "$OM/serving/flashrt/run.sh" --print --gpu "${G[$i]}" --port "$((MPORT + i))" "${fargs[@]}" >/dev/null ||
      fail "FlashRT cannot serve GPU ${G[$i]} (the reason is above); nothing was started"
  done
fi
[ -z "$(sessions)" ] || fail "sessions exist: $(sessions | tr '\n' ' '); run $0 --stop --prefix $PREFIX"
# A fresh log per launch: the readiness checks grep the log, and a previous launch's ready line must not count.
for f in "$LOGS/$PREFIX"-*.log; do [ -f "$f" ] && mv -f "$f" "$f.prev"; done

listen_addrs() {  # local addresses LISTENing on a port (/proc, works without ss)
  local hex; hex=$(printf ':%04X' "$1")
  awk -v h="$hex" '$4 == "0A" && substr($2, length($2) - 4) == h { print $2 }' /proc/net/tcp /proc/net/tcp6 2>/dev/null
}
check_loopback() {  # every listener on the port must be 127.0.0.1 / ::1, else stop that session
  local a found=0
  for a in $(listen_addrs "$2"); do
    found=1
    case ${a%:*} in 0100007F | 00000000000000000000000001000000) ;; *) tmux kill-session -t "$1"; fail "$1 bound ${a%:*} on :$2, not loopback; stopped" ;; esac
  done
  ((found)) || fail "$1: nothing listening on :$2"
}
wait_for() {  # wait_for <session> <log> <pattern> <seconds>
  local i
  for ((i = 0; i < $4; i++)); do
    grep -q "$3" "$2" 2>/dev/null && return 0
    tmux has-session -t "$1" 2>/dev/null || { tail -20 "$2" >&2; fail "$1 exited (log $2)"; }
    sleep 1
  done
  fail "$1 not ready after $4 s (log $2)"
}
q() { printf '%q ' "$@"; }
t0=$(date +%s)

# 1. model servers (the slowest piece: weights + CUDA graphs), in the background
TRTS=()
if [ -n "$GPUS" ] && [ "$ENGINE" = trt ]; then
  source "$OM/serving/loopback.sh"
  enable_loopback
  # Each server has one isolated OpenMPI singleton.
  IFS=, read -ra G <<<"$GPUS"; IFS=, read -ra C <<<"$PCAMS"; IFS=, read -ra D <<<"$PDEC"
  trt_serve=scripts/serve_qwen35_trt_streaming.py; weights=fp8; [ "$PREC" != bf16 ] || weights=bf16
  targs=(--embodiment-id xdof_bimanual_chunk_rel_eef_rot6d_measured_anchor --camera "base_0_rgb=${C[0]}"
    --camera "left_wrist_0_rgb=${C[1]}" --camera "right_wrist_0_rgb=${C[2]}" --action-decoder-device cuda
    --text-temperature "${D[0]}" --text-top-k "${D[1]}" --action-temperature "${D[2]}" --action-top-k "${D[3]}"
    --max-context-tokens "$CTX" --text-graph-capacity "$CTX" --allow-recurrent-approximation --max-text-tokens "$PTXT"
    --decoder-weights "$weights" --drafter-weights "$PREC" --reuse-sessions --fixed-capacity-state-padding
    --startup-warmup-prompt "$(cat "$UI/trt_warmup_prompt.txt")" ${SERVE_ARGS[@]+"${SERVE_ARGS[@]}"})
  if [ "$PREC" = mixed ]; then trt_serve=scripts/export/nvfp4/serve.py; [[ -z $CALIBRATION ]] || targs+=(--draft-calibration "$CALIBRATION"); fi
  [ "$DRAFT" = none ] || targs+=(--text-drafter "$DRAFT")  # --drafter none: plain decoding, no DFlash2
  for ((i = 0; i < ${#G[@]} * TPG; i++)); do
    p=$((MPORT + i)) tlog=$LOGS/$PREFIX-trt-$i.log; : >"$tlog"
    # a server whose CUDA context dies (TRT_CUDA_CONTEXT_LOST, exit 70) restarts on its port, like a sim station
    tmux new -d -s "$PREFIX-trt-$i" "trap 'exit 0' INT TERM; cd $(q "$OM") && while :; do CUDA_VISIBLE_DEVICES=${G[$((i / TPG))]} \
PYTHONPATH=$(q "$PP") CUDA_HOME=$(q "${CUDA_HOME:-$TLIB/python3.12/site-packages/nvidia/cu13}") LD_PRELOAD=$(q "$LD_PRELOAD") LD_LIBRARY_PATH=$(q "$TLIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}") OMPI_MCA_ess_singleton_isolated=1 OMPI_MCA_oob_tcp_if_include=lo OMPI_MCA_btl_tcp_if_include=lo \
OMPI_MCA_btl=self,vader OMPI_MCA_pml=ob1 UCX_TLS=self,sm PMIX_MCA_ptl_tcp_if_include=lo $(q "$TPY" "$trt_serve" --engine-checkpoint \
"$TCKPT" --host 127.0.0.1 --port "$p" "${targs[@]}") 2>&1 | tee -a $tlog; \
echo \"TRT_EXIT \${PIPESTATUS[0]} \$(date +%T): restarting in 3 s\" | tee -a $tlog; sleep 3; done"
    TRTS+=("$p") MODELS+=("ws://127.0.0.1:$p")
  done
  echo "model: ${#TRTS[@]} TRT servers on GPUs $GPUS ($TPG each) -> 127.0.0.1:$MPORT..$((MPORT + ${#TRTS[@]} - 1)), cameras $PCAMS"
fi
if [ -n "$GPUS" ] && [ "$ENGINE" = sglang ]; then
  # SGLang's DFLASH reads the drafter in its own layout: a converted copy (config + mask embedding, weights linked)
  draft_args=()
  if [[ $DRAFT != none ]]; then
    draft_cache=$ROOT/.cache/dflash2-sglang; mkdir -p "$draft_cache"
    key=$({ stat -Lc '%d %i %s %y' "$DRAFT/model.safetensors"; sha256sum "$DRAFT/config.json" "$CKPT/tokenizer.json" \
      "$OM/scripts/export/dflash2_to_sglang.py"; realpath "$DRAFT"; } | sha256sum | cut -c1-24)
    SDRAFT=$draft_cache/$key
    (flock -x 9
     if [ ! -d "$SDRAFT" ]; then
       tmp=$(mktemp -d "$draft_cache/build.XXXXXXXX"); trap 'rm -rf "$tmp"' EXIT
       "$SPY" "$OM/scripts/export/dflash2_to_sglang.py" --src "$(realpath "$DRAFT")" --dst "$tmp" --target-tokenizer "$CKPT" >/dev/null \
         && mv "$tmp" "$SDRAFT" || exit 1
     fi) 9>"$draft_cache/$key.lock" || fail "converting --drafter $DRAFT for SGLang"
    draft_args=(--dflash "$SDRAFT")
  fi
  quant=(); [ "$PREC" = fp8 ] && quant=(--quantization fp8)
  model_env=("PLAYGROUND_PRECISION=$PREC"); graph=breakable; engine_json='{"enable_mixed_chunk":true}'
  # PLAYGROUND_ENGINE_THREADS: cap each engine's CPU thread pools (a container with a small thread budget)
  [ -z "${PLAYGROUND_ENGINE_THREADS:-}" ] || for v in OMP MKL OPENBLAS NUMEXPR RAYON; do model_env+=("${v}_NUM_THREADS=$PLAYGROUND_ENGINE_THREADS"); done
  case ${PLAYGROUND_ENGINE_PROFILE:-reference} in reference | normal) FAST=0 ;; fast) FAST=1 ;; *) fail "PLAYGROUND_ENGINE_PROFILE is reference (default) or fast" ;; esac
  if ((BLACKWELL && !FAST)); then
    # The B200 reference uses eager Triton attention. The H200 graph shortcuts require a captured drafter sampler.
    graph=off
    # A first launch compiles FlashInfer's top-k kernels inside the scheduler during warmup.
    engine_json='{"attention_backend":"triton","enable_mixed_chunk":true,"watchdog_timeout":1800,"cuda_graph_config":{"decode":{"backend":"disabled"},"prefill":{"backend":"disabled"}}}'
    model_env+=("DFLASH_GDN_FOLD=${DFLASH_GDN_FOLD:-0}" "DFLASH_TAIL_GRAPH=${DFLASH_TAIL_GRAPH:-0}"
      "DFLASH_APPEND_GRAPH=${DFLASH_APPEND_GRAPH:-0}" "DFLASH_SHORT_BLOCK=${DFLASH_SHORT_BLOCK:-0}"
      "DFLASH_ACTION_SKIP=${DFLASH_ACTION_SKIP:-0}" "OMNI_VISION_GRAPH=${OMNI_VISION_GRAPH:-0}"
      "SGLANG_FORCE_FP8_MARLIN=${SGLANG_FORCE_FP8_MARLIN:-0}")
  else
    model_env+=("DFLASH_ACTION_SKIP=${DFLASH_ACTION_SKIP:-1}")
    if ((BLACKWELL)); then  # PLAYGROUND_ENGINE_PROFILE=fast: FlashInfer attention, FA4 vision attention, CUDA graphs, drafter shortcuts
      model_env+=("OMNI_ATTENTION_BACKEND=${OMNI_ATTENTION_BACKEND:-flashinfer}" "OMNI_VISION_ATTENTION=${OMNI_VISION_ATTENTION:-fa4}")
      # with the NVFP4 drafter its tail / append graphs fault under concurrent load (CUDA illegal memory access): off
      [ "$PREC" != mixed ] || model_env+=("DFLASH_TAIL_GRAPH=${DFLASH_TAIL_GRAPH:-0}" "DFLASH_APPEND_GRAPH=${DFLASH_APPEND_GRAPH:-0}")
    fi
  fi
  if [ "$PREC" = mixed ]; then
    quant=(--quantization modelopt_fp4)
    model_env+=("SGLANG_EXTERNAL_MODEL_PACKAGE=ora_sglang_mixed" "MIXED_DRAFT_CALIBRATION=$CALIBRATION"
      "SGLANG_DISABLE_SILU_FP4_QUANT_FUSION=1" "SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16=0" "SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION=0")
  fi
  # PLAYGROUND_ENGINE_JSON: more engine settings, as JSON members ('"prefill_decode_interval": 5'); PLAYGROUND_ENGINE_ENV:
  # more engine environment ("OMNI_VISION_PER_REQUEST=0"); both win over the defaults above
  [ -z "${PLAYGROUND_ENGINE_JSON:-}" ] || engine_json="${engine_json%\}},$PLAYGROUND_ENGINE_JSON}"
  # shellcheck disable=SC2206
  [ -z "${PLAYGROUND_ENGINE_ENV:-}" ] || model_env+=($PLAYGROUND_ENGINE_ENV)
  mlog=$LOGS/$PREFIX-model.log; : >"$mlog"; sa=""; ((${#SERVE_ARGS[@]})) && sa=$(q "${SERVE_ARGS[@]}")
  tmux new -d -s "$PREFIX-model" "export PATH=$(dirname "$SPY"):\$PATH; cd $(q "$OM/serving/sglang") && \
OMNI_VISION_PREENCODE=0 OMNI_GDN_PREFILL_GRAPH=0 DFLASH_GUARD_V2=0 DFLASH_LIGHT_ACCEPT=1 \
env $(q "${model_env[@]}") SGLANG_PYTHON=$(q "$SPY") ${YAM_DEPS:+YAM_DEPS=$(q "$YAM_DEPS")} OMNI_LOG_DIR=$(q "$LOGS/$PREFIX-model") \
$MPIN ./cluster.sh $(q "$CKPT" "$GPUS" "$MPORT" - --max-clients "$MAXC" --max-context-tokens "$CTX" --max-text-tokens "$PTXT" \
"${quant[@]}" "${draft_args[@]}" --prefill-graph "$graph" --engine-json "$engine_json") $sa 2>&1 | tee $mlog"
  MODELS=("ws://127.0.0.1:$MPORT" ${MODELS[@]+"${MODELS[@]}"})
  echo "model: GPUs $GPUS -> front 127.0.0.1:$MPORT ($PREC, ${CTX} ctx, $MAXC clients/engine; log $mlog)"
fi

# FlashRT: one native server per model GPU (serving/flashrt/serve.py: the card's program and checkpoints, the
# preset's cameras and decode), each with an episode for every station it serves
FRTS=()
if [ -n "$GPUS" ] && [ "$ENGINE" = flashrt ]; then  # (the command line and environment validated above)
  for ((i = 0; i < ${#G[@]}; i++)); do
    p=$((MPORT + i)) flog=$LOGS/$PREFIX-flashrt-$i.log; : >"$flog"
    tmux new -d -s "$PREFIX-flashrt-$i" "cd $(q "$PWD") && $(q "${fenv[@]}" "$OM/serving/flashrt/run.sh" \
      --gpu "${G[$i]}" --port "$p" "${fargs[@]}") 2>&1 | tee $(q "$flog")"
    FRTS+=("$p") MODELS+=("ws://127.0.0.1:$p")
  done
  echo "model: ${#FRTS[@]} FlashRT server(s) on GPU(s) $GPUS ($fr episodes each) -> 127.0.0.1:$MPORT..$((MPORT + ${#FRTS[@]} - 1)), cameras $PCAMS"
fi

# 2. scene prewarm (sim default: seed 0 of every task x robot, in the background at low priority; the stations share
#    the cache and need nothing from it to start; a cached scene is skipped, so later starts cost nothing)
PREWARM=${PREWARM:-0}; [ "$PREWARM" = off ] && PREWARM=""
if [ -n "$PREWARM" ]; then
  plog=$LOGS/$PREFIX-prewarm.log; : >"$plog"
  tmux new -d -s "$PREFIX-prewarm" "cd $(q "$OM") && $MJB GLIBC_TUNABLES=$TUNE MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=${SGPUS%%,*} \
PYTHONPATH=$(q "$PP") nice -n 10 $(q "$APY" "$UI/tools/prewarm_scenes.py") --workers ${PREWARM_JOBS:-8} --seeds $PREWARM --first $(q "$TASK") 2>&1 | tee $plog"
  echo "prewarm: seeds $PREWARM, all tasks x variants (log $plog)"
fi

# 3. stations, round-robin over the EGL GPUs (or the one real station)
IFS=, read -ra SG <<<"$SGPUS"; STATIONS=()
if [ "$ADAPTER" = yam_real ]; then
  slog=$LOGS/$PREFIX-station-0.log; : >"$slog"; ra=(--rig "$RIG"); [ -n "$REST" ] && ra+=(--rest-pose "$REST")
  [ -d "${REAL_SCENES:-$OM/.real-scenes}" ] && ra+=(--scenes "${REAL_SCENES:-$OM/.real-scenes}")  # the sim's scenes for the 3D view (tools/export_scenes.py)
  ((GMODES)) || ra+=(--no-gripper-modes)
  tmux new -d -s "$PREFIX-station-0" "cd $(q "$OM") && $(pins 0) $VK PYTHONPATH=$(q "$PP") $(q "$APY" "$UI/station_server.py") --port $SPORT --view-port $((SPORT + 1)) \
--adapter yam_real ${TASK_SET:+--task $(q "$TASK")} --preset $(q "$PRESET") --record-dir $(q "$RECDIR") $(q "${ra[@]}") 2>&1 | tee $slog"
  STATIONS+=("$SPORT")
fi
for ((i = ${#STATIONS[@]}; i < NST; i++)); do
  p=$((SPORT + 2 * i)) g=${SG[$((i % ${#SG[@]}))]} slog=$LOGS/$PREFIX-station-$i.log; : >"$slog"
  view_args=(--no-view); ((VIEW)) && view_args=(--view-port "$((p + 1))")
  # a sim station that dies (e.g. a GPU fault) restarts on its port; the suite takes it back (the real one never does)
  # every station starts on seed 0, the prewarmed one: its first robot / task switch maps a cached scene
  tmux new -d -s "$PREFIX-station-$i" "trap 'exit 0' INT TERM; cd $(q "$OM") && while :; do $MJB GLIBC_TUNABLES=$TUNE MUJOCO_GL=egl ${PLAYGROUND_LOCK_SETUP:+PLAYGROUND_LOCK_SETUP=$PLAYGROUND_LOCK_SETUP} ${PLAYGROUND_TASK_DISPLAY:+PLAYGROUND_TASK_DISPLAY=$PLAYGROUND_TASK_DISPLAY} \
CUDA_VISIBLE_DEVICES=$g $(pins $i) $VK PYTHONPATH=$(q "$PP") $(q "$APY" "$UI/station_server.py") --host 127.0.0.1 --port $p $(q "${view_args[@]}") \
--variant $(q "$VARIANT") --adapter abc_da --task $TASK --seed 0 --preset $(q "$PRESET") --record-dir $(q "$RECDIR") ${CLOCK:+--sim-clock $CLOCK} 2>&1 | tee -a $slog; \
echo \"STATION_EXIT \${PIPESTATUS[0]} \$(date +%T): restarting in 3 s\" | tee -a $slog; sleep 3; done"
  STATIONS+=("$p")
done
echo "stations: $NST ($ADAPTER) on GPU(s) $SGPUS, ports $SPORT..$((SPORT + 2 * NST - 2)), preset $PRESET"
for ((i = 0; i < NST; i++)); do
  p=${STATIONS[$i]}; wait_for "$PREFIX-station-$i" "$LOGS/$PREFIX-station-$i.log" STATION_READY 600
  check_loopback "$PREFIX-station-$i" "$p"; [ "$ADAPTER" = yam_real ] || ((!VIEW)) || check_loopback "$PREFIX-station-$i" "$((p + 1))"
done
echo "  stations ready ($(($(date +%s) - t0)) s)"

for ((i = 0; i < ${#TRTS[@]}; i++)); do
  p=${TRTS[$i]}; wait_for "$PREFIX-trt-$i" "$LOGS/$PREFIX-trt-$i.log" "STARTUP_WARMUP turns=" 2400
  for ((k = 0; ; k++)); do [ -n "$(listen_addrs "$p")" ] && break; ((k < 120)) || fail "trt-$i not listening on :$p"; sleep 1; done
  check_loopback "$PREFIX-trt-$i" "$p"
done
((${#TRTS[@]})) && echo "  TRT servers ready ($(($(date +%s) - t0)) s)"
for ((i = 0; i < ${#FRTS[@]}; i++)); do
  p=${FRTS[$i]}; wait_for "$PREFIX-flashrt-$i" "$LOGS/$PREFIX-flashrt-$i.log" ORA_NATIVE_READY 900
  # Nexus reports warmup completion before the WebSocket server binds.
  for ((k = 0; ; k++)); do
    tmux has-session -t "$PREFIX-flashrt-$i" 2>/dev/null || fail "flashrt-$i exited (log $LOGS/$PREFIX-flashrt-$i.log)"
    [ -z "$(listen_addrs "$p")" ] || break
    ((k < 120)) || fail "flashrt-$i not listening on :$p"
    sleep 1
  done
  check_loopback "$PREFIX-flashrt-$i" "$p"
done
((${#FRTS[@]})) && echo "  FlashRT servers ready ($(($(date +%s) - t0)) s)"
if [ -n "$GPUS" ] && [ "$ENGINE" = sglang ]; then
  wait_for "$PREFIX-model" "$mlog" "engines ready" 1800
  for ((i = 0; ; i++)); do [ -n "$(listen_addrs "$MPORT")" ] && break; ((i < 120)) || fail "front not listening on :$MPORT"; sleep 1; done
  check_loopback "$PREFIX-model" "$MPORT"
  echo "  model ready ($(($(date +%s) - t0)) s)"
fi

if ((NST == 0)) && [[ -n $GPUS ]]; then
  echo "Model ready on 127.0.0.1:$MPORT. Stop it with $0 --stop --prefix $PREFIX."
  exit 0
fi

# 4. web UI
args=(--host 127.0.0.1 --port "$PORT"); { [ "$ADAPTER" != yam_real ] || [ -n "${TASK_SET:-}" ]; } && args+=(--task "$TASK")  # a real scene has no task list: the box shows its hint
for m in "${MODELS[@]}"; do args+=(--model "$m"); done
[ -z "${MODEL_HEADERS:-}" ] || args+=(--model-headers "$MODEL_HEADERS")
for d in ${DIAGS[@]+"${DIAGS[@]}"}; do args+=(--diagnostics "$d"); done
for p in "${STATIONS[@]}"; do
  args+=(--station "ws://127.0.0.1:$p"); ((VIEW)) && args+=(--view-port "$((p + 1))")
done
if [ -z "$VOICE" ] && [ "$ADAPTER" != yam_real ] && [ -x "$VPY" ]; then  # one process serves dictation and the voice to every tab
  vlog=$LOGS/$PREFIX-voice.log; : >"$vlog"
  tmux new -d -s "$PREFIX-voice" "cd $(q "$OM") && CUDA_VISIBLE_DEVICES=${VGPU:-${SGPUS##*,}} $(q "$VPY" "$UI/voice_worker.py") --port $VPORT 2>&1 | tee $vlog"
  wait_for "$PREFIX-voice" "$vlog" VOICE_READY 300
  check_loopback "$PREFIX-voice" "$VPORT"
  VOICE=ws://127.0.0.1:$VPORT
fi
[ -n "$VOICE" ] && args+=(--voice "$VOICE")
[ -n "${YAM_WHISPER_CLI:-}" ] && args+=(--whisper-cli "$YAM_WHISPER_CLI")
[ -n "${YAM_WHISPER_MODEL:-}" ] && args+=(--whisper-model "$YAM_WHISPER_MODEL")
wlog=$LOGS/$PREFIX-web.log; : >"$wlog"
lim=""; for v in PLAYGROUND_PLAY_SECONDS PLAYGROUND_COOLDOWN_SECONDS PLAYGROUND_MAX_PER_IP; do [ -z "${!v:-}" ] || lim+="$v=$(q "${!v}") "; done
tmux new -d -s "$PREFIX-web" "PYTHONUNBUFFERED=1 $lim${PLAYGROUND_USAGE_FILE:+PLAYGROUND_USAGE_FILE=$(q "$PLAYGROUND_USAGE_FILE")} $(q "$SPY" "$UI/server.py" "${args[@]}") 2>&1 | tee $wlog"
wait_for "$PREFIX-web" "$wlog" AGENT_UI_READY 60
check_loopback "$PREFIX-web" "$PORT"

# 5. link (optional): the user's command to expose the UI port (a tunnel or proxy CLI), restarted when it exits
if [ -n "$LINK" ]; then
  llog=$LOGS/$PREFIX-link.log
  tmux new -d -s "$PREFIX-link" "while true; do PORT=$PORT bash -c $(q "$LINK") 2>&1 | tee -a $llog; sleep 3; done"
  echo "link: $LINK -> 127.0.0.1:$PORT (log $llog)"
fi

cat <<EOF
Playground ready on 127.0.0.1:$PORT in $(($(date +%s) - t0)) s  (sessions: $(sessions | tr '\n' ' '))
  From your laptop:  ssh -N -L 18770:127.0.0.1:$PORT <this-node>   then open http://127.0.0.1:18770
  Stop:              $0 --stop --prefix $PREFIX
EOF
