#!/usr/bin/env bash
# One TensorRT-LLM model server on one GPU, without the playground's stations or UI: for a workstation card that only
# serves a robot elsewhere (H200 / SM90, and SM120: RTX PRO 6000 Blackwell, RTX 5090). Nothing is exported per GPU:
# the pinned BF16, FP8 and NVFP4 exports include their serving weights. Triton kernels compile at startup
# (ora/inference/trtllm; pdl.fit / pdl.shared_memory fit them to the card's shared memory).
#
#   scripts/playground_setup.sh --server-only --trt
#   scripts/export/serve_trt.sh --gpu 0
#
#   --drafter none (no DFlash2) · --port 18371 (loopback only; reach it through an SSH forward) · --preset real|abc-sim
#   (the camera contract and decode, ora/playground/presets.py) · --cameras HxW,HxW,HxW (top, left wrist, right
#   wrist; default the preset's) · --precision fp8|bf16|mixed · --context N · --print (show the command, do not run)
#   · --draft-calibration FILE (mixed on Blackwell, resolved automatically for the pinned Ora checkpoint)
#   · --nvfp4 (a mixed NVFP4/FP8 checkpoint of scripts/export/nvfp4: its load-time tuning; add
#   -- --draft-calibration FILE for the NVFP4 drafter MLPs)
#   · everything after -- goes to scripts/serve_qwen35_trt_streaming.py
set -euo pipefail
OM=$(cd "$(dirname "$0")/../.." && pwd)
ENV_FILE=${PLAYGROUND_ENV:-$OM/playground.env}
if [[ -f $ENV_FILE ]]; then set -a; source "$ENV_FILE"; set +a; fi
PYTHON=${TRT_PYTHON:-$OM/envs/trtllm/.venv/bin/python}
V=$(dirname "$(dirname "$PYTHON")")
MDIR=${MODELS_DIR:-$OM/.cache/models}
CK=${TRT_CHECKPOINT:-${CHECKPOINT:-}} DR=${DRAFTER:-}
GPU=0 PORT=18371 PRESET=real CAMS="" PREC="" CTX="" CALIBRATION=${MIXED_DRAFT_CALIBRATION:-} PRINT=0 EXTRA=() SERVE=scripts/serve_qwen35_trt_streaming.py
while (($#)); do
  case $1 in
    --checkpoint) CK=$2; shift 2 ;; --drafter) DR=$2; shift 2 ;; --gpu) GPU=$2; shift 2 ;; --port) PORT=$2; shift 2 ;;
    --preset) PRESET=$2; shift 2 ;; --cameras) CAMS=$2; shift 2 ;; --precision) PREC=$2; shift 2 ;;
    --draft-calibration) CALIBRATION=$2; shift 2 ;;
    --context) CTX=$2; shift 2 ;; --print) PRINT=1; shift ;; --nvfp4) SERVE=scripts/export/nvfp4/serve.py; shift ;; --) shift; EXTRA=("$@"); break ;;
    -h | --help) sed -n '2,/^set -e/{/^set -e/!p}' "$0"; exit 0 ;;
    *) echo "serve_trt: unknown option $1" >&2; exit 2 ;;
  esac
done
fail() { echo "serve_trt: $*" >&2; exit 1; }
[ -x "$PYTHON" ] || fail "TRT_PYTHON=$PYTHON not found. Run scripts/playground_setup.sh --server-only --trt."
# the preset's camera contract and decode, read without importing the package (no sim or robot dependencies here)
preset_values=$("$PYTHON" -c "import importlib.util as u, sys
s = u.spec_from_file_location('presets', sys.argv[1]); m = u.module_from_spec(s); s.loader.exec_module(m)
p = m.PRESETS[sys.argv[2]]; sv = p['serving']
print(','.join(p['camera_shapes']), ','.join(map(str, p['decode'].values())), sv['precision'], sv['context'], sv['max_text_tokens'])" \
  "$OM/ora/playground/presets.py" "$PRESET") || fail "unknown --preset $PRESET"
read -r PCAMS PDEC PPREC PCTX PTXT <<<"$preset_values"
IFS=, read -ra C <<<"${CAMS:-$PCAMS}"; IFS=, read -ra D <<<"$PDEC"; PREC=${PREC:-$PPREC} CTX=${CTX:-$PCTX}
[[ $PREC =~ ^(bf16|fp8|mixed)$ ]] || fail "--precision must be bf16, fp8 or mixed"
policy=policy
if [[ $PREC == mixed || $SERVE == scripts/export/nvfp4/serve.py ]]; then policy=policy-nvfp4; fi
if [[ $PREC == fp8 && $policy == policy && -f $MDIR/policy-fp8/model.safetensors ]]; then policy=policy-fp8; fi
suffix=$PREC; [[ $PREC != mixed ]] || suffix=nvfp4
if [[ -z $DR && ( $policy != policy-nvfp4 || $PREC == mixed ) && -f $MDIR/dflash2-$suffix/model.safetensors ]]; then DR=$MDIR/dflash2-$suffix; fi
DR=${DR:-$MDIR/dflash2}
CK=${CK:-$MDIR/$policy}
[[ -f $CK/model.safetensors ]] || fail "give --checkpoint DIR or install $MDIR/$policy"
[[ $DR == none || -f $DR/draft_vocab.safetensors ]] || fail "give --drafter DIR (or none) or install $MDIR/dflash2"
CK=$(realpath "$CK")
[[ $DR == none ]] || DR=$(realpath "$DR")
weights=fp8; [ "$PREC" != bf16 ] || weights=bf16
draft_weights=$PREC
if [ "$PREC" = mixed ] || [ "$SERVE" = scripts/export/nvfp4/serve.py ]; then
  if ((!PRINT)); then
    capability=$(nvidia-smi -i "$GPU" --query-gpu=compute_cap --format=csv,noheader) || fail "cannot identify --gpu $GPU"
    [[ $capability =~ ^(10|11|12)\.[0-9]+$ ]] || fail "mixed NVFP4/FP8 needs a Blackwell GPU (got $capability)"
  fi
  [ -f "$CK/hf_quant_config.json" ] || fail "give the NVFP4 policy export as --checkpoint"
  SERVE=scripts/export/nvfp4/serve.py
  if [ "$PREC" = mixed ]; then
    [[ $DR == none ]] || CALIBRATION=$("$PYTHON" "$OM/scripts/export/nvfp4/draft_calibration.py" "$CK" "$DR" ${CALIBRATION:+"$CALIBRATION"})
  else
    # --nvfp4 predates --precision mixed and serves the original short-row FP8 recipe.
    [ "$weights" != fp8 ] || weights=fp8-row
    draft_weights=fp8-row
  fi
elif [ -f "$CK/hf_quant_config.json" ]; then
  fail "use --precision mixed with an NVFP4 policy export"
fi
args=(--engine-checkpoint "$CK" --host 127.0.0.1 --port "$PORT"
  --embodiment-id xdof_bimanual_chunk_rel_eef_rot6d_measured_anchor --camera "base_0_rgb=${C[0]}"
  --camera "left_wrist_0_rgb=${C[1]}" --camera "right_wrist_0_rgb=${C[2]}" --action-decoder-device cuda
  --text-temperature "${D[0]}" --text-top-k "${D[1]}" --action-temperature "${D[2]}" --action-top-k "${D[3]}"
  --max-context-tokens "$CTX" --text-graph-capacity "$CTX" --allow-recurrent-approximation --max-text-tokens "$PTXT"
  --decoder-weights "$weights" --drafter-weights "$draft_weights" --reuse-sessions --fixed-capacity-state-padding
  --startup-warmup-prompt "$(cat "$OM/ora/playground/trt_warmup_prompt.txt")")
[ "$DR" = none ] || args+=(--text-drafter "$DR")
if [[ -n $CALIBRATION && $SERVE == scripts/export/nvfp4/serve.py ]]; then args+=(--draft-calibration "$CALIBRATION"); fi
# CUDA from the venv's wheels unless the node has a toolkit (TensorRT-LLM asks for CUDA_HOME); the venv's OpenMPI;
# MPI as an isolated singleton on loopback (it would otherwise listen on every interface)
export CUDA_VISIBLE_DEVICES=$GPU CUDA_HOME=${CUDA_HOME:-$V/lib/python3.12/site-packages/nvidia/cu13} PYTHONPATH=$OM
export LD_LIBRARY_PATH=$V/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export OMPI_MCA_ess_singleton_isolated=1 OMPI_MCA_oob_tcp_if_include=lo OMPI_MCA_btl_tcp_if_include=lo OMPI_MCA_btl=self,vader OMPI_MCA_pml=ob1 UCX_TLS=self,sm PMIX_MCA_ptl_tcp_if_include=lo
cd "$OM"
if ((PRINT)); then printf '%q ' "$PYTHON" "$SERVE" "${args[@]}" ${EXTRA[@]+"${EXTRA[@]}"}; echo; exit 0; fi
source "$OM/serving/loopback.sh"
enable_loopback
exec "$PYTHON" "$SERVE" "${args[@]}" ${EXTRA[@]+"${EXTRA[@]}"}  # ready: STARTUP_WARMUP turns=
