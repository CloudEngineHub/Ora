#!/usr/bin/env bash
# The sources of the FlashRT engine, next to its Python environment (envs/flashrt, `uv sync`):
#   1. FlashRT and FlashRT-Nexus at the commits of sources.env, in $FLASHRT_SOURCES (default .cache/flashrt);
#   2. FlashRT's hybrid kernel library for each GPU architecture of this node that it serves Ora on
#      (FlashRT-Nexus examples/ora_robot/targets.py: sm120, sm110, sm90, sm80), built with the node's CUDA 13 toolkit;
#      for sm110 (Jetson AGX Thor) also the CUTLASS headers its fused GEMMs are written on, at the commit of sources.env.
# Idempotent: a checkout at the pinned commit and a library built from it are kept. A checkout on a branch, or a
# worktree, is a developer's and is left where it is. The setup's own checkout (detached) is moved to a new pin only
# when nothing in it would be lost: local changes or a git lock there stop the setup. Called by
# scripts/playground_setup.sh --flashrt; serving/flashrt/serve.py starts the server from these checkouts.
#
#   install.sh             # the checkouts and the libraries
#   install.sh --toolkit   # only check the node's CUDA toolkit (what the setup asks before it installs anything)
#
# Env: FLASHRT_SOURCES · NVCC (default: nvcc on PATH, $CUDA_HOME/bin/nvcc, /usr/local/cuda/bin/nvcc)
#      · FLASHRT_LIBRARIES ("sm120 sm90 sm80": build these instead of the node's; a build host without the GPUs)
#      · CUTLASS_DIR (sm110: an existing CUTLASS v4.4.2 checkout instead of fetching one)
#      · FLASHRT_PYTHON (envs/flashrt/.venv/bin/python) · JOBS (compilers at a time)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OM=$(cd "$HERE/../.." && pwd)
# shellcheck source=/dev/null
. "$HERE/sources.env"
SRC=${FLASHRT_SOURCES:-$OM/.cache/flashrt}
PYTHON=${FLASHRT_PYTHON:-$HERE/.venv/bin/python}
fail() { echo "flashrt install: $*" >&2; exit 1; }

# the toolkit first: the kernel library is compiled on the node, and nothing else is worth doing without it
nvcc=${NVCC:-$(command -v nvcc || true)}
[ -n "$nvcc" ] || for candidate in "${CUDA_HOME:-/nonexistent}/bin/nvcc" /usr/local/cuda/bin/nvcc; do
  if [ -x "$candidate" ]; then nvcc=$candidate; break; fi
done
[ -n "$nvcc" ] && [ -x "$nvcc" ] || fail "nvcc not found: the kernel library is compiled on the node and needs the CUDA 13 toolkit (set NVCC or CUDA_HOME)"
release=$("$nvcc" --version | sed -n 's/.*release \([0-9]*\)\..*/\1/p')
[ "${release:-0}" -ge 13 ] || fail "$nvcc is CUDA ${release:-?}; the library links the CUDA 13 runtime of this environment's PyTorch"
if [ "${1:-}" = --toolkit ]; then echo "toolkit: $nvcc (CUDA $release)"; exit 0; fi

[ -x "$PYTHON" ] || fail "$PYTHON not found (uv sync --project envs/flashrt, or scripts/playground_setup.sh --flashrt)"
case $SRC in *[[:space:]]*) fail "FLASHRT_SOURCES ($SRC) has a space in its path, which FlashRT's kernel build scripts do not take" ;; esac
# one setup at a time in these sources: two would share the scratch directory of a checkout and the build directory
mkdir -p "$SRC"
exec 9>"$SRC/.install.lock"
flock -n 9 || { echo "another setup is working in $SRC: waiting for it"; flock 9; }
# git also looks for a repository in the parent directories, and by default the sources are inside this checkout: a
# directory in a checkout's place that is not one would be read as this repository (on its branch: a developer's)
export GIT_CEILING_DIRECTORIES=${GIT_CEILING_DIRECTORIES:+$GIT_CEILING_DIRECTORIES:}$(cd "$SRC" && pwd)

checkout() {  # checkout <name> <url> <commit>
  local dir=$SRC/$1 url=$2 rev=$3 branch
  if [ "$(git -C "$dir" rev-parse HEAD 2>/dev/null || true)" = "$rev" ]; then echo "$1: at ${rev:0:12}"; return; fi
  if [ -f "$dir/.git" ]; then echo "$1: a worktree, a developer's checkout: left as it is (the pin is ${rev:0:12})"; return; fi
  if branch=$(git -C "$dir" symbolic-ref -q --short HEAD 2>/dev/null) && git -C "$dir" rev-parse -q --verify HEAD >/dev/null 2>&1; then
    echo "$1: on branch $branch, a developer's checkout: left as it is (the pin is ${rev:0:12})"; return
  fi
  if [ -n "$(ls -A "$dir" 2>/dev/null)" ]; then
    # The setup's checkout at another commit. It moves when nothing there would be lost.
    [ -d "$dir/.git" ] && git -C "$dir" rev-parse -q --verify HEAD >/dev/null 2>&1 ||
      fail "$dir is not a checkout the setup can move (no commit in it). Remove it and run the setup again."
    [ ! -e "$dir/.git/index.lock" ] ||
      fail "$dir/.git/index.lock exists: a git command is running there, or one stopped. The setup does not remove it."
    [ -z "$(git -C "$dir" status --porcelain --untracked-files=no)" ] ||
      fail "$1 in $dir has local changes, which moving it to ${rev:0:12} would overwrite. Commit them on a branch (the setup leaves a branch alone) or discard them, then run the setup again."
    git -C "$dir" fetch -q --depth 1 "$url" "$rev" || fail "cannot fetch $1 $rev from $url"
    # (an ignored file with the name of one the new commit has is not overwritten either: git would, by default)
    git -C "$dir" checkout -q --no-overwrite-ignore --detach FETCH_HEAD ||
      fail "$1 in $dir was not moved to ${rev:0:12} (git says why above)"
    echo "$1: checked out ${rev:0:12}"
    return
  fi
  # A new checkout is made in a scratch directory of this run's own, beside its place, and moved there when it is
  # whole: a run that stops leaves no half-made checkout. The run removes that directory and no other: whatever else
  # is in the sources, by any name, is not the setup's.
  (
    incoming=$(mktemp -d "$SRC/$1.incoming.XXXXXXXX")
    trap 'rm -rf -- "$incoming"' EXIT  # (bash runs it when the run fails and when it is interrupted)
    chmod "$(printf '%o' $((0777 & ~$(umask))))" "$incoming"  # (mktemp makes it private; a checkout is not)
    git -C "$incoming" init -q
    git -C "$incoming" fetch -q --depth 1 "$url" "$rev" || fail "cannot fetch $1 $rev from $url"
    git -C "$incoming" checkout -q --detach FETCH_HEAD
    [ ! -d "$dir" ] || rmdir "$dir"
    mv -T "$incoming" "$dir"
    trap - EXIT
  )  # (nothing after it on this line: in a `||` list bash does not stop at a step that fails in there)
  echo "$1: checked out ${rev:0:12}"
}
checkout FlashRT "$FLASHRT_URL" "$FLASHRT_REV"
checkout FlashRT-Nexus "$FLASHRT_NEXUS_URL" "$FLASHRT_NEXUS_REV"
built_from=$(git -C "$SRC/FlashRT" rev-parse HEAD)  # the pin, or a developer's commit

# the libraries this node needs: one per supported GPU architecture present
libraries=${FLASHRT_LIBRARIES:-}
if [ -z "$libraries" ]; then
  capabilities=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | sort -u) ||
    fail "no GPU visible (nvidia-smi); on a build host name the libraries: FLASHRT_LIBRARIES=\"sm120 sm90 sm80\""
  for capability in $capabilities; do
    if row=$("$PYTHON" "$SRC/FlashRT-Nexus/examples/ora_robot/targets.py" "$capability" 2>/dev/null); then
      libraries="$libraries ${row%% *}"
    else
      echo "SM $capability: FlashRT has no Ora program for it (skipped)"
    fi
  done
fi
libraries=$(echo "$libraries" | tr ' ' '\n' | sort -u | tr '\n' ' ')
[ -n "${libraries// /}" ] || fail "none of this node's GPUs is one FlashRT serves Ora on (serving/flashrt/README.md)"

build_env=()
if [[ " $libraries " == *" sm110 "* ]]; then
  # Thor: CUTLASS headers, and the cuBLAS this environment's PyTorch loads (its wheel) rather than the toolkit's
  if [ -z "${CUTLASS_DIR:-}" ]; then checkout cutlass "$CUTLASS_URL" "$CUTLASS_REV"; CUTLASS_DIR=$SRC/cutlass; fi
  build_env+=("CUTLASS_DIR=$CUTLASS_DIR")
  wheel=$("$PYTHON" -c "import importlib.util as u, pathlib; s = u.find_spec('nvidia'); print(next((str(pathlib.Path(p) / 'cu13') for p in (s.submodule_search_locations if s else []) if (pathlib.Path(p) / 'cu13/include/cublasLt.h').is_file()), ''))")
  [ -z "$wheel" ] || build_env+=("CUBLAS_ROOT=$wheel")
fi
# the CUDA runtime the library is linked to is found through its run path: the toolkit's lib64, or (sm110) the
# PyTorch wheel's own cuBLAS. In the server PyTorch has loaded the same libraries before the kernel library.
[[ " ${build_env[*]-} " == *" CUBLAS_ROOT="* ]] || build_env+=("LD_RUN_PATH=$(dirname "$(dirname "$(realpath "$nvcc")")")/lib64")
for library in $libraries; do
  script=$SRC/FlashRT/csrc/hybrid_$library/build.sh
  [ -f "$script" ] || fail "FlashRT ${built_from:0:12} has no csrc/hybrid_$library"
  out=$SRC/FlashRT/flash_rt/libflashrt_hybrid_$library.so stamp=$SRC/build/$library/.built
  if [ -f "$out" ] && [ "$(cat "$stamp" 2>/dev/null || true)" = "$built_from $release" ]; then echo "$library: built"; continue; fi
  echo "$library: building with $nvcc (CUDA $release) ..."
  mkdir -p "$SRC/build/$library"
  # From nothing, and into a file of its own. The build keeps the objects it has, so one of another commit (or of a
  # compile that failed) would be linked into a library recorded as this one. The record goes first and comes back
  # last, after the finished library has taken its place: until then the launcher does not take what is there (the
  # previous commit's library, or none), and a build that stops leaves no half-written one.
  rm -f "$SRC/build/$library"/*.o "$stamp" "$out.building"
  env NVCC="$nvcc" OBJDIR="$SRC/build/$library" ${build_env[@]+"${build_env[@]}"} bash "$script" "$out.building" > "$SRC/build/$library/build.log" 2>&1 ||
    { rm -f "$out.building"; tail -20 "$SRC/build/$library/build.log" >&2; fail "building libflashrt_hybrid_$library.so failed ($SRC/build/$library/build.log)"; }
  mv -f "$out.building" "$out"
  echo "$built_from $release" > "$stamp"
  echo "$library: $out"
done
PYTHONPATH=$OM:$SRC/FlashRT:$SRC/FlashRT-Nexus "$PYTHON" -c "
import flash_rt, flashrt_nexus.fleet, torch
import ora.inference.streaming
print('flashrt engine ok: torch', torch.__version__, 'CUDA', torch.version.cuda)"
