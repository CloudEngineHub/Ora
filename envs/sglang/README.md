# Stateful SGLang engine

This isolated environment provides a pinned SGLang engine with an experimental
streaming-session extension for Qwen3.5. A session can retain its recurrent
state while evicting selected attention history. The package also includes
explicit visual-feature capture, optional visual-output IPC and bounded vision
graph settings and engine contract tests.

The first-party API in `ora.rl.rollout.sglang_serving` contains validated
engine settings and runtime-receipt checks. See the [policy serving guide](../../serving/sglang/README.md) for complete server commands and deployment presets.

## Environment and patch

The environment requires Linux x86-64 and Python 3.12. The lockfile pins SGLang
revision `de700e693026ae36891047ba6524bd4ac74f17ce`, with package version
`0.5.23+miles.de700e69`. The patch and its affected-file manifest are in
`patches/`; the manifest records both upstream and patched identities.

From the repository root:

```bash
scripts/playground_setup.sh --server-only
```

The setup script also downloads the prepared Ora policy and drafter from their pinned Hugging Face snapshot.

The installer checks the installed Git revision, patch and affected files before
applying changes. It verifies the result and writes `sglang/one_model_patch.json`
inside the environment. Repeating the installer checks the already-patched
state and reconciles its receipt. The installer invalidates the prior receipt
before changing source files and publishes the verified target receipt
atomically. An incompatible or partially modified installation fails explicitly.

To upgrade a patch, first run the old installer with `--restore`, then update
the environment source and apply the new patch. Restoration checks the existing
patched files before changing them.

`validate_serving_runtime()` checks the declared manifest, installed package
version and patch receipt. Routine validation does not read source contents.
`validate_serving_runtime(audit_files=True)` explicitly checks the patch and
affected installed files against the manifest.

## Engine configuration

```python
from pathlib import Path

from ora.rl.rollout.sglang_serving import (
    SglangServingCfg,
    validate_serving_runtime,
)

validate_serving_runtime()
cfg = SglangServingCfg(max_context_tokens=16_384, max_running_requests=16)
settings = cfg.engine_settings(Path("/path/to/checkpoint"))
```

Pass the resulting settings to the pinned `sglang.Engine`. This configuration
uses BF16 model execution, TP1, FP32 recurrent state, page size 1, the unified
`no_buffer` recurrent cache, deterministic per-request sampling and disabled
overlap scheduling. The engine context includes seven slots beyond the logical
context limit to support input validation and the final sampled-token flush.

Decode CUDA graphs are explicitly configurable. A nonempty
`prefill_cuda_graph_sizes` enables the breakable prefill backend with increasing
positive buckets; an empty tuple leaves prefill graphs disabled. Optional
prefill/decode cadence values are omitted from serialization and engine settings
unless selected, preserving the pinned upstream defaults.

`SglangOutputIpcCfg` selects the native `pickle5-visual` output path and finite
socket limits. `SglangVisionTailGraphCfg` selects bounded vision-tail graph
capture and reload handling. These options are omitted by default. The registered policy server owns the client transport.

Exact vision tails support drained disk reloads and native full-base P2P
weight-update sessions. P2P begin requires paused, drained generation and retires
old graph references before weight restoration. Successful end runs native
postprocessing and published-storage checks, synchronizes, and releases the old
cache; the next visual request captures the new generation. Incomplete or failed
updates block generation resume. Aborting in-place base writes requires an engine
restart. Adapter-only sessions, streamed adapters, and other online update paths
remain unsupported when exact vision tails are selected.

## Streaming extension contract

Open a streaming session with `attention_eviction=True`. Every generation
request supplies exact three-axis positions for its appended inputs through
`session_params.mrope_positions`. Resident attention positions and retained
recurrent history are tracked separately.

A request with `max_new_tokens=0` consumes a pending sampled token and any
appended input without sampling another token. Set
`session_params.evict_attention_to` to the retained attention-prefix length to
free its tail after this flush. Recurrent state remains owned by that session.
A zero-input flush can consume the last sampled token.

Eviction boundaries are checked against resolved new and inherited media spans
before a request enters the execution queue. A cut through an image aborts that
request without changing committed history or freeing session KV. Cancellation
releases an unmaterialized append reservation; abandoning a request that owns
recurrent state invalidates that history. Rejected concurrent requests cannot
clear another request's ownership, and session close waits for the owner.

The extension requires streaming sessions, the unified recurrent cache and
disabled overlap scheduling. Speculative decoding and prefill/decode
disaggregation are unsupported. It rejects replay of shortened recurrent
history after retraction. Continuations retain their request rows, including
when a new request is queued before a continuation and the pool is full.

Visual capture is selected per request through
`session_params.capture_visual_features`. Completion metadata contains
`one_model_visual_features`: BF16 image rows, shape, chronological token indices
and owned raw bytes under wire ABI `qwen35-actor-postcast-image-v2`. Capture
collects newly consumed image rows across prefill chunks and excludes retained
prefix images. Incomplete captures fail; aborted requests discard partial rows.
Breakable prefill replay retains both recurrent-state ownership and visual
capture metadata.

`sampling_params.stop_token_ids_only=True` makes the explicit stop-token set
authoritative even when tokenizer/checkpoint EOS IDs differ. It requires a
nonempty stop set and `ignore_eos=False`. The same stop set governs minimum-length
token suppression. Leaving it false preserves the
upstream token-stop behavior. Deterministic inference must be enabled for the
pinned runtime to honor per-request sampling seeds; seed ownership does not
guarantee identical numerics across batch layouts.

## Contract tests

After applying the patch, run the engine contract and request-protocol tests from the repository root.

```bash
env -u UV_PROJECT_ENVIRONMENT -u VIRTUAL_ENV CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD" \
  uv run --project envs/sglang --locked --extra playground --group dev python -m pytest \
    envs/sglang/tests ora/tests/rl/rollout/test_sglang_protocol.py
```

The tests exercise session admission, attention eviction, request-row reuse, stop tokens, visual capture, patch installation and receipt validation.
