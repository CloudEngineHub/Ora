# Native Ora on SGLang

The isolated environment pins the upstream Git revision in `pyproject.toml` and `uv.lock`. It includes [Ora support](https://github.com/sgl-project/sglang/pull/59852) and the [multimodal fixes](https://github.com/sgl-project/sglang/pull/59855). Setup verifies the installed Git source and revision. Use Python 3.12 on Linux x86-64 with a driver compatible with the locked CUDA wheels.

## Install

From the repository root, run `scripts/playground_setup.sh --server-only --sglang --precision fp8`. Use `--precision mixed` on Blackwell for NVFP4. The server reads the released policy and DFlash2 directories directly. If you supply `SGLANG_PYTHON`, install the same locked environment there.

For an environment without model downloads, run the following from the repository root.

```bash
uv sync --project envs/sglang --locked --extra playground --group dev --python 3.12
PYTHONPATH="$PWD:$PWD/serving/sglang" envs/sglang/.venv/bin/python -m pytest envs/sglang/tests
```

When using the locked CUDA wheels as a toolkit, set `CUDA_HOME` to the environment's `lib/python3.12/site-packages/nvidia/cu13` directory. Ora supplies a private `libcudart.so` link for FlashInfer's compiler and removes it at process exit. System CUDA development installations already provide this link.

## Integration boundary

SGLang owns recurrent state, streaming attention eviction, explicit M-RoPE coordinates, checkpoint quantization and speculative decoding. Ora prepares inputs and masks logits for each verify row. A completed retained reply leaves the next user message's first token pending. Ora validates that header and skips it exactly once on the next append. Evicted action turns leave no pending header. Authored turns and intermediate media segments use prefill-only requests.

See the [streaming server](../../serving/sglang/README.md) for launch and isolation checks.
