# TensorRT-LLM environment

The Ora streaming server uses TensorRT-LLM 1.3.0rc25 with its native dense Qwen3.5 registrations and Ora's session, graph and vision extensions. The Linux x86-64 environment pins Python 3.12, CUDA 13 libraries and compatible versions of PyTorch, FlashInfer, CUTLASS DSL and Open MPI.

From the repository root, install the server and its prepared policy and drafter weights. The setup script uses the Hugging Face revision pinned in `scripts/playground_models.py`.

```bash
scripts/playground_setup.sh --server-only --trt
scripts/export/serve_trt.sh --gpu 0 --preset real
```

The launcher binds to `127.0.0.1:18371`, configures the local MPI transport and runs the startup warmup. Use `--preset abc-sim` with the simulator, `--drafter none` for target-only decoding, and `--print` to inspect the effective command. The launcher supports BF16, FP8 row weights and mixed NVFP4/FP8 with its matching prepared checkpoint on Blackwell. [Serving workflow](../../docs/workflows/trt-inference.md)

## Historical BF16 loading measurements

On a 24 GB RTX 4090 running desktop workloads, parallel loading exhausted memory with a 17.73 GiB 9B BF16 weight artifact. With `TRT_LLM_DISABLE_LOAD_WEIGHTS_IN_PARALLEL=1`, loading peaked at 19.86 GiB and allocation after initialization was 17.87 GiB. Observation processing and CUDA graph capture require additional memory. The streaming worker enters `torch.inference_mode()` on the thread that runs inference.
