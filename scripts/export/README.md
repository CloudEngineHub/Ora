# Prepare and serve the released models

`scripts/playground_setup.sh` installs the policy and DFlash2 drafter for the selected precision in `.cache/models`. SGLang caches a converted copy of the drafter on first launch. TensorRT reads the released drafter directly.

```bash
scripts/playground_setup.sh --models-only --precision bf16   # policy and dflash2
scripts/playground_setup.sh --models-only --precision fp8    # policy-fp8 and dflash2-fp8
scripts/playground_setup.sh --models-only --precision mixed  # policy-nvfp4 and dflash2-nvfp4 (Blackwell)
```

## TensorRT on a workstation GPU

On H200 and SM120 GPUs, including the RTX PRO 6000 Blackwell and RTX 5090, the default TensorRT launch uses the FP8 pair. Triton compiles kernels for the local GPU. The `fit` and `shared_memory` helpers in `ora/inference/trtllm/pdl.py` select the pipeline depth and tile size for the device.

Start a standalone server on GPU 0 using the installed weights.

```bash
scripts/playground_setup.sh --server-only --trt
scripts/export/serve_trt.sh --gpu 0
```

The server listens on `127.0.0.1:18371` and reports `STARTUP_WARMUP turns=` after startup warmup. To use it from another node, forward the port over SSH and start the playground with `--model ws://127.0.0.1:<forwarded port>`.

On a GPU workstation, run the kernel tests with the environment's locked development dependencies.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PWD" LD_LIBRARY_PATH="$PWD/envs/trtllm/.venv/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  uv run --project envs/trtllm --locked --group dev python -m pytest -q \
  ora/tests/inference/test_trtllm_fp8_weights.py ora/tests/inference/test_trtllm_single_row_gemm.py \
  ora/tests/inference/test_trtllm_grouped_attention.py ora/tests/inference/test_trtllm_dflash_verify_gpu.py
```

## FlashRT

[FlashRT](../../serving/flashrt/README.md) serves the released FP8 and NVFP4 pairs as they are on RTX 5090 and RTX PRO 6000 Blackwell (NVFP4 pair), H100 / H200 (FP8 pair, or NVFP4), A100 / A800 and Jetson AGX Thor (NVFP4 pair): no export or engine build. The setup compiles its kernel library for the node's GPU, which needs the CUDA 13 toolkit (`nvcc`).

```bash
scripts/playground_setup.sh --server-only --flashrt   # the card's pair, the environment, the kernel library
serving/flashrt/run.sh --gpu 0                        # add --robots N for N robots on this GPU
```

The server listens on `127.0.0.1:18371` and reports `ORA_NATIVE_READY` after startup. Attach the playground with `--model ws://127.0.0.1:18371`, as for a TensorRT server on another node.
