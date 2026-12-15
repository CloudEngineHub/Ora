# Mixed NVFP4/FP8 inference on Blackwell GPUs

The prepared NVFP4 policy stores 64 packed MLP linears. The remaining eligible decoder projections use FP8 and the vision tower uses BF16. Setup downloads the pinned NVFP4 policy and matching NVFP4 DFlash2 drafter.

```bash
scripts/playground_setup.sh --server-only --trt --precision mixed
scripts/export/serve_trt.sh --precision mixed --gpu 0
```

`serve.py` starts the TensorRT streaming server with the load-time tuning in `runtime.py`. The server listens on loopback and reports `STARTUP_WARMUP turns=` when ready. The playground accepts `--precision mixed` for both TensorRT and SGLang on Blackwell.

The released NVFP4 drafter includes its activation scales. If you supply a custom BF16 drafter for mixed-precision serving, pass its matching scales with `--draft-calibration FILE`.

## Historical measurements

These measurements used an RTX PRO 6000 Blackwell Max-Q with a 131,072-token context and real-station cameras at 540 × 960 and two at 360 × 640. The table reports median time per action turn (`graph_ms`) over 37 turns with an FP8 drafter.

| Policy weights and GPU | Action turn | GPU memory |
|---|---|---|
| BF16 policy with FP8 rows at load, RTX PRO 6000 | 135 ms | 41 GB |
| NVFP4 MLPs and FP8 rows, RTX PRO 6000 | 97 ms | 30 GB |
| BF16 policy with FP8 rows at load, H200 | 57 ms | 40 GB |

The mixed-policy action turn measured 97 ms at both 20,480 and 131,072 context tokens. The GPU profile attributed 35 ms to BF16 matrix products in the vision tower and image-prefill recurrent and attention projections, 25 ms to NVFP4 MLPs, 14 ms to recurrent state updates over image tokens, and 6 ms to FP8 single-row decoding. Convolutions and attention accounted for the remainder.

Across 82 held-out probes (410 action tokens), the BF16 policy and NVFP4 policy selected the same greedy token in 61% of cases. The BF16 choice appeared in the NVFP4 top five in 87% of cases. Mean KL divergence was 0.09.
