"""FP8 linear: run the cutlass GEMM at a padded row count where that is faster (exact).

sgl-kernel's channelwise fp8_scaled_mm picks its tile config by M, and its time is far from monotonic in M (e.g.
M=80: 2.95 ms per model pass vs 2.44 ms at M=128; M=1312: 20.3 vs 18.0 at 1344). For M >= 65 every config in that
range accumulates each output row identically, so the first M rows of a GEMM over P >= M rows equal the M-row GEMM
bit for bit (checked for M in 65..300 x P in {128,256,512}, and per pad target by tests/test_fp8_pad.py). The
quantized activation is written into a P-row buffer (no extra copy; rows M..P are unused scratch, row-local in
the GEMM) and the output is the first M rows. The measured H200 pad targets are in fp8_pad_h200.json.
Other devices and untabulated shapes use the original GEMM. OMNI_FP8_PAD=0 disables padding.
"""
import bisect
import json
import os
from pathlib import Path

import torch

ENABLED = os.environ.get("OMNI_FP8_PAD", "1") == "1"
_TABLES = {"H200": "fp8_pad_h200.json"}
_pad = {}  # (N, K) -> (starts, ends, targets)


def _load():
    name = torch.cuda.get_device_name()
    f = next((v for k, v in _TABLES.items() if k in name), None)
    if f is None:
        return
    d = json.loads((Path(__file__).with_name(f)).read_text())
    for key, rng in d["ranges"].items():
        n, k = map(int, key.split("x"))
        _pad[(n, k)] = ([r[0] for r in rng], [r[1] for r in rng], [r[2] for r in rng])


def target(n, k, m):
    t = _pad.get((n, k))
    if t is None or m < 65:
        return m
    i = bisect.bisect_right(t[0], m) - 1
    return t[2][i] if i >= 0 and m <= t[1][i] else m


def install(module):
    """sglang.srt.layers.quantization.fp8: Fp8LinearMethod's apply_fp8_linear (dynamic per-token, channelwise)."""
    if not ENABLED:
        return
    from sglang.kernels.ops.gemm import fp8_scaled_mm
    from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype, sglang_per_token_quant_fp8
    from sglang.srt.layers.quantization import fp8_utils as fu

    orig, loaded = module.apply_fp8_linear, []

    def apply_fp8_linear(input, weight, weight_scale, input_scale=None, *args, bias=None, **kw):
        if not loaded:  # first call, in the scheduler process (no CUDA query at import time)
            loaded.append(_load())
            print(f"[fp8-pad] padded-M GEMM tables for {len(_pad)} shapes ({torch.cuda.get_device_name()})", flush=True)
        x = input.view(-1, input.shape[-1])
        m, (k, n) = x.shape[0], weight.shape
        p = target(n, k, m)
        if (p == m or args or input_scale is not None or bias is not None or x.dtype != torch.bfloat16
                or kw.get("compressed_tensor_quant") or kw.get("cutlass_fp8_supported") is False
                or weight_scale.numel() != n or fu.use_triton_w8a8_fp8_kernel or not x.is_contiguous()):
            return orig(input, weight, weight_scale, input_scale, *args, bias=bias, **kw)
        q = torch.empty((p, k), dtype=fp8_dtype, device=x.device)
        s = torch.empty((p, 1), dtype=torch.float32, device=x.device)
        sglang_per_token_quant_fp8(x, output_q=q[:m], output_s=s[:m])
        out = fp8_scaled_mm(q, weight, s, weight_scale, out_dtype=input.dtype, bias=None)[:m]
        return out.view(*input.shape[:-1], n)

    module.apply_fp8_linear = apply_fp8_linear
