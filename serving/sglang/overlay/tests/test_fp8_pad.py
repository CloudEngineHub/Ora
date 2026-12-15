"""fp8_pad: padded GEMM == unpadded for every pad target in the table (bitwise)."""
import sys, torch
sys.path.insert(0, __file__.rsplit("/tests/", 1)[0])
import fp8_pad
from sglang.kernels.ops.gemm import fp8_scaled_mm
from sglang.kernels.ops.quantization.fp8_kernel import per_token_group_quant_fp8, sglang_per_token_quant_fp8
from sglang.srt.layers.quantization import fp8 as F, fp8_utils as fu
fp8_pad._load(); torch.manual_seed(0); dev = "cuda"
fp8_pad.install(F); new = F.apply_fp8_linear; old = fu.apply_fp8_linear
bad = checked = 0
for (n, k), (st, en, tg) in fp8_pad._pad.items():
    w = torch.randn(n, k, device=dev, dtype=torch.bfloat16) * 0.02
    qw, ws = per_token_group_quant_fp8(w, k); qwt, wsr = qw.t(), ws.t().contiguous()
    ms = sorted(set([a for a in st] + [b for b in en] + list(range(65, 300, 7))))
    for m in ms:
        x = torch.randn(m, k, device=dev, dtype=torch.bfloat16) * 3
        r = old(input=x, weight=qwt, weight_scale=wsr, input_scale=None, bias=None, cutlass_fp8_supported=True)
        o = new(input=x, weight=qwt, weight_scale=wsr, input_scale=None, bias=None, cutlass_fp8_supported=True)
        checked += 1
        if not torch.equal(r, o): bad += 1; print("MISMATCH", n, k, m, fp8_pad.target(n, k, m))
print(f"checked {checked} (shape, M) pairs, mismatches {bad}")
assert bad == 0
