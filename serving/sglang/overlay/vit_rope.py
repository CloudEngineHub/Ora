"""ViT rotary (q, k) in one Triton launch, bit-identical to sglang's torch.compile'd apply_rotary_pos_emb.

Same per-element arithmetic as the Inductor kernel it replaces: fp32 q*cos + rotate_half(q)*sin with fp contraction
on, cast to bf16. The Inductor kernel is 1D over every element with runtime-size int64 div/mod index math (~5x off
the memory roofline at ViT sizes); this one tiles (rows = token x head) x head_dim with a constexpr head_dim and
reads the un-duplicated half cos/sin table. OMNI_VIT_ROPE=0 disables.
"""
import os

import torch
import triton
import triton.language as tl

ENABLED = os.environ.get("OMNI_VIT_ROPE", "1") == "1"


@triton.jit
def _rope(q_ptr, k_ptr, cos_ptr, sin_ptr, qo_ptr, ko_ptr, n_rows, HQ: tl.constexpr, HK: tl.constexpr,
          sq_t, sk_t, sc_t, HALF: tl.constexpr, BH: tl.constexpr, BR: tl.constexpr, CS_FULL: tl.constexpr):
    r = tl.program_id(0) * BR + tl.arange(0, BR)[:, None]  # rows over tokens x (HQ + HK)
    d = tl.arange(0, BH)[None, :]
    H: tl.constexpr = HQ + HK
    t = r // H
    h = r % H
    ok = (r < n_rows * H) & (d < HALF)
    is_q = h < HQ
    src = tl.where(is_q, q_ptr + t * sq_t + h * (2 * HALF), k_ptr + t * sk_t + (h - HQ) * (2 * HALF))
    dst = tl.where(is_q, qo_ptr + (t * HQ + h) * (2 * HALF), ko_ptr + (t * HK + h - HQ) * (2 * HALF))
    x1 = tl.load(src + d, mask=ok, other=0.0).to(tl.float32)
    x2 = tl.load(src + HALF + d, mask=ok, other=0.0).to(tl.float32)
    c1 = tl.load(cos_ptr + t * sc_t + d, mask=ok, other=0.0)
    s1 = tl.load(sin_ptr + t * sc_t + d, mask=ok, other=0.0)
    if CS_FULL:
        c2 = tl.load(cos_ptr + t * sc_t + HALF + d, mask=ok, other=0.0)
        s2 = tl.load(sin_ptr + t * sc_t + HALF + d, mask=ok, other=0.0)
    else:
        c2, s2 = c1, s1
    y1 = x1 * c1 + (-x2) * s1  # = q*cos + rotate_half(q)*sin, element by element (rotate_half = cat(-x2, x1))
    y2 = x2 * c2 + x1 * s2
    tl.store(dst + d, y1.to(qo_ptr.dtype.element_ty), mask=ok)
    tl.store(dst + HALF + d, y2.to(qo_ptr.dtype.element_ty), mask=ok)


def rope(q, k, cos, sin):
    """q [T, HQ, D], k [T, HK, D] (token stride free, heads contiguous); cos/sin [T, D] or [T, D/2] fp32."""
    T, HQ, D = q.shape
    HK = k.shape[1]
    qo = torch.empty((T, HQ, D), dtype=q.dtype, device=q.device)
    ko = torch.empty((T, HK, D), dtype=k.dtype, device=k.device)
    BR = int(os.environ.get("OMNI_VIT_ROPE_BR", "64"))
    grid = (triton.cdiv(T * (HQ + HK), BR),)
    _rope[grid](q, k, cos, sin, qo, ko, T, HQ, HK, q.stride(0), k.stride(0), cos.stride(0), D // 2,
                triton.next_power_of_2(D // 2), BR, cos.shape[-1] == D, num_warps=int(os.environ.get("OMNI_VIT_ROPE_W", "4")))
    return qo, ko


def _usable(q, k, cos, sin):
    return (q.dim() == 3 and k.dim() == 3 and q.dtype == k.dtype == torch.bfloat16 and q.is_cuda
            and cos.dtype == sin.dtype == torch.float32 and cos.dim() == 2 and cos.shape == sin.shape
            and cos.shape[0] == q.shape[0] == k.shape[0] and q.shape[2] == k.shape[2] and q.shape[2] % 2 == 0
            and cos.shape[1] in (q.shape[2], q.shape[2] // 2) and cos.stride(1) == 1 and sin.stride() == cos.stride()
            and q.stride(2) == k.stride(2) == 1 and q.stride(1) == k.stride(1) == q.shape[2])


def install(module):
    """sglang.srt.layers.attention.vision: VisionAttention's compiled rotary."""
    if not ENABLED:
        return
    orig = module.apply_rotary_pos_emb

    def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
        if unsqueeze_dim == 1 and _usable(q, k, cos, sin):
            return rope(q, k, cos, sin)
        return orig(q, k, cos, sin, unsqueeze_dim)

    module.apply_rotary_pos_emb = apply_rotary_pos_emb
