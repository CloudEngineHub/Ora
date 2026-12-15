"""Fused kernels for the Qwen3.5 vision tower, independent of image size and camera count.

TensorRT-LLM rotates vision queries and keys through PyTorch elementwise ops when FlashInfer RoPE does not
support the head size (72) and flash-attn is absent: per block that is a split, four multiplies, two
adds/subtracts and a concatenation for each of Q and K. One Triton launch rotates both in place with the
same BF16 rounding after every operation. The patch embedding's stride-equals-kernel Conv3d is the linear
map of each flattened patch, so it runs as one GEMM.
"""

from __future__ import annotations

import importlib
from types import MethodType
from typing import Any

torch = importlib.import_module("torch")
triton = importlib.import_module("triton")
tl = importlib.import_module("triton.language")
round_bf16 = importlib.import_module("ora.inference.trtllm.triton_rounding").round_bf16


@triton.jit
def _neox_rope_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    q_row_stride,
    k_row_stride,
    table_row_stride,
    Q_HEADS: tl.constexpr,
    K_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF: tl.constexpr,
    BLOCK: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    lanes = tl.arange(0, BLOCK)
    heads = tl.arange(0, HEAD_BLOCK)
    lane_valid = lanes < HALF
    cos = tl.load(cos_ptr + row * table_row_stride + lanes, mask=lane_valid, other=0.0).to(tl.float32)[None, :]
    sin = tl.load(sin_ptr + row * table_row_stride + lanes, mask=lane_valid, other=0.0).to(tl.float32)[None, :]
    for target in tl.static_range(2):
        if target == 0:
            base = q_ptr + row * q_row_stride
            head_valid = heads < Q_HEADS
        else:
            base = k_ptr + row * k_row_stride
            head_valid = heads < K_HEADS
        offsets = heads[:, None] * HEAD_DIM + lanes[None, :]
        valid = head_valid[:, None] & lane_valid[None, :]
        x1 = tl.load(base + offsets, mask=valid, other=0.0)
        x2 = tl.load(base + HALF + offsets, mask=valid, other=0.0)
        dtype = x1.dtype
        f1 = x1.to(tl.float32)
        f2 = x2.to(tl.float32)
        # Round after each multiply and add, as the eager BF16 elementwise ops do.
        a = round_bf16(f1 * cos)
        b = round_bf16(f2 * sin)
        c = round_bf16(f2 * cos)
        d = round_bf16(f1 * sin)
        tl.store(base + offsets, round_bf16(a - b).to(dtype), mask=valid)
        tl.store(base + HALF + offsets, round_bf16(c + d).to(dtype), mask=valid)


def neox_rope_(q: Any, k: Any, cos: Any, sin: Any, *, head_dim: int) -> None:
    """Rotate ``q``/``k`` ``[tokens, heads * head_dim]`` in place by neox RoPE over all ``head_dim`` channels.

    ``cos``/``sin`` are ``[tokens, head_dim // 2]`` in the activations' dtype.
    """
    tokens = q.shape[0]
    half = cos.shape[-1]
    if 2 * half != head_dim:
        raise ValueError(f"fused vision RoPE rotates the whole head; got rotary width {2 * half} for {head_dim}")
    if q.stride(-1) != 1 or k.stride(-1) != 1 or cos.stride(-1) != 1 or sin.stride() != cos.stride():
        raise ValueError("fused vision RoPE needs unit-stride channels and matching cos/sin layouts")
    q_heads = q.shape[1] // head_dim
    k_heads = k.shape[1] // head_dim
    _neox_rope_kernel[(tokens,)](
        q,
        k,
        cos,
        sin,
        q.stride(0),
        k.stride(0),
        cos.stride(0),
        Q_HEADS=q_heads,
        K_HEADS=k_heads,
        HEAD_DIM=head_dim,
        HALF=half,
        BLOCK=triton.next_power_of_2(half),
        HEAD_BLOCK=triton.next_power_of_2(max(q_heads, k_heads)),
        num_warps=4,
    )


def _fused_apply_rope(self: Any, q: Any, k: Any, v: Any, position_ids: Any = None, position_embeddings: Any = None):
    cos, sin = position_embeddings
    neox_rope_(q, k, cos.to(dtype=q.dtype), sin.to(dtype=q.dtype), head_dim=self.head_dim)
    return q, k, v


def _linear_patch_embed(self: Any, hidden_states: Any) -> Any:
    weight = self.proj.weight
    return torch.nn.functional.linear(
        hidden_states.reshape(-1, weight[0].numel()).to(dtype=weight.dtype),
        weight.reshape(weight.shape[0], -1),
        self.proj.bias,
    )


def install_vision_fusions(visual: Any) -> None:
    """Route a vision tower's RoPE and patch embedding through the fused implementations."""
    proj = visual.patch_embed.proj
    if tuple(proj.kernel_size) != tuple(proj.stride) or proj.padding not in ((0, 0, 0), "valid", 0):
        raise ValueError("linear patch embedding requires a non-overlapping, unpadded Conv3d")
    visual.patch_embed.forward = MethodType(_linear_patch_embed, visual.patch_embed)
    for block in visual.blocks:
        block.attn.apply_rope = MethodType(_fused_apply_rope, block.attn)
