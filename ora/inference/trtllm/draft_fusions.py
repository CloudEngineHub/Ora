"""Fused elementwise steps of a DFlash draft (a few rows wide, so each separate op is one tiny launch).

* ``norm_rope``: per-head RMSNorm then rotary embedding of query rows.
* ``write_key_value``: the same for the key half of a fused K/V projection, written with its value half straight
  into a layer's ``[kv_heads, slots, head_dim]`` caches at given slots.
* ``add_rms_norm``: residual add (rounded to bf16, as a separate add would be) and RMSNorm of the sum.
* ``silu_mul``: ``silu(gate) * up`` of a fused gate/up projection.
* ``block_conv``: DFlash 2's two-tap dynamic causal convolution over the block's rows; ``conv_add_rms_norm`` the
  same of a sublayer output, fused with the residual add and the next norm.
* ``select_path``: DFlash 2's path through each slot's top-k candidates: every adjacent candidate pair scored
  in parallel, then one cheap walk over the table.

Rotary tables are FP32 ``cos``/``sin`` of ``position * inv_freq`` ``[rows, head_dim / 2]``; the two halves of a head
share them.
"""

from __future__ import annotations

import importlib
from typing import Any

torch = importlib.import_module("torch")
triton = importlib.import_module("triton")
tl = importlib.import_module("triton.language")
pdl = importlib.import_module("ora.inference.trtllm.pdl")


@triton.jit
def _rotated_norm(x_ptr, w_ptr, cos_ptr, sin_ptr, row, eps, D: tl.constexpr):
    """(first, second) halves of rope(rms_norm(x) * w) for one head of row ``row``, in FP32."""
    HALF: tl.constexpr = D // 2
    half = tl.arange(0, HALF)
    x1 = tl.load(x_ptr + half).to(tl.float32)
    x2 = tl.load(x_ptr + HALF + half).to(tl.float32)
    rstd = tl.rsqrt((tl.sum(x1 * x1, 0) + tl.sum(x2 * x2, 0)) / D + eps)
    n1 = x1 * rstd * tl.load(w_ptr + half).to(tl.float32)
    n2 = x2 * rstd * tl.load(w_ptr + HALF + half).to(tl.float32)
    cos = tl.load(cos_ptr + row * HALF + half)
    sin = tl.load(sin_ptr + row * HALF + half)
    return n1 * cos - n2 * sin, n2 * cos + n1 * sin


@triton.jit
def _norm_rope_kernel(x_ptr, w_ptr, cos_ptr, sin_ptr, out_ptr, eps, HEADS: tl.constexpr, D: tl.constexpr):
    row, head = tl.program_id(0), tl.program_id(1)
    offset = (row * HEADS + head) * D
    first, second = _rotated_norm(x_ptr + offset, w_ptr, cos_ptr, sin_ptr, row, eps, D)
    half = tl.arange(0, D // 2)
    tl.store(out_ptr + offset + half, first.to(tl.bfloat16))
    tl.store(out_ptr + offset + D // 2 + half, second.to(tl.bfloat16))


@triton.jit
def _write_key_value_kernel(
    kv_ptr,
    w_ptr,
    cos_ptr,
    sin_ptr,
    index_ptr,
    k_ptr,
    v_ptr,
    stride_cache_head,
    eps,
    HEADS: tl.constexpr,
    D: tl.constexpr,
):
    row, head = tl.program_id(0), tl.program_id(1)
    key = kv_ptr + (row * 2 * HEADS + head) * D
    first, second = _rotated_norm(key, w_ptr, cos_ptr, sin_ptr, row, eps, D)
    slot = tl.load(index_ptr + row)
    dest = head * stride_cache_head + slot * D
    half = tl.arange(0, D // 2)
    tl.store(k_ptr + dest + half, first.to(tl.bfloat16))
    tl.store(k_ptr + dest + D // 2 + half, second.to(tl.bfloat16))
    dims = tl.arange(0, D)
    tl.store(v_ptr + dest + dims, tl.load(key + HEADS * D + dims))


@triton.jit
def _add_rms_norm_kernel(h_ptr, d_ptr, w_ptr, sum_ptr, out_ptr, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    live = cols < N
    total = tl.load(h_ptr + row * N + cols, mask=live, other=0.0) + tl.load(
        d_ptr + row * N + cols, mask=live, other=0.0
    )
    tl.store(sum_ptr + row * N + cols, total, mask=live)
    x = total.to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, 0) / N + eps)
    w = tl.load(w_ptr + cols, mask=live, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * N + cols, (x * rstd * w).to(tl.bfloat16), mask=live)


@triton.jit
def _conv_add_rms_norm_kernel(h_ptr, d_ptr, base_ptr, dyn_ptr, dyn_row, dyn_tap, w_ptr, sum_ptr, out_ptr, N, eps,
                              KERNEL: tl.constexpr, GROUP: tl.constexpr, BLOCK: tl.constexpr,
                              PDL: tl.constexpr):  # fmt: skip
    pdl.wait(PDL)
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    live = cols < N
    delta = tl.zeros((BLOCK,), dtype=tl.float32)
    for j in tl.static_range(KERNEL):
        if row >= j:
            tap = tl.load(base_ptr + j * N + cols, mask=live, other=0.0).to(tl.float32)
            tap += tl.load(dyn_ptr + row * dyn_row + j * dyn_tap + cols // GROUP, mask=live, other=0.0).to(tl.float32)
            delta += tap * tl.load(d_ptr + (row - j) * N + cols, mask=live, other=0.0).to(tl.float32)
    # The convolved delta is rounded to bf16 before the residual add, as a separate convolution would leave it.
    total = tl.load(h_ptr + row * N + cols, mask=live, other=0.0) + delta.to(tl.bfloat16)
    x = total.to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, 0) / N + eps)
    w = tl.load(w_ptr + cols, mask=live, other=0.0).to(tl.float32)
    pdl.launch_dependents(PDL)
    tl.store(sum_ptr + row * N + cols, total, mask=live)
    tl.store(out_ptr + row * N + cols, (x * rstd * w).to(tl.bfloat16), mask=live)


@triton.jit
def _silu_mul_kernel(gu_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    live = cols < N
    gate = tl.load(gu_ptr + row * 2 * N + cols, mask=live, other=0.0).to(tl.float32)
    up = tl.load(gu_ptr + row * 2 * N + N + cols, mask=live, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * N + cols, (gate * tl.sigmoid(gate) * up).to(tl.bfloat16), mask=live)


@triton.jit
def _block_conv_kernel(x_ptr, base_ptr, dyn_ptr, dyn_row, dyn_tap, out_ptr, D,
                       KERNEL: tl.constexpr, GROUP: tl.constexpr, BLOCK: tl.constexpr, PDL: tl.constexpr):  # fmt: skip
    pdl.wait(PDL)
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    live = cols < D
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for j in tl.static_range(KERNEL):
        if row >= j:
            x = tl.load(x_ptr + (row - j) * D + cols, mask=live, other=0.0).to(tl.float32)
            tap = tl.load(base_ptr + j * D + cols, mask=live, other=0.0).to(tl.float32)
            tap += tl.load(dyn_ptr + row * dyn_row + j * dyn_tap + cols // GROUP, mask=live, other=0.0).to(tl.float32)
            acc += tap * x
    pdl.launch_dependents(PDL)
    tl.store(out_ptr + row * D + cols, acc.to(tl.bfloat16), mask=live)


@triton.jit
def _pair_scores_kernel(cand_ptr, hproj_ptr, pred_ptr, succ_ptr, anchor_ptr, table_ptr,
                        K: tl.constexpr, R: tl.constexpr, PDL: tl.constexpr):  # fmt: skip
    """table[t, a, b] = <predecessor[cand[t-1, a]] * projected[t], successor[cand[t, b]]> (slot 0: the anchor)."""
    pdl.wait(PDL)
    t = tl.program_id(0)
    k = tl.arange(0, K)
    r = tl.arange(0, R)
    if t == 0:
        prev = tl.zeros((K,), dtype=tl.int64) + tl.load(anchor_ptr).to(tl.int64)
    else:
        prev = tl.load(cand_ptr + (t - 1) * K + k).to(tl.int64)
    gate = (
        tl.load(pred_ptr + prev[:, None] * R + r[None, :]).to(tl.float32)
        * tl.load(hproj_ptr + t * R + r).to(tl.float32)[None, :]
    )
    succ = tl.load(succ_ptr + tl.load(cand_ptr + t * K + k).to(tl.int64)[:, None] * R + r[None, :]).to(tl.float32)
    table = tl.dot(gate, tl.trans(succ), input_precision="ieee")
    pdl.launch_dependents(PDL)
    tl.store(table_ptr + t * K * K + k[:, None] * K + k[None, :], table)


@triton.jit
def _walk_kernel(unary_ptr, cand_ptr, table_ptr, out_ptr, uniform_ptr, probs_ptr, temperature,
                 SLOTS: tl.constexpr, K: tl.constexpr, SAMPLE: tl.constexpr, PDL: tl.constexpr):  # fmt: skip
    pdl.wait(PDL)
    k = tl.arange(0, K)
    a = tl.arange(0, K)[:, None]
    pick = 0  # slot 0's rows all hold the anchor's scores
    for t in tl.static_range(SLOTS):
        row = tl.sum(tl.where(a == pick, tl.load(table_ptr + t * K * K + a * K + k[None, :]), 0.0), 0)
        scores = tl.load(unary_ptr + t * K + k) + row
        if SAMPLE:
            # Draw from softmax(scores / T) over the candidates; the row is the proposal q of this slot.
            weights = tl.exp((scores - tl.max(scores, 0)) / temperature)
            probs = weights / tl.sum(weights, 0)
            tl.store(probs_ptr + t * K + k, probs)
            below = tl.cumsum(probs, 0) <= tl.load(uniform_ptr + t)
            pick = tl.minimum(tl.sum(below.to(tl.int32), 0), K - 1)
        else:
            pick = tl.argmax(scores, 0)
        tl.store(out_ptr + t, tl.sum(tl.where(k == pick, tl.load(cand_ptr + t * K + k), 0)))


def block_conv(x: Any, base: Any, dynamic: Any, group_size: int) -> Any:
    """One block's DFlash 2 convolution: ``x`` [rows, D] bf16 (contiguous), ``base`` [kernel, D] taps, ``dynamic``
    [rows, kernel, D / group_size] corrections (unit last stride) -> ``out[t] = sum_j (base_j + dynamic[t, j]) *
    x[t - j]`` (rows before the first contribute nothing), accumulated in FP32."""
    rows, d = x.shape
    kernel = base.shape[0]
    if dynamic.stride(-1) != 1:
        raise ValueError("dynamic taps need a unit last stride")
    out = torch.empty_like(x)
    _block_conv_kernel[(rows, triton.cdiv(d, 1024))](
        x, base, dynamic, dynamic.stride(0), dynamic.stride(1), out, d, KERNEL=kernel, GROUP=group_size, BLOCK=1024,
        num_warps=4, **pdl.launch_options(x),
    )  # fmt: skip
    return out


def select_path(
    unary: Any, candidates: Any, projected: Any, predecessor: Any, successor: Any, anchor: Any,
    temperature: float = 0.0, uniform: Any = None,
) -> tuple[Any, Any]:  # fmt: skip
    """DFlash 2 drafts [slots] (int64) along the selector's path: slot ``t`` scores its candidates ``b`` as
    ``unary[t, b] + <predecessor[a] * projected[t], successor[b]>`` given the previous pick ``a`` (``anchor`` for
    slot 0) and takes the best, or at ``temperature`` > 0 draws from their softmax with ``uniform[t]``, returning
    those proposal distributions [slots, k] too (``None`` when greedy). ``unary`` FP32 / ``candidates`` int64
    [slots, k] (k a power of two), ``projected`` [slots, rank], codebooks [vocab, rank] (all contiguous)."""
    slots, k = candidates.shape
    rank = projected.shape[1]
    out = torch.empty(slots, dtype=torch.long, device=candidates.device)
    table = torch.empty(slots, k, k, dtype=torch.float32, device=candidates.device)
    _pair_scores_kernel[(slots,)](candidates, projected, predecessor, successor, anchor, table, K=k, R=rank,
                                  num_warps=4, **pdl.launch_options(table))  # fmt: skip
    sample = temperature > 0
    probs = torch.empty(slots, k, dtype=torch.float32, device=candidates.device) if sample else out
    _walk_kernel[(1,)](
        unary, candidates, table, out, uniform if sample else out, probs, float(temperature) if sample else 1.0,
        SLOTS=slots, K=k, SAMPLE=sample, num_warps=1, **pdl.launch_options(table),
    )  # fmt: skip
    return out, (probs if sample else None)


def norm_rope(x: Any, weight: Any, cos: Any, sin: Any, eps: float) -> Any:
    """``x`` [rows, heads, head_dim] bf16 (contiguous) -> rope(rms_norm(x) * weight)."""
    rows, heads, head_dim = x.shape
    out = torch.empty_like(x)
    _norm_rope_kernel[(rows, heads)](x, weight, cos, sin, out, eps, HEADS=heads, D=head_dim, num_warps=1)
    return out


def write_key_value(
    key_value: Any, weight: Any, cos: Any, sin: Any, index: Any, keys: Any, values: Any, eps: float
) -> None:
    """Write row ``r`` of ``key_value`` [rows, 2, kv_heads, head_dim] (contiguous) to cache slot ``index[r]``: the
    key half normed and rotated into ``keys``, the value half into ``values`` (both [kv_heads, slots, head_dim])."""
    rows, _, heads, head_dim = key_value.shape
    _write_key_value_kernel[(rows, heads)](
        key_value, weight, cos, sin, index, keys, values, keys.stride(0), eps, HEADS=heads, D=head_dim, num_warps=1
    )


def add_rms_norm(hidden: Any, delta: Any, weight: Any, eps: float) -> tuple[Any, Any]:
    """``(hidden + delta, rms_norm(hidden + delta) * weight)`` for [rows, N] bf16 (contiguous)."""
    rows, n = hidden.shape
    total, normed = torch.empty_like(hidden), torch.empty_like(hidden)
    _add_rms_norm_kernel[(rows,)](hidden, delta, weight, total, normed, n, eps, BLOCK=triton.next_power_of_2(n))
    return total, normed


def conv_add_rms_norm(
    hidden: Any, delta: Any, base: Any, dynamic: Any, group_size: int, weight: Any, eps: float
) -> tuple[Any, Any]:
    """``add_rms_norm`` of the block-convolved ``delta`` (``block_conv(delta, base, dynamic, group_size)``): a
    sublayer output's DFlash 2 output convolution fused with the residual add and the next norm."""
    rows, n = hidden.shape
    if dynamic.stride(-1) != 1:
        raise ValueError("dynamic taps need a unit last stride")
    total, normed = torch.empty_like(hidden), torch.empty_like(hidden)
    _conv_add_rms_norm_kernel[(rows,)](
        hidden, delta, base, dynamic, dynamic.stride(0), dynamic.stride(1), weight, total, normed, n, eps,
        KERNEL=base.shape[0], GROUP=group_size, BLOCK=triton.next_power_of_2(n), num_warps=8,
        **pdl.launch_options(hidden),
    )  # fmt: skip
    return total, normed


def silu_mul(gate_up: Any) -> Any:
    """[rows, 2N] -> ``silu(gate_up[:, :N]) * gate_up[:, N:]``."""
    rows, width = gate_up.shape
    n = width // 2
    out = torch.empty(rows, n, dtype=gate_up.dtype, device=gate_up.device)
    _silu_mul_kernel[(rows, triton.cdiv(n, 1024))](gate_up, out, n, BLOCK=1024, num_warps=4)
    return out
