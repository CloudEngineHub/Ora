"""Split-KV attention of a DFlash draft block against the drafter's fixed-size K/V caches.

A draft attends ``block`` query rows (all heads) to one layer's cache. Each K/V head's query heads are folded into
one ``groups * block`` row tile, so every K/V row is read once; the cache is split into chunks attended in
parallel and merged with their log-sum-exp. The anchor is read from a device tensor, so the launch is
graph-capturable and every replay reads only the slots the anchor makes visible:

* full layer (``slot_rows=None``): slot ``i`` holds row ``i``; rows ``< anchor + block`` are visible to every
  query (the block attends bidirectionally), and chunks past them exit immediately.
* sliding ring (``slot_rows`` = the row tag of each slot, ``-1`` empty): query row ``r = anchor + j`` sees context
  rows ``anchor - window < row < anchor`` within ``r - row < window``, and block rows ``anchor <= row <= r``.
"""

from __future__ import annotations

import importlib
from typing import Any

torch = importlib.import_module("torch")
triton = importlib.import_module("triton")
tl = importlib.import_module("triton.language")

SPLITS = 64
BLOCK_N = 64
MERGE_ROWS = 16
MIN_CHUNK = 512


@triton.jit
def _draft_attention_split_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    rows_ptr,
    anchor_ptr,
    acc_ptr,
    stats_ptr,
    slots,
    chunk,
    stride_kh,
    stride_ks,
    scale,
    HEADS: tl.constexpr,
    GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    WINDOW: tl.constexpr,
    SLIDING: tl.constexpr,
):
    kv_head = tl.program_id(0)
    split = tl.program_id(1)
    num_splits = tl.num_programs(1)
    M: tl.constexpr = GROUPS * BLOCK
    tile = tl.arange(0, M)
    group, row = tile // BLOCK, tile % BLOCK
    dims = tl.arange(0, D)
    anchor = tl.load(anchor_ptr)
    query_row = anchor + row
    head = kv_head * GROUPS + group
    q = tl.load(q_ptr + row[:, None] * (HEADS * D) + head[:, None] * D + dims[None, :])

    start = split * chunk
    end = tl.minimum(start + chunk, slots)
    if not SLIDING:
        end = tl.minimum(end, anchor + BLOCK)
    m_i = tl.full((M,), float("-inf"), tl.float32)
    l_i = tl.zeros((M,), tl.float32)
    acc = tl.zeros((M, D), tl.float32)
    for n0 in range(start, end, BLOCK_N):
        cols = n0 + tl.arange(0, BLOCK_N)
        live = cols < end
        offsets = kv_head * stride_kh + cols[:, None] * stride_ks + dims[None, :]
        k = tl.load(k_ptr + offsets, mask=live[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        if SLIDING:
            key_row = tl.load(rows_ptr + cols, mask=live, other=-1)[None, :]
            context = (key_row >= 0) & (key_row < anchor) & (query_row[:, None] - key_row < WINDOW)
            in_block = (key_row >= anchor) & (key_row <= query_row[:, None])
            visible = (context | in_block) & live[None, :]
        else:
            visible = live[None, :] & (tile[:, None] >= 0)
        s = tl.where(visible, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp(m_i - m_safe)
        p = tl.exp(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        v = tl.load(v_ptr + offsets, mask=live[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    part = kv_head * num_splits + split
    tl.store(acc_ptr + part * M * D + tile[:, None] * D + dims[None, :], acc)
    tl.store(stats_ptr + part * 2 * M + tile, m_i)
    tl.store(stats_ptr + part * 2 * M + M + tile, l_i)


@triton.jit
def _draft_attention_merge_kernel(
    acc_ptr,
    stats_ptr,
    anchor_ptr,
    out_ptr,
    num_splits,
    chunk,
    HEADS: tl.constexpr,
    GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
    D: tl.constexpr,
    ROWS: tl.constexpr,
    SLIDING: tl.constexpr,
):
    kv_head = tl.program_id(0)
    M: tl.constexpr = GROUPS * BLOCK
    tile = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    dims = tl.arange(0, D)
    live = num_splits
    if not SLIDING:
        live = tl.minimum(num_splits, tl.cdiv(tl.load(anchor_ptr) + BLOCK, chunk))
    m = tl.full((ROWS,), float("-inf"), tl.float32)
    for split in range(0, live):
        m = tl.maximum(m, tl.load(stats_ptr + (kv_head * num_splits + split) * 2 * M + tile))
    l_total = tl.zeros((ROWS,), tl.float32)
    out = tl.zeros((ROWS, D), tl.float32)
    for split in range(0, live):
        part = kv_head * num_splits + split
        m_s = tl.load(stats_ptr + part * 2 * M + tile)
        weight = tl.where(m_s == float("-inf"), 0.0, tl.exp(m_s - m))
        l_total += weight * tl.load(stats_ptr + part * 2 * M + M + tile)
        out += weight[:, None] * tl.load(acc_ptr + part * M * D + tile[:, None] * D + dims[None, :])
    out = out / l_total[:, None]
    group, row = tile // BLOCK, tile % BLOCK
    head = kv_head * GROUPS + group
    tl.store(out_ptr + row[:, None] * (HEADS * D) + head[:, None] * D + dims[None, :], out.to(tl.bfloat16))


def draft_attention(
    query: Any,
    keys: Any,
    values: Any,
    anchor: Any,
    *,
    slots: int,
    slot_rows: Any = None,
    window: int = 0,
    scratch: dict | None = None,
) -> Any:
    """``query`` [block, heads, head_dim] (bf16) against the first ``slots`` slots of ``keys``/``values``
    [kv_heads, capacity, head_dim]; ``anchor`` a device scalar. Returns [block, heads * head_dim] bf16.

    ``scratch`` (optional) caches the split partials per shape, so graph replays reuse one allocation.
    """
    block, heads, head_dim = query.shape
    kv_heads = keys.shape[0]
    groups = heads // kv_heads
    rows = groups * block
    chunk = max(triton.cdiv(triton.cdiv(slots, SPLITS), BLOCK_N) * BLOCK_N, MIN_CHUNK)
    splits = triton.cdiv(slots, chunk)
    key = (kv_heads, splits, rows, head_dim)
    buffers = None if scratch is None else scratch.get(key)
    if buffers is None:
        buffers = (
            torch.empty(kv_heads * splits * rows * head_dim, dtype=torch.float32, device=query.device),
            torch.empty(kv_heads * splits * 2 * rows, dtype=torch.float32, device=query.device),
        )
        if scratch is not None:
            scratch[key] = buffers
    partials, stats = buffers
    out = torch.empty(block, heads * head_dim, dtype=torch.bfloat16, device=query.device)
    sliding = slot_rows is not None
    _draft_attention_split_kernel[(kv_heads, splits)](
        query.contiguous(),
        keys,
        values,
        slot_rows if sliding else anchor,
        anchor,
        partials,
        stats,
        slots,
        chunk,
        keys.stride(0),
        keys.stride(1),
        head_dim**-0.5,
        HEADS=heads,
        GROUPS=groups,
        BLOCK=block,
        D=head_dim,
        BLOCK_N=BLOCK_N,
        WINDOW=window,
        SLIDING=sliding,
        num_warps=4,
    )
    _draft_attention_merge_kernel[(kv_heads, rows // MERGE_ROWS)](
        partials,
        stats,
        anchor,
        out,
        splits,
        chunk,
        HEADS=heads,
        GROUPS=groups,
        BLOCK=block,
        D=head_dim,
        ROWS=MERGE_ROWS,
        SLIDING=sliding,
        num_warps=4,
    )
    return out
