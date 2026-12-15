"""Split-KV GQA attention for short appends over a fixed-capacity K/V buffer.

Each program owns one K/V head, one of the key-range splits and one chunk of appended rows. Key
ranges are derived from the device-side live length, so a captured graph adapts to any resident
length without a key bound. The query heads that share the K/V head, for every row of the chunk,
are packed into one query tile, so the chunk reads each K/V tile once. Row ``r`` of ``rows``
attends to ``key_length - rows + 1 + r`` keys (bottom-right causal). A second kernel merges the
per-split partial outputs by log-sum-exp.

Tiles widen with the append (16, 64 or 128 packed rows) and the split count shrinks as row chunks
grow, keeping roughly a thousand programs in flight. On H200 with 16 query / 4 K/V heads of 256,
this beats TensorRT-LLM's context FMHA, which parallelizes only over query tiles, for appends of up
to 256 rows at every resident length: 256 rows take 53 / 220 / 651 / 2284 us against 74 / 421 /
1355 / 4848 us at 2k / 16k / 55k / 200k keys.
"""

from __future__ import annotations

import importlib
from typing import Any

torch = importlib.import_module("torch")
triton = importlib.import_module("triton")
tl = importlib.import_module("triton.language")
pdl = importlib.import_module("ora.inference.trtllm.pdl")

MAX_ROWS = 256
_MAX_SPLITS = 64
_MIN_SPLITS = 8
_KEY_BLOCK = 64


def _launch_shape(rows: int, group: int) -> tuple[int, int, int, int, int]:
    """Packed query tile, warps, key splits, pipeline stages and key block for ``rows`` appended rows of ``group``
    heads each."""
    # Up to 4 rows keep the 16-slot tile that single-token decode has always used.
    if rows * group <= 16:
        tile, warps = 16, 4
    elif rows * group <= 64:
        # A speculative verify block: one 64-slot chunk. Measured on H200 (16 rows, 4 K/V heads of 256), 32 splits
        # of 32-key blocks four stages deep take 16 / 40 / 67 us at 8k / 30k / 60k keys against 26 / 58 / 91 us.
        return 64, 4, 32, 4, 32
    else:
        # the 128-slot tile's key block needs 115 KB of shared memory a block; a smaller GPU takes the rows 64 slots a chunk
        tile, warps = (128, 8) if pdl.shared_memory(torch.cuda.current_device()) >= 1 << 17 else (64, 4)
    chunks = triton.cdiv(rows, tile // group)
    # The merge kernel ranges over splits, so keep the count a power of two.
    splits = 1 << ((_MAX_SPLITS // chunks).bit_length() - 1) if chunks <= _MAX_SPLITS else 1
    return tile, warps, max(_MIN_SPLITS, splits), 2, _KEY_BLOCK


@triton.jit
def _split_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    key_length_ptr,
    partial_ptr,
    lse_ptr,
    scale,
    block_stride,
    head_stride,
    token_stride,
    ROWS: tl.constexpr,
    GROUP: tl.constexpr,
    KV_HEADS: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    QUERY_TILE: tl.constexpr,
    KEY_BLOCK: tl.constexpr,
    PDL: tl.constexpr,
):
    pdl.wait(PDL)
    kv_head = tl.program_id(0)
    split = tl.program_id(1)
    chunk = tl.program_id(2)
    heads = KV_HEADS * GROUP
    key_length = tl.load(key_length_ptr).to(tl.int32)
    per_split = (key_length + NUM_SPLITS - 1) // NUM_SPLITS
    per_split = (per_split + KEY_BLOCK - 1) // KEY_BLOCK * KEY_BLOCK
    start = split * per_split
    end = tl.minimum(start + per_split, key_length)

    slots = tl.arange(0, QUERY_TILE)
    row = chunk * (QUERY_TILE // GROUP) + slots // GROUP
    slot_valid = row < ROWS
    head = kv_head * GROUP + slots % GROUP
    row_keys = key_length - ROWS + 1 + row
    dims = tl.arange(0, HEAD_DIM)
    q = tl.load(q_ptr + (row * heads + head)[:, None] * HEAD_DIM + dims[None, :], mask=slot_valid[:, None], other=0.0)

    m = tl.full((QUERY_TILE,), -float("inf"), tl.float32)
    denominator = tl.zeros((QUERY_TILE,), tl.float32)
    acc = tl.zeros((QUERY_TILE, HEAD_DIM), tl.float32)
    for block in range(start, end, KEY_BLOCK):
        keys = block + tl.arange(0, KEY_BLOCK)
        key_valid = keys < end
        rows = (keys // BLOCK_TOKENS) * block_stride + (keys % BLOCK_TOKENS) * token_stride + kv_head * head_stride
        offsets = rows[:, None] + dims[None, :]
        k = tl.load(k_ptr + offsets, mask=key_valid[:, None], other=0.0)
        scores = tl.dot(q, tl.trans(k)) * scale
        visible = key_valid[None, :] & (keys[None, :] < row_keys[:, None])
        scores = tl.where(visible, scores, -float("inf"))
        m_next = tl.maximum(m, tl.max(scores, 1))
        m_shift = tl.where(m_next == -float("inf"), 0.0, m_next)
        weights = tl.exp(scores - m_shift[:, None])
        rescale = tl.exp(m - m_shift)
        denominator = denominator * rescale + tl.sum(weights, 1)
        v = tl.load(v_ptr + offsets, mask=key_valid[:, None], other=0.0)
        acc = acc * rescale[:, None] + tl.dot(weights.to(v.dtype), v)
        m = m_next

    pdl.launch_dependents(PDL)
    empty = denominator == 0
    partial = acc / tl.where(empty, 1.0, denominator)[:, None]
    index = (split * ROWS + row) * heads + head
    tl.store(partial_ptr + index[:, None] * HEAD_DIM + dims[None, :], partial, mask=slot_valid[:, None])
    tl.store(lse_ptr + index, tl.where(empty, -float("inf"), m + tl.log(denominator)), mask=slot_valid)


@triton.jit
def _combine_kernel(
    partial_ptr,
    lse_ptr,
    out_ptr,
    ROWS_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PDL: tl.constexpr,
):
    pdl.wait(PDL)
    row_head = tl.program_id(0)
    splits = tl.arange(0, NUM_SPLITS)
    dims = tl.arange(0, HEAD_DIM)
    lse = tl.load(lse_ptr + splits * ROWS_HEADS + row_head)
    weights = tl.exp(lse - tl.max(lse, 0))
    weights = weights / tl.sum(weights, 0)
    partial = tl.load(partial_ptr + (splits[:, None] * ROWS_HEADS + row_head) * HEAD_DIM + dims[None, :])
    pdl.launch_dependents(PDL)
    tl.store(out_ptr + row_head * HEAD_DIM + dims, tl.sum(partial * weights[:, None], 0).to(out_ptr.dtype.element_ty))


def split_kv_decode_attention(query: Any, key: Any, value: Any, key_length: Any, *, scale: float) -> Any:
    """Attend ``query`` ``[rows, heads, head_dim]`` to the first ``key_length`` tokens of ``key``/``value``.

    ``key`` and ``value`` are either row-major ``[capacity, kv_heads, head_dim]`` buffers or paged
    ``[blocks, kv_heads, block_tokens, head_dim]`` buffers (TRT-LLM's head-major block layout), and
    ``key_length`` is a device scalar covering every appended row. Returns ``[rows, heads * head_dim]``.
    """
    rows, heads, head_dim = query.shape
    kv_heads = key.shape[1]
    group = heads // kv_heads
    if rows > MAX_ROWS or group > 16 or 16 % group:
        raise ValueError(f"split-KV decode attention supports up to {MAX_ROWS} rows of 16-divisible groups")
    tile, warps, splits, stages, key_block = _launch_shape(rows, group)
    if key.ndim == 4:
        block_tokens = key.shape[2]
        block_stride, head_stride, token_stride = key.stride(0), key.stride(1), key.stride(2)
    else:
        block_tokens = key_block
        block_stride, head_stride, token_stride = key_block * key.stride(0), key.stride(1), key.stride(0)
    if value.stride() != key.stride() or key.stride(-1) != 1:
        raise ValueError("key and value must share one layout with contiguous head dimensions")
    if block_tokens % key_block:
        raise ValueError(f"block_tokens must be a multiple of {key_block}, got {block_tokens}")
    chunks = triton.cdiv(rows, tile // group)
    query = query.contiguous()
    partial = torch.empty((splits, rows, heads, head_dim), dtype=torch.float32, device=query.device)
    lse = torch.empty((splits, rows, heads), dtype=torch.float32, device=query.device)
    output = torch.empty((rows, heads, head_dim), dtype=query.dtype, device=query.device)
    pdl.fit(_split_kernel)[(kv_heads, splits, chunks)](
        query,
        key,
        value,
        key_length,
        partial,
        lse,
        scale,
        block_stride,
        head_stride,
        token_stride,
        ROWS=rows,
        GROUP=group,
        KV_HEADS=kv_heads,
        BLOCK_TOKENS=block_tokens,
        HEAD_DIM=head_dim,
        NUM_SPLITS=splits,
        QUERY_TILE=tile,
        KEY_BLOCK=key_block,
        num_warps=warps,
        num_stages=stages,
        **pdl.launch_options(query),
    )
    _combine_kernel[(rows * heads,)](
        partial,
        lse,
        output,
        ROWS_HEADS=rows * heads,
        NUM_SPLITS=splits,
        HEAD_DIM=head_dim,
        num_warps=4,
        **pdl.launch_options(query),
    )
    return output.flatten(1)


@triton.jit
def _write_rows_kernel(
    key_ptr,
    value_ptr,
    key_rows_ptr,
    value_rows_ptr,
    start_ptr,
    block_stride,
    head_stride,
    token_stride,
    KV_HEADS: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PDL: tl.constexpr,
):
    pdl.wait(PDL)
    row = tl.program_id(0)
    head = tl.program_id(1)
    token = tl.load(start_ptr) + row
    dims = tl.arange(0, HEAD_DIM)
    target = (token // BLOCK_TOKENS) * block_stride + (token % BLOCK_TOKENS) * token_stride + head * head_stride + dims
    source = (row * KV_HEADS + head) * HEAD_DIM + dims
    keys = tl.load(key_rows_ptr + source)
    values = tl.load(value_rows_ptr + source)
    pdl.launch_dependents(PDL)
    tl.store(key_ptr + target, keys)
    tl.store(value_ptr + target, values)


def write_paged_rows(key: Any, value: Any, key_rows: Any, value_rows: Any, start: Any) -> None:
    """Write ``[rows, kv_heads, head_dim]`` K/V at device position ``start`` of paged ``key``/``value``."""
    blocks, kv_heads, block_tokens, head_dim = key.shape
    if value.stride() != key.stride():
        raise ValueError("key and value pools must share one layout")
    _write_rows_kernel[(key_rows.shape[0], kv_heads)](
        key,
        value,
        key_rows.contiguous(),
        value_rows.contiguous(),
        start,
        key.stride(0),
        key.stride(1),
        key.stride(2),
        KV_HEADS=kv_heads,
        BLOCK_TOKENS=block_tokens,
        HEAD_DIM=head_dim,
        num_warps=1,
        **pdl.launch_options(key),
    )
