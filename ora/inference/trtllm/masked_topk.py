"""Top-k of few rows of full-vocabulary scores under the text sampler's masks, in two passes over the scores.

The first pass splits each row into vocabulary blocks and keeps every block's k largest entries; the second
merges a row's block candidates. Masked entries (ids at or past ``vocabulary_limit`` except ``keep_token_id``,
``excluded_token_id``, and NaN scores) never compete. Values come out in descending order; equal values rank by lower id,
so k = 1 is the masked argmax.
"""

from __future__ import annotations

import importlib
from typing import Any

torch = importlib.import_module("torch")
triton = importlib.import_module("triton")
tl = importlib.import_module("triton.language")

_BLOCK = 4096


@triton.jit
def _take_top(values, ids, K: tl.constexpr, K_PAD: tl.constexpr):
    """The ``K`` largest of ``values`` (lower id first among equals) as ``[K_PAD]`` value and id vectors."""
    slots = tl.arange(0, K_PAD)
    top_values = tl.full((K_PAD,), float("-inf"), tl.float32)
    top_ids = tl.full((K_PAD,), -1, tl.int32)
    for rank in tl.static_range(K):
        best = tl.max(values, 0)
        best_id = tl.min(tl.where(values == best, ids, 2147483647), 0)
        top_values = tl.where(slots == rank, best, top_values)
        top_ids = tl.where(slots == rank, best_id, top_ids)
        values = tl.where(ids == best_id, float("-inf"), values)
    return top_values, top_ids


@triton.jit
def _block_topk_kernel(
    scores_ptr,
    score_stride,
    candidate_values_ptr,
    candidate_ids_ptr,
    vocab,
    limit,
    keep_id,
    excluded_id,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    block = tl.program_id(1)
    ids = block * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(scores_ptr + row * score_stride + ids, mask=ids < vocab, other=float("-inf")).to(tl.float32)
    # NaN never competes: it equals no max, so it would leave ids out of range (an indexing assert downstream)
    allowed = (ids < vocab) & ((ids < limit) | (ids == keep_id)) & (ids != excluded_id) & (values == values)
    values = tl.where(allowed, values, float("-inf"))
    top_values, top_ids = _take_top(values, ids, K, K_PAD)
    out = (row * tl.num_programs(1) + block) * K_PAD + tl.arange(0, K_PAD)
    tl.store(candidate_values_ptr + out, top_values)
    tl.store(candidate_ids_ptr + out, top_ids)


@triton.jit
def _merge_topk_kernel(
    candidate_values_ptr,
    candidate_ids_ptr,
    values_ptr,
    ids_ptr,
    candidates,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    CANDIDATES_PAD: tl.constexpr,
):
    row = tl.program_id(0)
    slots = tl.arange(0, CANDIDATES_PAD)
    live = slots < candidates
    values = tl.load(candidate_values_ptr + row * candidates + slots, mask=live, other=float("-inf"))
    ids = tl.load(candidate_ids_ptr + row * candidates + slots, mask=live, other=2147483647)
    # Empty candidate slots carry id -1; give them the largest id so a real entry wins every tie.
    ids = tl.where(ids < 0, 2147483647, ids)
    top_values, top_ids = _take_top(values, ids, K, K_PAD)
    out = tl.arange(0, K_PAD)
    tl.store(values_ptr + row * K + out, top_values, mask=out < K)
    tl.store(ids_ptr + row * K + out, top_ids.to(tl.int64), mask=out < K)


def masked_topk(
    scores: Any,
    k: int,
    *,
    vocabulary_limit: int | None = None,
    keep_token_id: int | None = None,
    excluded_token_id: int | None = None,
) -> tuple[Any, Any]:
    """``(values FP32 [rows, k], ids int64 [rows, k])`` of the masked ``scores`` [rows, vocab] (unit column
    stride), descending, lower id first among equal values."""
    rows, vocab = scores.shape
    if scores.stride(1) != 1:
        raise ValueError("scores need a unit column stride")
    if not 0 < k <= 64:
        raise ValueError(f"masked_topk takes 1-64 entries per row, got {k}")
    k_pad = triton.next_power_of_2(k)
    blocks = triton.cdiv(vocab, _BLOCK)
    device = scores.device
    candidate_values = torch.empty((rows, blocks, k_pad), dtype=torch.float32, device=device)
    candidate_ids = torch.empty((rows, blocks, k_pad), dtype=torch.int32, device=device)
    _block_topk_kernel[(rows, blocks)](
        scores,
        scores.stride(0),
        candidate_values,
        candidate_ids,
        vocab,
        vocab if vocabulary_limit is None else vocabulary_limit,
        -1 if keep_token_id is None else keep_token_id,
        -1 if excluded_token_id is None else excluded_token_id,
        K=k,
        K_PAD=k_pad,
        BLOCK=_BLOCK,
        num_warps=8,
    )
    values = torch.empty((rows, k), dtype=torch.float32, device=device)
    ids = torch.empty((rows, k), dtype=torch.int64, device=device)
    _merge_topk_kernel[(rows,)](
        candidate_values,
        candidate_ids,
        values,
        ids,
        blocks * k_pad,
        K=k,
        K_PAD=k_pad,
        CANDIDATES_PAD=triton.next_power_of_2(blocks * k_pad),
        num_warps=4,
    )
    return values, ids
