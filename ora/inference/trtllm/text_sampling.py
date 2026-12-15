"""Masked top-candidate extraction for text decoding over the full shared vocabulary.

One pass masks the action-token rows (keeping an optional completion token) and an optional excluded
token, then returns the highest scores sorted descending, ties broken toward the lower token id as
``argmax`` does. Temperature/top-k sampling over ``top_k + 1`` or more candidates is identical to
sampling over the full masked vocabulary; ``top_k`` up to ``MAX_TOP_K`` is supported.
"""

from __future__ import annotations

import importlib
from typing import Any

torch = importlib.import_module("torch")
triton = importlib.import_module("triton")
tl = importlib.import_module("triton.language")
pdl = importlib.import_module("ora.inference.trtllm.pdl")

MAX_TOP_K = 63
_BLOCK = 4096


def candidate_count(top_k: int) -> int:
    """Candidates kept for ``top_k`` sampling: room for top_k plus a dropped stop token."""
    if not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"fused text sampling needs 1 <= top_k <= {MAX_TOP_K}, got {top_k}")
    return max(2, triton.next_power_of_2(top_k + 1))


@triton.jit
def _block_top_kernel(
    scores_ptr,
    values_ptr,
    indices_ptr,
    vocabulary,
    vocabulary_limit,
    keep_token,
    excluded_token,
    BLOCK: tl.constexpr,
    COUNT: tl.constexpr,
    PDL: tl.constexpr,
):
    pdl.wait(PDL)
    block = tl.program_id(0)
    ids = block * BLOCK + tl.arange(0, BLOCK)
    in_range = ids < vocabulary
    x = tl.load(scores_ptr + ids, mask=in_range, other=-float("inf")).to(tl.float32)
    masked = (ids >= vocabulary_limit) & (ids != keep_token)
    x = tl.where(masked | (ids == excluded_token) | ~in_range, -float("inf"), x)
    big = 2**31 - 1
    for slot in tl.static_range(COUNT):
        best = tl.max(x, 0)
        best_id = tl.min(tl.where(x == best, ids, big), 0)
        tl.store(values_ptr + block * COUNT + slot, best)
        tl.store(indices_ptr + block * COUNT + slot, best_id)
        x = tl.where(ids == best_id, -float("inf"), x)
    pdl.launch_dependents(PDL)


@triton.jit
def _merge_top_kernel(
    values_ptr,
    indices_ptr,
    out_values_ptr,
    out_indices_ptr,
    total,
    BLOCK: tl.constexpr,
    COUNT: tl.constexpr,
    PDL: tl.constexpr,
):
    pdl.wait(PDL)
    offsets = tl.arange(0, BLOCK)
    valid = offsets < total
    x = tl.load(values_ptr + offsets, mask=valid, other=-float("inf"))
    ids = tl.load(indices_ptr + offsets, mask=valid, other=2**31 - 1)
    big = 2**31 - 1
    for slot in tl.static_range(COUNT):
        best = tl.max(x, 0)
        best_id = tl.min(tl.where(x == best, ids, big), 0)
        tl.store(out_values_ptr + slot, best)
        tl.store(out_indices_ptr + slot, best_id)
        x = tl.where((x == best) & (ids == best_id), -float("inf"), x)
    pdl.launch_dependents(PDL)


def masked_top_candidates(
    scores: Any,
    *,
    count: int,
    vocabulary_limit: int | None = None,
    keep_token_id: int | None = None,
    excluded_token_id: int | None = None,
) -> tuple[Any, Any]:
    """Return the top ``count`` masked scores of one ``[1, vocabulary]`` row and their token ids.

    Ids at or above ``vocabulary_limit`` are masked except ``keep_token_id``; ``excluded_token_id`` is
    always masked. Values are FP32 and sorted descending; ids are int64.
    """
    row = scores.reshape(-1)
    vocabulary = row.numel()
    blocks = triton.cdiv(vocabulary, _BLOCK)
    partial_values = torch.empty(blocks * count, dtype=torch.float32, device=row.device)
    partial_indices = torch.empty(blocks * count, dtype=torch.int32, device=row.device)
    _block_top_kernel[(blocks,)](
        row,
        partial_values,
        partial_indices,
        vocabulary,
        vocabulary if vocabulary_limit is None else vocabulary_limit,
        -1 if keep_token_id is None else keep_token_id,
        -1 if excluded_token_id is None else excluded_token_id,
        BLOCK=_BLOCK,
        COUNT=count,
        num_warps=8,
        **pdl.launch_options(row),
    )
    total = blocks * count
    values = torch.empty(count, dtype=torch.float32, device=row.device)
    indices = torch.empty(count, dtype=torch.int32, device=row.device)
    _merge_top_kernel[(1,)](
        partial_values,
        partial_indices,
        values,
        indices,
        total,
        BLOCK=triton.next_power_of_2(total),
        COUNT=count,
        num_warps=8,
        **pdl.launch_options(row),
    )
    return values, indices.to(torch.long)


@triton.jit
def _sample_candidates_kernel(
    values_ptr, indices_ptr, temperature_ptr, uniform_ptr, out_ptr, stop_token, TOP_K: tl.constexpr, COUNT: tl.constexpr
):
    slots = tl.arange(0, COUNT)
    values = tl.load(values_ptr + slots)
    ids = tl.load(indices_ptr + slots)
    temperature = tl.load(temperature_ptr).to(tl.float32)
    keep = ids != stop_token
    stop_rank = tl.cumsum(keep.to(tl.int32), 0) - 1
    for variant in tl.static_range(2):
        # Variant 0 samples the masked row; variant 1 samples it with the stop token removed.
        included = slots < TOP_K if variant == 0 else keep & (stop_rank < TOP_K)
        first = tl.min(tl.where(included, slots, COUNT), 0)
        best = tl.sum(tl.where(slots == first, values, 0.0), 0)
        greedy = tl.sum(tl.where(slots == first, ids, 0), 0)
        scale = tl.where(temperature > 0, 1.0 / tl.where(temperature > 0, temperature, 1.0), 0.0)
        weights = tl.where(included, tl.exp((values - best) * scale), 0.0)
        cumulative = tl.cumsum(weights, 0)
        target = tl.load(uniform_ptr + variant) * tl.sum(weights, 0)
        chosen = tl.min(tl.where(included & (cumulative > target), slots, COUNT), 0)
        sampled = tl.sum(tl.where(slots == chosen, ids, 0), 0)
        tl.store(out_ptr + variant, tl.where(temperature > 0, sampled, greedy))


def text_candidates(
    scores: Any,
    stop_token_id: int,
    temperature: Any,
    top_k: int,
    *,
    vocabulary_limit: int | None,
    keep_token_id: int | None,
    excluded_token_id: int | None,
) -> Any:
    """Return ``[selected, selected_without_stop]`` with full-vocabulary masked top-k sampling semantics.

    Temperature zero selects the highest-scoring candidate; otherwise one token is drawn per variant from
    ``softmax(top_k scores / temperature)`` by inverse CDF on a uniform from torch's graph-safe generator.
    """
    count = candidate_count(top_k)
    values, indices = masked_top_candidates(
        scores,
        count=count,
        vocabulary_limit=vocabulary_limit,
        keep_token_id=keep_token_id,
        excluded_token_id=excluded_token_id,
    )
    torch._assert_async(torch.isfinite(values[0]), "selected logits must be finite")
    if not isinstance(temperature, torch.Tensor):
        temperature = torch.tensor(float(temperature), dtype=torch.float32, device=values.device)
    uniform = torch.rand(2, dtype=torch.float32, device=values.device)
    out = torch.empty(2, dtype=torch.long, device=values.device)
    _sample_candidates_kernel[(1,)](
        values, indices, temperature, uniform, out, stop_token_id, TOP_K=top_k, COUNT=count, num_warps=1
    )
    return out
