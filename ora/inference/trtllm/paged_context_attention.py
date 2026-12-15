"""TensorRT-LLM paged context attention (Hopper fmha_v2) over the eviction runtime's fixed K/V pools.

Each full-attention layer owns one pool laid out as ``[2 * blocks, kv_heads, block_tokens, head_dim]``:
blocks ``[0, blocks)`` hold keys and ``[blocks, 2 * blocks)`` hold values, in TRT-LLM's head-major block
layout. The block table maps logical block ``b`` to key offset ``b`` and value offset ``blocks + b``, so a
single sequence's tokens are contiguous per block. The op writes the appended rows' K/V at
``sequence_length - context_length`` and attends them bottom-right causally to everything before.
"""

from __future__ import annotations

import importlib
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

torch = importlib.import_module("torch")
importlib.import_module("tensorrt_llm")
thop = importlib.import_module("tensorrt_llm.bindings.internal.thop")

BLOCK_TOKENS = 64
_CAUSAL_MASK = 1
_NO_POSITION_EMBEDDING = 0
_SCALES: dict[Any, tuple[Any, Any]] = {}
_WORKSPACES: dict[tuple[Any, int, int], Any] = {}
_EAGER_WORKSPACE: ContextVar[Any | None] = ContextVar("paged_attention_eager_workspace", default=None)


@dataclass(frozen=True)
class PagedKVTables:
    """Block table and pool descriptors that TRT-LLM's attention op reads for every layer."""

    blocks: int
    max_sequence_tokens: int
    block_offsets: Any
    pool_pointers: Any
    pool_mapping: Any
    sequence_length: Any
    context_length: Any


def make_paged_kv_tables(storages: list[Any], *, max_sequence_tokens: int) -> PagedKVTables:
    """Describe one pool per layer; ``storages[i]`` is layer ``i``'s ``[2 * blocks, ...]`` tensor.

    ``max_sequence_tokens`` is the engine's context window. TRT-LLM builds one attention operator per
    launch configuration, outside graph capture, so every session of a runner, including small
    disposable warm-up sessions, passes the same window regardless of its pool size.
    """
    blocks = storages[0].shape[0] // 2
    device = storages[0].device
    logical = torch.arange(blocks, dtype=torch.int32, device=device)
    per_pool = torch.stack((logical, logical + blocks))
    return PagedKVTables(
        blocks=blocks,
        max_sequence_tokens=max_sequence_tokens,
        block_offsets=per_pool.expand(len(storages), 2, blocks).unsqueeze(1).contiguous(),
        pool_pointers=torch.tensor([[storage.data_ptr(), 0] for storage in storages], dtype=torch.int64),
        pool_mapping=torch.tensor([[index, 0] for index in range(len(storages))], dtype=torch.int32),
        sequence_length=torch.zeros(1, dtype=torch.int32, device=device),
        context_length=torch.zeros(1, dtype=torch.int32, device=device),
    )


def _shared_scales(device: Any) -> tuple[Any, Any]:
    scales = _SCALES.get(device)
    if scales is None:
        scales = (
            torch.ones(1, dtype=torch.float32, device=device),
            torch.zeros(2, dtype=torch.uint32, device=device),
        )
        _SCALES[device] = scales
    return scales


def release_workspaces(*, keep_rows: set[int]) -> None:
    """Free workspaces of launch configurations whose row count is not in ``keep_rows``.

    Call outside graph capture once the graphs that used those configurations are gone; eager-only
    configurations are always safe to free.
    """
    for key in [key for key in _WORKSPACES if key[1] not in keep_rows]:
        del _WORKSPACES[key]


@contextmanager
def use_eager_workspace(workspace: Any) -> Iterator[None]:
    """Use a caller-owned, resizable workspace for serial eager prefills of any length."""
    token = _EAGER_WORKSPACE.set(workspace)
    try:
        yield
    finally:
        _EAGER_WORKSPACE.reset(token)


def _workspace(device: Any, rows: int, window: int) -> Any:
    eager_workspace = _EAGER_WORKSPACE.get()
    if eager_workspace is not None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("an eager attention workspace cannot be used during CUDA graph capture")
        return eager_workspace
    # The op grows a too-small workspace in place, which would strand graphs captured against the old
    # storage. One workspace per launch configuration is sized by that configuration's first (eager)
    # call and never changes again, so every captured graph keeps referencing live memory.
    key = (device, rows, window)
    workspace = _WORKSPACES.get(key)
    if workspace is None:
        workspace = torch.empty(0, dtype=torch.int8, device=device)
        _WORKSPACES[key] = workspace
    return workspace


def paged_context_attention(
    qkv: Any,
    tables: PagedKVTables,
    *,
    pool_index: int,
    key_length: Any,
    host_key_length: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    q_scaling: float,
) -> Any:
    """Append ``qkv`` ``[rows, (heads + 2 * kv_heads) * head_dim]`` to pool ``pool_index`` and attend it.

    ``key_length`` is the device count of keys after the append; ``host_key_length`` mirrors it for
    the op's host-side launch configuration (captured graphs keep the capture-time value, while the
    kernels read lengths from device memory).
    """
    rows = qkv.shape[0]
    window = tables.max_sequence_tokens
    unit_scale, skip_softmax_stat = _shared_scales(qkv.device)
    workspace = _workspace(qkv.device, rows, window)
    if workspace.numel() == 0 and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("TensorRT-LLM attention workspace must be sized by an eager call before capture")
    workspace_bytes = workspace.numel()
    tables.sequence_length.copy_(key_length.reshape(1))
    tables.context_length.fill_(rows)
    output = torch.empty((rows, num_heads * head_dim), dtype=qkv.dtype, device=qkv.device)
    thop.attention(
        q=qkv,
        k=None,
        v=None,
        output=output,
        output_sf=None,
        workspace_=workspace,
        sequence_length=tables.sequence_length,
        host_past_key_value_lengths=torch.tensor([host_key_length], dtype=torch.int32),
        host_total_kv_lens=torch.tensor([host_key_length, 0], dtype=torch.int32),
        context_lengths=tables.context_length,
        host_context_lengths=torch.tensor([rows], dtype=torch.int32),
        host_request_types=torch.zeros(1, dtype=torch.int32),
        max_context_q_len_override=None,
        kv_cache_block_offsets=tables.block_offsets,
        host_kv_cache_pool_pointers=tables.pool_pointers,
        host_kv_cache_pool_mapping=tables.pool_mapping,
        cache_indirection=None,
        kv_scale_orig_quant=unit_scale,
        kv_scale_quant_orig=unit_scale,
        out_scale=None,
        rotary_inv_freq=None,
        rotary_cos_sin=None,
        latent_cache=None,
        q_pe=None,
        block_ids_per_seq=None,
        attention_sinks=None,
        is_fused_qkv=True,
        update_kv_cache=True,
        predicted_tokens_per_seq=1,
        local_layer_idx=pool_index,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_dim,
        tokens_per_block=BLOCK_TOKENS,
        max_num_requests=1,
        max_context_length=rows,
        max_seq_len=window,
        attention_window_size=window,
        beam_width=1,
        mask_type=_CAUSAL_MASK,
        quant_mode=0,
        q_scaling=q_scaling,
        position_embedding_type=_NO_POSITION_EMBEDDING,
        rope_dim=0,
        rope_base=10000.0,
        rope_scale_type=0,
        rope_scale=1.0,
        rope_short_m_scale=1.0,
        rope_long_m_scale=1.0,
        rope_max_positions=window,
        rope_original_max_positions=1024,
        use_paged_context_fmha=True,
        attention_input_type=None,
        is_mla_enable=False,
        chunked_prefill_buffer_batch_size=1,
        q_lora_rank=None,
        kv_lora_rank=None,
        qk_nope_head_dim=None,
        qk_rope_head_dim=None,
        v_head_dim=head_dim,
        rope_append=None,
        mrope_rotary_cos_sin=None,
        mrope_position_deltas=None,
        helix_position_offsets=None,
        helix_is_inactive_rank=None,
        attention_chunk_size=None,
        softmax_stats_tensor=None,
        is_spec_decoding_enabled=False,
        use_spec_decoding=False,
        is_spec_dec_tree=False,
        spec_decoding_generation_lengths=None,
        spec_decoding_position_offsets_for_cpp=None,
        spec_decoding_packed_mask=None,
        spec_decoding_bl_tree_mask_offset=None,
        spec_decoding_bl_tree_mask=None,
        spec_bl_tree_first_sparse_mask_offset_kv=None,
        sparse_kv_indices=None,
        sparse_kv_offsets=None,
        sparse_attn_indices=None,
        sparse_attn_offsets=None,
        sparse_attn_indices_block_size=1,
        skip_softmax_stat=skip_softmax_stat,
        num_contexts=1,
        num_ctx_tokens=rows,
        max_num_sequences=1,
    )
    if torch.cuda.is_current_stream_capturing() and workspace.numel() != workspace_bytes:
        raise RuntimeError("TensorRT-LLM attention resized its workspace during graph capture")
    return output
