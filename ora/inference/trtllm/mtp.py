"""Retained Qwen3.5 MTP execution over an eviction-managed context."""

from __future__ import annotations

import importlib
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any


def make_eviction_mtp_layer(model_config: Any, stock_mtp_class: type, aux_stream_dict: Any) -> Any:
    """Construct a BF16 retained head at the stock weight mapper's layer index."""
    torch = importlib.import_module("torch")
    if model_config.mapping.tp_size != 1 or model_config.mapping.enable_attention_dp:
        raise ValueError("eviction MTP currently requires tensor_parallel_size=1 without attention DP")
    config = deepcopy(model_config.pretrained_config)
    config.dtype = torch.bfloat16
    config.quantization_config = None
    head_config = replace(
        model_config,
        pretrained_config=config,
        quant_config=type(model_config.quant_config)(),
        quant_config_dict=None,
    )
    head_config.extra_attrs = model_config.extra_attrs
    head_type = type("Qwen35EvictionMTP", (Qwen35EvictionMTPMixin, stock_mtp_class), {"__module__": __name__})
    head = head_type(head_config, config.num_hidden_layers, aux_stream_dict)
    head.fusion_config.PRE_MOE_FUSION = False
    head.fusion_config.POST_MOE_FUSION = False
    return head


class Qwen35EvictionMTPMixin:
    """Execute stock TRT MTP parameters with composed conditioning embeddings."""

    def _fuse_inputs(self, hidden_states: Any, conditioning_embeddings: Any) -> Any:
        torch = importlib.import_module("torch")
        return self.fc(
            torch.cat(
                (
                    self.pre_fc_norm_embedding(conditioning_embeddings),
                    self.pre_fc_norm_hidden(hidden_states),
                ),
                dim=-1,
            )
        )

    def eviction_observe(
        self,
        hidden_states: Any,
        conditioning_embeddings: Any,
        position_ids: Any,
        context: Qwen35MTPContext,
    ) -> None:
        """Append the single MTP layer's K/V from accepted target pairs."""
        from ora.inference.trtllm._runtime import _project_and_append_attention

        hidden_states = self.input_layernorm(self._fuse_inputs(hidden_states, conditioning_embeddings))
        _project_and_append_attention(self, hidden_states, position_ids, context)

    def eviction_forward(
        self,
        hidden_states: Any,
        conditioning_embeddings: Any,
        position_ids: Any,
        context: Qwen35MTPContext,
    ) -> Any:
        from ora.inference.trtllm._runtime import (
            _batch1_compact_attention,
            _finish_eviction_decoder_layer,
        )

        fused = self._fuse_inputs(hidden_states, conditioning_embeddings)
        residual = fused
        hidden_states = self.input_layernorm(fused)
        hidden_states = _batch1_compact_attention(self, hidden_states, position_ids, context)
        hidden_states, residual = _finish_eviction_decoder_layer(self, hidden_states, residual)
        hidden_states, _ = self.shared_head.norm(hidden_states, residual)
        return hidden_states


@dataclass(frozen=True)
class MTPContextSnapshot:
    """Committed MTP lengths and pending-anchor values for rollback."""

    attention: Any
    has_pending: bool
    pending_hidden: Any | None
    pending_position: Any | None


class Qwen35MTPContext:
    """One session's paired-token MTP cache and unpaired final target anchor.

    The MTP block and embedding table belong to the loaded model. Each context
    owns only K/V and pending-anchor tensors. Graph callers record Python lengths
    explicitly after replay; captured operations update device metadata.
    """

    def __init__(self, head: Any, embed_tokens: Any) -> None:
        from ora.inference.trtllm._runtime import PreservedTransientKVCache

        self.head = head
        self.embed_tokens = embed_tokens
        self.attention_cache = PreservedTransientKVCache((head.layer_idx,), token_dim=0)
        self.has_pending = False
        self.pending_hidden = None
        self.pending_position = None
        self._observation_suspended = False
        self._provisional = False
        self.active_valid_token_count = None

    @property
    def observation_enabled(self) -> bool:
        """Whether ordinary target appends update this context."""
        return not self._observation_suspended

    @property
    def storage_generation(self) -> int:
        """Storage revision used to invalidate graphs after cache growth."""
        return self.attention_cache.storage_generation

    @contextmanager
    def suspend_observation(self) -> Iterator[None]:
        """Exclude provisional target verification from committed MTP context."""
        previous = self._observation_suspended
        self._observation_suspended = True
        try:
            yield
        finally:
            self._observation_suspended = previous

    def _positions(self, positions: Any, token_count: int) -> Any:
        if positions.numel() == token_count:
            return positions.reshape(1, 1, token_count).expand(3, -1, -1)
        if positions.numel() != 3 * token_count:
            raise ValueError("MTP positions must provide one or three axes per target token")
        return positions.reshape(3, 1, token_count)

    def allocate_attention_storage(self, token_capacity: int, *, max_sequence_tokens: int | None = None) -> None:
        """Allocate K/V, device cursors, and pending-anchor buffers before capture."""
        torch = importlib.import_module("torch")
        attention = self.head.self_attn
        weight = self.embed_tokens.weight
        self.attention_cache.allocate_fixed(
            token_capacity,
            row_shape=(attention.num_key_value_heads, attention.head_dim),
            dtype=weight.dtype,
            device=weight.device,
            paged=weight.is_cuda,
            max_sequence_tokens=max_sequence_tokens,
        )
        if self.pending_hidden is None:
            self.pending_hidden = weight.new_empty((1, weight.shape[-1]))
            self.pending_position = torch.empty((3, 1, 1), dtype=torch.long, device=weight.device)

    def _initialize_storage(self, token_count: int) -> None:
        cache = self.attention_cache
        if self.pending_hidden is None or not cache.has_storage:
            self.allocate_attention_storage(max(64, cache.preserved_tokens + cache.transient_tokens + token_count))

    def append_attention_layer(self, layer_id: int, key: Any, value: Any, *, write: bool = True) -> tuple[Any, Any]:
        """Supply the MTP decoder's separate causal K/V resident set."""
        cache = self.attention_cache
        prior_transient = cache.transient_tokens
        resident = cache.append_at_cursor(layer_id, key, value, self.active_valid_token_count, write=write)
        if self._provisional:
            cache.set_transient_tokens(prior_transient)
        return resident

    def observe(
        self,
        target_hidden_states: Any,
        composed_embeddings: Any,
        position_ids: Any,
        *,
        valid_token_count: Any | None = None,
        logical_token_count: int | None = None,
    ) -> None:
        """Commit adjacent same-turn pairs from an accepted target append."""
        torch = importlib.import_module("torch")
        if target_hidden_states.ndim != 2 or target_hidden_states.shape != composed_embeddings.shape:
            raise ValueError("MTP observation requires matching token-major hidden states and embeddings")
        capacity = target_hidden_states.shape[0]
        if capacity == 0:
            raise ValueError("MTP observation requires a nonempty target span")
        logical = capacity if logical_token_count is None else logical_token_count
        if not 0 < logical <= capacity:
            raise ValueError("MTP observation logical length must be within target capacity")
        if valid_token_count is None and logical != capacity:
            raise ValueError("padded MTP observation requires a device valid length")
        positions = self._positions(position_ids, capacity)
        self._initialize_storage(capacity)
        had_pending = self.has_pending
        if had_pending:
            anchors = torch.cat((self.pending_hidden, target_hidden_states[:-1]), dim=0)
            conditioning = composed_embeddings
            anchor_positions = torch.cat((self.pending_position, positions[..., :-1]), dim=-1)
        else:
            anchors = target_hidden_states[:-1]
            conditioning = composed_embeddings[1:]
            anchor_positions = positions[..., :-1]
        pair_count = logical - int(not had_pending)
        prior_transient = self.attention_cache.transient_tokens
        if anchors.shape[0]:
            self.active_valid_token_count = (
                None if valid_token_count is None else valid_token_count - int(not had_pending)
            )
            try:
                self.head.eviction_observe(anchors, conditioning, anchor_positions, self)
            finally:
                self.active_valid_token_count = None
            self.attention_cache.set_transient_tokens(prior_transient + pair_count)
            self.attention_cache.advance_graph_cursor(
                pair_count if valid_token_count is None else valid_token_count.reshape(()) - int(not had_pending)
            )
        if valid_token_count is None:
            last_hidden = target_hidden_states[-1:]
            last_position = positions[..., -1:]
        else:
            last = valid_token_count.reshape(()).to(dtype=torch.long).sub(1).reshape(1)
            last_hidden = target_hidden_states.index_select(0, last)
            last_position = positions.index_select(-1, last)
        self.pending_hidden.copy_(last_hidden)
        self.pending_position.copy_(last_position)
        self.has_pending = True

    def draft(self, conditioning_token_ids: Any) -> Any:
        """Evaluate one provisional pair without advancing committed context."""
        if not self.has_pending:
            raise RuntimeError("MTP drafting requires a pending target anchor")
        if conditioning_token_ids.numel() != 1:
            raise ValueError("MTP drafting accepts exactly one conditioning token")
        conditioning = self.embed_tokens(conditioning_token_ids.reshape(-1))
        self._provisional = True
        try:
            result = self.head.eviction_forward(
                self.pending_hidden,
                conditioning,
                self.pending_position,
                self,
            )
        finally:
            self._provisional = False
        return result

    def enable_decode_graph(self, *, capacity_tokens: int, device: Any) -> None:
        """Reserve stable MTP K/V and device cursors before capture."""
        self.attention_cache.enable_single_token_graph(capacity_tokens=capacity_tokens, device=device)

    def prepare_decode_graph_append(self, token_count: int = 1) -> None:
        """Set the committed MTP frontier before a draft or observation replay."""
        self.attention_cache.prepare_decode_graph_append(token_count=token_count)

    def disable_decode_graph(self) -> None:
        """Leave stable storage allocated and return to ordinary append mode."""
        self.attention_cache.disable_single_token_graph()

    def record_observation_graph_replay(self, token_count: int, *, had_pending: bool = True) -> None:
        """Advance only host metadata after accepted observation graph replay."""
        if token_count <= 0:
            raise ValueError("MTP observation replay requires at least one target token")
        if self.has_pending != had_pending:
            raise RuntimeError("MTP observation replay pending-anchor state differs from its captured variant")
        pairs = token_count - int(not had_pending)
        cache = self.attention_cache
        if pairs:
            if had_pending:
                cache.record_decode_graph_replay(token_count=pairs)
            else:
                cache.record_graph_replay(pairs)
        self.has_pending = True

    def snapshot(self, *, reserve_tokens: int | None = None) -> MTPContextSnapshot:
        """Save logical context and pending values while retaining cache storage."""
        if reserve_tokens is not None:
            self.attention_cache.reserve(reserve_tokens)
        return MTPContextSnapshot(
            attention=self.attention_cache.snapshot(),
            has_pending=self.has_pending,
            pending_hidden=None if self.pending_hidden is None else self.pending_hidden.clone(),
            pending_position=None if self.pending_position is None else self.pending_position.clone(),
        )

    def restore_in_place(self, snapshot: MTPContextSnapshot) -> None:
        """Restore capture or transaction state without replacing live buffers."""
        self.attention_cache.restore(snapshot.attention)
        self.has_pending = snapshot.has_pending
        if snapshot.pending_hidden is not None:
            if self.pending_hidden is None:
                self.pending_hidden = snapshot.pending_hidden.clone()
                self.pending_position = snapshot.pending_position.clone()
            else:
                self.pending_hidden.copy_(snapshot.pending_hidden)
                self.pending_position.copy_(snapshot.pending_position)

    def finish_turn(self, disposition: Any) -> None:
        """Apply paired-token preservation and discard the unpaired final anchor."""
        self.attention_cache.finish_turn(disposition)
        self.attention_cache.disable_single_token_graph()
        self.has_pending = False

    def export_portable_state(self, *, device: Any) -> dict[str, Any]:
        """Export a closed-turn MTP context alongside the target session."""
        if self.has_pending or self.attention_cache.transient_tokens:
            raise RuntimeError("portable MTP export requires a closed turn")
        resident = self.attention_cache.resident(self.head.layer_idx)
        return {
            "schema": "one-model.qwen3_5.mtp-context.v1",
            "key": None if resident is None else resident[0].detach().to(device=device, copy=True).contiguous(),
            "value": None if resident is None else resident[1].detach().to(device=device, copy=True).contiguous(),
            "preserved_tokens": self.attention_cache.preserved_tokens,
        }

    def import_portable_state(self, state: Mapping[str, Any], *, device: Any) -> None:
        """Restore an explicit MTP snapshot into a fresh context."""
        if state.get("schema") != "one-model.qwen3_5.mtp-context.v1":
            raise ValueError("unsupported portable MTP context schema")
        if self.has_pending or self.attention_cache.has_storage:
            raise RuntimeError("portable MTP import requires a fresh context")
        count = state["preserved_tokens"]
        if type(count) is not int or count < 0:
            raise ValueError("portable MTP preserved token count must be a nonnegative integer")
        key, value = state["key"], state["value"]
        if count == 0:
            if key is not None or value is not None:
                raise ValueError("empty portable MTP context must not contain K/V")
            return
        attention = self.head.self_attn
        shape = (count, attention.num_key_value_heads, attention.head_dim)
        if key is None or value is None or tuple(key.shape) != shape or tuple(value.shape) != shape:
            raise ValueError("portable MTP K/V shape does not match the retained head")
        weight = self.embed_tokens.weight
        if key.dtype != weight.dtype or value.dtype != weight.dtype:
            raise ValueError("portable MTP K/V dtype does not match the retained head")
        self.attention_cache.load_preserved_layer(
            self.head.layer_idx,
            key.to(device=device, copy=True).contiguous(),
            value.to(device=device, copy=True).contiguous(),
            copy=False,
        )

    def reset(self) -> None:
        """Release the context's cache and pending buffers."""
        self.attention_cache.reset()
        self.pending_hidden = None
        self.pending_position = None
        self.has_pending = False
        self._observation_suspended = False
        self._provisional = False
