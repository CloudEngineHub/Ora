"""Executable TensorRT-LLM runtime primitives for Qwen3.5 eviction."""

from __future__ import annotations

import importlib
import math
import os
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from types import MethodType, ModuleType
from typing import Any, Protocol, runtime_checkable

EVICTION_RUNTIME_API_VERSION = 1
GDN_CHUNK_SIZE = 64
_PADDED_GDN_METADATA: dict[tuple[Any, int, int], tuple[Any, Any, Any, Any]] = {}


def prepare_padded_gdn_metadata(valid_token_count: Any, execution_token_count: int) -> None:
    """Prepare shared fixed-address GDN sequence metadata before graph replay."""
    torch = importlib.import_module("torch")
    valid = valid_token_count.reshape(())
    key = (valid.device, execution_token_count, valid.data_ptr())
    metadata = _PADDED_GDN_METADATA.get(key)
    if metadata is None:
        query_start_loc = torch.zeros(2, dtype=torch.int32, device=valid.device)
        cu_seqlens = torch.zeros(2, dtype=torch.long, device=valid.device)
        cache_indices = torch.zeros(1, dtype=torch.int32, device=valid.device)
        has_initial_state = torch.ones(1, dtype=torch.bool, device=valid.device)
        metadata = (query_start_loc, cu_seqlens, cache_indices, has_initial_state)
        _PADDED_GDN_METADATA[key] = metadata
    query_start_loc, cu_seqlens, _cache_indices, _has_initial_state = metadata
    query_start_loc[1].copy_(valid.to(dtype=torch.int32))
    cu_seqlens[1].copy_(valid.to(dtype=torch.long))


def _select_token_index(
    scores: Any, temperature: float, top_k: int = 0, retained_indices: list[Any] | None = None
) -> Any:
    """Select masked logits using scalar or mutable tensor temperature."""
    torch = importlib.import_module("torch")
    if isinstance(temperature, torch.Tensor):
        # Mutable temperatures keep graph structure fixed across zero and
        # nonzero values. Top-k-one remains greedy; other zero-temperature
        # calls return argmax after advancing RNG.
        if temperature.ndim != 0:
            raise ValueError("temperature must be a scalar")
        if type(top_k) is not int or top_k < 0:
            raise ValueError("top_k must be a nonnegative integer")
        torch._assert_async(torch.isfinite(temperature) & (temperature >= 0), "invalid temperature")
        global_greedy = scores.argmax(dim=-1)
        global_selected_scores = scores.gather(-1, global_greedy.unsqueeze(-1))
        torch._assert_async(torch.isfinite(global_selected_scores).all(), "selected logits must be finite")
        if top_k == 1:
            if retained_indices is not None:
                retained_indices.append(global_greedy.unsqueeze(-1))
            return global_greedy
        values, indices = torch.topk(scores, min(top_k, scores.shape[-1]), dim=-1) if top_k else (scores, None)
        if retained_indices is not None:
            sampled_indices = (
                indices
                if indices is not None
                else torch.arange(scores.shape[-1], device=scores.device).expand(*scores.shape[:-1], -1)
            )
            retained_indices.append(
                torch.where(
                    temperature == 0,
                    global_greedy.unsqueeze(-1).expand_as(sampled_indices),
                    sampled_indices,
                )
            )
        divisor = torch.where(temperature > 0, temperature, torch.ones_like(temperature))
        logits = (values.float() - global_selected_scores.float()) / divisor
        probabilities = torch.softmax(logits, dim=-1)
        torch._assert_async(torch.isfinite(probabilities).all(), "sampling probabilities must be finite")
        sampled = torch.multinomial(probabilities, num_samples=1).squeeze(-1)
        selected = sampled if indices is None else indices.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
        return torch.where(temperature == 0, global_greedy, selected)
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and nonnegative")
    if type(top_k) is not int or top_k < 0:
        raise ValueError("top_k must be a nonnegative integer")
    torch = importlib.import_module("torch")
    if temperature == 0 or top_k == 1:
        selected = scores.argmax(dim=-1)
        selected_scores = scores.gather(dim=-1, index=selected.unsqueeze(-1))
        torch._assert_async(torch.isfinite(selected_scores).all(), "selected logits must be finite")
        if retained_indices is not None:
            retained_indices.append(selected.unsqueeze(-1))
        return selected
    if top_k:
        values, indices = torch.topk(scores, min(top_k, scores.shape[-1]), dim=-1)
        if retained_indices is not None:
            retained_indices.append(indices)
        probabilities = torch.softmax(values.float() / temperature, dim=-1)
        torch._assert_async(torch.isfinite(probabilities).all(), "sampling probabilities must be finite")
        torch._assert_async((probabilities.sum(dim=-1) > 0).all(), "sampling probabilities must have positive mass")
        selected = torch.multinomial(probabilities, num_samples=1)
        return indices.gather(-1, selected).squeeze(-1)
    if retained_indices is not None:
        retained_indices.append(torch.arange(scores.shape[-1], device=scores.device))
    probabilities = torch.softmax(scores.float() / temperature, dim=-1)
    torch._assert_async(torch.isfinite(probabilities).all(), "sampling probabilities must be finite")
    torch._assert_async((probabilities.sum(dim=-1) > 0).all(), "sampling probabilities must have positive mass")
    return torch.multinomial(probabilities, num_samples=1).squeeze(-1)


def _mask_repeated_action_scores(
    scores: Any, allowed_ids: Any, selected_ids: list[Any], previous_action_token_ids: Any
) -> Any:
    """Exclude the previous final token when the entire action prefix matches."""
    torch = importlib.import_module("torch")
    if not selected_ids or previous_action_token_ids.shape != (len(selected_ids) + 1,):
        raise ValueError("previous action tokens must match a schedule with at least two slots")
    if allowed_ids.numel() < 2:
        raise ValueError("action repetition prevention requires at least two final-slot choices")
    prefix_matches = (torch.stack(selected_ids) == previous_action_token_ids[:-1]).all()
    blocked = prefix_matches & (allowed_ids == previous_action_token_ids[-1])
    return scores.masked_fill(blocked, float("-inf"))


def _validate_action_repeat_schedule(
    schedule: tuple[tuple[int, ...], ...],
    previous_action_token_ids: Any | None,
    action_repeat_slot: Any | None,
    action_repeat_triggered: Any | None,
) -> None:
    """Validate repetition controls before committing any action tokens."""
    torch = importlib.import_module("torch")
    if previous_action_token_ids is not None and previous_action_token_ids.shape != (len(schedule),):
        raise ValueError("previous action tokens must match the action decode schedule")
    if action_repeat_slot is None:
        if action_repeat_triggered is not None:
            raise ValueError("action_repeat_triggered requires action_repeat_slot")
        if previous_action_token_ids is not None:
            if len(schedule) < 2:
                raise ValueError("previous action tokens must match a schedule with at least two slots")
            if len(set(schedule[-1])) < 2:
                raise ValueError("action repetition prevention requires at least two final-slot choices")
        return
    if previous_action_token_ids is None:
        raise ValueError("action_repeat_slot requires previous_action_token_ids")
    if action_repeat_slot.shape != () or action_repeat_slot.dtype != torch.int64:
        raise ValueError("action_repeat_slot must be a scalar int64 tensor")
    if action_repeat_triggered is not None and (
        action_repeat_triggered.shape != () or action_repeat_triggered.dtype != torch.bool
    ):
        raise ValueError("action_repeat_triggered must be a scalar bool tensor")
    if any(len(set(slot)) < 2 for slot in schedule):
        raise ValueError("progressive action repetition prevention requires at least two choices in every slot")
    torch._assert_async(
        (action_repeat_slot >= 0) & (action_repeat_slot < len(schedule)),
        "action_repeat_slot is outside the action decode schedule",
    )


def _select_guarded_action_token(
    scores: Any,
    allowed_ids: Any,
    selected_ids: list[Any],
    previous_action_token_ids: Any,
    action_repeat_slot: Any,
    action_repeat_triggered: Any | None,
    temperature: float,
    top_k: int,
    retained_indices: list[Any] | None = None,
    candidate_token: Any | None = None,
) -> Any:
    """Replace a repeated candidate at the target slot using device-only decisions."""
    torch = importlib.import_module("torch")
    slot = len(selected_ids)
    if previous_action_token_ids.ndim != 1 or previous_action_token_ids.numel() <= slot:
        raise ValueError("previous action tokens must cover the selected prefix and current slot")
    if action_repeat_slot.shape != () or action_repeat_slot.dtype != torch.int64:
        raise ValueError("action_repeat_slot must be a scalar int64 tensor")
    if action_repeat_triggered is not None and (
        action_repeat_triggered.shape != () or action_repeat_triggered.dtype != torch.bool
    ):
        raise ValueError("action_repeat_triggered must be a scalar bool tensor")
    if allowed_ids.numel() < 2:
        raise ValueError("progressive action repetition prevention requires at least two choices in every slot")
    candidate = (
        allowed_ids.index_select(0, _select_token_index(scores, temperature, top_k).reshape(1)).reshape(())
        if candidate_token is None
        else candidate_token.reshape(())
    )
    prefix_matches = (
        (torch.stack(selected_ids) == previous_action_token_ids[:slot]).all()
        if selected_ids
        else torch.ones((), dtype=torch.bool, device=scores.device)
    )
    active = (action_repeat_slot == slot) & prefix_matches & (candidate == previous_action_token_ids[slot])
    blocked = active & (allowed_ids == previous_action_token_ids[slot])
    replacement_scores = scores.masked_fill(blocked, float("-inf"))
    replacement_retained = []
    selection_kwargs = {"retained_indices": replacement_retained} if retained_indices is not None else {}
    # Both selections execute on every replay; only device tensors decide
    # which token is returned and whether the intervention flag is set.
    replacement_index = _select_token_index(replacement_scores, temperature, top_k, **selection_kwargs).reshape(())
    if retained_indices is not None:
        indices = replacement_retained[0]
        # Top-k can retain a masked entry when k covers the entire legal set.
        # Duplicate a legal index so diagnostics preserve fixed-size masks.
        retained_indices.append(torch.where(blocked[indices], replacement_index, indices))
    if action_repeat_triggered is not None:
        action_repeat_triggered.logical_or_(active)
    replacement = allowed_ids.index_select(0, replacement_index.reshape(1)).reshape(())
    return torch.where(active, replacement, candidate)


def install_fixed_grid_vision_capture(model: Any, grid_thw: Any) -> tuple[tuple[int, ...], ...]:
    """Freeze Qwen3.5 vision geometry so its encoder can enter a CUDA graph; return the grid key.

    Each image grid gets its own attention metadata, rotary tables and position embeddings, built once
    and never re-prepared, so graphs captured for one grid stay valid while other grids are captured.
    Call ``activate_fixed_grid_vision`` with the key before running the encoder for that grid.
    """
    torch = importlib.import_module("torch")
    visual = model.mm_encoder.visual
    if grid_thw.is_cuda:
        importlib.import_module("ora.inference.trtllm.vision_fusion").install_vision_fusions(visual)
    grid_rows = grid_thw.detach().to("cpu").tolist()
    key = tuple(tuple(int(value) for value in row) for row in grid_rows)
    states = visual.__dict__.setdefault("_one_model_fixed_grid_forwards", {})
    if key not in states:
        seq_lens: list[int] = []
        for temporal, height, width in grid_rows:
            seq_lens.extend([height * width] * temporal)
        # Preparing metadata reallocates its sequence-length tensors and the attention op may grow its
        # workspace, so each grid owns a metadata object that no other grid prepares.
        shared = visual.attn_metadata
        attn_metadata = visual.prepare_attn_metadata(
            seq_lens,
            visual.metadata_cls(
                max_num_requests=shared.max_num_requests, max_num_tokens=shared.max_num_tokens, kv_cache_manager=None
            ),
        )
        cos, sin = visual.rot_pos_emb(grid_rows)
        position_embeds = visual.fast_pos_embed_interpolate(grid_rows)
        rope_position_ids = torch.arange(sum(seq_lens), dtype=torch.int32, device=grid_thw.device)

        @torch.inference_mode()
        def fixed_forward(self, pixel_values, grid_thw, **_kwargs):
            del grid_thw
            hidden_states = self.patch_embed(pixel_values)
            hidden_states += position_embeds
            hidden_states = hidden_states.flatten(1)
            position_embeddings = (cos, sin)
            deepstack_features = []
            for layer_num, block in enumerate(self.blocks):
                hidden_states = block(
                    hidden_states,
                    position_ids=rope_position_ids,
                    attn_metadata=attn_metadata,
                    position_embeddings=position_embeddings,
                )
                merger_idx = self._deepstack_layer_to_merger_idx.get(layer_num)
                if merger_idx is not None:
                    deepstack_features.append(self.deepstack_merger_list[merger_idx](hidden_states))
            return self.merger(hidden_states), deepstack_features

        states[key] = MethodType(fixed_forward, visual)
    visual.forward = states[key]
    return key


def activate_fixed_grid_vision(model: Any, key: tuple[tuple[int, ...], ...]) -> None:
    """Route the vision encoder to one installed grid's captured state (host-only, capture-safe)."""
    visual = model.mm_encoder.visual
    visual.forward = visual.__dict__["_one_model_fixed_grid_forwards"][key]


@contextmanager
def temporary_fixed_grid_vision(model: Any, grid_thw: Any) -> Iterator[None]:
    """Use eager media geometry for one encode, retaining the original graph-owned grids."""
    visual = model.mm_encoder.visual
    missing = object()
    original_states = visual.__dict__.get("_one_model_fixed_grid_forwards", missing)
    original_forward = visual.__dict__.get("forward", missing)
    visual._one_model_fixed_grid_forwards = {} if original_states is missing else dict(original_states)
    try:
        install_fixed_grid_vision_capture(model, grid_thw)
        yield
    finally:
        if original_forward is missing:
            visual.__dict__.pop("forward", None)
        else:
            visual.forward = original_forward
        if original_states is missing:
            del visual._one_model_fixed_grid_forwards
        else:
            visual._one_model_fixed_grid_forwards = original_states


def _token_count(tensor: Any, token_dim: int) -> int:
    ndim = tensor.ndim
    normalized_dim = token_dim if token_dim >= 0 else ndim + token_dim
    if normalized_dim < 0 or normalized_dim >= ndim:
        raise ValueError(f"token_dim={token_dim} is invalid for rank-{ndim} tensor")
    return int(tensor.shape[normalized_dim])


def _slice_tokens(tensor: Any, start: int, end: int, token_dim: int) -> Any:
    index = [slice(None)] * tensor.ndim
    index[token_dim] = slice(start, end)
    return tensor[tuple(index)]


def _concat_tensors(tensors: list[Any], token_dim: int) -> Any:
    if len(tensors) == 1:
        return tensors[0]
    torch = importlib.import_module("torch")
    return torch.cat(tensors, dim=token_dim)


def torch_device_is_cuda(device: Any) -> bool:
    torch = importlib.import_module("torch")
    return torch.device(device).type == "cuda"


def _clone_tensor(tensor: Any | None) -> Any | None:
    return None if tensor is None else tensor.clone()


@dataclass
class GDNVerifyBuffers:
    """Scratch for one speculative verify append of up to ``capacity`` rows on one GDN layer.

    The append leaves the committed state untouched and records what is needed to commit any accepted prefix:
    the delta rule's per-row inputs (queries, keys, values, gates, betas), so committing reruns the recurrence over
    just the kept rows, and the append's convolution inputs, so committing advances the (untouched) convolution
    window over just the kept rows.
    """

    capacity: int
    # The append's convolution inputs [channels, capacity], as the verify kernel saved them.
    block_input: Any | None = None
    # The open append's recurrence inputs (queries, keys, values, gates, betas), as its kernels produced them.
    inputs: tuple[Any, ...] | None = None
    # The commit's one recurrent state slot.
    commit_indices: Any | None = None
    rows: int = 0


@dataclass
class GDNLayerRuntimeState:
    """Committed convolution and recurrent state for one GDN layer."""

    conv_state: Any | None = None
    recurrent_state: Any | None = None
    # Set only while a speculative verify append runs (``Qwen35EvictionRuntimeSession.begin_verify``).
    verify: GDNVerifyBuffers | None = None

    @property
    def initialized(self) -> bool:
        """Return whether both state components have been materialized."""
        initialized = self.conv_state is not None and self.recurrent_state is not None
        if initialized != (self.conv_state is not None or self.recurrent_state is not None):
            raise RuntimeError("GDN convolution and recurrent state must initialize together")
        return initialized


@runtime_checkable
class GDNChunkRunner(Protocol):
    """Low-level execution contract consumed by GDN state cursors."""

    token_dim: int

    def empty_state(self) -> GDNLayerRuntimeState:
        """Create an uninitialized layer state."""

    def clone_state(self, state: GDNLayerRuntimeState) -> GDNLayerRuntimeState:
        """Clone a layer state for speculation or rollback."""

    def run_chunk(self, hidden_states: Any, state: GDNLayerRuntimeState) -> Any:
        """Run and commit exactly 64 token rows into ``state``."""

    def run_recurrent(
        self,
        hidden_states: Any,
        state: GDNLayerRuntimeState,
        *,
        valid_token_count: Any | None = None,
    ) -> Any:
        """Append token rows to recurrent state, respecting the live sequence length."""


@dataclass
class GDNLayerCursorSnapshot:
    """Rollback snapshot for one exact-grid cursor."""

    state: GDNLayerRuntimeState
    tail: Any | None
    n_flushed: int


class GDN64GridCursor:
    """Advance one GDN layer on one persistent global 64-token grid."""

    def __init__(self, runner: GDNChunkRunner) -> None:
        self._runner = runner
        self._state = runner.empty_state()
        self._tail: Any | None = None
        self._n_flushed = 0

    @property
    def n_flushed(self) -> int:
        """Number of physical tokens committed into recurrent state."""
        return self._n_flushed

    @property
    def n_buffered(self) -> int:
        """Number of physical tokens held after the last 64-token boundary."""
        return 0 if self._tail is None else _token_count(self._tail, self._runner.token_dim)

    @property
    def n_tokens(self) -> int:
        """Total physical tokens observed by this layer."""
        return self.n_flushed + self.n_buffered

    @property
    def state(self) -> GDNLayerRuntimeState:
        """Return the committed state object owned by the cursor."""
        return self._state

    @property
    def token_dim(self) -> int:
        """Token dimension consumed by this cursor's runner."""
        return self._runner.token_dim

    def snapshot(self) -> GDNLayerCursorSnapshot:
        """Capture exact state for transactional session rollback."""
        return GDNLayerCursorSnapshot(
            state=self._runner.clone_state(self._state),
            tail=_clone_tensor(self._tail),
            n_flushed=self._n_flushed,
        )

    def restore(self, snapshot: GDNLayerCursorSnapshot) -> None:
        """Restore a previously captured exact state."""
        self._state = snapshot.state
        self._tail = snapshot.tail
        self._n_flushed = snapshot.n_flushed

    def append(
        self,
        hidden_states: Any,
        *,
        valid_token_count: Any | None = None,
        logical_token_count: int | None = None,
    ) -> Any:
        """Run newly appended layer inputs and return outputs for only those rows."""
        if valid_token_count is not None:
            raise RuntimeError("device valid_token_count requires a recurrent GDN cursor")
        if logical_token_count is not None and logical_token_count != _token_count(
            hidden_states, self._runner.token_dim
        ):
            raise ValueError("exact-grid GDN logical_token_count must match the activation length")
        if hidden_states.ndim != 2 or _token_count(hidden_states, self._runner.token_dim) == 0:
            raise ValueError(f"expected non-empty token-major rank-2 activations, got {tuple(hidden_states.shape)}")

        snapshot = self.snapshot()
        old_buffered = self.n_buffered
        combined = (
            hidden_states
            if self._tail is None
            else _concat_tensors([self._tail, hidden_states], self._runner.token_dim)
        )
        total = _token_count(combined, self._runner.token_dim)
        n_whole = (total // GDN_CHUNK_SIZE) * GDN_CHUNK_SIZE
        outputs: list[Any] = []

        try:
            for start in range(0, n_whole, GDN_CHUNK_SIZE):
                chunk = _slice_tokens(combined, start, start + GDN_CHUNK_SIZE, self._runner.token_dim)
                outputs.append(self._runner.run_chunk(chunk, self._state))
                self._n_flushed += GDN_CHUNK_SIZE

            tail = _slice_tokens(combined, n_whole, total, self._runner.token_dim)
            self._tail = tail.contiguous() if _token_count(tail, self._runner.token_dim) else None
            if self._tail is not None:
                torch = importlib.import_module("torch")
                pad_shape = list(self._tail.shape)
                pad_shape[self._runner.token_dim] = GDN_CHUNK_SIZE - self.n_buffered
                padding = torch.zeros(
                    pad_shape,
                    dtype=self._tail.dtype,
                    device=self._tail.device,
                )
                padded_tail = _concat_tensors([self._tail, padding], self._runner.token_dim)
                speculative_state = self._runner.clone_state(self._state)
                speculative_output = self._runner.run_chunk(padded_tail, speculative_state)
                outputs.append(_slice_tokens(speculative_output, 0, self.n_buffered, self._runner.token_dim))

            combined_output = _concat_tensors(outputs, self._runner.token_dim)
            return _slice_tokens(combined_output, old_buffered, total, self._runner.token_dim)
        except Exception:
            self.restore(snapshot)
            raise

    def reset(self) -> None:
        """Reset committed state, activation tail, and the physical cursor."""
        self._state = self._runner.empty_state()
        self._tail = None
        self._n_flushed = 0

    def record_graph_replay(self, token_count: int) -> None:
        """Reject replay accounting for the padded exact-grid implementation."""
        del token_count
        raise RuntimeError("CUDA-graph replay accounting requires recurrent GDN cursors")


@dataclass
class GDNRecurrentCursorSnapshot:
    """Rollback snapshot for one recurrent GDN cursor."""

    state: GDNLayerRuntimeState
    n_tokens: int


@dataclass(frozen=True)
class GDNVerificationBuffers:
    """Per-token convolution and recurrent frontiers for one verification span."""

    conv_states: Any
    recurrent_states: Any
    token_count: int


class GDNRecurrentCursor:
    """Advance one GDN layer's recurrent state without a buffered chunk grid."""

    def __init__(self, runner: GDNChunkRunner) -> None:
        self._runner = runner
        self._state = runner.empty_state()
        self._n_tokens = 0

    @property
    def token_dim(self) -> int:
        return self._runner.token_dim

    @property
    def n_tokens(self) -> int:
        return self._n_tokens

    def snapshot(self) -> GDNRecurrentCursorSnapshot:
        return GDNRecurrentCursorSnapshot(
            state=self._runner.clone_state(self._state),
            n_tokens=self._n_tokens,
        )

    def restore(self, snapshot: GDNRecurrentCursorSnapshot) -> None:
        self._state = snapshot.state
        self._n_tokens = snapshot.n_tokens

    def restore_in_place(self, snapshot: GDNRecurrentCursorSnapshot) -> None:
        """Restore values without changing tensor addresses captured by CUDA graphs."""
        if self._state.initialized != snapshot.state.initialized:
            raise RuntimeError("cannot restore recurrent GDN initialization state in place")
        if self._state.initialized:
            self._state.conv_state.copy_(snapshot.state.conv_state)
            self._state.recurrent_state.copy_(snapshot.state.recurrent_state)
        self._n_tokens = snapshot.n_tokens

    def append(
        self,
        hidden_states: Any,
        *,
        valid_token_count: Any | None = None,
        logical_token_count: int | None = None,
        transactional: bool = True,
        verification: GDNVerificationBuffers | None = None,
    ) -> Any:
        capacity = _token_count(hidden_states, self.token_dim)
        if hidden_states.ndim != 2 or capacity == 0:
            raise ValueError(f"expected non-empty token-major rank-2 activations, got {tuple(hidden_states.shape)}")
        if logical_token_count is None:
            logical_token_count = capacity
        if logical_token_count <= 0 or logical_token_count > capacity:
            raise ValueError(f"logical_token_count must be within [1, {capacity}], got {logical_token_count}")
        if valid_token_count is None and logical_token_count != capacity:
            raise ValueError("short logical GDN appends require device valid_token_count")
        # A rollback copy taken during graph capture would be recorded into the graph and replayed on
        # every step, yet replay cannot roll back; capture itself launches no work, so a failed capture
        # leaves the state untouched.
        torch = importlib.import_module("torch")
        capturing = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        snapshot = self.snapshot() if transactional and not capturing else None
        try:
            if verification is not None:
                if valid_token_count is not None or logical_token_count != capacity:
                    raise ValueError("verification requires an unpadded recurrent append")
                output = self._runner.run_verification(hidden_states, self._state, verification)
            elif valid_token_count is None:
                output = self._runner.run_recurrent(hidden_states, self._state)
            else:
                output = self._runner.run_recurrent(
                    hidden_states,
                    self._state,
                    valid_token_count=valid_token_count,
                )
            if _token_count(output, self.token_dim) != capacity:
                raise RuntimeError("recurrent GDN runner returned the wrong token count")
            self._n_tokens += logical_token_count
            return output
        except Exception:
            if snapshot is not None:
                self.restore(snapshot)
            raise

    def reset(self) -> None:
        self._state = self._runner.empty_state()
        self._n_tokens = 0

    def rewind(self) -> None:
        """Back to an empty stream, zeroing state in place so captured graphs keep their addresses."""
        if self._state.initialized:
            self._state.conv_state.zero_()
            self._state.recurrent_state.zero_()
        self._state.verify = None
        self._n_tokens = 0

    def record_graph_replay(self, token_count: int) -> None:
        """Advance the Python cursor after a captured recurrent append replays."""
        if token_count <= 0:
            raise ValueError("graph replay token_count must be positive")
        self._n_tokens += token_count


@dataclass
class AttentionKVLayerState:
    """Preallocated preserved-prefix plus transient-tail K/V storage."""

    key: Any | None = None
    value: Any | None = None
    preserved_len: int = 0
    transient_len: int = 0


@dataclass(frozen=True)
class AttentionKVSnapshot:
    """Storage references and logical lengths for O(1) rollback."""

    keys: tuple[Any | None, ...]
    values: tuple[Any | None, ...]
    preserved_lens: tuple[int, ...]
    transient_lens: tuple[int, ...]
    signatures: Mapping[int, tuple[tuple[int, ...], tuple[int, ...], Any, Any, Any, Any]]
    single_token_graph_active: bool = False
    paged_tables: Any | None = None


class PreservedTransientKVCache:
    """Full-attention K/V represented as preserved prefix plus transient tail."""

    def __init__(self, layer_ids: Iterable[int], *, token_dim: int = -2) -> None:
        ids = tuple(layer_ids)
        if len(set(ids)) != len(ids):
            raise ValueError("full-attention layer ids must be unique")
        self._layer_ids = ids
        self._layers = {layer_id: AttentionKVLayerState() for layer_id in ids}
        self._token_dim = token_dim
        self._signatures: dict[int, tuple[tuple[int, ...], tuple[int, ...], Any, Any, Any, Any]] = {}
        self._graph_write_index: Any | None = None
        self._graph_resident_length: Any | None = None
        self._graph_prefix_end: Any | None = None
        # Device extent of keys visible to the current multi-token append (resident prefix plus its rows).
        self._graph_append_key_length: Any | None = None
        self._single_token_graph_active = False
        self._minimum_capacity = 0
        self._storage_generation = 0
        # Set when fixed storage uses TRT-LLM's paged layout; layer key/value are then
        # ``[blocks, kv_heads, block_tokens, head_dim]`` views of one pool per layer.
        self._paged_tables: Any | None = None

    @property
    def layer_ids(self) -> tuple[int, ...]:
        """Physical full-attention layer ids managed by this cache."""
        return self._layer_ids

    @property
    def token_dim(self) -> int:
        """Token dimension used by stored K/V tensors."""
        return self._token_dim

    @property
    def storage_generation(self) -> int:
        """Incremented whenever a layer's K/V storage address can change."""
        return self._storage_generation

    @property
    def has_storage(self) -> bool:
        """Whether every configured layer has allocated K/V tensors."""
        return all(layer.key is not None and layer.value is not None for layer in self._layers.values())

    def require_minimum_capacity(self, token_capacity: int) -> None:
        """Apply a lower bound to subsequent K/V allocations."""
        if token_capacity <= 0:
            raise ValueError("token_capacity must be positive")
        self._minimum_capacity = max(self._minimum_capacity, token_capacity)

    def allocate_fixed(
        self,
        token_capacity: int,
        *,
        row_shape: tuple[int, ...],
        dtype: Any,
        device: Any,
        paged: bool = False,
        max_sequence_tokens: int | None = None,
    ) -> None:
        """Allocate every layer's K/V storage once so captured graphs keep stable addresses.

        Storage holds ``token_capacity`` rows of ``row_shape`` along the token dimension. With ``paged``,
        it uses TRT-LLM's paged pool layout instead, so TensorRT-LLM attention kernels can read and write
        it; ``max_sequence_tokens`` (default ``token_capacity``) is the context window those kernels are
        configured for. Allocation must happen outside CUDA graph capture; a capture would otherwise
        record the fill.
        """
        torch = importlib.import_module("torch")
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("fixed K/V storage must be allocated outside CUDA graph capture")
        if paged:
            self._allocate_paged(
                token_capacity,
                row_shape=row_shape,
                dtype=dtype,
                device=device,
                max_sequence_tokens=max_sequence_tokens or token_capacity,
            )
            return
        self.require_minimum_capacity(token_capacity)
        token_dim = self._token_dim if self._token_dim >= 0 else len(row_shape) + 1 + self._token_dim
        shape = list(row_shape)
        shape.insert(token_dim, token_capacity)
        for layer in self._layers.values():
            if layer.key is not None:
                if layer.key.shape[token_dim] < token_capacity:
                    self._grow_storage(layer, layer.key, layer.value, token_capacity, token_dim)
                continue
            layer.key = torch.zeros(shape, dtype=dtype, device=device)
            layer.value = torch.zeros(shape, dtype=dtype, device=device)
            self._storage_generation += 1
        self._ensure_graph_metadata(device)

    def _allocate_paged(
        self, token_capacity: int, *, row_shape: tuple[int, ...], dtype: Any, device: Any, max_sequence_tokens: int
    ) -> None:
        if self._paged_tables is not None and self.capacity >= token_capacity:
            return
        if self._token_dim != 0 or len(row_shape) != 2:
            raise ValueError("paged K/V storage requires token-major (tokens, kv_heads, head_dim) rows")
        torch = importlib.import_module("torch")
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("paged K/V storage cannot be allocated or grown during CUDA graph capture")
        paged = _load_paged_context_attention()
        block_tokens = paged.BLOCK_TOKENS
        blocks = -(-max(token_capacity, self._minimum_capacity) // block_tokens)
        kv_heads, head_dim = row_shape
        # Existing row-major or smaller paged K/V moves into the new pools before any capture.
        residents = {layer_id: self.resident(layer_id) for layer_id in self._layer_ids}
        storages = []
        for layer_id, layer in self._layers.items():
            storage = torch.zeros((2 * blocks, kv_heads, block_tokens, head_dim), dtype=dtype, device=device)
            key, value = storage[:blocks], storage[blocks:]
            resident = residents[layer_id]
            if resident is not None:
                padded = blocks * block_tokens
                for target, source in zip((key, value), resident, strict=True):
                    rows = torch.zeros((padded, kv_heads, head_dim), dtype=dtype, device=device)
                    rows[: source.shape[0]].copy_(source)
                    target.copy_(rows.view(blocks, block_tokens, kv_heads, head_dim).transpose(1, 2))
            layer.key, layer.value = key, value
            storages.append(storage)
        self._paged_tables = paged.make_paged_kv_tables(
            storages, max_sequence_tokens=max(max_sequence_tokens, blocks * block_tokens)
        )
        self._minimum_capacity = blocks * block_tokens
        self._storage_generation += 1
        self._ensure_graph_metadata(device)

    @property
    def paged_tables(self) -> Any | None:
        """TRT-LLM pool descriptors when storage uses the paged layout, else ``None``."""
        return self._paged_tables

    def pool_index(self, layer_id: int) -> int:
        """Position of a layer's pool in the paged tables."""
        return self._layer_ids.index(layer_id)

    def resident_length(self, layer_id: int) -> int:
        """Host count of one layer's resident rows, including an append in progress."""
        layer = self._layers[layer_id]
        return layer.preserved_len + layer.transient_len

    def _layer_capacity(self, layer: AttentionKVLayerState) -> int:
        if self._paged_tables is not None:
            return self._paged_tables.blocks * layer.key.shape[2]
        token_dim = self._token_dim if self._token_dim >= 0 else layer.key.ndim + self._token_dim
        return int(layer.key.shape[token_dim])

    def _ensure_graph_metadata(self, device: Any) -> None:
        """Allocate the device cursor tensors and mirror the host lengths into them."""
        if self._graph_append_key_length is not None:
            return
        torch = importlib.import_module("torch")
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("graph K/V metadata must be allocated outside CUDA graph capture")
        if self._graph_write_index is None:
            self._graph_write_index = torch.zeros(1, dtype=torch.long, device=device)
            self._graph_resident_length = torch.zeros((), dtype=torch.long, device=device)
        if self._graph_prefix_end is None:
            self._graph_prefix_end = torch.zeros((), dtype=torch.long, device=device)
        self._graph_append_key_length = torch.zeros((), dtype=torch.long, device=device)
        self._sync_graph_cursor()

    def _sync_graph_cursor(self) -> None:
        """Mirror the host resident length into the device cursor between turns."""
        if self._graph_write_index is None:
            return
        resident_len = self.preserved_tokens + self.transient_tokens
        self._graph_write_index.fill_(resident_len)
        self._graph_resident_length.fill_(resident_len)
        if self._graph_prefix_end is not None:
            self._graph_prefix_end.fill_(resident_len)

    @property
    def capacity(self) -> int:
        """Allocated K/V rows per layer, or zero before allocation."""
        layer = self._layers[self._layer_ids[0]]
        if layer.key is None:
            return 0
        return self._layer_capacity(layer)

    @property
    def graph_append_key_length(self) -> Any:
        """Device count of keys visible to the latest multi-token append."""
        if self._graph_append_key_length is None:
            raise RuntimeError("graph K/V metadata is not allocated")
        return self._graph_append_key_length

    def append_at_cursor(
        self,
        layer_id: int,
        key: Any,
        value: Any,
        valid_token_count: Any | None = None,
        *,
        write: bool = True,
        update_lengths: bool = True,
    ) -> tuple[Any, Any]:
        """Write K/V rows at the device cursor and expose the layer's whole storage.

        Rows land at ``cursor + arange(token_count)``. Padded rows beyond ``valid_token_count`` are
        written too; they lie past the live length, so later appends overwrite them and attention
        never reads them. The cursor itself advances once per model append, after every layer.
        ``write=False`` records the append for a kernel that writes the same rows itself. The device
        key and resident lengths are the same for every layer of one append, so callers pass
        ``update_lengths=False`` after its first layer.
        """
        token_count = self._validate_span(layer_id, key, value)
        torch = importlib.import_module("torch")
        layer = self._layers[layer_id]
        token_dim = self._token_dim if self._token_dim >= 0 else key.ndim + self._token_dim
        required = layer.preserved_len + layer.transient_len + token_count
        if layer.key is None or self._layer_capacity(layer) < required:
            self._grow_storage(layer, key, value, required, token_dim)
        self._ensure_graph_metadata(key.device)
        start = self._graph_write_index.reshape(())
        if write and self._paged_tables is not None:
            _load_decode_attention().write_paged_rows(layer.key, layer.value, key, value, self._graph_write_index)
        elif write:
            rows = start + torch.arange(token_count, device=key.device)
            layer.key.index_copy_(token_dim, rows, key)
            layer.value.index_copy_(token_dim, rows, value)
        if update_lengths:
            self._graph_append_key_length.copy_(start + token_count)
            live = token_count if valid_token_count is None else valid_token_count.reshape(()).to(torch.long)
            self._graph_resident_length.copy_(start + live)
        layer.transient_len += token_count
        return layer.key, layer.value

    def _grow_storage(self, layer: AttentionKVLayerState, key: Any, value: Any, required: int, token_dim: int) -> None:
        torch = importlib.import_module("torch")
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("K/V storage cannot grow during CUDA graph capture; allocate fixed capacity first")
        if self._paged_tables is not None or (key.is_cuda and self._token_dim == 0 and key.ndim == 3):
            # CUDA K/V always uses the paged layout that TensorRT-LLM attention kernels read.
            previous = self.capacity
            window = self._paged_tables.max_sequence_tokens if self._paged_tables is not None else 0
            capacity = max(64, required, previous * 2, self._minimum_capacity)
            self._allocate_paged(
                capacity,
                row_shape=tuple(key.shape[1:]),
                dtype=key.dtype,
                device=key.device,
                max_sequence_tokens=max(window, capacity),
            )
            return
        capacity = 0 if layer.key is None else layer.key.shape[token_dim]
        next_capacity = max(64, required, capacity * 2, self._minimum_capacity)
        key_shape = list(key.shape)
        value_shape = list(value.shape)
        key_shape[token_dim] = next_capacity
        value_shape[token_dim] = next_capacity
        next_key = key.new_zeros(key_shape)
        next_value = value.new_zeros(value_shape)
        resident_len = layer.preserved_len + layer.transient_len
        if resident_len:
            old_slice = [slice(None)] * key.ndim
            old_slice[token_dim] = slice(0, resident_len)
            next_key[tuple(old_slice)].copy_(layer.key[tuple(old_slice)])
            next_value[tuple(old_slice)].copy_(layer.value[tuple(old_slice)])
        layer.key = next_key
        layer.value = next_value
        self._storage_generation += 1

    def advance_graph_cursor(self, token_count: Any) -> None:
        """Advance the device cursor by one model append's live token count."""
        if self._graph_write_index is None:
            raise RuntimeError("graph K/V metadata is not allocated")
        self._graph_write_index.add_(token_count)

    def set_graph_prefix_from_cursor(self, prefix_token_count: Any, *, device: Any) -> None:
        """Record the device boundary the next prefix append will reach, leaving the cursor in place."""
        self._ensure_graph_metadata(device)
        self._graph_prefix_end.copy_(self._graph_write_index.reshape(()) + prefix_token_count)

    def snapshot(self) -> AttentionKVSnapshot:
        """Capture storage references and logical lengths for rollback."""
        return AttentionKVSnapshot(
            keys=tuple(self._layers[layer_id].key for layer_id in self._layer_ids),
            values=tuple(self._layers[layer_id].value for layer_id in self._layer_ids),
            preserved_lens=tuple(self._layers[layer_id].preserved_len for layer_id in self._layer_ids),
            transient_lens=tuple(self._layers[layer_id].transient_len for layer_id in self._layer_ids),
            signatures=dict(self._signatures),
            single_token_graph_active=self._single_token_graph_active,
            paged_tables=self._paged_tables,
        )

    def restore(self, snapshot: AttentionKVSnapshot) -> None:
        """Truncate every layer back to a prior snapshot."""
        for layer_id, key, value, preserved_len, transient_len in zip(
            self._layer_ids,
            snapshot.keys,
            snapshot.values,
            snapshot.preserved_lens,
            snapshot.transient_lens,
            strict=True,
        ):
            layer = self._layers[layer_id]
            layer.key = key
            layer.value = value
            layer.preserved_len = preserved_len
            layer.transient_len = transient_len
        self._signatures = dict(snapshot.signatures)
        self._single_token_graph_active = snapshot.single_token_graph_active
        self._paged_tables = snapshot.paged_tables
        self._sync_graph_cursor()

    def _validate_span(self, layer_id: int, key: Any, value: Any) -> int:
        if layer_id not in self._layers:
            raise KeyError(f"unknown full-attention layer {layer_id}")
        if key.ndim != value.ndim:
            raise ValueError(f"layer {layer_id} K/V ranks differ: {key.ndim} and {value.ndim}")
        key_tokens = _token_count(key, self._token_dim)
        value_tokens = _token_count(value, self._token_dim)
        if key_tokens == 0 or key_tokens != value_tokens:
            raise ValueError(
                f"layer {layer_id} requires matching non-empty K/V token counts, got {key_tokens} and {value_tokens}"
            )

        key_shape = list(key.shape)
        value_shape = list(value.shape)
        key_shape[self._token_dim] = -1
        value_shape[self._token_dim] = -1
        signature = (
            tuple(key_shape),
            tuple(value_shape),
            key.dtype,
            value.dtype,
            key.device,
            value.device,
        )
        previous = self._signatures.setdefault(layer_id, signature)
        if previous != signature:
            raise ValueError(f"full-attention layer {layer_id} changed K/V shape, dtype, or device")
        return key_tokens

    def resident(self, layer_id: int) -> tuple[Any, Any] | None:
        """Materialize the layer's causal resident set in prefix-then-tail order."""
        if layer_id not in self._layers:
            raise KeyError(f"unknown full-attention layer {layer_id}")
        layer = self._layers[layer_id]
        resident_len = layer.preserved_len + layer.transient_len
        if resident_len == 0:
            return None
        if self._paged_tables is not None:
            blocks, kv_heads, block_tokens, head_dim = layer.key.shape
            return tuple(
                storage.transpose(1, 2).reshape(blocks * block_tokens, kv_heads, head_dim)[:resident_len]
                for storage in (layer.key, layer.value)
            )
        token_dim = self._token_dim if self._token_dim >= 0 else layer.key.ndim + self._token_dim
        resident_slice = [slice(None)] * layer.key.ndim
        resident_slice[token_dim] = slice(0, resident_len)
        return layer.key[tuple(resident_slice)], layer.value[tuple(resident_slice)]

    def _uniform_lengths(self, part: str) -> int:
        field_name = "preserved_len" if part == "preserved" else "transient_len"
        lengths = {getattr(self._layers[layer_id], field_name) for layer_id in self._layer_ids}
        if not lengths:
            return 0
        if len(lengths) != 1:
            raise RuntimeError(f"full-attention {part} lengths disagree across layers: {sorted(lengths)}")
        return lengths.pop()

    @property
    def preserved_tokens(self) -> int:
        """Number of resident tokens committed across completed preserved turns."""
        return self._uniform_lengths("preserved")

    @property
    def transient_tokens(self) -> int:
        """Number of resident tokens in the currently open turn."""
        return self._uniform_lengths("transient")

    def set_transient_tokens(self, token_count: int) -> None:
        """Set logical transient length after fixed-capacity padded execution."""
        if token_count < 0:
            raise ValueError("token_count must be nonnegative")
        for layer in self._layers.values():
            layer.transient_len = token_count

    def finish_turn(self, disposition: Any) -> None:
        """Commit or discard every layer's current transient tail."""
        value = getattr(disposition, "value", disposition)
        self._uniform_lengths("transient")
        if value == "preserve":
            for layer in self._layers.values():
                layer.preserved_len += layer.transient_len
                layer.transient_len = 0
        elif value == "evict":
            for layer in self._layers.values():
                layer.transient_len = 0
        else:
            raise ValueError(f"unknown turn disposition {disposition!r}")
        self._sync_graph_cursor()

    def rewind_graph_cursor(self, token_count: Any) -> None:
        """Move the device write cursor and live length back by a device ``token_count`` (graph-capturable)."""
        self._graph_write_index.sub_(token_count)
        self._graph_resident_length.sub_(token_count.reshape(()))

    def extend_transient_tail(self, token_count: int) -> None:
        """Host lengths for ``token_count`` rows a captured append already wrote at the device cursor."""
        for layer in self._layers.values():
            layer.transient_len += token_count

    def discard_transient_tail(self, token_count: int) -> None:
        """Drop the last ``token_count`` rows of the open turn, on the host and at the device cursor."""
        if token_count < 0 or token_count > self.transient_tokens:
            raise ValueError(f"cannot discard {token_count} of {self.transient_tokens} transient rows")
        if token_count == 0:
            return
        for layer in self._layers.values():
            layer.transient_len -= token_count
        if self._graph_write_index is not None:
            self._graph_write_index.sub_(token_count)
            self._graph_resident_length.sub_(token_count)

    def record_graph_replay(self, token_count: int) -> None:
        """Expose K/V rows written by a captured append to Python lifecycle state."""
        self.validate_graph_replay(token_count)
        for layer in self._layers.values():
            layer.transient_len = token_count

    def validate_graph_replay(self, token_count: int) -> None:
        """Require captured K/V writes to fit without mutating logical state."""
        if token_count <= 0:
            raise ValueError("graph replay token_count must be positive")
        if self.transient_tokens:
            raise RuntimeError("cannot record a graph replay while a transient K/V tail is open")
        for layer_id, layer in self._layers.items():
            if layer.key is None or layer.value is None:
                raise RuntimeError(f"full-attention layer {layer_id} has no captured K/V storage")
            required = layer.preserved_len + token_count
            if self._layer_capacity(layer) < required:
                raise RuntimeError(
                    f"captured K/V storage for layer {layer_id} cannot expose {token_count} replayed tokens"
                )

    def reserve(self, additional_tokens: int) -> None:
        """Ensure captured appends cannot replace K/V storage addresses."""
        if additional_tokens < 0:
            raise ValueError("additional_tokens must be non-negative")
        for layer_id, layer in self._layers.items():
            if layer.key is None or layer.value is None:
                raise RuntimeError(f"full-attention layer {layer_id} has no preserved K/V storage")
            token_dim = self._token_dim if self._token_dim >= 0 else layer.key.ndim + self._token_dim
            resident_len = layer.preserved_len + layer.transient_len
            required = resident_len + additional_tokens
            if self._layer_capacity(layer) >= required:
                continue
            if self._paged_tables is not None:
                self._allocate_paged(
                    max(required, self.capacity * 2, self._minimum_capacity),
                    row_shape=(layer.key.shape[1], layer.key.shape[3]),
                    dtype=layer.key.dtype,
                    device=layer.key.device,
                    max_sequence_tokens=self._paged_tables.max_sequence_tokens,
                )
                continue
            next_capacity = max(
                required,
                layer.key.shape[token_dim] * 2,
                self._minimum_capacity,
            )
            key_shape = list(layer.key.shape)
            value_shape = list(layer.value.shape)
            key_shape[token_dim] = next_capacity
            value_shape[token_dim] = next_capacity
            next_key = layer.key.new_zeros(key_shape)
            next_value = layer.value.new_zeros(value_shape)
            if resident_len:
                resident = [slice(None)] * layer.key.ndim
                resident[token_dim] = slice(0, resident_len)
                next_key[tuple(resident)].copy_(layer.key[tuple(resident)])
                next_value[tuple(resident)].copy_(layer.value[tuple(resident)])
            layer.key = next_key
            layer.value = next_value
            self._storage_generation += 1

    @property
    def single_token_graph_enabled(self) -> bool:
        """Return whether one-token dynamic-index K/V writes are active."""
        return self._single_token_graph_active

    @property
    def graph_resident_length(self) -> Any:
        """Device scalar holding the live length of fixed-capacity K/V storage."""
        if self._graph_resident_length is None:
            raise RuntimeError("single-token graph K/V mode is not enabled")
        return self._graph_resident_length

    def enable_single_token_graph(self, *, capacity_tokens: int, device: Any) -> None:
        """Reserve fixed K/V storage and allocate dynamic write metadata."""
        resident_len = self.preserved_tokens + self.transient_tokens
        if capacity_tokens <= resident_len:
            raise ValueError("single-token graph capacity must exceed resident K/V length")
        self.reserve(capacity_tokens - resident_len)
        self._ensure_graph_metadata(device)
        self._single_token_graph_active = True

    def prepare_single_token_graph_append(self) -> None:
        """Update device write index and resident length for the next replay."""
        self.prepare_decode_graph_append(token_count=1)

    def prepare_decode_graph_append(self, *, token_count: int) -> None:
        """Set device metadata for a fixed-size decode span."""
        if token_count <= 0:
            raise ValueError("decode graph token_count must be positive")
        if not self.single_token_graph_enabled:
            raise RuntimeError("single-token graph K/V mode is not enabled")
        write_index = self.preserved_tokens + self.transient_tokens
        self._graph_write_index.fill_(write_index)
        self._graph_resident_length.fill_(write_index + token_count)

    def reset_graph_write_index_to_prefix_end(self) -> None:
        """Reset action writes after capture mutated the device cursor."""
        if self._graph_prefix_end is None:
            raise RuntimeError("graph prefix metadata is not initialized")
        self._graph_write_index.copy_(self._graph_prefix_end.reshape(1))
        self._graph_resident_length.copy_(self._graph_prefix_end)

    def record_single_token_graph_replay(self) -> None:
        """Advance logical K/V lengths after one graph replay."""
        self.record_decode_graph_replay(token_count=1)

    def record_decode_graph_replay(self, *, token_count: int) -> None:
        """Expose a fixed-size captured decode span to Python lifecycle state."""
        if token_count <= 0:
            raise ValueError("decode graph token_count must be positive")
        if not self.single_token_graph_enabled:
            raise RuntimeError("single-token graph K/V mode is not enabled")
        for layer in self._layers.values():
            layer.transient_len += token_count

    def discard_transient_suffix(self, token_count: int) -> None:
        """Hide rejected speculative rows without moving their backing storage."""
        if token_count < 0 or token_count > self.transient_tokens:
            raise ValueError("discarded token count must fit the transient K/V tail")
        for layer in self._layers.values():
            layer.transient_len -= token_count
        if self._graph_write_index is not None:
            resident_len = self.preserved_tokens + self.transient_tokens
            self._graph_write_index.fill_(resident_len)
            self._graph_resident_length.fill_(resident_len)

    def disable_single_token_graph(self) -> None:
        """Leave fixed storage allocated while disabling dynamic-index writes."""
        self._single_token_graph_active = False

    def load_preserved_layer(
        self,
        layer_id: int,
        key: Any,
        value: Any,
        *,
        copy: bool = True,
    ) -> None:
        """Initialize one empty layer from a portable preserved K/V snapshot."""
        if layer_id not in self._layers:
            raise KeyError(f"unknown full-attention layer {layer_id}")
        layer = self._layers[layer_id]
        if layer.key is not None or layer.value is not None or layer.preserved_len or layer.transient_len:
            raise RuntimeError(f"portable K/V import requires empty layer {layer_id}")
        token_count = self._validate_span(layer_id, key, value)
        layer.key = key.detach().to(device=key.device, copy=copy).contiguous()
        layer.value = value.detach().to(device=value.device, copy=copy).contiguous()
        layer.preserved_len = token_count
        layer.transient_len = 0
        self._storage_generation += 1

    def sync_graph_cursor(self) -> None:
        """Mirror host lengths into the device cursor after every layer has been imported."""
        self._sync_graph_cursor()

    def rewind(self) -> None:
        """Drop every resident row and zero the storage in place, so graphs captured against it stay valid.

        Attention never reads past the resident length; zeroing anyway leaves no trace of the previous stream.
        """
        for layer in self._layers.values():
            layer.preserved_len = 0
            layer.transient_len = 0
            for storage in (layer.key, layer.value):
                if storage is not None:
                    storage.zero_()
        self._single_token_graph_active = False
        self._sync_graph_cursor()

    def reset(self) -> None:
        """Release every preserved and transient K/V span."""
        for layer in self._layers.values():
            layer.key = None
            layer.value = None
            layer.preserved_len = 0
            layer.transient_len = 0
        self._signatures.clear()
        self._graph_write_index = None
        self._graph_resident_length = None
        self._graph_prefix_end = None
        self._graph_append_key_length = None
        self._single_token_graph_active = False
        self._minimum_capacity = 0
        self._paged_tables = None
        self._storage_generation += 1


@dataclass
class GappedPositionState:
    """Reusable M-RoPE span cursor aligned to preserved turn residency."""

    preserved_end: int = 0
    transient_span: int = 0

    @property
    def next_position(self) -> int:
        """Start position for the next append in the current turn."""
        return self.preserved_end + self.transient_span

    def append(self, span: int) -> tuple[int, int]:
        """Advance the transient M-RoPE frontier; media chunks may reuse the current span."""
        if span < 0:
            raise ValueError("M-RoPE append span must be nonnegative")
        start = self.next_position
        self.transient_span += span
        return start, self.next_position

    def finish_turn(self, disposition: Any) -> None:
        """Commit a preserved span or release an evicted span for reuse."""
        value = getattr(disposition, "value", disposition)
        if value == "preserve":
            self.preserved_end += self.transient_span
        elif value != "evict":
            raise ValueError(f"unknown turn disposition {disposition!r}")
        self.transient_span = 0

    def reset(self) -> None:
        """Reset the reusable position window."""
        self.preserved_end = 0
        self.transient_span = 0


@dataclass(frozen=True)
class Qwen35EvictionAppendRequest:
    """One step-homogeneous physical token append."""

    mrope_span: int
    gdn_hidden_states: Mapping[int, Any]
    attention_key_values: Mapping[int, tuple[Any, Any]]
    execution_token_count: int | None = None
    logical_token_count: int | None = None
    valid_token_count: Any | None = None
    token_count: int | None = None

    def __post_init__(self) -> None:
        logical_token_count = self.logical_token_count
        if logical_token_count is None:
            logical_token_count = self.token_count
        elif self.token_count is not None and self.token_count != logical_token_count:
            raise ValueError("token_count compatibility alias must match logical_token_count")
        if logical_token_count is None or logical_token_count <= 0:
            raise ValueError("logical_token_count must be positive")
        if self.execution_token_count is not None and self.execution_token_count < logical_token_count:
            raise ValueError("execution_token_count must be at least logical_token_count")
        if self.mrope_span < 0:
            raise ValueError("mrope_span must be nonnegative")
        object.__setattr__(self, "logical_token_count", logical_token_count)


@dataclass(frozen=True)
class Qwen35EvictionAppendResult:
    """Outputs and resident cache views after one append."""

    gdn_outputs: Mapping[int, Any]
    resident_attention_key_values: Mapping[int, tuple[Any, Any]]
    position_range: tuple[int, int]
    physical_tokens: int


@dataclass(frozen=True)
class Qwen35EvictionModelAppendResult:
    """Hidden states and optional compact action scores from a model append."""

    hidden_states: Any
    allowed_token_ids: Any | None
    action_scores: Any | None
    position_range: tuple[int, int]
    physical_tokens: int


@dataclass(frozen=True)
class Qwen35EvictionDecodeResult:
    """Fixed-schedule shared-head action decode output."""

    token_ids: Any
    slot_scores: tuple[Any, ...]
    physical_tokens: int
    gripper_retained_indices: tuple[Any, ...] = ()


@dataclass(frozen=True)
class Qwen35EvictionRouteResult:
    """First generated token and legal route-token scores."""

    token_id: Any
    allowed_token_ids: Any
    scores: Any


@dataclass(frozen=True)
class Qwen35EvictionTextResult:
    """One variable-length text turn terminated by a learned stop token."""

    token_ids: Any
    physical_tokens: int


@dataclass
class Qwen35EvictionSessionState:
    """Scalar lifecycle state for one lower-level eviction session."""

    physical_tokens: int = 0
    turn_tokens: int = 0
    completed_turns: int = 0
    closed: bool = False
    task_done_token_id: int | None = None


@dataclass(frozen=True)
class Qwen35GraphCaptureSnapshot:
    """Live session values restored after speculative graph capture."""

    gdn: Mapping[int, GDNRecurrentCursorSnapshot]
    attention: AttentionKVSnapshot
    preserved_end: int
    transient_span: int
    physical_tokens: int
    turn_tokens: int
    completed_turns: int
    task_done_token_id: int | None = None
    mtp: Any | None = None
    verification_pending_tokens: int = 0


@dataclass(frozen=True)
class Qwen35GDNGraphBackup:
    """Preallocated recurrent-state backup used by speculative action graphs."""

    states: Mapping[int, tuple[Any, Any]]


@dataclass
class _ActiveModelAppend:
    execution_token_count: int
    logical_token_count: int
    valid_token_count: Any | None = None
    gdn_layers_seen: set[int] = field(default_factory=set)
    attention_layers_seen: set[int] = field(default_factory=set)


class Qwen35EvictionRuntimeSession:
    """Transactional lower-level append session over GDN and full-attention state."""

    def __init__(
        self,
        gdn_cursors: Mapping[int, GDN64GridCursor],
        attention_cache: PreservedTransientKVCache,
        *,
        transactional: bool = True,
    ) -> None:
        self._gdn_cursors = dict(gdn_cursors)
        self._attention_cache = attention_cache
        self._positions = GappedPositionState()
        self._transactional = transactional
        self._active_append: _ActiveModelAppend | None = None
        self._attention_row_spec: tuple[tuple[int, ...], Any, Any] | None = None
        self._verification_buffers: dict[int, GDNVerificationBuffers] = {}
        self._verification_active = False
        self._verification_pending_tokens = 0
        self.mtp = None
        self.state = Qwen35EvictionSessionState()
        # Optional drafter hooks (``feature_tap.py``): layer-output capture and the text-turn row stream.
        self.feature_tap: Any | None = None
        self.text_turn_observer: Any | None = None
        self.text_drafter: Any | None = None
        self._verify_buffers: dict[int, GDNVerifyBuffers] = {}
        self._verify_rows: int | None = None

    @property
    def gdn_layer_ids(self) -> tuple[int, ...]:
        """Physical GDN layer ids managed by the session."""
        return tuple(self._gdn_cursors)

    @property
    def attention_layer_ids(self) -> tuple[int, ...]:
        """Physical full-attention layer ids managed by the session."""
        return self._attention_cache.layer_ids

    @property
    def positions(self) -> GappedPositionState:
        """Return the session's reusable M-RoPE span state."""
        return self._positions

    @property
    def attention_cache(self) -> PreservedTransientKVCache:
        """Return the preserved/transient full-attention cache."""
        return self._attention_cache

    def configure_attention_rows(self, row_shape: tuple[int, ...], *, dtype: Any, device: Any) -> None:
        """Record the per-token K/V row layout used to allocate fixed storage."""
        self._attention_row_spec = (tuple(row_shape), dtype, device)

    def allocate_attention_storage(self, token_capacity: int, *, max_sequence_tokens: int | None = None) -> None:
        """Allocate fixed full-attention storage before any CUDA graph is captured.

        ``max_sequence_tokens`` is the context window attention kernels are configured for; it defaults to
        ``token_capacity`` and lets small sessions share launch configurations with full-size ones.
        """
        if self._attention_row_spec is None:
            raise RuntimeError("attention row layout is not configured for fixed storage")
        row_shape, dtype, device = self._attention_row_spec
        # CUDA storage uses TRT-LLM's paged layout so its Hopper attention kernels serve long appends.
        self._attention_cache.allocate_fixed(
            token_capacity,
            row_shape=row_shape,
            dtype=dtype,
            device=device,
            paged=torch_device_is_cuda(device),
            max_sequence_tokens=max_sequence_tokens,
        )

    @property
    def attention_storage_generation(self) -> int:
        """Changes whenever full-attention storage addresses may have changed."""
        return self._attention_cache.storage_generation

    @property
    def active_valid_token_count(self) -> Any | None:
        """Device valid length for the active fixed-capacity append."""
        return None if self._active_append is None else self._active_append.valid_token_count

    def _require_open(self) -> None:
        if self.state.closed:
            raise RuntimeError("eviction session is closed")

    def require_active(self) -> None:
        """Refuse inference after generated task completion until reset."""
        self._require_open()
        if self.state.task_done_token_id is not None:
            raise RuntimeError("eviction episode is terminal after task_done; reset is required")

    def mark_task_done(self, token_id: int) -> None:
        """Latch generated task completion before callbacks or further inference."""
        self.require_active()
        self.state.task_done_token_id = token_id

    def _execute_append(
        self,
        *,
        execution_token_count: int,
        logical_token_count: int,
        valid_token_count: Any | None = None,
        mrope_span: int,
        callback: Callable[[], Any],
    ) -> tuple[Any, tuple[int, int]]:
        self.require_active()
        if logical_token_count <= 0:
            raise ValueError("logical_token_count must be positive")
        if execution_token_count < logical_token_count:
            raise ValueError(
                f"execution_token_count={execution_token_count} must be at least "
                f"logical_token_count={logical_token_count}"
            )
        if valid_token_count is None and execution_token_count != logical_token_count:
            raise ValueError("padded appends require device valid_token_count")
        if mrope_span < 0:
            raise ValueError("mrope_span must be nonnegative")
        if self._active_append is not None:
            raise RuntimeError("nested eviction appends are not supported")
        if self._verification_active and (
            execution_token_count != 2 or logical_token_count != 2 or valid_token_count is not None or mrope_span != 2
        ):
            raise ValueError("verification requires an unpadded two-token decode append")
        if self._verification_active and self._verification_pending_tokens:
            raise RuntimeError("verification permits exactly one target append")

        cursor_snapshots = (
            {layer_id: cursor.snapshot() for layer_id, cursor in self._gdn_cursors.items()}
            if self._transactional
            else None
        )
        kv_snapshot = self._attention_cache.snapshot() if self._transactional else None
        mtp_snapshot = self.mtp.snapshot() if self._transactional and self.mtp is not None else None
        position_snapshot = (self._positions.preserved_end, self._positions.transient_span)
        scalar_snapshot = (self.state.physical_tokens, self.state.turn_tokens)
        self._active_append = _ActiveModelAppend(
            execution_token_count=execution_token_count,
            logical_token_count=logical_token_count,
            valid_token_count=valid_token_count,
        )

        try:
            position_range = self._positions.append(mrope_span)
            result = callback()
            expected_gdn = set(self._gdn_cursors)
            expected_attention = set(self._attention_cache.layer_ids)
            if self._active_append.gdn_layers_seen != expected_gdn:
                raise RuntimeError(
                    "model append did not execute every GDN layer: "
                    f"expected {sorted(expected_gdn)}, got {sorted(self._active_append.gdn_layers_seen)}"
                )
            if self._active_append.attention_layers_seen != expected_attention:
                raise RuntimeError(
                    "model append did not execute every full-attention layer: "
                    f"expected {sorted(expected_attention)}, got "
                    f"{sorted(self._active_append.attention_layers_seen)}"
                )
            self._attention_cache.advance_graph_cursor(
                logical_token_count if valid_token_count is None else valid_token_count.reshape(())
            )
            if valid_token_count is not None:
                self._attention_cache.set_transient_tokens(logical_token_count)

            self.state.physical_tokens += logical_token_count
            self.state.turn_tokens += logical_token_count
            cursor_lengths = {cursor.n_tokens for cursor in self._gdn_cursors.values()}
            if cursor_lengths != {self.state.physical_tokens}:
                raise RuntimeError(
                    f"GDN cursors disagree with physical stream: {sorted(cursor_lengths)} "
                    f"versus {self.state.physical_tokens}"
                )
            if self._verification_active:
                self._verification_pending_tokens = 2
            return result, position_range
        except Exception:
            if self._transactional:
                for layer_id, snapshot in cursor_snapshots.items():
                    self._gdn_cursors[layer_id].restore(snapshot)
                self._attention_cache.restore(kv_snapshot)
                if mtp_snapshot is not None:
                    self.mtp.restore_in_place(mtp_snapshot)
                self._positions.preserved_end, self._positions.transient_span = position_snapshot
                self.state.physical_tokens, self.state.turn_tokens = scalar_snapshot
            raise
        finally:
            self._active_append = None

    def run_gdn_layer(self, layer_id: int, hidden_states: Any) -> Any:
        """Execute one physical GDN layer inside the active model append."""
        if self._active_append is None:
            raise RuntimeError("GDN layers can run only inside execute_model_append")
        if layer_id in self._active_append.gdn_layers_seen:
            raise RuntimeError(f"GDN layer {layer_id} executed twice in one append")
        cursor = self._gdn_cursors.get(layer_id)
        if cursor is None:
            raise KeyError(f"unknown GDN layer {layer_id}")
        if _token_count(hidden_states, cursor.token_dim) != self._active_append.execution_token_count:
            raise ValueError(
                f"GDN layer {layer_id} append does not match execution_token_count="
                f"{self._active_append.execution_token_count}"
            )
        append_kwargs = {
            "valid_token_count": self._active_append.valid_token_count,
            "logical_token_count": self._active_append.logical_token_count,
        }
        if isinstance(cursor, GDNRecurrentCursor):
            # The enclosing append owns transaction recovery for every layer.
            append_kwargs["transactional"] = False
            if self._verification_active:
                append_kwargs["verification"] = self._verification_buffers[layer_id]
        output = cursor.append(hidden_states, **append_kwargs)
        if _token_count(output, cursor.token_dim) != self._active_append.execution_token_count:
            raise RuntimeError(f"GDN layer {layer_id} returned the wrong token count")
        self._active_append.gdn_layers_seen.add(layer_id)
        return output

    def append_attention_layer(self, layer_id: int, key: Any, value: Any, *, write: bool = True) -> tuple[Any, Any]:
        """Append one full-attention layer's current K/V and return its resident set.

        ``write=False`` records the append for an attention kernel that writes the rows itself.
        """
        if self._active_append is None:
            raise RuntimeError("full-attention layers can run only inside execute_model_append")
        if layer_id in self._active_append.attention_layers_seen:
            raise RuntimeError(f"full-attention layer {layer_id} executed twice in one append")
        if _token_count(key, self._attention_cache.token_dim) != self._active_append.execution_token_count:
            raise ValueError(
                f"attention layer {layer_id} append does not match execution_token_count="
                f"{self._active_append.execution_token_count}"
            )
        resident = self._attention_cache.append_at_cursor(
            layer_id,
            key,
            value,
            self._active_append.valid_token_count,
            write=write,
            update_lengths=not self._active_append.attention_layers_seen,
        )
        self._active_append.attention_layers_seen.add(layer_id)
        return resident

    def execute_model_append(
        self,
        *,
        execution_token_count: int,
        logical_token_count: int,
        valid_token_count: Any | None = None,
        mrope_span: int,
        callback: Callable[[], Any],
    ) -> tuple[Any, tuple[int, int]]:
        """Run one complete model append transaction."""
        return self._execute_append(
            execution_token_count=execution_token_count,
            logical_token_count=logical_token_count,
            valid_token_count=valid_token_count,
            mrope_span=mrope_span,
            callback=callback,
        )

    def append(self, request: Qwen35EvictionAppendRequest) -> Qwen35EvictionAppendResult:
        """Advance explicit per-layer tensors through the lower-level state API."""
        expected_gdn = set(self._gdn_cursors)
        expected_attention = set(self._attention_cache.layer_ids)
        if set(request.gdn_hidden_states) != expected_gdn:
            raise ValueError(
                f"GDN append layers must be exactly {sorted(expected_gdn)}, got {sorted(request.gdn_hidden_states)}"
            )
        if set(request.attention_key_values) != expected_attention:
            raise ValueError(
                "attention append layers must be exactly "
                f"{sorted(expected_attention)}, got {sorted(request.attention_key_values)}"
            )

        def run_layers() -> Mapping[int, Any]:
            outputs = {
                layer_id: self.run_gdn_layer(layer_id, request.gdn_hidden_states[layer_id])
                for layer_id in self._gdn_cursors
            }
            for layer_id, (key, value) in request.attention_key_values.items():
                self.append_attention_layer(layer_id, key, value)
            return outputs

        capacities = {
            _token_count(hidden_states, self._gdn_cursors[layer_id].token_dim)
            for layer_id, hidden_states in request.gdn_hidden_states.items()
        }
        if len(capacities) != 1:
            raise ValueError(f"GDN append capacities disagree across layers: {sorted(capacities)}")
        inferred_execution_token_count = capacities.pop()
        execution_token_count = request.execution_token_count
        if execution_token_count is None:
            execution_token_count = inferred_execution_token_count
        elif execution_token_count != inferred_execution_token_count:
            raise ValueError(
                f"execution_token_count={execution_token_count} does not match "
                f"GDN activation length={inferred_execution_token_count}"
            )
        gdn_outputs, position_range = self._execute_append(
            execution_token_count=execution_token_count,
            logical_token_count=request.logical_token_count,
            valid_token_count=request.valid_token_count,
            mrope_span=request.mrope_span,
            callback=run_layers,
        )
        resident = {layer_id: self._attention_cache.resident(layer_id) for layer_id in self._attention_cache.layer_ids}
        if any(value is None for value in resident.values()):
            raise RuntimeError("full-attention resident K/V is missing after append")
        return Qwen35EvictionAppendResult(
            gdn_outputs=gdn_outputs,
            resident_attention_key_values=resident,
            position_range=position_range,
            physical_tokens=self.state.physical_tokens,
        )

    def finish_turn(self, disposition: Any) -> None:
        """Apply one turn boundary to K/V and gapped positions only."""
        self._require_open()
        if self.state.turn_tokens == 0:
            raise RuntimeError("cannot finish an empty turn")
        self._attention_cache.finish_turn(disposition)
        if self.mtp is not None:
            self.mtp.finish_turn(disposition)
        self._positions.finish_turn(disposition)
        self.state.turn_tokens = 0
        self.state.completed_turns += 1

    def record_graph_replay(self, *, token_count: int, mrope_span: int) -> None:
        """Advance scalar/cache metadata after captured GPU work has replayed."""
        self.validate_graph_replay(
            token_count=token_count,
            mrope_span=mrope_span,
        )
        for cursor in self._gdn_cursors.values():
            cursor.record_graph_replay(token_count)
        self._attention_cache.record_graph_replay(token_count)
        self._positions.append(mrope_span)
        self.state.physical_tokens += token_count
        self.state.turn_tokens = token_count

    def available_kv_rows(self) -> int | None:
        """Full-attention K/V rows still free behind the resident ones, or ``None`` before allocation."""
        cache = self._attention_cache
        if cache.capacity == 0:
            return None
        return cache.capacity - cache.preserved_tokens - cache.transient_tokens

    def validate_graph_replay(
        self, *, token_count: int, mrope_span: int, physical_token_count: int | None = None
    ) -> None:
        """Validate graph replay metadata before launching captured GPU mutation.

        ``physical_token_count`` is the number of rows the captured graph writes, padding included, when that
        exceeds the logical ``token_count``; the K/V storage must hold all of them.
        """
        self.require_active()
        if self._active_append is not None:
            raise RuntimeError("cannot record graph replay during an active append")
        if self.state.turn_tokens:
            raise RuntimeError("cannot record graph replay while a turn is open")
        if self._positions.transient_span or self._attention_cache.transient_tokens:
            raise RuntimeError("graph replay metadata requires an empty transient window")
        if token_count <= 0:
            raise ValueError("graph replay token_count must be positive")
        if mrope_span <= 0:
            raise ValueError("graph replay mrope_span must be positive")
        for cursor in self._gdn_cursors.values():
            if not isinstance(cursor, GDNRecurrentCursor):
                raise RuntimeError("CUDA-graph replay requires recurrent GDN cursors")
        self._attention_cache.validate_graph_replay(max(token_count, physical_token_count or 0))

    def require_kv_capacity(self, token_capacity: int) -> None:
        """Require future K/V allocations to preserve graph-captured addresses."""
        self._attention_cache.require_minimum_capacity(token_capacity)
        if self.mtp is not None:
            self.mtp.attention_cache.require_minimum_capacity(token_capacity)

    def enable_single_token_graph(self, *, capacity_tokens: int, device: Any) -> None:
        """Enable fixed-capacity dynamic-index K/V writes for text decode."""
        self._attention_cache.enable_single_token_graph(
            capacity_tokens=capacity_tokens,
            device=device,
        )

    def prepare_single_token_graph_append(self) -> None:
        """Prepare device K/V metadata for one captured text token."""
        self._attention_cache.prepare_single_token_graph_append()

    def prepare_decode_graph_append(self, *, token_count: int) -> None:
        """Prepare device K/V metadata for a fixed-size captured decode span."""
        self._attention_cache.prepare_decode_graph_append(token_count=token_count)

    def prepare_graph_prefix(self, *, prefix_token_count: Any, device: Any) -> None:
        """Record on device the resident K/V boundary reached by the next prefix append."""
        self._attention_cache.set_graph_prefix_from_cursor(prefix_token_count, device=device)

    def reset_graph_write_index_to_prefix_end(self) -> None:
        """Restore device action-write metadata after graph capture."""
        self._attention_cache.reset_graph_write_index_to_prefix_end()

    def record_single_token_graph_replay(self) -> None:
        """Advance Python state after a one-token text graph replay."""
        self.record_decode_graph_replay(token_count=1)

    def record_decode_graph_replay(self, *, token_count: int) -> None:
        """Advance Python state after a fixed-size decode graph replay."""
        self._require_open()
        if self._active_append is not None:
            raise RuntimeError("cannot record text graph replay during an active append")
        if not self._attention_cache.single_token_graph_enabled:
            raise RuntimeError("single-token graph K/V mode is not enabled")
        if token_count <= 0:
            raise ValueError("decode graph token_count must be positive")
        for cursor in self._gdn_cursors.values():
            cursor.record_graph_replay(token_count)
        self._attention_cache.record_decode_graph_replay(token_count=token_count)
        self._positions.append(token_count)
        self.state.physical_tokens += token_count
        self.state.turn_tokens += token_count

    def disable_single_token_graph(self) -> None:
        """Disable dynamic-index K/V writes after text generation."""
        self._attention_cache.disable_single_token_graph()

    def begin_verify(self, rows: int) -> None:
        """Make the next model append a speculative verify of ``rows`` rows.

        The append writes K/V for every row and saves each GDN layer’s convolution and recurrence inputs,
        leaving committed recurrent state unchanged; ``commit_verify`` then keeps an accepted prefix.
        """
        self.require_active()
        if rows <= 0:
            raise ValueError("verify rows must be positive")
        if self._verify_rows is not None:
            raise RuntimeError("a verify append is already open")
        for layer_id, cursor in self._gdn_cursors.items():
            if not isinstance(cursor, GDNRecurrentCursor):
                raise RuntimeError("speculative verify requires recurrent GDN cursors")
            state = cursor._state
            if not state.initialized:
                raise RuntimeError(f"GDN layer {layer_id} is not initialized")
            buffers = self._verify_buffers.get(layer_id)
            if buffers is None or buffers.capacity < rows:
                buffers = GDNVerifyBuffers(capacity=rows)
                self._verify_buffers[layer_id] = buffers
            buffers.rows = 0
            state.verify = buffers
        self._verify_rows = rows

    def commit_verify(self, accepted_rows: int) -> None:
        """Keep the first ``accepted_rows`` rows of the verify append and discard the rest."""
        rows = self._verify_rows
        if rows is None:
            raise RuntimeError("no verify append is open")
        if not 1 <= accepted_rows <= rows:
            raise ValueError(f"accepted_rows must be within [1, {rows}], got {accepted_rows}")
        torch = importlib.import_module("torch")
        device = next(iter(self._gdn_cursors.values()))._state.recurrent_state.device
        kept = torch.tensor(accepted_rows, dtype=torch.long, device=device)
        for cursor in self._gdn_cursors.values():
            cursor._runner.commit_verify(cursor._state, kept)
            cursor._state.verify = None
            cursor._n_tokens -= rows - accepted_rows
        self._verify_rows = None
        discarded = rows - accepted_rows
        self._attention_cache.discard_transient_tail(discarded)
        self._positions.transient_span -= discarded
        self.state.physical_tokens -= discarded
        self.state.turn_tokens -= discarded

    def commit_verify_on_device(self, accepted_rows: Any) -> None:
        """Device half of ``commit_verify`` for a graph-captured verify: ``accepted_rows`` is a device scalar.

        Keeps the accepted prefix's GDN state and convolution window and moves the K/V device cursor back over the
        discarded rows. ``record_verify`` then applies the same count to host bookkeeping after each replay.
        """
        rows = self._verify_rows
        if rows is None:
            raise RuntimeError("no verify append is open")
        torch = importlib.import_module("torch")
        accepted_rows = accepted_rows.reshape(1).to(torch.long)
        for cursor in self._gdn_cursors.values():
            cursor._runner.commit_verify(cursor._state, accepted_rows)
        self._attention_cache.rewind_graph_cursor(rows - accepted_rows)

    def record_verify(self, *, rows: int, accepted_rows: int) -> None:
        """Host bookkeeping after a graph-captured verify of ``rows`` rows kept ``accepted_rows``."""
        if not 1 <= accepted_rows <= rows:
            raise ValueError(f"accepted_rows must be within [1, {rows}], got {accepted_rows}")
        for cursor in self._gdn_cursors.values():
            cursor.record_graph_replay(accepted_rows)
        self._attention_cache.extend_transient_tail(accepted_rows)
        self._positions.append(accepted_rows)
        self.state.physical_tokens += accepted_rows
        self.state.turn_tokens += accepted_rows

    def abort_verify(self) -> None:
        """Forget an open verify after a failed append; the committed GDN state was never touched."""
        for cursor in self._gdn_cursors.values():
            cursor._state.verify = None
        self._verify_rows = None

    def prepare_verification(self, *, token_count: int = 2) -> None:
        """Prepare stable recurrent frontiers reused until the session is reset."""
        self.require_active()
        if token_count != 2:
            raise ValueError("MTP verification supports exactly two target tokens")
        if self._verification_active or self._verification_pending_tokens:
            raise RuntimeError("cannot prepare buffers while verification is pending")
        if self._verification_buffers and self._verification_buffers.keys() != self._gdn_cursors.keys():
            raise RuntimeError("verification buffer layers do not match the session")
        buffers = {}
        for layer_id, cursor in self._gdn_cursors.items():
            if not isinstance(cursor, GDNRecurrentCursor):
                raise RuntimeError("verification requires recurrent GDN cursors")
            if not cursor._state.initialized:
                raise RuntimeError("verification requires initialized recurrent state")
            existing = self._verification_buffers.get(layer_id)
            if existing is None:
                buffers[layer_id] = cursor._runner.make_verification_buffers(cursor._state, token_count=token_count)
                continue
            if existing.token_count != token_count:
                raise ValueError("verification frontier count changed within the session")
            for frontier, live in (
                (existing.conv_states, cursor._state.conv_state),
                (existing.recurrent_states, cursor._state.recurrent_state),
            ):
                expected_shape = (live.shape[0], token_count, *live.shape[1:])
                if frontier.shape != expected_shape or frontier.dtype != live.dtype or frontier.device != live.device:
                    raise ValueError("verification frontier shape, dtype or device changed within the session")
            buffers[layer_id] = existing
        self._verification_buffers = buffers

    @contextmanager
    def verification(self) -> Any:
        """Record intermediate frontiers during one target append or its capture.

        The enclosing model append retains its configured transaction ownership.
        Failed CUDA graph execution requires closing the session at the caller.
        """
        self.require_active()
        if self._verification_active or self._active_append is not None:
            raise RuntimeError("nested verification is not supported")
        if self._verification_buffers.keys() != self._gdn_cursors.keys():
            raise RuntimeError("prepare_verification must run before verification")
        self._verification_active = True
        self._verification_pending_tokens = 0
        try:
            yield
            if self._verification_pending_tokens != 2:
                raise RuntimeError("verification did not execute a target append")
        finally:
            self._verification_active = False

    def restore_verification_state(self, accepted_tokens: int) -> None:
        """Copy a verified GDN frontier in place; this operation can be captured."""
        if accepted_tokens not in (1, 2):
            raise ValueError("accepted verification prefix must contain one or two tokens")
        if self._verification_buffers.keys() != self._gdn_cursors.keys():
            raise RuntimeError("verification buffers are not prepared")
        torch = importlib.import_module("torch")
        destinations = []
        sources = []
        for layer_id, buffers in self._verification_buffers.items():
            state = self._gdn_cursors[layer_id]._state
            destinations.extend((state.conv_state, state.recurrent_state))
            sources.extend(
                (
                    buffers.conv_states[:, accepted_tokens - 1],
                    buffers.recurrent_states[:, accepted_tokens - 1],
                )
            )
        torch._foreach_copy_(destinations, sources)

    def commit_verification_prefix(
        self, accepted_tokens: int, *, graph_replay: bool = False, restore_state: bool = True
    ) -> None:
        """Commit one or two verified target tokens and hide every rejected row.

        ``graph_replay=True`` also records the two graph-written rows; callers
        must not separately record that replay. Set ``restore_state=False`` only
        after a captured ``restore_verification_state`` has replayed.
        """
        self.require_active()
        if accepted_tokens not in (1, 2):
            raise ValueError("accepted verification prefix must contain one or two tokens")
        if self._verification_active or self._active_append is not None:
            raise RuntimeError("cannot commit verification during an active append")
        if self._verification_buffers.keys() != self._gdn_cursors.keys():
            raise RuntimeError("verification buffers are not prepared")
        if graph_replay:
            self.record_decode_graph_replay(token_count=2)
            self._verification_pending_tokens = 2
        if self._verification_pending_tokens != 2:
            raise RuntimeError("no target verification is pending")
        discarded = 2 - accepted_tokens
        if discarded:
            if restore_state:
                self.restore_verification_state(accepted_tokens)
            self._attention_cache.discard_transient_suffix(discarded)
            self._positions.transient_span -= discarded
            self.state.physical_tokens -= discarded
            self.state.turn_tokens -= discarded
            for cursor in self._gdn_cursors.values():
                cursor._n_tokens -= discarded
        self._verification_pending_tokens = 0

    def snapshot_for_graph_capture(
        self, *, max_turn_tokens: int, allow_open_turn: bool = False
    ) -> Qwen35GraphCaptureSnapshot:
        """Reserve stable K/V addresses and clone values before dummy capture."""
        self.require_active()
        if self.state.turn_tokens and not allow_open_turn:
            raise RuntimeError("graph capture snapshot requires a closed turn")
        self._attention_cache.reserve(max_turn_tokens)
        gdn: dict[int, GDNRecurrentCursorSnapshot] = {}
        for layer_id, cursor in self._gdn_cursors.items():
            if not isinstance(cursor, GDNRecurrentCursor):
                raise RuntimeError("graph capture snapshots require recurrent GDN cursors")
            gdn[layer_id] = cursor.snapshot()
        return Qwen35GraphCaptureSnapshot(
            gdn=gdn,
            attention=self._attention_cache.snapshot(),
            preserved_end=self._positions.preserved_end,
            transient_span=self._positions.transient_span,
            physical_tokens=self.state.physical_tokens,
            turn_tokens=self.state.turn_tokens,
            completed_turns=self.state.completed_turns,
            task_done_token_id=self.state.task_done_token_id,
            mtp=None if self.mtp is None else self.mtp.snapshot(reserve_tokens=max_turn_tokens),
            verification_pending_tokens=self._verification_pending_tokens,
        )

    def restore_after_graph_capture(self, snapshot: Qwen35GraphCaptureSnapshot) -> None:
        """Restore live values while retaining graph-captured tensor addresses."""
        self._require_open()
        if (self.mtp is None) != (snapshot.mtp is None):
            raise ValueError("graph snapshot MTP mode does not match the session")
        if snapshot.gdn.keys() != self._gdn_cursors.keys():
            raise ValueError("graph capture snapshot GDN layers do not match the session")
        for layer_id, cursor_snapshot in snapshot.gdn.items():
            cursor = self._gdn_cursors[layer_id]
            if not isinstance(cursor, GDNRecurrentCursor):
                raise RuntimeError("graph capture restore requires recurrent GDN cursors")
            cursor.restore_in_place(cursor_snapshot)
        self._attention_cache.restore(snapshot.attention)
        self._positions.preserved_end = snapshot.preserved_end
        self._positions.transient_span = snapshot.transient_span
        self.state.physical_tokens = snapshot.physical_tokens
        self.state.turn_tokens = snapshot.turn_tokens
        self.state.completed_turns = snapshot.completed_turns
        self.state.task_done_token_id = snapshot.task_done_token_id
        self._verification_pending_tokens = snapshot.verification_pending_tokens
        if self.mtp is not None:
            self.mtp.restore_in_place(snapshot.mtp)

    def make_gdn_graph_backup(self) -> Qwen35GDNGraphBackup:
        """Allocate stable backup tensors for every initialized recurrent layer."""
        states: dict[int, tuple[Any, Any]] = {}
        for layer_id, cursor in self._gdn_cursors.items():
            if not isinstance(cursor, GDNRecurrentCursor):
                raise RuntimeError("GDN graph backup requires recurrent cursors")
            if not cursor._state.initialized:
                raise RuntimeError(f"GDN layer {layer_id} is not initialized")
            states[layer_id] = (
                cursor._state.conv_state.clone(),
                cursor._state.recurrent_state.clone(),
            )
        return Qwen35GDNGraphBackup(states=states)

    def copy_gdn_to_graph_backup(self, backup: Qwen35GDNGraphBackup) -> None:
        """Copy live recurrent values into preallocated backup tensors."""
        if backup.states.keys() != self._gdn_cursors.keys():
            raise ValueError("GDN graph backup layers do not match the session")
        torch = importlib.import_module("torch")
        destinations = []
        sources = []
        for layer_id, (conv_backup, recurrent_backup) in backup.states.items():
            cursor = self._gdn_cursors[layer_id]
            destinations.extend((conv_backup, recurrent_backup))
            sources.extend((cursor._state.conv_state, cursor._state.recurrent_state))
        torch._foreach_copy_(destinations, sources)

    def restore_gdn_from_graph_backup(self, backup: Qwen35GDNGraphBackup) -> None:
        """Restore recurrent values after a speculative graph selected text."""
        if backup.states.keys() != self._gdn_cursors.keys():
            raise ValueError("GDN graph backup layers do not match the session")
        torch = importlib.import_module("torch")
        destinations = []
        sources = []
        for layer_id, (conv_backup, recurrent_backup) in backup.states.items():
            cursor = self._gdn_cursors[layer_id]
            destinations.extend((cursor._state.conv_state, cursor._state.recurrent_state))
            sources.extend((conv_backup, recurrent_backup))
        torch._foreach_copy_(destinations, sources)

    def export_portable_state(self, *, device: Any = "cpu") -> dict[str, Any]:
        """Clone a closed recurrent session for transfer between compatible models."""
        self.require_active()
        if (
            self._active_append is not None
            or self.state.turn_tokens
            or self._attention_cache.transient_tokens
            or self._positions.transient_span
        ):
            raise RuntimeError("portable export requires a closed turn")
        cursor_token_counts = {cursor.n_tokens for cursor in self._gdn_cursors.values()}
        if cursor_token_counts != {self.state.physical_tokens}:
            raise RuntimeError(
                f"GDN cursor token counts {sorted(cursor_token_counts)} do not match "
                f"physical_tokens={self.state.physical_tokens}"
            )
        gdn = {}
        for layer_id, cursor in self._gdn_cursors.items():
            if not isinstance(cursor, GDNRecurrentCursor):
                raise RuntimeError("portable export requires recurrent GDN cursors")
            if not cursor._state.initialized:
                raise RuntimeError(f"GDN layer {layer_id} is not initialized")
            gdn[layer_id] = {
                "conv_state": cursor._state.conv_state.detach().to(device=device, copy=True).contiguous(),
                "recurrent_state": (cursor._state.recurrent_state.detach().to(device=device, copy=True).contiguous()),
                "n_tokens": cursor.n_tokens,
            }
        preserved_tokens = self._attention_cache.preserved_tokens
        attention = {}
        for layer_id in self._attention_cache.layer_ids:
            resident = self._attention_cache.resident(layer_id)
            if preserved_tokens:
                if resident is None:
                    raise RuntimeError(f"attention layer {layer_id} has no preserved state")
                key, value = resident
                attention[layer_id] = {
                    "key": key.detach().to(device=device, copy=True).contiguous(),
                    "value": value.detach().to(device=device, copy=True).contiguous(),
                }
            else:
                if resident is not None:
                    raise RuntimeError(f"attention layer {layer_id} unexpectedly has resident state")
                attention[layer_id] = {"key": None, "value": None}
        return {
            "schema": "one-model.qwen3_5.eviction-session.v1",
            "gdn": gdn,
            "attention": attention,
            "preserved_tokens": preserved_tokens,
            "preserved_end": self._positions.preserved_end,
            "physical_tokens": self.state.physical_tokens,
            "completed_turns": self.state.completed_turns,
            **({} if self.mtp is None else {"mtp": self.mtp.export_portable_state(device=device)}),
        }

    def import_portable_state(self, state: Mapping[str, Any], *, device: Any) -> None:
        """Initialize an empty recurrent session from a portable state snapshot."""
        self.require_active()
        if state.get("schema") != "one-model.qwen3_5.eviction-session.v1":
            raise ValueError(f"unsupported portable session schema: {state.get('schema')!r}")
        if (self.mtp is None) != ("mtp" not in state):
            raise ValueError("portable session MTP mode differs; active MTP requires an explicit context snapshot")
        if self._active_append is not None:
            raise RuntimeError("portable import cannot run during an active append")
        if (
            self.state.physical_tokens
            or self.state.turn_tokens
            or self.state.completed_turns
            or self._positions.preserved_end
            or self._positions.transient_span
            or self._attention_cache.preserved_tokens
            or self._attention_cache.transient_tokens
            or self._attention_cache.single_token_graph_enabled
            or any(cursor.n_tokens for cursor in self._gdn_cursors.values())
        ):
            raise RuntimeError("portable import requires a fresh session")
        if set(state["gdn"]) != set(self._gdn_cursors):
            raise ValueError("portable GDN layers do not match the target session")
        if set(state["attention"]) != set(self._attention_cache.layer_ids):
            raise ValueError("portable attention layers do not match the target session")

        physical_tokens = int(state["physical_tokens"])
        preserved_tokens = int(state["preserved_tokens"])
        if preserved_tokens < 0 or preserved_tokens > physical_tokens:
            raise ValueError(
                f"portable preserved_tokens={preserved_tokens} must be between 0 and physical_tokens={physical_tokens}"
            )
        gdn_token_counts = {int(values["n_tokens"]) for values in state["gdn"].values()}
        if gdn_token_counts != {physical_tokens}:
            raise ValueError(
                f"portable GDN token counts {sorted(gdn_token_counts)} do not match physical_tokens={physical_tokens}"
            )

        staged_gdn = {}
        for layer_id, values in state["gdn"].items():
            cursor = self._gdn_cursors[layer_id]
            if not isinstance(cursor, GDNRecurrentCursor):
                raise RuntimeError("portable import requires recurrent GDN cursors")
            if cursor._state.initialized:
                raise RuntimeError(f"portable import requires uninitialized GDN layer {layer_id}")
            recurrent_state = values["recurrent_state"]
            recurrent_state_dtype = getattr(cursor._runner, "recurrent_state_dtype", None)
            if recurrent_state_dtype is not None:
                torch = importlib.import_module("torch")
                recurrent_state = recurrent_state.to(dtype=getattr(torch, recurrent_state_dtype))
            staged_gdn[layer_id] = GDNLayerRuntimeState(
                conv_state=values["conv_state"].to(device=device, copy=True).contiguous(),
                recurrent_state=recurrent_state.to(device=device, copy=True).contiguous(),
            )
            if not staged_gdn[layer_id].initialized:
                raise ValueError(f"portable GDN layer {layer_id} has incomplete state")

        staged_attention = {}
        for layer_id, values in state["attention"].items():
            key = values["key"]
            value = values["value"]
            if preserved_tokens == 0:
                if key is not None or value is not None:
                    raise ValueError(f"portable attention layer {layer_id} must be empty")
                continue
            if key is None or value is None:
                raise ValueError(f"portable attention layer {layer_id} is missing K/V state")
            if key.ndim != value.ndim:
                raise ValueError(f"portable attention layer {layer_id} K/V ranks differ")
            key_tokens = _token_count(key, self._attention_cache.token_dim)
            value_tokens = _token_count(value, self._attention_cache.token_dim)
            if key_tokens != preserved_tokens or value_tokens != preserved_tokens:
                raise ValueError(
                    f"portable attention layer {layer_id} has K/V token counts "
                    f"{key_tokens}/{value_tokens}, expected {preserved_tokens}"
                )
            staged_attention[layer_id] = (
                key.to(device=device, copy=True).contiguous(),
                value.to(device=device, copy=True).contiguous(),
            )

        staged_mtp = None
        if self.mtp is not None:
            from ora.inference.trtllm.mtp import Qwen35MTPContext

            if state["mtp"]["preserved_tokens"] > preserved_tokens:
                raise ValueError("portable MTP pairs cannot exceed preserved target tokens")
            staged_mtp = Qwen35MTPContext(self.mtp.head, self.mtp.embed_tokens)
            staged_mtp.import_portable_state(state["mtp"], device=device)
        for layer_id, values in state["gdn"].items():
            cursor = self._gdn_cursors[layer_id]
            cursor._state = staged_gdn[layer_id]
            cursor._n_tokens = int(values["n_tokens"])
        for layer_id, (key, value) in staged_attention.items():
            self._attention_cache.load_preserved_layer(
                layer_id,
                key,
                value,
                copy=False,
            )
        self._attention_cache.sync_graph_cursor()
        self._positions.preserved_end = int(state["preserved_end"])
        self._positions.transient_span = 0
        self.state.physical_tokens = physical_tokens
        self.state.turn_tokens = 0
        self.state.completed_turns = int(state["completed_turns"])
        if staged_mtp is not None:
            self.mtp = staged_mtp

    def reset(self) -> None:
        """Reset all recurrent, K/V, position, and scalar session state."""
        self._require_open()
        for cursor in self._gdn_cursors.values():
            cursor.reset()
        self._attention_cache.reset()
        if self.mtp is not None:
            self.mtp.reset()
        self._verification_buffers.clear()
        self._verification_active = False
        self._verification_pending_tokens = 0
        self._positions.reset()
        self.state.physical_tokens = 0
        self.state.turn_tokens = 0
        self.state.completed_turns = 0
        self.state.task_done_token_id = None

    def rewind(self) -> None:
        """Start a new stream on the same storage: lengths, positions and recurrent state back to empty.

        Every tensor keeps its address, so graphs captured against this session replay for the next episode. A
        zero recurrent state continues exactly like a fresh one.
        """
        self._require_open()
        if self._active_append is not None or self._verify_rows is not None:
            raise RuntimeError("cannot rewind during an append or an open verify")
        for cursor in self._gdn_cursors.values():
            if not isinstance(cursor, GDNRecurrentCursor):
                raise RuntimeError("rewinding requires recurrent GDN cursors")
            cursor.rewind()
        self._attention_cache.rewind()
        self._positions.reset()
        self.state.physical_tokens = 0
        self.state.turn_tokens = 0
        self.state.completed_turns = 0
        self.state.task_done_token_id = None

    def close(self) -> None:
        """Release references owned by this session."""
        if self.state.closed:
            return
        for cursor in self._gdn_cursors.values():
            cursor.reset()
        self._attention_cache.reset()
        if self.mtp is not None:
            self.mtp.reset()
        self._verification_buffers.clear()
        self._verification_active = False
        self._verification_pending_tokens = 0
        self._positions.reset()
        # Release the drafter's context caches and invalidate any live verification captures before closing.
        drafter, self.text_drafter = self.text_drafter, None
        if drafter is not None:
            drafter.close()
        self.feature_tap = None
        self.text_turn_observer = None
        self.state.closed = True


@dataclass(frozen=True)
class _TRTGDNBindings:
    qwen3next_gdn_cls: type
    causal_conv1d_fn: Callable[..., Any]
    causal_conv1d_varlen_fn: Callable[..., Any]
    causal_conv1d_update: Callable[..., Any]
    extract_transpose_prefill_slice: Callable[..., Any]
    fused_gdn_post_conv: Callable[..., Any]
    chunk_gated_delta_rule: Callable[..., Any]
    fused_recurrent_gated_delta_rule_update: Callable[..., Any]
    fused_sigmoid_gating_delta_rule_update: Callable[..., Any]
    parallel_prefill: Callable[..., Any] | None = None


@lru_cache(maxsize=1)
def _load_trt_gdn_bindings() -> _TRTGDNBindings:
    mixer = importlib.import_module("tensorrt_llm._torch.modules.mamba.gdn_mixer")
    elementwise = importlib.import_module("tensorrt_llm._torch.modules.mamba.fuse_elementwise_ops")
    convolution = importlib.import_module("tensorrt_llm._torch.modules.mamba.causal_conv1d_triton")
    parallel_prefill = None
    # Chunked parallel prefill is the default where FlashInfer ships GDN kernels; "0" opts out.
    if os.getenv("TLLM_USE_FLASHINFER_GDN_PREFILL", "1") == "1" and mixer.is_flashinfer_gdn_supported_arch():
        parallel_prefill = importlib.import_module(
            "tensorrt_llm._torch.modules.fla.flashinfer_chunk"
        ).chunk_gated_delta_rule
    return _TRTGDNBindings(
        qwen3next_gdn_cls=mixer.Qwen3NextGatedDeltaNet,
        causal_conv1d_fn=mixer.causal_conv1d_fn,
        causal_conv1d_varlen_fn=convolution.causal_conv1d_fn,
        causal_conv1d_update=mixer.causal_conv1d_update,
        extract_transpose_prefill_slice=elementwise.extract_transpose_prefill_slice,
        fused_gdn_post_conv=elementwise.fused_gdn_post_conv,
        chunk_gated_delta_rule=mixer.chunk_gated_delta_rule,
        fused_recurrent_gated_delta_rule_update=mixer.fused_recurrent_gated_delta_rule_update,
        fused_sigmoid_gating_delta_rule_update=mixer.fused_sigmoid_gating_delta_rule_update,
        parallel_prefill=parallel_prefill,
    )


class TRTQwen3NextGDNChunkRunner:
    """TRT GDN execution for exact-grid chunks and recurrent-state appends."""

    token_dim = 0
    recurrent_state_dtype = "float32"

    def __init__(self, layer: Any) -> None:
        bindings = _load_trt_gdn_bindings()
        if not isinstance(layer, bindings.qwen3next_gdn_cls):
            raise TypeError(
                f"TRT GDN runner requires Qwen3NextGatedDeltaNet, got {type(layer).__module__}.{type(layer).__name__}"
            )
        self._layer = layer
        self._bindings = bindings
        metadata_cache = getattr(layer, "_one_model_recurrent_metadata_cache", None)
        if metadata_cache is None:
            metadata_cache = {}
            setattr(layer, "_one_model_recurrent_metadata_cache", metadata_cache)
        self._recurrent_metadata_cache = metadata_cache

    def empty_state(self) -> GDNLayerRuntimeState:
        """Create a cold TRT GDN state."""
        return GDNLayerRuntimeState()

    def clone_state(self, state: GDNLayerRuntimeState) -> GDNLayerRuntimeState:
        """Clone TRT convolution and recurrent state tensors."""
        return GDNLayerRuntimeState(
            conv_state=_clone_tensor(state.conv_state),
            recurrent_state=_clone_tensor(state.recurrent_state),
        )

    def _initialize_state(self, hidden_states: Any, state: GDNLayerRuntimeState) -> bool:
        has_initial_state = state.initialized
        if has_initial_state:
            return True
        torch = importlib.import_module("torch")
        layer = self._layer
        state.conv_state = hidden_states.new_zeros((1, layer.conv_dim_per_tp, layer.conv_kernel_size - 1))
        state.recurrent_state = torch.zeros(
            (
                1,
                layer.num_v_heads_per_tp,
                layer.head_v_dim,
                layer.head_k_dim,
            ),
            dtype=torch.float32,
            device=hidden_states.device,
        )
        return False

    def run_chunk(self, hidden_states: Any, state: GDNLayerRuntimeState) -> Any:
        """Run one native TRT GDN chunk and commit its conv/recurrent state."""
        if hidden_states.ndim != 2 or hidden_states.shape[0] != GDN_CHUNK_SIZE:
            raise ValueError(
                f"TRT Qwen3Next GDN calls require ({GDN_CHUNK_SIZE}, hidden) activations, "
                f"got {tuple(hidden_states.shape)}"
            )
        torch = importlib.import_module("torch")
        layer = self._layer
        had_initial_state = self._initialize_state(hidden_states, state)
        mixed_qkv, z, a, b = layer._compute_tokenwise_inputs(hidden_states)
        mixed_qkv_t = self._bindings.extract_transpose_prefill_slice(
            mixed_qkv,
            GDN_CHUNK_SIZE,
            0,
            mixed_qkv.shape[1],
        )
        cache_indices = torch.zeros(1, dtype=torch.int32, device=hidden_states.device)
        query_start_loc = torch.tensor(
            [0, GDN_CHUNK_SIZE],
            dtype=torch.int32,
            device=hidden_states.device,
        )
        mixed_qkv_t = self._bindings.causal_conv1d_fn(
            mixed_qkv_t,
            layer.conv1d.weight,
            layer.conv1d.bias,
            activation=layer.activation,
            conv_states=state.conv_state,
            has_initial_state=torch.tensor(
                [had_initial_state],
                dtype=torch.bool,
                device=hidden_states.device,
            ),
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
        )
        query, key, value, gate, beta = self._bindings.fused_gdn_post_conv(
            mixed_qkv_t,
            None,
            a,
            b,
            layer.A_log,
            layer.dt_bias,
            layer.num_k_heads_per_tp,
            layer.head_k_dim,
            layer.num_v_heads_per_tp,
            layer.head_v_dim,
        )
        output, final_state = self._bindings.chunk_gated_delta_rule(
            q=query,
            k=key,
            v=value,
            g=gate,
            beta=beta,
            initial_state=state.recurrent_state,
            output_final_state=True,
            cu_seqlens=torch.tensor(
                [0, GDN_CHUNK_SIZE],
                dtype=torch.long,
                device=hidden_states.device,
            ),
            head_first=False,
            use_qk_l2norm_in_kernel=False,
        )
        state.recurrent_state = final_state.to(state.recurrent_state.dtype, copy=False)
        return layer._postprocess_gdn_output(output, z, all_reduce_params=None)

    def make_verification_buffers(self, state: GDNLayerRuntimeState, *, token_count: int = 2) -> GDNVerificationBuffers:
        """Allocate stable per-token frontiers in the live state's precision."""
        if token_count != 2 or not state.initialized:
            raise ValueError("verification needs initialized state and exactly two tokens")
        return GDNVerificationBuffers(
            conv_states=state.conv_state.new_empty(state.conv_state.shape[0], token_count, *state.conv_state.shape[1:]),
            recurrent_states=state.recurrent_state.new_empty(
                state.recurrent_state.shape[0], token_count, *state.recurrent_state.shape[1:]
            ),
            token_count=token_count,
        )

    def run_verification(self, hidden_states: Any, state: GDNLayerRuntimeState, buffers: GDNVerificationBuffers) -> Any:
        """Run two target rows and retain both recurrent and convolution frontiers."""
        if hidden_states.ndim != 2 or hidden_states.shape[0] != buffers.token_count or buffers.token_count != 2:
            raise ValueError("verification buffers require a two-token input")
        if not state.initialized:
            raise RuntimeError("verification requires initialized recurrent state")
        torch = importlib.import_module("torch")
        layer = self._layer
        mixed_qkv, z, a, b = layer._compute_tokenwise_inputs(hidden_states)
        cache_indices, cu_seqlens = self._decode_metadata(hidden_states.device)
        convolution_input = mixed_qkv.T.unsqueeze(0)
        state_length = state.conv_state.shape[-1]
        history = torch.cat((state.conv_state, convolution_input), dim=-1)
        buffers.conv_states.copy_(history.unfold(-1, state_length, 1)[:, :, 1:].transpose(1, 2))
        mixed_qkv = (
            self._bindings.causal_conv1d_update(
                convolution_input,
                state.conv_state,
                layer.conv1d.weight,
                layer.conv1d.bias,
                layer.activation,
                conv_state_indices=cache_indices,
            )
            .squeeze(0)
            .T
        )
        output = mixed_qkv.new_empty(1, 2, layer.num_v_heads_per_tp, layer.head_v_dim)
        if self._supports_flashinfer_verification(mixed_qkv, state):
            query, key, value = self._recurrent_qkv(mixed_qkv)
            importlib.import_module("flashinfer.gdn_decode").gated_delta_rule_mtp(
                q=query,
                k=key,
                v=value,
                initial_state=state.recurrent_state,
                initial_state_indices=cache_indices,
                A_log=layer.A_log,
                a=a.unsqueeze(0),
                dt_bias=layer.dt_bias,
                b=b.unsqueeze(0),
                scale=layer.head_k_dim**-0.5,
                output=output,
                intermediate_states_buffer=buffers.recurrent_states,
                disable_state_update=False,
                use_qk_l2norm=True,
            )
        else:
            for index in range(2):
                self._fused_decode_update(
                    mixed_qkv[index : index + 1],
                    a[index : index + 1],
                    b[index : index + 1],
                    state,
                    cache_indices,
                    cu_seqlens,
                    output=output[:, index : index + 1],
                )
                buffers.recurrent_states[:, index].copy_(state.recurrent_state)
        return layer._postprocess_gdn_output(output, z, all_reduce_params=None)

    def _supports_flashinfer_verification(self, mixed_qkv: Any, state: GDNLayerRuntimeState) -> bool:
        torch = importlib.import_module("torch")
        layer = self._layer
        # The pinned FlashInfer release has stable softplus in its SM90 inline
        # FP32 MTP kernel, selected when batch * value_heads <= 128.
        return (
            mixed_qkv.is_cuda
            and mixed_qkv.ndim == 2
            and mixed_qkv.shape[0] == 2
            and mixed_qkv.dtype == torch.bfloat16
            and state.recurrent_state.ndim == 4
            and state.recurrent_state.shape[0] == 1
            and state.recurrent_state.dtype == torch.float32
            and state.recurrent_state.is_contiguous()
            and layer.head_k_dim == 128
            and layer.head_v_dim == 128
            and layer.num_v_heads_per_tp <= 128
            and torch.cuda.get_device_capability(mixed_qkv.device) == (9, 0)
        )

    def run_recurrent(
        self,
        hidden_states: Any,
        state: GDNLayerRuntimeState,
        *,
        valid_token_count: Any | None = None,
    ) -> Any:
        """Append a span using parallel prefill for supported long sequences."""
        if hidden_states.ndim != 2 or hidden_states.shape[0] == 0:
            raise ValueError(f"expected non-empty (tokens, hidden) activations, got {tuple(hidden_states.shape)}")
        torch = importlib.import_module("torch")
        layer = self._layer
        self._initialize_state(hidden_states, state)
        mixed_qkv, z, a, b = layer._compute_tokenwise_inputs(hidden_states)
        execution_token_count = hidden_states.shape[0]
        if execution_token_count == 1 and valid_token_count is None and state.verify is None:
            return self._decode_one_token(mixed_qkv, z, a, b, state)
        if valid_token_count is None:
            metadata_key = (execution_token_count, hidden_states.device)
            metadata = self._recurrent_metadata_cache.get(metadata_key)
            if metadata is None:
                cache_indices = torch.zeros(1, dtype=torch.int32, device=hidden_states.device)
                query_start_loc = torch.tensor(
                    [0, execution_token_count],
                    dtype=torch.int32,
                    device=hidden_states.device,
                )
                has_initial_state_true = torch.ones(1, dtype=torch.bool, device=hidden_states.device)
                cu_seqlens = torch.tensor(
                    [0, execution_token_count],
                    dtype=torch.long,
                    device=hidden_states.device,
                )
                metadata = (cache_indices, query_start_loc, has_initial_state_true, cu_seqlens)
                self._recurrent_metadata_cache[metadata_key] = metadata
            cache_indices, query_start_loc, has_initial_state_true, cu_seqlens = metadata
        else:
            if not isinstance(valid_token_count, torch.Tensor) or valid_token_count.numel() != 1:
                raise TypeError("valid_token_count must be a one-element torch.Tensor")
            if valid_token_count.device != hidden_states.device:
                raise ValueError("valid_token_count must be on the same device as hidden_states")
            if valid_token_count.dtype not in (
                torch.int8,
                torch.int16,
                torch.int32,
                torch.int64,
                torch.uint8,
            ):
                raise TypeError("valid_token_count must have an integer dtype")
            valid_token_count = valid_token_count.reshape(())
            torch._assert_async(valid_token_count > 0, "valid_token_count must be positive")
            torch._assert_async(
                valid_token_count <= execution_token_count,
                "valid_token_count cannot exceed the padded token capacity",
            )
            metadata_key = (
                valid_token_count.device,
                execution_token_count,
                valid_token_count.data_ptr(),
            )
            metadata = _PADDED_GDN_METADATA.get(metadata_key)
            if metadata is None:
                if valid_token_count.is_cuda and torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("padded GDN metadata must be prepared before CUDA graph capture")
                prepare_padded_gdn_metadata(valid_token_count, execution_token_count)
                metadata = _PADDED_GDN_METADATA[metadata_key]
            query_start_loc, cu_seqlens, cache_indices, has_initial_state_true = metadata
        verify = state.verify
        if verify is not None:
            if valid_token_count is not None or execution_token_count > verify.capacity:
                raise ValueError(f"a verify append takes 1-{verify.capacity} unpadded rows")
            if execution_token_count >= GDN_CHUNK_SIZE:
                raise ValueError("verify appends must stay on the recurrent path")
            # The convolution reads the committed window without advancing it and saves this append's inputs;
            # the commit rebuilds the window from both.
            if verify.block_input is None:
                verify.block_input = mixed_qkv.new_empty((mixed_qkv.shape[1], verify.capacity))
            verify.rows = execution_token_count
            query, key, value, gate, beta = _load_gdn_verify().verify_conv_post(
                mixed_qkv,
                state.conv_state,
                layer.conv1d.weight,
                layer.conv1d.bias,
                a,
                b,
                layer.A_log,
                layer.dt_bias,
                verify.block_input,
                num_k_heads=layer.num_k_heads_per_tp,
                head_k_dim=layer.head_k_dim,
                num_v_heads=layer.num_v_heads_per_tp,
                head_v_dim=layer.head_v_dim,
            )
        else:
            mixed_qkv_t = self._bindings.extract_transpose_prefill_slice(
                mixed_qkv,
                execution_token_count,
                0,
                mixed_qkv.shape[1],
            )
            # The fixed launch grid covers capacity; query_start_loc supplies the
            # device live length and masks partial sequence tails on every replay.
            convolution = (
                self._bindings.causal_conv1d_fn if valid_token_count is None else self._bindings.causal_conv1d_varlen_fn
            )
            mixed_qkv_t = convolution(
                mixed_qkv_t,
                layer.conv1d.weight,
                layer.conv1d.bias,
                activation=layer.activation,
                conv_states=state.conv_state,
                has_initial_state=has_initial_state_true,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                **({"seq_lens_cpu": [execution_token_count]} if valid_token_count is not None else {}),
            )
            query, key, value, gate, beta = self._bindings.fused_gdn_post_conv(
                mixed_qkv_t,
                None,
                a,
                b,
                layer.A_log,
                layer.dt_bias,
                layer.num_k_heads_per_tp,
                layer.head_k_dim,
                layer.num_v_heads_per_tp,
                layer.head_v_dim,
            )
        if execution_token_count >= GDN_CHUNK_SIZE and self._bindings.parallel_prefill is not None:
            if valid_token_count is not None:
                # Chunk GEMMs read the final tile's padding. Neutral operands
                # keep unwritten convolution rows out of live outputs/state.
                padding = (torch.arange(execution_token_count, device=hidden_states.device) >= valid_token_count).view(
                    1, -1, 1
                )
                for operand in (query, key, value):
                    operand.masked_fill_(padding.unsqueeze(-1), 0)
                gate.masked_fill_(padding, 0)
                beta.masked_fill_(padding, 0)
            output, final_state = self._bindings.parallel_prefill(
                q=query,
                k=key,
                v=value,
                g=gate,
                beta=beta,
                initial_state=state.recurrent_state,
                output_final_state=True,
                cu_seqlens=cu_seqlens,
                head_first=False,
                use_qk_l2norm_in_kernel=False,
            )
            if final_state.dtype != torch.float32:
                raise TypeError("GDN parallel prefill must return FP32 recurrent state")
            state.recurrent_state.copy_(final_state)
        else:
            if verify is not None:
                # The post-convolution kernel allocates these per append, so the commit can read them as they are:
                # it runs before the next append replaces them (in a captured graph, at the same addresses).
                verify.inputs = (query, key, value, gate, beta)
                output = _load_gdn_verify().verify_recurrence(
                    query, key, value, gate, beta, state.recurrent_state, cache_indices
                )
            else:
                output = self._bindings.fused_recurrent_gated_delta_rule_update(
                    q=query,
                    k=key,
                    v=value,
                    g=gate,
                    beta=beta,
                    initial_state_source=state.recurrent_state,
                    initial_state_indices=cache_indices,
                    cu_seqlens=cu_seqlens,
                    use_qk_l2norm_in_kernel=False,
                )
        return layer._postprocess_gdn_output(output, z, all_reduce_params=None)

    def commit_verify(self, state: GDNLayerRuntimeState, accepted_rows: Any) -> None:
        """Advance ``state`` over the first ``accepted_rows`` (device scalar) rows of its open verify append.

        One launch reruns the delta rule over just the kept rows of the saved inputs and advances the (untouched)
        convolution window over them, so the committed state equals the one a plain append of those rows would
        leave; graph-capturable.
        """
        torch = importlib.import_module("torch")
        buffers = state.verify
        if buffers.commit_indices is None:
            buffers.commit_indices = torch.zeros(1, dtype=torch.int32, device=state.recurrent_state.device)
        _load_gdn_verify().commit_verify_state(
            *buffers.inputs,
            state.recurrent_state,
            buffers.commit_indices,
            accepted_rows,
            state.conv_state,
            buffers.block_input,
        )

    def _decode_one_token(self, mixed_qkv: Any, z: Any, a: Any, b: Any, state: GDNLayerRuntimeState) -> Any:
        """Advance one token with TRT-LLM's fused decode kernels, updating state in place."""
        layer = self._layer
        cache_indices, cu_seqlens = self._decode_metadata(mixed_qkv.device)
        mixed_qkv = self._bindings.causal_conv1d_update(
            mixed_qkv,
            state.conv_state,
            layer.conv1d.weight,
            layer.conv1d.bias,
            layer.activation,
            conv_state_indices=cache_indices,
        )
        output = self._fused_decode_update(mixed_qkv, a, b, state, cache_indices, cu_seqlens)
        return layer._postprocess_gdn_output(output, z, all_reduce_params=None)

    def _decode_metadata(self, device: Any) -> tuple[Any, Any]:
        torch = importlib.import_module("torch")
        metadata_key = ("decode", device)
        metadata = self._recurrent_metadata_cache.get(metadata_key)
        if metadata is None:
            metadata = (
                torch.zeros(1, dtype=torch.int32, device=device),
                torch.tensor([0, 1], dtype=torch.long, device=device),
            )
            self._recurrent_metadata_cache[metadata_key] = metadata
        return metadata

    def _fused_decode_update(
        self,
        mixed_qkv: Any,
        a: Any,
        b: Any,
        state: GDNLayerRuntimeState,
        cache_indices: Any,
        cu_seqlens: Any,
        *,
        output: Any | None = None,
    ) -> Any:
        layer = self._layer
        query, key, value = self._recurrent_qkv(mixed_qkv)
        return _load_gdn_decode().fused_sigmoid_gating_delta_rule_update(
            self._bindings,
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            q=query,
            k=key,
            v=value,
            a=a,
            b=b,
            initial_state_source=state.recurrent_state,
            initial_state_indices=cache_indices,
            cu_seqlens=cu_seqlens,
            use_qk_l2norm_in_kernel=True,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            output=output,
        )

    def _recurrent_qkv(self, mixed_qkv: Any) -> tuple[Any, Any, Any]:
        layer = self._layer
        tokens = mixed_qkv.shape[0]
        key_width = layer.num_k_heads_per_tp * layer.head_k_dim
        query, key, value = mixed_qkv.split((key_width, key_width, layer.num_v_heads_per_tp * layer.head_v_dim), dim=-1)
        return (
            query.view(1, tokens, layer.num_k_heads_per_tp, layer.head_k_dim),
            key.view(1, tokens, layer.num_k_heads_per_tp, layer.head_k_dim),
            value.view(1, tokens, layer.num_v_heads_per_tp, layer.head_v_dim),
        )


@dataclass(frozen=True)
class _Batch1Metadata:
    all_rank_num_tokens: list[int]


@lru_cache(maxsize=1)
def _load_paged_context_attention() -> ModuleType:
    return importlib.import_module("ora.inference.trtllm.paged_context_attention")


@lru_cache(maxsize=1)
def _load_gdn_decode() -> ModuleType:
    return importlib.import_module("ora.inference.trtllm.gdn_decode")


@lru_cache(maxsize=1)
def _load_gdn_verify() -> ModuleType:
    return importlib.import_module("ora.inference.trtllm.gdn_verify")


def _load_decode_attention() -> ModuleType:
    return importlib.import_module("ora.inference.trtllm.decode_attention")


@lru_cache(maxsize=1)
def _load_all_reduce_params_cls() -> type:
    distributed = importlib.import_module("tensorrt_llm._torch.distributed")
    return distributed.AllReduceParams


def _finish_eviction_decoder_layer(
    layer: Any,
    hidden_states: Any,
    residual: Any,
) -> tuple[Any, Any]:
    all_reduce_params_cls = _load_all_reduce_params_cls()
    hidden_states, residual = layer.post_attention_layernorm(hidden_states, residual)
    metadata = _Batch1Metadata(all_rank_num_tokens=[int(hidden_states.shape[0])] * layer.mapping.tp_size)
    hidden_states = layer.mlp(
        hidden_states,
        metadata,
        all_reduce_params=all_reduce_params_cls(
            enable_allreduce=layer.mapping.tp_size > 1 and not layer.enable_attention_dp
        ),
        do_finalize=True,
        lora_params=None,
    )
    if layer.next_layer_layernorm is not None:
        hidden_states, residual = layer.next_layer_layernorm(hidden_states, residual)
    return hidden_states, residual


def _grouped_query_attention(query: Any, key: Any, value: Any, mask: Any, *, scale: float) -> Any:
    """Attend token-major Q/K/V with shared K/V heads and an optional mask."""
    functional = importlib.import_module("torch.nn.functional")
    tokens, query_heads, head_dim = query.shape
    kv_heads = key.shape[1]
    if query_heads % kv_heads:
        raise ValueError(f"query heads {query_heads} must be divisible by K/V heads {kv_heads}")
    groups = query_heads // kv_heads
    # Each K/V head becomes a batch entry; its query heads share zero-stride
    # K/V views. Equal head counts admit fused masked SDPA without copying K/V.
    grouped_query = query.reshape(tokens, kv_heads, groups, head_dim).permute(1, 2, 0, 3)
    grouped_key = key.permute(1, 0, 2).unsqueeze(1).expand(-1, groups, -1, -1)
    grouped_value = value.permute(1, 0, 2).unsqueeze(1).expand(-1, groups, -1, -1)
    output = functional.scaled_dot_product_attention(
        grouped_query, grouped_key, grouped_value, attn_mask=mask, dropout_p=0.0, scale=scale
    )
    return output.permute(2, 0, 1, 3).reshape(tokens, query_heads * value.shape[-1])


def _cached_decode_attention(query: Any, key: Any, value: Any, valid_tokens: Any, *, scale: float) -> Any:
    """Masked reference attention of one query over the live prefix of a fixed K/V buffer."""
    torch = importlib.import_module("torch")
    if query.shape[0] != 1:
        raise ValueError("cached decode attention requires one query token")
    mask = (torch.arange(key.shape[0], device=query.device) < valid_tokens).view(1, 1, 1, -1)
    return _grouped_query_attention(query, key, value, mask, scale=scale)


def _appended_prefix_attention(query: Any, key: Any, value: Any, key_length: Any, *, scale: float) -> Any:
    """Masked reference attention of appended rows over a row-major K/V buffer (bottom-right causal).

    ``key_length`` equals the resident length before the append plus the appended row count, so query
    row ``i`` sees keys ``[0, key_length - rows + i]``. CUDA appends use TensorRT-LLM and split-KV kernels.
    """
    torch = importlib.import_module("torch")
    rows = query.shape[0]
    prior = int(key_length) - rows
    query_rows = torch.arange(rows, device=query.device)[:, None] + prior
    key_rows = torch.arange(key.shape[0], device=query.device)[None, :]
    return _grouped_query_attention(query, key, value, key_rows <= query_rows, scale=scale)


def _project_attention(
    layer: Any,
    hidden_states: Any,
    position_ids: Any,
    session: Any,
) -> tuple[Any, Any, Any, Any]:
    """Project and rotate token-major Q/K/V, zeroing padded attention rows."""
    attention = layer.self_attn
    qkv = attention.qkv_proj(hidden_states)
    query, key, value, gate = attention.preprocess_qkv(qkv, position_ids)
    query, key, value = attention.split_qkv(query, key, value)
    token_count = int(hidden_states.shape[0])
    head_dim = attention.head_dim
    query = query.view(token_count, -1, head_dim)
    key = key.view(token_count, -1, head_dim)
    value = value.view(token_count, -1, head_dim)
    valid_token_count = session.active_valid_token_count
    if valid_token_count is not None:
        torch = importlib.import_module("torch")
        padding = (torch.arange(token_count, device=query.device) >= valid_token_count.reshape(())).view(-1, 1, 1)
        query = query.masked_fill(padding, 0)
        key = key.masked_fill(padding, 0)
        value = value.masked_fill(padding, 0)
    return query, key, value, gate


def _project_and_append_attention(
    layer: Any,
    hidden_states: Any,
    position_ids: Any,
    session: Any,
) -> tuple[Any, Any, Any, Any]:
    """Project and append K/V for observation without computing attention outputs."""
    query, key, value, gate = _project_attention(layer, hidden_states, position_ids, session)
    resident_key, resident_value = session.append_attention_layer(layer.layer_idx, key, value)
    return query, resident_key, resident_value, gate


def _batch1_compact_attention(
    layer: Any,
    hidden_states: Any,
    position_ids: Any,
    session: Qwen35EvictionRuntimeSession,
) -> Any:
    attention = layer.self_attn
    query, key, value, gate = _project_attention(layer, hidden_states, position_ids, session)
    token_count = int(hidden_states.shape[0])
    head_dim = attention.head_dim
    query_heads = query.shape[1]
    kv_heads = key.shape[1]
    cache = session.attention_cache
    if query.is_cuda and token_count > _load_decode_attention().MAX_ROWS:
        # TensorRT-LLM's Hopper context FMHA writes the appended K/V into the paged pool itself.
        session.append_attention_layer(layer.layer_idx, key, value, write=False)
        torch = importlib.import_module("torch")
        attention_output = _load_paged_context_attention().paged_context_attention(
            torch.cat((query.flatten(1), key.flatten(1), value.flatten(1)), dim=-1),
            cache.paged_tables,
            pool_index=cache.pool_index(layer.layer_idx),
            key_length=cache.graph_append_key_length,
            host_key_length=cache.resident_length(layer.layer_idx),
            num_heads=query_heads,
            num_kv_heads=kv_heads,
            head_dim=head_dim,
            q_scaling=attention.q_scaling,
        )
        return _finish_compact_attention(layer, attention, attention_output, gate)
    resident_key, resident_value = session.append_attention_layer(layer.layer_idx, key, value)

    scale = 1.0 / ((head_dim**0.5) * attention.q_scaling)
    if query.is_cuda and token_count <= _load_decode_attention().MAX_ROWS:
        # The prefix kernel parallelizes only over 128-row query tiles and starves short appends.
        attention_output = _load_decode_attention().split_kv_decode_attention(
            query, resident_key, resident_value, cache.graph_append_key_length, scale=scale
        )
    elif token_count == 1:
        attention_output = _cached_decode_attention(
            query, resident_key, resident_value, cache.graph_resident_length, scale=scale
        )
    else:
        attention_output = _appended_prefix_attention(
            query, resident_key, resident_value, cache.graph_append_key_length, scale=scale
        )
    return _finish_compact_attention(layer, attention, attention_output, gate)


def native_attention_output_gate(attention_output: Any, gate: Any) -> Any:
    """Materialize sigmoid in the gate dtype before multiplying attention rows."""
    torch = importlib.import_module("torch")
    if attention_output.dtype != gate.dtype:
        raise ValueError("Native attention gating requires matching attention and gate dtypes.")
    return attention_output * torch.sigmoid(gate.reshape(attention_output.shape))


def _finish_compact_attention(layer: Any, attention: Any, attention_output: Any, gate: Any) -> Any:
    if attention.attn_output_gate:
        if getattr(layer, "_one_model_native_attention_output_gate", False):
            attention_output = native_attention_output_gate(attention_output, gate)
        else:
            attention_output = attention.apply_output_gate(attention_output, gate)
    all_reduce_params_cls = _load_all_reduce_params_cls()
    return attention.o_proj(
        attention_output,
        all_reduce_params=all_reduce_params_cls(enable_allreduce=not layer.disable_attn_allreduce),
        layer_idx=layer.layer_idx,
    )


class _Qwen35EvictionLinearDecoderLayerAPI:
    """Eviction forward path mixed into TRT Qwen3Next linear decoder layers."""

    def eviction_forward(
        self,
        *,
        hidden_states: Any,
        residual: Any,
        position_ids: Any,
        session: Qwen35EvictionRuntimeSession,
    ) -> tuple[Any, Any]:
        del position_ids
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        hidden_states = session.run_gdn_layer(self.layer_idx, hidden_states)
        return _finish_eviction_decoder_layer(self, hidden_states, residual)


class _Qwen35EvictionFullAttentionDecoderLayerAPI:
    """Eviction forward path mixed into TRT Qwen3Next full-attention layers."""

    def eviction_forward(
        self,
        *,
        hidden_states: Any,
        residual: Any,
        position_ids: Any,
        session: Qwen35EvictionRuntimeSession,
    ) -> tuple[Any, Any]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        hidden_states = _batch1_compact_attention(self, hidden_states, position_ids, session)
        return _finish_eviction_decoder_layer(self, hidden_states, residual)


def install_native_attention_output_gate(decoder_model: Any) -> int:
    """Select materialized native gate arithmetic on one decoder's attention layers.

    Install before creating sessions or CUDA graphs. The choice is local to the
    supplied model and covers prefill and decode through its eviction forward.
    """
    attention_layers = [
        layer
        for layer in decoder_model.layers[: decoder_model.num_hidden_layers]
        if isinstance(layer, _Qwen35EvictionFullAttentionDecoderLayerAPI)
    ]
    if not attention_layers:
        raise ValueError("Native attention gating requires registered Qwen3.5 full-attention layers.")
    if any(not layer.self_attn.attn_output_gate for layer in attention_layers):
        raise ValueError("Every selected full-attention layer must have an output gate.")
    for layer in attention_layers:
        layer._one_model_native_attention_output_gate = True
    return len(attention_layers)


class _Qwen35EvictionModelAPI:
    """Batch-1 append execution mixed into the custom Qwen3Next model."""

    def eviction_forward(
        self,
        *,
        session: Qwen35EvictionRuntimeSession,
        position_ids: Any,
        mrope_span: int,
        input_ids: Any | None = None,
        inputs_embeds: Any | None = None,
        execution_token_count: int | None = None,
        logical_token_count: int | None = None,
        valid_token_count: Any | None = None,
    ) -> tuple[Any, tuple[int, int]]:
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            if input_ids.ndim == 2:
                if input_ids.shape[0] != 1:
                    raise ValueError(f"eviction runtime supports batch size 1, got {input_ids.shape[0]}")
                input_ids = input_ids.reshape(-1)
            inputs_embeds = self.embed_tokens(input_ids)
        if inputs_embeds.ndim == 3:
            if inputs_embeds.shape[0] != 1:
                raise ValueError(f"eviction runtime supports batch size 1, got {inputs_embeds.shape[0]}")
            inputs_embeds = inputs_embeds.squeeze(0)
        if inputs_embeds.ndim != 2 or inputs_embeds.shape[0] == 0:
            raise ValueError(f"expected non-empty token-major rank-2 embeddings, got {tuple(inputs_embeds.shape)}")
        inferred_execution_token_count = int(inputs_embeds.shape[0])
        if execution_token_count is None:
            execution_token_count = inferred_execution_token_count
        elif execution_token_count != inferred_execution_token_count:
            raise ValueError(
                f"execution_token_count={execution_token_count} does not match "
                f"embedding length={inferred_execution_token_count}"
            )
        if logical_token_count is None:
            logical_token_count = execution_token_count
        if logical_token_count <= 0 or logical_token_count > execution_token_count:
            raise ValueError(
                f"logical_token_count must be within [1, {execution_token_count}], got {logical_token_count}"
            )
        if valid_token_count is None and logical_token_count != execution_token_count:
            raise ValueError("short logical model appends require device valid_token_count")
        if position_ids.numel() not in (execution_token_count, execution_token_count * 3):
            raise ValueError(
                f"position_ids must contain one or three axes for {execution_token_count} tokens, "
                f"got shape {tuple(position_ids.shape)}"
            )

        def run_layers() -> Any:
            hidden_states = inputs_embeds
            residual = None
            layers = self.layers[: self.num_hidden_layers]
            tap = getattr(session, "feature_tap", None)  # sessions without DFlash taps (e.g. test doubles) omit it
            for layer_index, layer in enumerate(layers):
                hidden_states, residual = layer.eviction_forward(
                    hidden_states=hidden_states,
                    residual=residual,
                    position_ids=position_ids,
                    session=session,
                )
                if tap is not None:
                    # With the next layer's norm fused in, ``residual`` is this layer's output.
                    tap.capture(layer_index, residual)
            if layers and layers[-1].next_layer_layernorm is None:
                hidden_states, _ = self.norm(hidden_states, residual)
            if session.mtp is not None and session.mtp.observation_enabled:
                session.mtp.observe(
                    hidden_states,
                    inputs_embeds,
                    position_ids,
                    valid_token_count=valid_token_count,
                    logical_token_count=logical_token_count,
                )
            if valid_token_count is not None:
                torch = importlib.import_module("torch")
                live_last_index = valid_token_count.reshape(()).to(dtype=torch.long) - 1
                hidden_states = hidden_states.index_select(0, live_last_index.reshape(1))
            return hidden_states

        return session.execute_model_append(
            execution_token_count=execution_token_count,
            logical_token_count=logical_token_count,
            valid_token_count=valid_token_count,
            mrope_span=mrope_span,
            callback=run_layers,
        )


@runtime_checkable
class SharedLMHeadProjector(Protocol):
    """Precision-specific projection over the model's one shared token head."""

    def full_scores(self, lm_head: Any, hidden_states: Any) -> Any:
        """Project the final hidden row over the complete shared vocabulary."""

    def full_scores_rows(self, lm_head: Any, hidden_states: Any) -> Any:
        """Project each supplied hidden row over the complete shared vocabulary."""

    def restricted_scores(
        self,
        lm_head: Any,
        hidden_states: Any,
        allowed_token_ids: Sequence[int],
    ) -> tuple[Any, Any]:
        """Project the final hidden row onto selected global vocabulary IDs."""


class DenseSharedLMHeadProjector:
    """Full projection plus FP32-accumulated selected shared-head rows.

    With ``single_row_gemm``, full projection streams the BF16 head through
    bandwidth-bound kernels for one to sixteen hidden rows.
    """

    def __init__(self, *, single_row_gemm: bool = False) -> None:
        self._single_row_gemm = single_row_gemm

    def _weight_and_bias(self, lm_head: Any) -> tuple[Any, Any | None]:
        torch = importlib.import_module("torch")
        if getattr(lm_head, "tp_size", 1) != 1:
            raise NotImplementedError("dense restricted projection currently requires tensor_parallel_size=1")
        weight = lm_head.weight
        if weight.ndim != 2:
            raise ValueError(f"shared LM-head weight must be rank 2, got {tuple(weight.shape)}")
        if weight.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise NotImplementedError(
                f"packed {weight.dtype} LM-head weights require a precision-specific SharedLMHeadProjector"
            )
        return weight, getattr(lm_head, "bias", None)

    def full_scores(self, lm_head: Any, hidden_states: Any) -> Any:
        """Compute full-vocabulary scores from the shared dense LM head."""
        return self.full_scores_rows(lm_head, hidden_states[-1:])

    def full_scores_rows(self, lm_head: Any, hidden_states: Any) -> Any:
        """Compute full-vocabulary scores for all supplied hidden rows."""
        functional = importlib.import_module("torch.nn.functional")
        weight, bias = self._weight_and_bias(lm_head)
        if self._single_row_gemm and bias is None and hidden_states.is_cuda:
            single_row = importlib.import_module("ora.inference.trtllm.single_row_gemm")
            if single_row._is_single_bf16_row(hidden_states, weight):
                return single_row.single_row_gemm(hidden_states, weight).float()
            if single_row._is_small_m_bf16(hidden_states, weight):
                return single_row.small_m_gemm(hidden_states, weight).float()
        return functional.linear(hidden_states, weight, bias).float()

    def restricted_scores(
        self,
        lm_head: Any,
        hidden_states: Any,
        allowed_token_ids: Sequence[int],
    ) -> tuple[Any, Any]:
        """Compute scores for selected rows of the shared dense LM head."""
        torch = importlib.import_module("torch")
        functional = importlib.import_module("torch.nn.functional")
        canonical_ids = tuple(dict.fromkeys(int(token_id) for token_id in allowed_token_ids))
        if not canonical_ids:
            raise ValueError("restricted projection requires at least one allowed token id")
        if min(canonical_ids) < 0:
            raise ValueError("restricted projection token ids must be non-negative")
        weight, bias = self._weight_and_bias(lm_head)
        if max(canonical_ids) >= weight.shape[0]:
            raise ValueError("restricted projection token id is outside the shared vocabulary")

        cache = getattr(lm_head, "_one_model_restricted_projection_cache", None)
        if cache is None:
            cache = {}
            setattr(lm_head, "_one_model_restricted_projection_cache", cache)
        cache_key = (canonical_ids, hidden_states.device, torch.float32)
        cached = cache.get(cache_key)
        if cached is None:
            token_ids = torch.tensor(canonical_ids, dtype=torch.long, device=hidden_states.device)
            selected_weight = weight.index_select(0, token_ids).float()
            selected_bias = None if bias is None else bias.index_select(0, token_ids).float()
            cached = (token_ids, selected_weight, selected_bias)
            cache[cache_key] = cached
        token_ids, selected_weight, selected_bias = cached
        scores = functional.linear(
            hidden_states[-1:].float(),
            selected_weight,
            selected_bias,
        )
        return token_ids, scores


def install_shared_lm_head_projector(lm_head: Any, projector: SharedLMHeadProjector) -> None:
    """Install the explicit projection strategy for one shared LM head."""
    if not isinstance(projector, SharedLMHeadProjector):
        raise TypeError("projector must implement SharedLMHeadProjector")
    setattr(lm_head, "_one_model_shared_lm_head_projector", projector)


def _shared_lm_head_projector(lm_head: Any) -> SharedLMHeadProjector:
    projector = getattr(lm_head, "_one_model_shared_lm_head_projector", None)
    if projector is None:
        projector = DenseSharedLMHeadProjector()
        install_shared_lm_head_projector(lm_head, projector)
    return projector


def _restricted_token_scores(
    lm_head: Any,
    hidden_states: Any,
    allowed_token_ids: Iterable[int],
) -> tuple[Any, Any]:
    """Project selected rows from the model's shared text/action vocabulary head."""
    return _shared_lm_head_projector(lm_head).restricted_scores(
        lm_head,
        hidden_states,
        tuple(allowed_token_ids),
    )


def _slice_decode_position(position_ids: Any, slot: int) -> Any:
    if position_ids.ndim == 1:
        return position_ids[slot : slot + 1]
    return position_ids[..., slot : slot + 1]


def _sequential_decode_positions(
    *,
    start: int,
    count: int,
    device: Any,
) -> Any:
    torch = importlib.import_module("torch")
    return torch.arange(start, start + count, dtype=torch.long, device=device).view(1, 1, count).repeat(3, 1, 1)


class _Qwen35EvictionCausalLMAPI:
    """Executable append and shared-head decode API mixed into the causal LM."""

    @property
    def has_mtp(self) -> bool:
        """Whether strict loading constructed the artifact's retained MTP head."""
        return len(self.model.layers) == self.model.num_hidden_layers + 1

    def validate_mtp_execution(self) -> None:
        """Reject unsupported target precision before creating MTP session state."""
        from ora.inference.trtllm.mtp_artifacts import validate_mtp_execution_capability

        validate_mtp_execution_capability(
            retained_head=self.has_mtp,
            target_dtype=self._mtp_target_dtype,
            target_quantized=self._mtp_target_quantized,
            runtime_modules=self.modules(),
        )

    def open_eviction_session(
        self,
        *,
        recurrent: bool = False,
        transactional: bool = True,
        mtp: bool = False,
    ) -> Qwen35EvictionRuntimeSession:
        """Open isolated recurrent and compact K/V state for this model."""
        return Qwen35EvictionRuntime(register_models=False).open_model_session(
            self,
            recurrent=recurrent,
            transactional=transactional,
            mtp=mtp,
        )

    def eviction_append(
        self,
        session: Qwen35EvictionRuntimeSession,
        *,
        position_ids: Any,
        mrope_span: int,
        input_ids: Any | None = None,
        inputs_embeds: Any | None = None,
        allowed_token_ids: Iterable[int] | None = None,
        execution_token_count: int | None = None,
        logical_token_count: int | None = None,
        valid_token_count: Any | None = None,
    ) -> Qwen35EvictionModelAppendResult:
        """Run one batch-1 append with explicit positions and optional compact scores."""
        session.require_active()
        hidden_states, position_range = self.model.eviction_forward(
            session=session,
            position_ids=position_ids,
            mrope_span=mrope_span,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            execution_token_count=execution_token_count,
            logical_token_count=logical_token_count,
            valid_token_count=valid_token_count,
        )
        compact_ids = None
        action_scores = None
        if allowed_token_ids is not None:
            compact_ids, action_scores = _restricted_token_scores(
                self.lm_head,
                hidden_states,
                allowed_token_ids,
            )
        return Qwen35EvictionModelAppendResult(
            hidden_states=hidden_states,
            allowed_token_ids=compact_ids,
            action_scores=action_scores,
            position_range=position_range,
            physical_tokens=session.state.physical_tokens,
        )

    def eviction_route_from_hidden(
        self,
        *,
        initial_hidden_states: Any,
        allowed_first_token_ids: Iterable[int],
    ) -> Qwen35EvictionRouteResult:
        """Choose the first bare-assistant token from legal text/action starts."""
        allowed_ids, scores = self.eviction_restricted_scores_from_hidden(
            initial_hidden_states,
            allowed_first_token_ids,
        )
        selected = allowed_ids[scores.argmax(dim=-1)].reshape(())
        return Qwen35EvictionRouteResult(
            token_id=selected,
            allowed_token_ids=allowed_ids,
            scores=scores,
        )

    def eviction_restricted_scores_from_hidden(
        self, hidden_states: Any, allowed_token_ids: Iterable[int]
    ) -> tuple[Any, Any]:
        """Project the shared vocabulary onto an explicitly ordered token support."""
        return _restricted_token_scores(self.lm_head, hidden_states, allowed_token_ids)

    def eviction_full_scores_from_hidden(self, hidden_states: Any) -> Any:
        """Project the final hidden row over the complete shared vocabulary."""
        return _shared_lm_head_projector(self.lm_head).full_scores(
            self.lm_head,
            hidden_states,
        )

    def eviction_decode(
        self,
        session: Qwen35EvictionRuntimeSession,
        *,
        position_ids: Any,
        mrope_span: int,
        allowed_token_ids_per_slot: Iterable[Iterable[int]],
        decode_position_ids: Any,
        input_ids: Any | None = None,
        inputs_embeds: Any | None = None,
        temperature: float = 0.0,
        top_k: int = 0,
        previous_action_token_ids: Any | None = None,
        action_repeat_slot: Any | None = None,
        action_repeat_triggered: Any | None = None,
    ) -> Qwen35EvictionDecodeResult:
        """Decode a fixed action schedule with a greedy first token."""
        schedule = tuple(tuple(slot) for slot in allowed_token_ids_per_slot)
        if not schedule:
            raise ValueError("action decode schedule must contain at least one slot")
        if decode_position_ids.shape[-1] != len(schedule):
            raise ValueError("decode_position_ids must contain one explicit position per generated action token")
        _validate_action_repeat_schedule(
            schedule, previous_action_token_ids, action_repeat_slot, action_repeat_triggered
        )
        append_result = self.eviction_append(
            session,
            position_ids=position_ids,
            mrope_span=mrope_span,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
        )
        return self.eviction_decode_from_hidden(
            session,
            initial_hidden_states=append_result.hidden_states,
            allowed_token_ids_per_slot=schedule,
            decode_position_ids=decode_position_ids,
            temperature=temperature,
            top_k=top_k,
            previous_action_token_ids=previous_action_token_ids,
            action_repeat_slot=action_repeat_slot,
            action_repeat_triggered=action_repeat_triggered,
        )

    def eviction_decode_from_hidden(
        self,
        session: Qwen35EvictionRuntimeSession,
        *,
        initial_hidden_states: Any,
        allowed_token_ids_per_slot: Iterable[Iterable[int]],
        decode_position_ids: Any,
        temperature: float = 0.0,
        top_k: int = 0,
        record_gripper_diagnostics: bool = False,
        previous_action_token_ids: Any | None = None,
        action_repeat_slot: Any | None = None,
        action_repeat_triggered: Any | None = None,
        on_tokens_selected: Callable[[Any], None] | None = None,
        append_final_token: bool = True,
    ) -> Qwen35EvictionDecodeResult:
        """Keep slot zero greedy and sample subsequent allowed action slots.

        ``append_final_token=False`` leaves the last selected token unappended so the caller can
        append it together with the turn's trailing tokens in one forward.
        """
        session.require_active()
        torch = importlib.import_module("torch")
        schedule = tuple(tuple(slot) for slot in allowed_token_ids_per_slot)
        if not schedule:
            raise ValueError("action decode schedule must contain at least one slot")
        if decode_position_ids.shape[-1] != len(schedule):
            raise ValueError("decode_position_ids must contain one explicit position per generated action token")
        _validate_action_repeat_schedule(
            schedule, previous_action_token_ids, action_repeat_slot, action_repeat_triggered
        )
        hidden_states = initial_hidden_states
        selected_ids = []
        slot_scores = []
        gripper_retained_indices = []
        for slot, allowed_ids in enumerate(schedule):
            compact_ids, scores = _restricted_token_scores(self.lm_head, hidden_states, allowed_ids)
            if action_repeat_slot is None and previous_action_token_ids is not None and slot == len(schedule) - 1:
                scores = _mask_repeated_action_scores(scores, compact_ids, selected_ids, previous_action_token_ids)
            selection_kwargs = (
                {"retained_indices": gripper_retained_indices}
                if record_gripper_diagnostics and slot >= len(schedule) - 2
                else {}
            )
            if action_repeat_slot is not None:
                selected = _select_guarded_action_token(
                    scores,
                    compact_ids,
                    selected_ids,
                    previous_action_token_ids,
                    action_repeat_slot,
                    action_repeat_triggered,
                    0.0 if slot == 0 else temperature,
                    0 if slot == 0 else top_k,
                    **selection_kwargs,
                )
            else:
                selected = compact_ids[
                    _select_token_index(
                        scores, 0.0 if slot == 0 else temperature, 0 if slot == 0 else top_k, **selection_kwargs
                    )
                ]
            selected_ids.append(selected.reshape(()))
            slot_scores.append(scores)
            if slot == len(schedule) - 1:
                if on_tokens_selected is not None:
                    on_tokens_selected(torch.stack(selected_ids))
                if not append_final_token:
                    break
            append_result = self.eviction_append(
                session,
                position_ids=_slice_decode_position(decode_position_ids, slot),
                mrope_span=1,
                input_ids=selected.reshape(1),
            )
            hidden_states = append_result.hidden_states
        return Qwen35EvictionDecodeResult(
            token_ids=torch.stack(selected_ids),
            slot_scores=tuple(slot_scores),
            gripper_retained_indices=tuple(gripper_retained_indices),
            physical_tokens=session.state.physical_tokens,
        )

    def eviction_decode_action_from_first(
        self,
        session: Qwen35EvictionRuntimeSession,
        *,
        first_token_id: Any,
        allowed_token_ids_per_slot: Iterable[Iterable[int]],
        decode_position_ids: Any,
        temperature: float = 0.0,
        top_k: int = 0,
        record_gripper_diagnostics: bool = False,
        previous_action_token_ids: Any | None = None,
        action_repeat_slot: Any | None = None,
        action_repeat_triggered: Any | None = None,
        on_tokens_selected: Callable[[Any], None] | None = None,
        append_final_token: bool = True,
    ) -> Qwen35EvictionDecodeResult:
        """Append a routed first action token and decode the remaining fixed slots.

        ``append_final_token=False`` leaves the last selected token unappended so the caller can
        append it together with the turn's trailing tokens in one forward.
        """
        session.require_active()
        torch = importlib.import_module("torch")
        schedule = tuple(tuple(slot) for slot in allowed_token_ids_per_slot)
        if not schedule:
            raise ValueError("action decode schedule must contain at least one slot")
        if decode_position_ids.shape[-1] != len(schedule):
            raise ValueError("decode_position_ids must contain one explicit position per generated action token")
        _validate_action_repeat_schedule(
            schedule, previous_action_token_ids, action_repeat_slot, action_repeat_triggered
        )
        first = first_token_id.reshape(())
        selected_ids = [first]
        slot_scores = []
        gripper_retained_indices = []
        if len(schedule) == 1 and on_tokens_selected is not None:
            on_tokens_selected(torch.stack(selected_ids))
        if len(schedule) > 1 or append_final_token:
            hidden_states = self.eviction_append(
                session,
                position_ids=_slice_decode_position(decode_position_ids, 0),
                mrope_span=1,
                input_ids=first.reshape(1),
            ).hidden_states
        for slot in range(1, len(schedule)):
            allowed_ids, scores = _restricted_token_scores(self.lm_head, hidden_states, schedule[slot])
            if action_repeat_slot is None and previous_action_token_ids is not None and slot == len(schedule) - 1:
                scores = _mask_repeated_action_scores(scores, allowed_ids, selected_ids, previous_action_token_ids)
            selection_kwargs = (
                {"retained_indices": gripper_retained_indices}
                if record_gripper_diagnostics and slot >= len(schedule) - 2
                else {}
            )
            if action_repeat_slot is not None:
                selected = _select_guarded_action_token(
                    scores,
                    allowed_ids,
                    selected_ids,
                    previous_action_token_ids,
                    action_repeat_slot,
                    action_repeat_triggered,
                    temperature,
                    top_k,
                    **selection_kwargs,
                )
            else:
                selected = allowed_ids[_select_token_index(scores, temperature, top_k, **selection_kwargs)].reshape(())
            selected_ids.append(selected)
            slot_scores.append(scores)
            if slot == len(schedule) - 1:
                if on_tokens_selected is not None:
                    on_tokens_selected(torch.stack(selected_ids))
                if not append_final_token:
                    break
            append_result = self.eviction_append(
                session,
                position_ids=_slice_decode_position(decode_position_ids, slot),
                mrope_span=1,
                input_ids=selected.reshape(1),
            )
            hidden_states = append_result.hidden_states
        return Qwen35EvictionDecodeResult(
            token_ids=torch.stack(selected_ids),
            slot_scores=tuple(slot_scores),
            gripper_retained_indices=tuple(gripper_retained_indices),
            physical_tokens=session.state.physical_tokens,
        )

    def eviction_decode_text_from_first(
        self,
        session: Qwen35EvictionRuntimeSession,
        *,
        first_token_id: Any,
        stop_token_id: int,
        max_new_tokens: int,
        task_done_token_id: int | None = None,
        trailing_token_ids: Sequence[int] = (),
        target_new_tokens: int | None = None,
        temperature: float = 0.0,
        top_k: int = 0,
    ) -> Qwen35EvictionTextResult:
        """Continue a routed text turn at the requested sampling temperature."""
        session.require_active()
        torch = importlib.import_module("torch")
        if stop_token_id < 0:
            raise ValueError("stop_token_id must be non-negative")
        if task_done_token_id is not None:
            if type(task_done_token_id) is not int or task_done_token_id < 0:
                raise ValueError("task_done_token_id must be a non-negative integer or None")
            if task_done_token_id == stop_token_id:
                raise ValueError("task_done_token_id must differ from stop_token_id")
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        if target_new_tokens is not None and not (2 <= target_new_tokens <= max_new_tokens):
            raise ValueError("target_new_tokens must be within [2, max_new_tokens]")
        if any(token_id < 0 for token_id in trailing_token_ids):
            raise ValueError("trailing token ids must be non-negative")

        selected = first_token_id.reshape(())
        generated = []
        for _ in range(max_new_tokens):
            generated.append(selected)
            if task_done_token_id is not None and int(selected) == task_done_token_id:
                session.mark_task_done(task_done_token_id)
                break
            position_ids = _sequential_decode_positions(
                start=session.positions.next_position,
                count=1,
                device=selected.device,
            )
            append_result = self.eviction_append(
                session,
                position_ids=position_ids,
                mrope_span=1,
                input_ids=selected.reshape(1),
            )
            generated_count = len(generated)
            if target_new_tokens is None and int(selected) == stop_token_id:
                break
            if target_new_tokens is not None and generated_count == target_new_tokens:
                if int(selected) != stop_token_id:
                    raise RuntimeError("target-length text decode did not end on the configured stop token")
                break
            if generated_count == max_new_tokens:
                break
            scores = _shared_lm_head_projector(self.lm_head).full_scores(
                self.lm_head,
                append_result.hidden_states,
            )
            if task_done_token_id is not None:
                candidate = _select_token_index(scores, temperature, top_k).reshape(())
                if int(candidate) == task_done_token_id:
                    generated.append(candidate)
                    session.mark_task_done(task_done_token_id)
                    break
            if target_new_tokens is not None:
                if generated_count + 1 == target_new_tokens:
                    selected = torch.tensor(stop_token_id, dtype=torch.long, device=scores.device)
                else:
                    scores[..., stop_token_id] = float("-inf")
                    selected = (
                        candidate
                        if task_done_token_id is not None and int(candidate) != stop_token_id
                        else _select_token_index(scores, temperature, top_k).reshape(())
                    )
            else:
                selected = (
                    candidate
                    if task_done_token_id is not None
                    else _select_token_index(scores, temperature, top_k).reshape(())
                )
        if session.state.task_done_token_id is None and int(generated[-1]) != stop_token_id:
            raise RuntimeError(
                f"text decode reached max_new_tokens={max_new_tokens} without emitting stop token {stop_token_id}"
            )

        if trailing_token_ids and session.state.task_done_token_id is None:
            suffix = torch.tensor(
                trailing_token_ids,
                dtype=torch.long,
                device=first_token_id.device,
            )
            positions = _sequential_decode_positions(
                start=session.positions.next_position,
                count=suffix.numel(),
                device=suffix.device,
            )
            self.eviction_append(
                session,
                position_ids=positions,
                mrope_span=suffix.numel(),
                input_ids=suffix,
            )
        return Qwen35EvictionTextResult(
            token_ids=torch.stack(generated),
            physical_tokens=session.state.physical_tokens,
        )


class _Qwen35EvictionConditionalGenerationAPI:
    """Outer VLM API that preserves stock vision and weight-loading behavior."""

    @property
    def has_mtp(self) -> bool:
        """Whether the inner target model retains a loaded MTP head."""
        return self.llm.has_mtp

    def validate_mtp_execution(self) -> None:
        """Validate the inner target model's MTP execution capability."""
        self.llm.validate_mtp_execution()

    def open_eviction_session(
        self,
        *,
        recurrent: bool = False,
        transactional: bool = True,
        mtp: bool = False,
    ) -> Qwen35EvictionRuntimeSession:
        """Open isolated recurrent and compact K/V state for the inner LM."""
        return self.llm.open_eviction_session(
            recurrent=recurrent,
            transactional=transactional,
            mtp=mtp,
        )

    def eviction_append(self, *args: Any, **kwargs: Any) -> Qwen35EvictionModelAppendResult:
        """Delegate an already-fused embedding append to the inner causal LM."""
        return self.llm.eviction_append(*args, **kwargs)

    def eviction_decode(self, *args: Any, **kwargs: Any) -> Qwen35EvictionDecodeResult:
        """Delegate compact action decoding to the inner causal LM."""
        return self.llm.eviction_decode(*args, **kwargs)

    def eviction_decode_from_hidden(self, *args: Any, **kwargs: Any) -> Qwen35EvictionDecodeResult:
        """Delegate fixed-schedule decoding from a committed prefix hidden state."""
        return self.llm.eviction_decode_from_hidden(*args, **kwargs)

    def eviction_route_from_hidden(self, *args: Any, **kwargs: Any) -> Qwen35EvictionRouteResult:
        """Delegate first-token text/action routing to the shared LM head."""
        return self.llm.eviction_route_from_hidden(*args, **kwargs)

    def eviction_full_scores_from_hidden(self, *args: Any, **kwargs: Any) -> Any:
        """Delegate full shared-vocabulary projection to the inner LM."""
        return self.llm.eviction_full_scores_from_hidden(*args, **kwargs)

    def eviction_restricted_scores_from_hidden(self, *args: Any, **kwargs: Any) -> tuple[Any, Any]:
        """Delegate selected shared-vocabulary projection to the inner LM."""
        return self.llm.eviction_restricted_scores_from_hidden(*args, **kwargs)

    def eviction_decode_action_from_first(self, *args: Any, **kwargs: Any) -> Qwen35EvictionDecodeResult:
        """Delegate fixed action continuation after a routed first token."""
        return self.llm.eviction_decode_action_from_first(*args, **kwargs)

    def eviction_decode_text_from_first(self, *args: Any, **kwargs: Any) -> Qwen35EvictionTextResult:
        """Delegate arbitrary text continuation after a routed first token."""
        return self.llm.eviction_decode_text_from_first(*args, **kwargs)


@dataclass(frozen=True)
class Qwen35EvictionRegistrations:
    """External TensorRT-LLM classes installed for the two dense architectures."""

    model_class: type
    linear_decoder_layer_class: type
    full_attention_decoder_layer_class: type
    causal_lm_class: type
    conditional_generation_class: type


_REGISTRATIONS: Qwen35EvictionRegistrations | None = None


def _normalize_dense_mlp_quant_config(model_config: Any) -> None:
    """Map dense projection metadata to the wrapped TRT MLP module paths."""
    quant_configs = model_config.quant_config_dict
    if quant_configs is None:
        return
    for name in tuple(quant_configs):
        match = re.fullmatch(r"(model\.layers\.\d+)\.mlp\.(gate_proj|up_proj|down_proj)", name)
        if match is None:
            continue
        runtime_name = f"{match[1]}.mlp.mlp.{match[2]}"
        if runtime_name in quant_configs:
            raise ValueError(f"duplicate dense MLP quantization metadata for {runtime_name}")
        quant_configs[runtime_name] = quant_configs.pop(name)


def _make_registered_classes(
    stock_module: ModuleType,
    qwen3next_module: ModuleType,
    speculative_module: ModuleType,
    register_auto_model: Callable[[str], Callable[[type], type]],
    register_input_processor: Callable[..., Callable[[type], type]],
    register_vision_encoder: Callable[..., Callable[[type], type]],
) -> Qwen35EvictionRegistrations:
    class Qwen35EvictionLinearDecoderLayer(
        _Qwen35EvictionLinearDecoderLayerAPI,
        qwen3next_module.Qwen3NextLinearDecoderLayer,
    ):
        pass

    class Qwen35EvictionFullAttentionDecoderLayer(
        _Qwen35EvictionFullAttentionDecoderLayerAPI,
        qwen3next_module.Qwen3NextFullAttentionDecoderLayer,
    ):
        pass

    class Qwen35EvictionModel(
        _Qwen35EvictionModelAPI,
        qwen3next_module.Qwen3NextModel,
    ):
        def __init__(self, model_config: Any) -> None:
            super().__init__(model_config)
            for layer in self.layers[: self.num_hidden_layers]:
                if isinstance(layer, qwen3next_module.Qwen3NextLinearDecoderLayer):
                    layer.linear_attn.norm.float()
                    layer.__class__ = Qwen35EvictionLinearDecoderLayer
                elif isinstance(layer, qwen3next_module.Qwen3NextFullAttentionDecoderLayer):
                    layer.__class__ = Qwen35EvictionFullAttentionDecoderLayer
                else:
                    raise TypeError(
                        f"unsupported Qwen3Next decoder layer {type(layer).__module__}.{type(layer).__name__}"
                    )
                layer.fusion_config.PRE_MOE_FUSION = False
                layer.fusion_config.POST_MOE_FUSION = False
            metadata = getattr(model_config.pretrained_config, "one_model_mtp", None)
            if metadata is not None:
                from ora.inference.trtllm.mtp import make_eviction_mtp_layer
                from ora.inference.trtllm.mtp_artifacts import MTP_METADATA

                if metadata != MTP_METADATA:
                    raise ValueError("unsupported retained MTP artifact metadata")
                self.layers.append(
                    make_eviction_mtp_layer(model_config, qwen3next_module.Qwen3NextMTP, self.aux_stream_dict)
                )

    class Qwen35EvictionForCausalLM(
        _Qwen35EvictionCausalLMAPI,
        stock_module.Qwen3_5ForCausalLM,
    ):
        eviction_runtime_api_version = EVICTION_RUNTIME_API_VERSION

        def __init__(self, model_config: Any) -> None:
            if model_config.spec_config is not None:
                raise NotImplementedError("Qwen3.5 eviction runtime does not use stock speculative request state")
            keep_lm_head_quant = stock_module._lm_head_nvfp4_enabled(model_config)
            stock_module._normalize_qwen35_exclude_modules(
                model_config,
                keep_lm_head_quant=keep_lm_head_quant,
            )
            stock_module._normalize_qwen35_quant_config_dict(
                model_config,
                keep_lm_head_quant=keep_lm_head_quant,
            )
            _normalize_dense_mlp_quant_config(model_config)
            speculative_module.SpecDecOneEngineForCausalLM.__init__(
                self,
                Qwen35EvictionModel(model_config),
                model_config,
            )
            self._mtp_target_dtype = model_config.pretrained_config.dtype
            quant_configs = (model_config.quant_config, *(model_config.quant_config_dict or {}).values())
            self._mtp_target_quantized = any(
                config.quant_algo is not None or config.kv_cache_quant_algo is not None for config in quant_configs
            )
            self.preload_weight_modules = self.model.preload_weight_modules

    class Qwen35EvictionForConditionalGeneration(
        _Qwen35EvictionConditionalGenerationAPI,
        stock_module.Qwen3_5VLModel,
    ):
        eviction_runtime_api_version = EVICTION_RUNTIME_API_VERSION

        def __init__(self, model_config: Any, *args: Any, **kwargs: Any) -> None:
            config = model_config.pretrained_config
            metadata = getattr(config, "one_model_mtp", None)
            if metadata is not None:
                config.text_config.one_model_mtp = metadata
            super().__init__(model_config, *args, **kwargs)

    classes = (
        Qwen35EvictionLinearDecoderLayer,
        Qwen35EvictionFullAttentionDecoderLayer,
        Qwen35EvictionModel,
        Qwen35EvictionForCausalLM,
        Qwen35EvictionForConditionalGeneration,
    )
    for cls in classes:
        cls.__module__ = __name__
        cls.__qualname__ = cls.__name__

    causal = register_auto_model("Qwen3_5ForCausalLM")(Qwen35EvictionForCausalLM)
    conditional = register_input_processor(
        stock_module.Qwen3VLInputProcessorBase,
        model_type="qwen3_5",
        placeholder_metadata=stock_module._QWEN3_5_VL_PLACEHOLDER_METADATA,
    )(Qwen35EvictionForConditionalGeneration)
    conditional = register_auto_model("Qwen3_5ForConditionalGeneration")(conditional)
    conditional = register_vision_encoder(
        stock_module.Qwen3VisionModelBase,
        vlm_base_model=stock_module.Qwen3VisionModel,
    )(conditional)
    return Qwen35EvictionRegistrations(
        model_class=Qwen35EvictionModel,
        linear_decoder_layer_class=Qwen35EvictionLinearDecoderLayer,
        full_attention_decoder_layer_class=Qwen35EvictionFullAttentionDecoderLayer,
        causal_lm_class=causal,
        conditional_generation_class=conditional,
    )


def install_qwen35_eviction_registrations(
    *,
    import_module: Callable[[str], ModuleType] = importlib.import_module,
) -> Qwen35EvictionRegistrations:
    """Install external TRT-LLM registrations without patching its package."""
    global _REGISTRATIONS
    use_cache = import_module is importlib.import_module
    if use_cache and _REGISTRATIONS is not None:
        return _REGISTRATIONS

    stock_module = import_module("tensorrt_llm._torch.models.modeling_qwen3_5")
    qwen3next_module = import_module("tensorrt_llm._torch.models.modeling_qwen3_next")
    speculative_module = import_module("tensorrt_llm._torch.models.modeling_speculative")
    modeling_utils = import_module("tensorrt_llm._torch.models.modeling_utils")
    input_registry = import_module("tensorrt_llm.inputs.registry")
    registrations = _make_registered_classes(
        stock_module,
        qwen3next_module,
        speculative_module,
        modeling_utils.register_auto_model,
        input_registry.register_input_processor,
        modeling_utils.register_vision_encoder,
    )
    if use_cache:
        _REGISTRATIONS = registrations
        globals().update(
            {
                "Qwen35EvictionModel": registrations.model_class,
                "Qwen35EvictionLinearDecoderLayer": registrations.linear_decoder_layer_class,
                "Qwen35EvictionFullAttentionDecoderLayer": registrations.full_attention_decoder_layer_class,
                "Qwen35EvictionForCausalLM": registrations.causal_lm_class,
                "Qwen35EvictionForConditionalGeneration": registrations.conditional_generation_class,
            }
        )
    return registrations


class Qwen35EvictionRuntime:
    """Constructible owner of registrations and lower-level eviction sessions."""

    def __init__(self, *, register_models: bool = True) -> None:
        self.registrations = install_qwen35_eviction_registrations() if register_models else None

    def open_session_with_runners(
        self,
        *,
        gdn_runners: Mapping[int, GDNChunkRunner],
        attention_layer_ids: Iterable[int],
        attention_token_dim: int = -2,
        recurrent: bool = False,
        transactional: bool = True,
    ) -> Qwen35EvictionRuntimeSession:
        """Open a session from explicit low-level runners."""
        if not gdn_runners:
            raise ValueError("Qwen3.5 eviction runtime requires at least one GDN layer")
        cursor_cls = GDNRecurrentCursor if recurrent else GDN64GridCursor
        cursors = {layer_id: cursor_cls(runner) for layer_id, runner in gdn_runners.items()}
        attention_cache = PreservedTransientKVCache(
            attention_layer_ids,
            token_dim=attention_token_dim,
        )
        if not attention_cache.layer_ids:
            raise ValueError("Qwen3.5 eviction runtime requires at least one full-attention layer")
        return Qwen35EvictionRuntimeSession(
            cursors,
            attention_cache,
            transactional=transactional,
        )

    def open_session(
        self,
        *,
        gdn_layers: Mapping[int, Any],
        attention_layer_ids: Iterable[int],
        attention_token_dim: int = -2,
        recurrent: bool = False,
        transactional: bool = True,
    ) -> Qwen35EvictionRuntimeSession:
        """Open a real TRT session from physical Qwen3Next GDN modules."""
        runners = {layer_id: TRTQwen3NextGDNChunkRunner(layer) for layer_id, layer in gdn_layers.items()}
        return self.open_session_with_runners(
            gdn_runners=runners,
            attention_layer_ids=attention_layer_ids,
            attention_token_dim=attention_token_dim,
            recurrent=recurrent,
            transactional=transactional,
        )

    def open_model_session(
        self,
        model: Any,
        *,
        recurrent: bool = False,
        transactional: bool = True,
        mtp: bool = False,
    ) -> Qwen35EvictionRuntimeSession:
        """Discover hybrid decoder layers on a registered causal LM or VLM."""
        language_model = getattr(model, "llm", model)
        if mtp:
            language_model.validate_mtp_execution()
        decoder = language_model.model
        layers = decoder.layers[: decoder.num_hidden_layers]
        gdn_layers = {}
        attention_layer_ids = []
        for layer_id, layer in enumerate(layers):
            if hasattr(layer, "linear_attn"):
                gdn_layers[layer_id] = layer.linear_attn
            elif hasattr(layer, "self_attn"):
                attention_layer_ids.append(layer_id)
            else:
                raise TypeError(f"decoder layer {layer_id} is neither Qwen3Next linear attention nor full attention")
        if mtp and not recurrent:
            raise ValueError("MTP decoding requires recurrent target execution")
        session = self.open_session(
            gdn_layers=gdn_layers,
            attention_layer_ids=attention_layer_ids,
            attention_token_dim=0,
            recurrent=recurrent,
            transactional=transactional,
        )
        attention = layers[attention_layer_ids[0]].self_attn
        # K/V rows hold activations, which keep the embedding dtype when projections are quantized.
        embeddings = decoder.embed_tokens.weight
        session.configure_attention_rows(
            (attention.num_key_value_heads, attention.head_dim),
            dtype=embeddings.dtype,
            device=embeddings.device,
        )
        if mtp:
            from ora.inference.trtllm.mtp import Qwen35MTPContext

            session.mtp = Qwen35MTPContext(decoder.layers[decoder.num_hidden_layers], decoder.embed_tokens)
        return session


_DYNAMIC_REGISTRATION_CLASSES = {
    "Qwen35EvictionModel": "model_class",
    "Qwen35EvictionLinearDecoderLayer": "linear_decoder_layer_class",
    "Qwen35EvictionFullAttentionDecoderLayer": "full_attention_decoder_layer_class",
    "Qwen35EvictionForCausalLM": "causal_lm_class",
    "Qwen35EvictionForConditionalGeneration": "conditional_generation_class",
}


def __getattr__(name: str) -> Any:
    """Resolve TRT-dependent custom classes only when explicitly requested."""
    registration_field = _DYNAMIC_REGISTRATION_CLASSES.get(name)
    if registration_field is None:
        raise AttributeError(name)
    return getattr(install_qwen35_eviction_registrations(), registration_field)


__all__ = [
    "EVICTION_RUNTIME_API_VERSION",
    "AttentionKVLayerState",
    "GDN64GridCursor",
    "GDNChunkRunner",
    "GDNLayerRuntimeState",
    "GDNRecurrentCursor",
    "GappedPositionState",
    "PreservedTransientKVCache",
    "Qwen35EvictionAppendRequest",
    "Qwen35EvictionAppendResult",
    "Qwen35EvictionDecodeResult",
    "Qwen35EvictionModelAppendResult",
    "Qwen35EvictionRegistrations",
    "Qwen35EvictionRuntime",
    "Qwen35EvictionRuntimeSession",
    "Qwen35EvictionSessionState",
    "TRTQwen3NextGDNChunkRunner",
    "install_fixed_grid_vision_capture",
    "install_qwen35_eviction_registrations",
]
