"""CUDA-graph runner for fixed-shape Qwen3.5 XDOF acted steps."""

from __future__ import annotations

import importlib
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import torch

from ora.inference.trtllm._runtime import (
    _select_guarded_action_token,
    _select_token_index,
    activate_fixed_grid_vision,
    install_fixed_grid_vision_capture,
    prepare_padded_gdn_metadata,
)
from ora.inference.trtllm.text_graph import CudaTextGraph
from ora.inference.trtllm.turn_protocol import TurnKind, TurnRoutingCfg

if TYPE_CHECKING:
    from ora.inference.trtllm.dflash import DFlashVerifyGraph


@lru_cache(maxsize=1)
def _load_text_sampling() -> Any:
    return importlib.import_module("ora.inference.trtllm.text_sampling")


def _text_candidates(
    scores: torch.Tensor,
    stop_token_id: int,
    temperature: float,
    top_k: int,
    *,
    text_vocabulary_size: int | None = None,
    task_done_token_id: int | None = None,
    excluded_token_id: int | None = None,
) -> torch.Tensor:
    """Return ordinary and stop-excluding candidates for graph text decoding."""
    if scores.is_cuda and 1 <= top_k <= _load_text_sampling().MAX_TOP_K:
        # One masked top-candidate pass and one sampling kernel replace two full-vocabulary top-k passes.
        return _load_text_sampling().text_candidates(
            scores,
            stop_token_id,
            temperature,
            top_k,
            vocabulary_limit=text_vocabulary_size,
            keep_token_id=task_done_token_id if text_vocabulary_size is not None else None,
            excluded_token_id=excluded_token_id,
        )
    raw_scores = scores
    if text_vocabulary_size is not None or excluded_token_id is not None:
        scores = scores.clone()
    if text_vocabulary_size is not None:
        scores[..., text_vocabulary_size:] = float("-inf")
        if task_done_token_id is not None:
            scores[..., task_done_token_id] = raw_scores[..., task_done_token_id]
    if excluded_token_id is not None:
        scores[..., excluded_token_id] = float("-inf")
    if not isinstance(temperature, torch.Tensor) and temperature == 0:
        selected = scores.argmax(dim=-1).reshape(())
        without_stop = scores.clone()
        without_stop[..., stop_token_id] = float("-inf")
        non_stop = without_stop.argmax(dim=-1).reshape(())
        return torch.stack((selected, non_stop))
    selected = _select_token_index(scores, temperature, top_k).reshape(())
    without_stop = scores.clone()
    without_stop[..., stop_token_id] = float("-inf")
    non_stop = _select_token_index(without_stop, temperature, top_k).reshape(())
    return torch.stack((selected, non_stop))


@dataclass(frozen=True)
class GraphRunResult:
    """One complete graph replay result."""

    token_ids: torch.Tensor


@dataclass(frozen=True)
class MixedTurnRunResult:
    """One routed assistant turn."""

    kind: TurnKind
    token_ids: torch.Tensor


@dataclass(frozen=True)
class _SpeculativeMixedGraphOutput:
    route_token_id: torch.Tensor
    action_token_ids: torch.Tensor


@dataclass
class GraphLifecycle:
    """Capture identity and the K/V storage generation captured graphs depend on."""

    capture_count: int = 0
    generation: int = 0
    valid: bool = False
    storage_generation: int | None = None

    def captured(self) -> None:
        self.capture_count += 1
        self.generation += 1
        self.valid = True

    def invalidate(self) -> None:
        self.valid = False

    def require_valid(self) -> None:
        if not self.valid:
            raise RuntimeError("captured graphs are stale; recapture is required")


class Qwen35XdofGraphRunner:
    """Capture and replay image encode, prefix append, and fixed action decode."""

    def __init__(
        self,
        model: Any,
        *,
        input_ids: torch.Tensor,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        position_ids: torch.Tensor,
        input_mrope_span: int | None = None,
        allowed_token_ids_per_slot: Sequence[Sequence[int]],
        routing_cfg: TurnRoutingCfg | None = None,
        text_stop_token_id: int | None = None,
        text_vocabulary_size: int | None = None,
        text_excluded_token_id: int | None = None,
        text_trailing_token_ids: Sequence[int] = (),
        action_trailing_token_ids: Sequence[int] = (),
        max_text_tokens: int | None = None,
        text_graph_capacity: int = 5120,
        temperature: float | None = None,
        top_k: int | None = None,
        text_temperature: float | None = None,
        text_top_k: int | None = None,
        action_temperature: float | None = None,
        action_top_k: int | None = None,
        dynamic_temperatures: bool = False,
        record_gripper_diagnostics: bool = False,
        prevent_repeated_action_turns: bool = False,
        input_capacity: int | None = None,
        session: Any | None = None,
    ) -> None:
        if input_ids.ndim != 1:
            raise ValueError("input_ids must be one-dimensional")
        if position_ids.shape[-1] != input_ids.shape[0]:
            raise ValueError("position_ids length must match input_ids")
        if not allowed_token_ids_per_slot:
            raise ValueError("action-token schedule must contain at least one slot")
        if routing_cfg is not None and tuple(tuple(slot) for slot in allowed_token_ids_per_slot) != (
            routing_cfg.action_allowed_ids_per_slot
        ):
            raise ValueError("routing and action schedules must match exactly")
        if routing_cfg is not None:
            if text_stop_token_id is None:
                text_stop_token_id = routing_cfg.text_stop_token_id
            elif text_stop_token_id != routing_cfg.text_stop_token_id:
                raise ValueError("text_stop_token_id must match routing_cfg")
            if max_text_tokens is None:
                max_text_tokens = routing_cfg.max_text_tokens
        elif max_text_tokens is None:
            max_text_tokens = 512
        if max_text_tokens <= 0:
            raise ValueError("max_text_tokens must be positive")
        if text_graph_capacity <= max_text_tokens:
            raise ValueError("text_graph_capacity must exceed max_text_tokens")
        if text_vocabulary_size is not None and (type(text_vocabulary_size) is not int or text_vocabulary_size <= 0):
            raise ValueError("text_vocabulary_size must be a positive integer or None")

        if temperature is not None:
            if text_temperature is not None or action_temperature is not None:
                raise ValueError("legacy temperature cannot be combined with route-specific temperatures")
            text_temperature = action_temperature = temperature
        if top_k is not None:
            if text_top_k is not None or action_top_k is not None:
                raise ValueError("legacy top_k cannot be combined with route-specific top-k values")
            text_top_k = action_top_k = top_k
        text_temperature = 0.0 if text_temperature is None else float(text_temperature)
        action_temperature = 0.0 if action_temperature is None else float(action_temperature)
        text_top_k = 0 if text_top_k is None else text_top_k
        action_top_k = 0 if action_top_k is None else action_top_k
        for name, value in (
            ("text_temperature", text_temperature),
            ("action_temperature", action_temperature),
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        for name, value in (("text_top_k", text_top_k), ("action_top_k", action_top_k)):
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        self._record_gripper_diagnostics = record_gripper_diagnostics
        self.gripper_diagnostic_tensors = None
        self._text_temperature = text_temperature
        self._text_top_k = text_top_k
        self._action_temperature = action_temperature
        self._action_top_k = action_top_k
        self._dynamic_temperatures = dynamic_temperatures
        if dynamic_temperatures:
            self._text_temperature = torch.tensor(text_temperature, dtype=torch.float32, device=input_ids.device)
            self._action_temperature = torch.tensor(action_temperature, dtype=torch.float32, device=input_ids.device)
        self.model = model
        self._input_capacity = input_ids.numel() if input_capacity is None else input_capacity
        if input_ids.numel() > self._input_capacity:
            raise ValueError(f"input length {input_ids.numel()} exceeds fixed capacity {self._input_capacity}")
        self._padded_prefix = input_capacity is not None
        execution_tokens = self._input_capacity
        self._input_ids = torch.zeros(
            execution_tokens,
            dtype=input_ids.dtype,
            device=input_ids.device,
        )
        self._pixel_values = pixel_values.clone()
        self._grid = image_grid_thw
        self._relative_position_ids = torch.zeros(
            (*position_ids.shape[:-1], execution_tokens),
            dtype=position_ids.dtype,
            device=position_ids.device,
        )
        self._position_ids = self._relative_position_ids.clone()
        self._valid_input_tokens = torch.zeros((), dtype=torch.int32, device=input_ids.device)
        self._logical_input_tokens = 0
        self._prefix_mrope_span = 0
        self.load_inputs(
            input_ids=input_ids,
            position_ids=position_ids,
            pixel_values=pixel_values,
            mrope_span=input_mrope_span,
        )
        self._schedule = tuple(tuple(slot) for slot in allowed_token_ids_per_slot)
        if prevent_repeated_action_turns and any(len(set(slot)) < 2 for slot in self._schedule):
            raise ValueError("action repetition prevention requires at least two choices in every slot")
        self._previous_action_token_ids = (
            torch.full((len(self._schedule),), -1, dtype=torch.long, device=input_ids.device)
            if prevent_repeated_action_turns
            else None
        )
        self._action_repeat_slot = torch.tensor(len(self._schedule) - 1, dtype=torch.long, device=input_ids.device)
        self._action_repeat_triggered = torch.zeros((), dtype=torch.bool, device=input_ids.device)
        if prevent_repeated_action_turns and routing_cfg is not None:
            first_action_ids = tuple(dict.fromkeys(self._schedule[0]))
            route_ids = tuple(dict.fromkeys(routing_cfg.first_token_ids))
            self._first_action_route_indices = torch.tensor(
                [route_ids.index(token_id) for token_id in first_action_ids],
                dtype=torch.long,
                device=input_ids.device,
            )
            self._first_action_ids = torch.tensor(first_action_ids, dtype=torch.long, device=input_ids.device)
        self._routing_cfg = routing_cfg
        self._text_stop_token_id = text_stop_token_id
        self._text_vocabulary_size = text_vocabulary_size
        self._task_done_token_id = None if routing_cfg is None else routing_cfg.task_done_token_id
        self._text_excluded_token_id = text_excluded_token_id
        self._text_trailing_token_ids = tuple(int(token_id) for token_id in text_trailing_token_ids)
        self._action_trailing_token_ids = tuple(int(token_id) for token_id in action_trailing_token_ids)
        if any(token_id < 0 for token_id in self._text_trailing_token_ids):
            raise ValueError("text trailing token ids must be non-negative")
        if any(token_id < 0 for token_id in self._action_trailing_token_ids):
            raise ValueError("action trailing token ids must be non-negative")
        self._max_text_tokens = max_text_tokens
        self._text_graph_capacity = text_graph_capacity
        self._action_token_count = len(self._schedule)
        self._image_indices = (
            torch.isin(
                input_ids,
                model.multimodal_token_ids.to(self._input_ids.device),
            )
            .nonzero(as_tuple=False)
            .reshape(-1)
        )
        if self._image_indices.numel():
            if image_grid_thw.numel() == 0 or pixel_values.numel() == 0:
                raise ValueError("image placeholders require image tensors")
            self._vision_grid_key = install_fixed_grid_vision_capture(model, image_grid_thw)
        elif image_grid_thw.numel() or pixel_values.numel():
            raise ValueError("image tensors require image placeholders")

        self._decode_positions = torch.empty(
            (3, 1, self._action_token_count),
            dtype=torch.long,
            device=input_ids.device,
        )
        # The final action code and the turn's trailing tokens need no logits and share one append;
        # slot zero receives the selected code on device.
        self._action_tail = torch.tensor(
            (0, *self._action_trailing_token_ids),
            dtype=torch.long,
            device=input_ids.device,
        )
        self._action_tail_positions = torch.empty(
            (3, 1, self._action_tail.numel()),
            dtype=torch.long,
            device=input_ids.device,
        )
        self._session = session or model.open_eviction_session(
            recurrent=True,
            transactional=False,
        )
        if input_ids.is_cuda:
            # Fixed storage keeps every captured graph's K/V addresses valid across preserved turns.
            self._session.allocate_attention_storage(text_graph_capacity)
        self._graph: torch.cuda.CUDAGraph | None = None
        self._output = None
        self._route_graph: torch.cuda.CUDAGraph | None = None
        self._route_output = None
        self._action_graph: torch.cuda.CUDAGraph | None = None
        self._action_output = None
        self._action_ready_tokens = torch.empty(self._action_token_count, dtype=torch.long, device=input_ids.device)
        self._action_ready_event = torch.cuda.Event(external=True) if input_ids.is_cuda else None
        self._action_ready_stream = torch.cuda.Stream(device=input_ids.device) if input_ids.is_cuda else None
        self._speculative_graph: torch.cuda.CUDAGraph | None = None
        self._speculative_output: _SpeculativeMixedGraphOutput | None = None
        self._dflash_verify_graph: DFlashVerifyGraph | None = None
        self._gdn_graph_backup = None
        self._route_override = torch.full(
            (),
            -1,
            dtype=torch.long,
            device=input_ids.device,
        )
        self._text_decoder_graph = CudaTextGraph(
            model,
            self._session,
            capacity_tokens=text_graph_capacity,
            project_scores=lambda scores: _text_candidates(
                scores,
                self._text_stop_token_id,
                self._text_temperature,
                self._text_top_k,
                text_vocabulary_size=self._text_vocabulary_size,
                task_done_token_id=self._task_done_token_id,
                excluded_token_id=self._text_excluded_token_id,
            ),
        )
        self._action_stabilization_replays: int | None = None
        self._backup_physical_tokens: int | None = None
        self._lifecycle = GraphLifecycle()

    @property
    def input_capacity(self) -> int:
        """Maximum prefix length accommodated by this runner."""
        return self._input_capacity

    def load_inputs(
        self,
        *,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        pixel_values: torch.Tensor,
        mrope_span: int | None = None,
    ) -> None:
        """Load the current prefix tokens, pixels, and relative positions for execution."""
        logical_tokens = input_ids.numel()
        if logical_tokens <= 0 or logical_tokens > self._input_capacity:
            raise ValueError(f"input length must be within [1, {self._input_capacity}], got {logical_tokens}")
        if not self._padded_prefix and input_ids.shape != self._input_ids.shape:
            raise ValueError("input_ids shape changed; use the matching runner")
        if position_ids.shape[-1] != logical_tokens:
            raise ValueError("position_ids length must match input_ids")
        if pixel_values.shape != self._pixel_values.shape:
            raise ValueError("pixel_values shape changed; use the matching runner")
        self._input_ids.zero_()
        self._input_ids[:logical_tokens].copy_(input_ids)
        if mrope_span is None:
            position_origin = int(position_ids.min())
            relative_positions = position_ids - position_origin
            mrope_span = int(relative_positions.max()) + 1
        else:
            if mrope_span <= 0:
                raise ValueError("mrope_span must be positive")
            relative_positions = position_ids
        self._relative_position_ids.zero_()
        self._relative_position_ids[..., :logical_tokens].copy_(relative_positions)
        self._pixel_values.copy_(pixel_values)
        self._valid_input_tokens.fill_(logical_tokens)
        if self._padded_prefix:
            prepare_padded_gdn_metadata(self._valid_input_tokens, self._input_ids.numel())
        self._logical_input_tokens = logical_tokens
        self._prefix_mrope_span = mrope_span

    def _turn_token_count(self) -> int:
        return self._logical_input_tokens + self._action_token_count + len(self._action_trailing_token_ids)

    def _turn_mrope_span(self) -> int:
        return self._prefix_mrope_span + self._action_token_count + len(self._action_trailing_token_ids)

    def _prepare_replay_inputs(
        self,
        input_ids: torch.Tensor,
        pixel_values: torch.Tensor,
        position_ids: torch.Tensor | None,
        mrope_span: int | None,
    ) -> None:
        self._session.require_active()
        if self._padded_prefix and position_ids is None:
            raise ValueError("padded graph replay requires position_ids")
        if position_ids is not None:
            self.load_inputs(
                input_ids=input_ids,
                position_ids=position_ids,
                pixel_values=pixel_values,
                mrope_span=mrope_span,
            )
        else:
            if input_ids.shape != self._input_ids.shape:
                raise ValueError("input_ids shape changed; recapture is required")
            if pixel_values.shape != self._pixel_values.shape:
                raise ValueError("pixel_values shape changed; recapture is required")
            self._input_ids.copy_(input_ids)
            self._pixel_values.copy_(pixel_values)
        self._set_epoch_positions()

    @property
    def session(self) -> Any:
        """Episode-scoped eviction session."""
        return self._session

    @property
    def graph_lifecycle(self) -> GraphLifecycle:
        """Graph capture identity and validity."""
        return self._lifecycle

    def _set_epoch_positions(self) -> None:
        self._session.require_active()
        start = self._session.positions.preserved_end
        self._position_ids.copy_(self._relative_position_ids + start)
        decode_start = start + self._prefix_mrope_span
        positions = (
            torch.arange(
                decode_start,
                decode_start + self._action_token_count,
                dtype=torch.long,
                device=self._decode_positions.device,
            )
            .view(1, 1, -1)
            .repeat(3, 1, 1)
        )
        self._decode_positions.copy_(positions)
        tail_start = decode_start + self._action_token_count - 1
        tail_positions = (
            torch.arange(
                tail_start,
                tail_start + self._action_tail.numel(),
                dtype=torch.long,
                device=self._action_tail_positions.device,
            )
            .view(1, 1, -1)
            .repeat(3, 1, 1)
        )
        self._action_tail_positions.copy_(tail_positions)

    def set_temperatures(self, *, text_temperature: float, action_temperature: float | torch.Tensor) -> None:
        """Update captured sampling inputs between turns without resetting KV state."""
        if not self._dynamic_temperatures:
            raise RuntimeError("Runner was not created with dynamic temperatures")
        if not math.isfinite(text_temperature) or text_temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        if isinstance(action_temperature, torch.Tensor):
            if action_temperature.shape != () or action_temperature.dtype != torch.float32:
                raise ValueError("action temperature must be a scalar float32 tensor")
            torch._assert_async(
                torch.isfinite(action_temperature) & (action_temperature >= 0),
                "temperature must be finite and nonnegative",
            )
        elif not math.isfinite(action_temperature) or action_temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        self._text_temperature.fill_(text_temperature)
        if isinstance(action_temperature, torch.Tensor):
            self._action_temperature.copy_(action_temperature)
        else:
            self._action_temperature.fill_(action_temperature)

    def _forward(self):
        if self._previous_action_token_ids is not None:
            self._action_repeat_triggered.zero_()
        prefix = self._prefix_forward()
        output = self.model.eviction_decode_from_hidden(
            self._session,
            initial_hidden_states=prefix.hidden_states,
            allowed_token_ids_per_slot=self._schedule,
            decode_position_ids=self._decode_positions,
            temperature=self._action_temperature,
            top_k=self._action_top_k,
            **({"record_gripper_diagnostics": True} if self._record_gripper_diagnostics else {}),
            **self._action_repeat_kwargs(),
            **self._action_ready_kwargs(),
            append_final_token=False,
        )
        self._retain_gripper_diagnostics(output)
        self._append_action_tail(output.token_ids)
        return output

    def set_previous_action_tokens(
        self, token_ids: torch.Tensor | None, *, repeat_slot: torch.Tensor | None = None
    ) -> None:
        """Update the fixed-address constraint input without changing graph history."""
        if self._previous_action_token_ids is None:
            raise RuntimeError("action repetition prevention is disabled")
        if token_ids is None:
            self._previous_action_token_ids.fill_(-1)
        else:
            if token_ids.shape != self._previous_action_token_ids.shape or token_ids.dtype != torch.long:
                raise ValueError("previous action tokens must be an int64 tensor matching the action schedule")
            self._previous_action_token_ids.copy_(token_ids)
        if repeat_slot is None:
            self._action_repeat_slot.fill_(len(self._schedule) - 1)
        else:
            if repeat_slot.shape != () or repeat_slot.dtype != torch.long:
                raise ValueError("action repetition slot must be a scalar int64 tensor")
            torch._assert_async(
                (repeat_slot >= 0) & (repeat_slot < len(self._schedule)),
                "action repetition slot is outside the schedule",
            )
            self._action_repeat_slot.copy_(repeat_slot)

    def next_action_repeat_slot(self) -> torch.Tensor:
        """Move earlier after intervention and back off one slot after natural recovery."""
        if self._previous_action_token_ids is None:
            raise RuntimeError("action repetition prevention is disabled")
        return torch.where(
            self._action_repeat_triggered,
            (self._action_repeat_slot - 1).clamp_min(0),
            (self._action_repeat_slot + 1).clamp_max(len(self._schedule) - 1),
        )

    @property
    def action_repeat_triggered(self) -> torch.Tensor:
        """Return the latest replay's attempted-repeat flag before token replacement."""
        if self._previous_action_token_ids is None:
            raise RuntimeError("action repetition prevention is disabled")
        return self._action_repeat_triggered

    def _action_repeat_kwargs(self) -> dict[str, torch.Tensor]:
        if self._previous_action_token_ids is None:
            return {}
        return {
            "previous_action_token_ids": self._previous_action_token_ids,
            "action_repeat_slot": self._action_repeat_slot,
            "action_repeat_triggered": self._action_repeat_triggered,
        }

    def _guard_first_action_token(self, token_id: torch.Tensor, route: Any) -> torch.Tensor:
        """Constrain the first action code without changing text or terminal routing."""
        if self._previous_action_token_ids is None:
            return token_id
        self._action_repeat_triggered.zero_()
        return _select_guarded_action_token(
            route.scores.index_select(-1, self._first_action_route_indices),
            self._first_action_ids,
            [],
            self._previous_action_token_ids,
            self._action_repeat_slot,
            self._action_repeat_triggered,
            0.0,
            0,
            candidate_token=token_id,
        ).reshape(())

    def _action_ready_kwargs(self) -> dict[str, Any]:
        if self._action_ready_event is None:
            return {}
        return {"on_tokens_selected": self._record_action_ready}

    def _record_action_ready(self, token_ids: torch.Tensor) -> None:
        self._action_ready_tokens.copy_(token_ids)
        self._action_ready_event.record()

    def _publish_ready_action(self, callback: Callable[[tuple[int, ...]], None]) -> None:
        self._action_ready_event.synchronize()
        # Host copies and physical action decoding can overlap the remaining
        # model appends; the caller still waits for the graph before committing.
        with torch.cuda.stream(self._action_ready_stream):
            callback(tuple(self._action_ready_tokens.tolist()))

    def _retain_gripper_diagnostics(self, output) -> None:
        # Capture refreshes these small output buffers on replay. No extra
        # LM-head projection, RNG draw, or host copy inside the graph.
        if not self._record_gripper_diagnostics:
            return
        if len(self._schedule) != 14 or any(len(slot) != 512 for slot in self._schedule[-2:]):
            raise ValueError("Gripper diagnostics require the XDOF 14-slot/512-code schedule")
        scores = output.slot_scores[-2:]
        retained = output.gripper_retained_indices
        if len(retained) != 2:
            raise ValueError("Gripper diagnostics require both exact sampler masks")
        self.gripper_diagnostic_tensors = (
            torch.stack([s.reshape(-1) for s in scores]),
            torch.stack([indices.reshape(-1) for indices in retained]),
        )

    def _prefix_forward(self):
        self._session.prepare_graph_prefix(
            prefix_token_count=self._valid_input_tokens if self._padded_prefix else self._logical_input_tokens,
            device=self._input_ids.device,
        )
        inputs_embeds = self.model.text_embedding_layer(self._input_ids)
        if self._image_indices.numel():
            # The vision tower is shared by runners; select this runner's grid state before using it.
            activate_fixed_grid_vision(self.model, self._vision_grid_key)
            image_embeds = self.model.mm_encoder.encode_batched(
                self._pixel_values,
                self._grid,
            )
            inputs_embeds = inputs_embeds.index_copy(
                0,
                self._image_indices,
                image_embeds.to(inputs_embeds.dtype),
            )
        prefix = self.model.eviction_append(
            self._session,
            inputs_embeds=inputs_embeds,
            position_ids=self._position_ids,
            mrope_span=self._prefix_mrope_span,
            execution_token_count=self._input_ids.numel(),
            logical_token_count=self._logical_input_tokens,
            valid_token_count=self._valid_input_tokens if self._padded_prefix else None,
        )
        return prefix

    def _append_action_tail(self, action_token_ids: torch.Tensor) -> None:
        self._action_tail[:1].copy_(action_token_ids[-1:])
        self.model.eviction_append(
            self._session,
            input_ids=self._action_tail,
            position_ids=self._action_tail_positions,
            mrope_span=self._action_tail.numel(),
        )

    def _route_forward(self):
        prefix = self._prefix_forward()
        route_ids = self._routing_cfg.first_token_ids
        route = self.model.eviction_route_from_hidden(
            initial_hidden_states=prefix.hidden_states,
            allowed_first_token_ids=route_ids,
        )
        route.token_id.copy_(self._guard_first_action_token(route.token_id, route))
        return route

    def _action_from_route_forward(self):
        output = self.model.eviction_decode_action_from_first(
            self._session,
            first_token_id=self._route_output.token_id,
            allowed_token_ids_per_slot=self._schedule,
            decode_position_ids=self._decode_positions,
            temperature=self._action_temperature,
            top_k=self._action_top_k,
            **({"record_gripper_diagnostics": True} if self._record_gripper_diagnostics else {}),
            **self._action_repeat_kwargs(),
            **self._action_ready_kwargs(),
            append_final_token=False,
        )
        self._retain_gripper_diagnostics(output)
        self._append_action_tail(output.token_ids)
        return output

    def _speculative_action_forward(self) -> _SpeculativeMixedGraphOutput:
        prefix = self._prefix_forward()
        route_ids = self._routing_cfg.first_token_ids
        route = self.model.eviction_route_from_hidden(
            initial_hidden_states=prefix.hidden_states,
            allowed_first_token_ids=route_ids,
        )
        selected = torch.where(
            self._route_override >= 0,
            self._route_override,
            route.token_id,
        )
        selected = self._guard_first_action_token(selected, route)
        action = self.model.eviction_decode_action_from_first(
            self._session,
            first_token_id=selected,
            allowed_token_ids_per_slot=self._schedule,
            decode_position_ids=self._decode_positions,
            temperature=self._action_temperature,
            top_k=self._action_top_k,
            **({"record_gripper_diagnostics": True} if self._record_gripper_diagnostics else {}),
            **self._action_repeat_kwargs(),
            **self._action_ready_kwargs(),
            append_final_token=False,
        )
        self._retain_gripper_diagnostics(action)
        self._append_action_tail(action.token_ids)
        return _SpeculativeMixedGraphOutput(
            route_token_id=selected,
            action_token_ids=action.token_ids,
        )

    def _override_route_token(self, token_id: int | None) -> None:
        if token_id is None:
            return
        if self._task_done_token_id is not None and int(self._route_output.token_id) == self._task_done_token_id:
            return
        self._set_route_token(token_id)

    def _set_route_token(self, token_id: int) -> None:
        """Set the validated route used by disposable graph preparation."""
        self._routing_cfg.route(token_id)
        selected = torch.tensor(
            token_id,
            dtype=self._route_output.token_id.dtype,
            device=self._route_output.token_id.device,
        )
        self._route_output.token_id.copy_(self._guard_first_action_token(selected, self._route_output))

    def _set_route_override(self, token_id: int | None) -> None:
        if token_id is not None:
            self._routing_cfg.route(token_id)
        self._route_override.fill_(-1 if token_id is None else token_id)

    def _decode_text_graph(
        self,
        *,
        first_token_id: torch.Tensor,
        target_new_tokens: int | None,
        on_text_token: Callable[[int], None] | None = None,
    ) -> torch.Tensor:
        self._session.require_active()
        if target_new_tokens is not None and not (2 <= target_new_tokens <= self._max_text_tokens):
            raise ValueError("target_new_tokens must be within [2, max_text_tokens]")
        if self._task_done_token_id is not None and int(first_token_id) == self._task_done_token_id:
            self._session.mark_task_done(self._task_done_token_id)
            if on_text_token is not None:
                on_text_token(self._task_done_token_id)
            return first_token_id.reshape(1).detach().clone()
        required_capacity = (
            self._session.attention_cache.preserved_tokens
            + self._session.attention_cache.transient_tokens
            + self._max_text_tokens
            + len(self._text_trailing_token_ids)
        )
        if required_capacity > self._text_graph_capacity:
            raise RuntimeError(
                f"text graph requires {required_capacity} K/V tokens, capacity is {self._text_graph_capacity}"
            )
        # Optional drafter hooks; sessions without them (test fakes, plain serving) skip observation.
        drafter = getattr(self._session, "text_drafter", None)
        if drafter is not None and target_new_tokens is None:
            return self._decode_text_speculative(drafter, first_token_id=first_token_id, on_text_token=on_text_token)
        observer = getattr(self._session, "text_turn_observer", None)
        tap = getattr(self._session, "feature_tap", None)
        if observer is not None:
            tap.prefix.ingest(
                self._session,
                self._input_ids[: self._logical_input_tokens],
                start=self._session.attention_cache.preserved_tokens,
            )
        next_ids = self._text_decoder_graph.append(first_token_id)
        if observer is not None:
            observer.append_text_rows(
                first_token_id.reshape(1), tap, generated=True, next_token_scores=self._text_decoder_graph.full_scores
            )

        generated = [first_token_id.reshape(())]
        if on_text_token is not None:
            on_text_token(int(first_token_id))
        while len(generated) < self._max_text_tokens:
            selected = next_ids[0].detach().clone()
            selected_id = int(selected)
            terminal = selected_id == self._task_done_token_id
            if not terminal and target_new_tokens is not None and len(generated) + 1 == target_new_tokens:
                selected = torch.tensor(
                    self._text_stop_token_id,
                    dtype=torch.long,
                    device=first_token_id.device,
                )
                selected_id = self._text_stop_token_id
            elif not terminal and target_new_tokens is not None and selected_id == self._text_stop_token_id:
                selected = next_ids[1].detach().clone()
                selected_id = int(selected)
            terminal = selected_id == self._task_done_token_id
            if terminal:
                self._session.mark_task_done(self._task_done_token_id)
            else:
                next_ids = self._text_decoder_graph.append(selected)
                if observer is not None:
                    observer.append_text_rows(
                        selected.reshape(1),
                        tap,
                        generated=True,
                        next_token_scores=self._text_decoder_graph.full_scores,
                    )
            generated.append(selected.reshape(()))
            if on_text_token is not None:
                on_text_token(selected_id)
            if terminal or selected_id == self._text_stop_token_id:
                break
        else:
            self._text_decoder_graph.disable()
            raise RuntimeError(
                f"text decode reached max_text_tokens={self._max_text_tokens} "
                f"without emitting stop token {self._text_stop_token_id}"
            )

        if self._session.state.task_done_token_id is None:
            for trailing_token_id in self._text_trailing_token_ids:
                trailing = torch.tensor(
                    trailing_token_id,
                    dtype=torch.long,
                    device=first_token_id.device,
                )
                self._text_decoder_graph.append(trailing)
                if observer is not None:
                    observer.append_text_rows(trailing.reshape(1), tap, generated=False)
        self._text_decoder_graph.disable()
        if observer is not None:
            observer.end_text_turn(task_done=self._session.state.task_done_token_id is not None)
        return torch.stack(generated)

    def _decode_text_speculative(
        self,
        drafter: Any,
        *,
        first_token_id: torch.Tensor,
        on_text_token: Callable[[int], None] | None,
    ) -> torch.Tensor:
        """Decode a text turn by drafting blocks and verifying each in one captured target append.

        The drafter's context is the target's kept stream: every preserved row before this turn, then this turn's
        prefix rows (still in the feature tap), then each verify's kept rows. Acceptance implements speculative
        sampling against the target distributions computed during verification. Batched verification and
        ordinary decoding can round differently.
        """
        session = self._session
        cache = session.attention_cache
        session.feature_tap.prefix.ingest(
            session, self._input_ids[: self._logical_input_tokens], start=cache.preserved_tokens
        )
        graph = drafter.verify_graph(
            self.model,
            session,
            lm_head=self.model.llm.lm_head.weight,
            top_k=self._text_top_k,
            vocabulary_limit=self._text_vocabulary_size,
            keep_token_id=self._task_done_token_id if self._text_vocabulary_size is not None else None,
            excluded_token_id=self._text_excluded_token_id,
            stop_token_id=self._text_stop_token_id,
            task_done_token_id=self._task_done_token_id,
            trailing_token_ids=self._text_trailing_token_ids,
        )
        self._dflash_verify_graph = graph
        block = drafter.config.block_size
        stop_id, done_id = self._text_stop_token_id, self._task_done_token_id
        drafter.anchor_token.copy_(first_token_id.reshape(()))
        drafter.anchor_row.fill_(drafter.rows)
        generated = [int(first_token_id)]
        if on_text_token is not None:
            on_text_token(generated[0])
        finished = None
        if drafter.rows + block + 2 > min(drafter.capacity_rows, self._text_graph_capacity):
            raise RuntimeError(f"speculative text decode exceeds the drafter/K/V capacity at row {drafter.rows}")
        graph.launch(self._text_temperature)
        while finished is None:
            accepted, kept, next_token, finish, *drafts = graph.collect()
            drafter.stats.record(accepted=accepted, block=block)
            if finish == graph.FINISH_STOP_COMPLETE:
                new_tokens, finished = drafts[: kept - 1 - len(self._text_trailing_token_ids)], "complete"
            elif finish == graph.FINISH_STOP:
                new_tokens, finished = drafts[: kept - 1], "stop"
            elif finish == graph.FINISH_DONE:
                new_tokens, finished = drafts[:kept], "done"
            else:
                new_tokens = drafts[:accepted] + [next_token]
                if next_token == done_id:
                    finished = "done"
                elif next_token == stop_id:
                    # The resampled stop token is not in the K/V yet; it joins the trailing tokens' append.
                    finished = "stop_pending"
            generated.extend(new_tokens)
            if finished is None:
                if len(generated) >= self._max_text_tokens:
                    raise RuntimeError(
                        f"text decode reached max_text_tokens={self._max_text_tokens} "
                        f"without emitting stop token {stop_id}"
                    )
                if drafter.rows + block + 2 > min(drafter.capacity_rows, self._text_graph_capacity):
                    raise RuntimeError(
                        f"speculative text decode exceeds the drafter/K/V capacity at row {drafter.rows}"
                    )
                # The next block runs on the GPU while this one's tokens stream to the host callbacks.
                graph.launch()
            if on_text_token is not None:
                for token_id in new_tokens:
                    on_text_token(token_id)
        if finished == "done":
            session.mark_task_done(done_id)
        elif finished != "complete":
            tail = ([stop_id] if finished == "stop_pending" else []) + list(self._text_trailing_token_ids)
            for token_id in tail:
                # Single-token text graph: the same replay plain decoding uses for these rows.
                self._text_decoder_graph.append(torch.tensor(token_id, dtype=torch.long, device=first_token_id.device))
                drafter.ingest(drafter.rows, session.feature_tap.features(1))
            self._text_decoder_graph.disable()
        return torch.tensor(generated, dtype=torch.long, device=first_token_id.device)

    def warm(self) -> None:
        """Warm layer kernels and shared static caches on a disposable session."""
        original = self._session
        self._session = self.model.open_eviction_session(
            recurrent=True,
            transactional=False,
        )
        try:
            turn_tokens = self._input_ids.numel() + self._action_token_count + len(self._action_trailing_token_ids)
            self._session.require_kv_capacity(turn_tokens)
            if self._input_ids.is_cuda:
                # Warm the same paged-storage kernels the captured graphs use.
                self._session.allocate_attention_storage(turn_tokens, max_sequence_tokens=self._text_graph_capacity)
            self._set_epoch_positions()
            if self._routing_cfg is not None:
                self._route_output = self._route_forward()
                # Run the routed action decode eagerly too: Triton kernels first
                # specialized during graph capture invalidate the capture.
                self._set_route_token(int(self._schedule[0][0]))
                self._action_from_route_forward()
                self._session.finish_turn("evict")
                self._set_epoch_positions()
            self._forward()
            torch.cuda.synchronize()
        finally:
            self._session = original
            self._route_output = None

    def prime_preserved_prefix(self) -> None:
        """Append one persistent visual prefix before capturing acted-step replay."""
        if self._graph is not None:
            raise RuntimeError("persistent prefix must be primed before capture")
        self._set_epoch_positions()
        self._prefix_forward()
        self._session.finish_turn("preserve")
        torch.cuda.synchronize()

    def capture(self) -> GraphRunResult:
        """Capture the first real acted step and return its action IDs."""
        self._session.require_active()
        if self._routing_cfg is not None:
            raise RuntimeError("capture_mixed() is required when routing_cfg is configured")
        if self._graph is not None:
            raise RuntimeError("graph is already captured")
        if self._session.state.turn_tokens:
            raise RuntimeError("cannot capture an action graph while a turn is open")
        self._set_epoch_positions()
        self._prepare_capture()
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._output = self._forward()
        self._graph.replay()
        self._lifecycle.captured()
        torch.cuda.synchronize()
        self._session.finish_turn("evict")
        return GraphRunResult(token_ids=self._output.token_ids.detach().clone())

    def capture_mixed(
        self,
        *,
        route_token_override: int | None = None,
        target_text_tokens: int | None = None,
        on_route: Callable[[TurnKind, int], None] | None = None,
        on_text_token: Callable[[int], None] | None = None,
        on_action_ready: Callable[[tuple[int, ...]], None] | None = None,
    ) -> MixedTurnRunResult:
        """Capture a routed prefix and execute its first real assistant turn."""
        self._session.require_active()
        if self._routing_cfg is None:
            raise RuntimeError("capture() is required when routing_cfg is not configured")
        if self._route_graph is not None:
            raise RuntimeError("mixed-turn graph is already captured")
        if self._session.state.turn_tokens:
            raise RuntimeError("cannot capture a mixed-turn graph while a turn is open")

        self._session.require_kv_capacity(
            self._session.attention_cache.preserved_tokens
            + self._input_ids.numel()
            + self._action_token_count
            + len(self._action_trailing_token_ids)
        )
        self._set_epoch_positions()
        self._prepare_capture()
        self._route_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._route_graph):
            self._route_output = self._route_forward()
        self._route_graph.replay()
        torch.cuda.synchronize()
        self._override_route_token(route_token_override)
        kind = self._routing_cfg.route(int(self._route_output.token_id))
        self._lifecycle.captured()
        if self._task_done_token_id is not None and int(self._route_output.token_id) == self._task_done_token_id:
            return self._finish_terminal_route(self._route_output.token_id, on_route)
        if on_route is not None:
            on_route(kind, int(self._route_output.token_id))

        if kind is TurnKind.ACTION:
            self._action_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._action_graph):
                self._action_output = self._action_from_route_forward()
            self._session.reset_graph_write_index_to_prefix_end()
            self._action_graph.replay()
            if on_action_ready is not None:
                self._publish_ready_action(on_action_ready)
            torch.cuda.synchronize()
            self._session.finish_turn("evict")
            return MixedTurnRunResult(
                kind=kind,
                token_ids=self._action_output.token_ids.detach().clone(),
            )

        token_ids = self._decode_text_graph(
            first_token_id=self._route_output.token_id,
            target_new_tokens=target_text_tokens,
            on_text_token=on_text_token,
        )
        self._session.finish_turn("preserve")
        token_ids = token_ids.detach().clone()
        self._after_preserve()
        return MixedTurnRunResult(kind=kind, token_ids=token_ids)

    def _finish_terminal_route(
        self,
        token_id: torch.Tensor,
        on_route: Callable[[TurnKind, int], None] | None,
    ) -> MixedTurnRunResult:
        self._session.mark_task_done(int(token_id))
        if on_route is not None:
            on_route(TurnKind.TEXT, int(token_id))
        self._session.finish_turn("preserve")
        token_ids = token_id.reshape(1).detach().clone()
        self._after_preserve()
        return MixedTurnRunResult(kind=TurnKind.TEXT, token_ids=token_ids)

    def prepare_mixed_graph(self, *, route_token_override: int) -> GraphRunResult:
        """Capture ordinary route and action graphs without consuming live state."""
        if self._routing_cfg is None:
            raise RuntimeError("prepare_mixed_graph() requires routing_cfg")
        if self._routing_cfg.route(route_token_override) is not TurnKind.ACTION:
            raise ValueError("prepare_mixed_graph() requires an action-route token")
        if self._route_graph is not None or self._action_graph is not None:
            raise RuntimeError("prepare_mixed_graph() requires invalidated route and action graphs")
        max_turn_tokens = self._input_ids.numel() + self._action_token_count + len(self._action_trailing_token_ids)
        snapshot = self._session.snapshot_for_graph_capture(
            max_turn_tokens=max_turn_tokens,
        )
        try:
            self._set_epoch_positions()
            self._prepare_capture()
            self._route_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._route_graph):
                self._route_output = self._route_forward()
            self._route_graph.replay()
            torch.cuda.synchronize()
            self._set_route_token(route_token_override)
            self._action_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._action_graph):
                self._action_output = self._action_from_route_forward()
            self._session.reset_graph_write_index_to_prefix_end()
            self._action_graph.replay()
            torch.cuda.synchronize()
            self._session.finish_turn("evict")
            self._lifecycle.captured()
        finally:
            self._session.restore_after_graph_capture(snapshot)
        return GraphRunResult(
            token_ids=self._action_output.token_ids.detach().clone(),
        )

    def prepare_action_graph(self, *, route_token_override: int) -> GraphRunResult:
        """Capture the next action graphs without consuming live session state."""
        if self._routing_cfg is None:
            raise RuntimeError("prepare_action_graph() requires routing_cfg")
        if self._task_done_token_id is not None:
            raise ValueError("task_done requires prepare_mixed_graph() to stop before action decoding")
        if self._routing_cfg.route(route_token_override) is not TurnKind.ACTION:
            raise ValueError("prepare_action_graph() requires an action-route token")
        max_turn_tokens = self._input_ids.numel() + self._action_token_count + len(self._action_trailing_token_ids)
        snapshot = self._session.snapshot_for_graph_capture(
            max_turn_tokens=max_turn_tokens,
        )
        self._gdn_graph_backup = self._session.make_gdn_graph_backup()
        try:
            self._set_epoch_positions()
            self._set_route_override(route_token_override)
            self._prepare_capture()
            self._speculative_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._speculative_graph):
                self._speculative_output = self._speculative_action_forward()
            self._speculative_graph.replay()
            torch.cuda.synchronize()
            self._session.finish_turn("evict")
            self._lifecycle.captured()
        finally:
            self._session.restore_after_graph_capture(snapshot)
        self._backup_physical_tokens = snapshot.physical_tokens
        kind = self._routing_cfg.route(int(self._speculative_output.route_token_id))
        if kind is not TurnKind.ACTION:
            raise RuntimeError("prepared graph did not execute the action route")
        return GraphRunResult(
            token_ids=self._speculative_output.action_token_ids.detach().clone(),
        )

    def prepare_action_only_graph(self) -> GraphRunResult:
        """Capture a fixed action graph without consuming live session state."""
        if self._routing_cfg is not None:
            raise RuntimeError("action-only preparation requires routing_cfg=None")
        max_turn_tokens = self._input_ids.numel() + self._action_token_count + len(self._action_trailing_token_ids)
        snapshot = self._session.snapshot_for_graph_capture(
            max_turn_tokens=max_turn_tokens,
        )
        try:
            self._set_epoch_positions()
            self._prepare_capture()
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph):
                self._output = self._forward()
            self._graph.replay()
            torch.cuda.synchronize()
            self._session.finish_turn("evict")
            self._lifecycle.captured()
        finally:
            self._session.restore_after_graph_capture(snapshot)
        return GraphRunResult(token_ids=self._output.token_ids.detach().clone())

    @property
    def action_stabilization_replays(self) -> int | None:
        """Return how many identical-state replays were needed to stabilize."""
        return self._action_stabilization_replays

    def stabilize_action_only_graph(
        self,
        *,
        minimum_replays: int = 8,
        maximum_replays: int = 32,
    ) -> GraphRunResult:
        """Replay a captured action graph from identical state until kernels are hot."""
        if self._dynamic_temperatures or self._action_temperature != 0:
            raise ValueError("Identical-token graph stabilization requires temperature=0")
        if minimum_replays < 2:
            raise ValueError("minimum_replays must be at least 2")
        if maximum_replays < minimum_replays:
            raise ValueError("maximum_replays must be at least minimum_replays")
        if self._graph is None or self._output is None or self._routing_cfg is not None:
            raise RuntimeError("prepare_action_only_graph() must run before stabilization")
        max_turn_tokens = self._input_ids.numel() + self._action_token_count + len(self._action_trailing_token_ids)
        snapshot = self._session.snapshot_for_graph_capture(
            max_turn_tokens=max_turn_tokens,
        )
        self._action_stabilization_replays = None
        outputs = []
        try:
            for replay_index in range(maximum_replays):
                self._graph.replay()
                torch.cuda.synchronize()
                outputs.append(self._output.token_ids.detach().clone())
                self._session.restore_after_graph_capture(snapshot)
                if replay_index + 1 >= minimum_replays and torch.equal(outputs[-1], outputs[-2]):
                    self._action_stabilization_replays = replay_index + 1
                    break
        finally:
            self._session.restore_after_graph_capture(snapshot)
        if self._action_stabilization_replays is None:
            raise RuntimeError(f"action graph did not stabilize after {maximum_replays} identical-state replays")
        return GraphRunResult(token_ids=outputs[-1])

    def refresh_speculation_backup(self) -> None:
        """Queue the next pre-turn recurrent backup outside action latency."""
        if self._gdn_graph_backup is None:
            raise RuntimeError("prepare_action_graph() must run before refreshing its backup")
        self._session.copy_gdn_to_graph_backup(self._gdn_graph_backup)
        self._backup_physical_tokens = self._session.state.physical_tokens

    def replay_prepared_action(
        self,
        *,
        input_ids: torch.Tensor,
        pixel_values: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        mrope_span: int | None = None,
        action_first_token_id: int | None = None,
    ) -> GraphRunResult:
        """Replay a prepared graph when the caller has already selected action."""
        self._session.require_active()
        if self._graph is not None and self._routing_cfg is None:
            self._lifecycle.require_valid()
            if self._action_stabilization_replays is None:
                raise RuntimeError("stabilize_action_only_graph() must run before replay")
            self._prepare_replay_inputs(input_ids, pixel_values, position_ids, mrope_span)
            token_count = self._turn_token_count()
            mrope_span = self._turn_mrope_span()
            self._session.validate_graph_replay(
                token_count=token_count,
                mrope_span=mrope_span,
                physical_token_count=self._physical_turn_tokens(token_count),
            )
            self._graph.replay()
            torch.cuda.synchronize()
            self._session.record_graph_replay(
                token_count=token_count,
                mrope_span=mrope_span,
            )
            self._session.finish_turn("evict")
            return GraphRunResult(token_ids=self._output.token_ids.detach().clone())

        if self._speculative_graph is None or self._speculative_output is None:
            raise RuntimeError("prepare_action_graph() must run before replay")
        if action_first_token_id is None:
            raise ValueError("routed prepared action requires action_first_token_id")
        if self._routing_cfg.route(action_first_token_id) is not TurnKind.ACTION:
            raise ValueError("action_first_token_id does not select the action route")
        if input_ids.numel() > self._input_capacity:
            raise ValueError("input_ids exceed the prepared graph capacity")

        self._lifecycle.require_valid()
        self._prepare_replay_inputs(input_ids, pixel_values, position_ids, mrope_span)
        action_tokens = self._action_token_count + len(self._action_trailing_token_ids)
        self._session.validate_graph_replay(
            token_count=self._logical_input_tokens + action_tokens,
            mrope_span=self._prefix_mrope_span + action_tokens,
            physical_token_count=self._physical_turn_tokens(self._logical_input_tokens + action_tokens),
        )
        self._set_route_override(action_first_token_id)
        self._speculative_graph.replay()
        torch.cuda.synchronize()
        kind = self._routing_cfg.route(int(self._speculative_output.route_token_id))
        if kind is not TurnKind.ACTION:
            raise RuntimeError("prepared action graph selected text")
        self._session.record_graph_replay(
            token_count=self._logical_input_tokens + action_tokens,
            mrope_span=self._prefix_mrope_span + action_tokens,
        )
        self._session.finish_turn("evict")
        return GraphRunResult(
            token_ids=self._speculative_output.action_token_ids.detach().clone(),
        )

    def replay(
        self,
        *,
        input_ids: torch.Tensor,
        pixel_values: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        mrope_span: int | None = None,
    ) -> GraphRunResult:
        """Replay one fixed-shape acted step with updated token and image data."""
        self._session.require_active()
        if self._graph is None or self._output is None:
            raise RuntimeError("capture() must run before replay()")
        self._lifecycle.require_valid()
        self._prepare_replay_inputs(input_ids, pixel_values, position_ids, mrope_span)
        token_count = self._turn_token_count()
        mrope_span = self._turn_mrope_span()
        self._session.validate_graph_replay(
            token_count=token_count,
            mrope_span=mrope_span,
            physical_token_count=self._physical_turn_tokens(token_count),
        )
        self._graph.replay()
        torch.cuda.synchronize()
        self._session.record_graph_replay(
            token_count=token_count,
            mrope_span=mrope_span,
        )
        self._session.finish_turn("evict")
        return GraphRunResult(token_ids=self._output.token_ids.detach().clone())

    def _physical_turn_tokens(self, logical_turn_tokens: int) -> int:
        """K/V rows a replay writes: a padded prefix writes its whole fixed capacity, not just the live rows."""
        if not self._padded_prefix:
            return logical_turn_tokens
        return logical_turn_tokens - self._logical_input_tokens + self._input_capacity

    def replay_mixed(
        self,
        *,
        input_ids: torch.Tensor,
        pixel_values: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        mrope_span: int | None = None,
        route_token_override: int | None = None,
        target_text_tokens: int | None = None,
        on_route: Callable[[TurnKind, int], None] | None = None,
        on_text_token: Callable[[int], None] | None = None,
        on_action_ready: Callable[[tuple[int, ...]], None] | None = None,
    ) -> MixedTurnRunResult:
        """Replay one routed step and preserve text or evict the action turn."""
        self._session.require_active()
        if self._routing_cfg is None:
            raise RuntimeError("replay() is required when routing_cfg is not configured")
        if self._speculative_graph is None and (self._route_graph is None or self._route_output is None):
            raise RuntimeError("capture_mixed() must run before replay_mixed()")
        self._lifecycle.require_valid()
        self._prepare_replay_inputs(input_ids, pixel_values, position_ids, mrope_span)

        action_tokens = self._action_token_count + len(self._action_trailing_token_ids)
        self._session.validate_graph_replay(
            token_count=self._logical_input_tokens + action_tokens,
            mrope_span=self._prefix_mrope_span + action_tokens,
            physical_token_count=self._physical_turn_tokens(self._logical_input_tokens + action_tokens),
        )
        if self._speculative_graph is not None:
            if self._backup_physical_tokens != self._session.state.physical_tokens:
                raise RuntimeError(
                    "speculative GDN backup is stale; refresh_speculation_backup() must run after every accepted action"
                )
            self._set_route_override(route_token_override)
            self._speculative_graph.replay()
            if on_action_ready is not None:

                def publish_if_action(token_ids: tuple[int, ...]) -> None:
                    nonlocal kind
                    kind = self._routing_cfg.route(token_ids[0])
                    if on_route is not None:
                        on_route(kind, token_ids[0])
                    if kind is TurnKind.ACTION:
                        on_action_ready(token_ids)

                self._publish_ready_action(publish_if_action)
                torch.cuda.synchronize()
            else:
                torch.cuda.synchronize()
                kind = self._routing_cfg.route(int(self._speculative_output.route_token_id))
                if on_route is not None:
                    on_route(kind, int(self._speculative_output.route_token_id))
            if kind is TurnKind.ACTION:
                self._session.record_graph_replay(
                    token_count=self._logical_input_tokens + action_tokens,
                    mrope_span=self._prefix_mrope_span + action_tokens,
                )
                self._session.finish_turn("evict")
                self._backup_physical_tokens = None
                return MixedTurnRunResult(
                    kind=kind,
                    token_ids=self._speculative_output.action_token_ids.detach().clone(),
                )

            self._session.restore_gdn_from_graph_backup(self._gdn_graph_backup)
            torch.cuda.synchronize()
            self._set_epoch_positions()
            self._prefix_forward()
            token_ids = self._decode_text_graph(
                first_token_id=self._speculative_output.route_token_id,
                target_new_tokens=target_text_tokens,
                on_text_token=on_text_token,
            )
            self._session.finish_turn("preserve")
            token_ids = token_ids.detach().clone()
            self._after_preserve()
            return MixedTurnRunResult(kind=kind, token_ids=token_ids)

        self._route_graph.replay()
        torch.cuda.synchronize()
        self._override_route_token(route_token_override)
        kind = self._routing_cfg.route(int(self._route_output.token_id))
        if self._task_done_token_id is not None and int(self._route_output.token_id) == self._task_done_token_id:
            self._session.record_graph_replay(
                token_count=self._logical_input_tokens,
                mrope_span=self._prefix_mrope_span,
            )
            return self._finish_terminal_route(self._route_output.token_id, on_route)
        if on_route is not None:
            on_route(kind, int(self._route_output.token_id))

        if kind is TurnKind.ACTION:
            if self._action_graph is None or self._action_output is None:
                raise RuntimeError("the current capture has no action continuation graph")
            self._action_graph.replay()
            if on_action_ready is not None:
                self._publish_ready_action(on_action_ready)
            torch.cuda.synchronize()
            self._session.record_graph_replay(
                token_count=self._logical_input_tokens + action_tokens,
                mrope_span=self._prefix_mrope_span + action_tokens,
            )
            self._session.finish_turn("evict")
            return MixedTurnRunResult(
                kind=kind,
                token_ids=self._action_output.token_ids.detach().clone(),
            )

        self._session.record_graph_replay(
            token_count=self._logical_input_tokens,
            mrope_span=self._prefix_mrope_span,
        )
        token_ids = self._decode_text_graph(
            first_token_id=self._route_output.token_id,
            target_new_tokens=target_text_tokens,
            on_text_token=on_text_token,
        )
        self._session.finish_turn("preserve")
        token_ids = token_ids.detach().clone()
        self._after_preserve()
        return MixedTurnRunResult(kind=kind, token_ids=token_ids)

    def _after_preserve(self) -> None:
        """Keep cursor-addressed graphs; drop the speculative graph whose GDN backup is now stale."""
        self._speculative_graph = None
        self._speculative_output = None
        self._gdn_graph_backup = None
        self._backup_physical_tokens = None
        if self._route_graph is None:
            self._lifecycle.invalidate()

    def _prepare_capture(self) -> None:
        """Record the K/V storage generation that the next captured graphs rely on."""
        self._lifecycle.storage_generation = self._session.attention_storage_generation

    def refresh_graph_validity(self) -> bool:
        """Invalidate graphs whose K/V storage moved since capture."""
        lifecycle = self._lifecycle
        if lifecycle.valid and lifecycle.storage_generation != self._session.attention_storage_generation:
            self.invalidate_graphs()
        return lifecycle.valid

    def has_reusable_mixed_graphs(self) -> bool:
        """Whether valid route and action graphs can serve the next turn without capture."""
        return self.refresh_graph_validity() and self._route_graph is not None and self._action_graph is not None

    def invalidate_graphs(self) -> None:
        """Release every captured graph so the next turn recaptures against current storage."""
        self._graph = None
        self._output = None
        self._route_graph = None
        self._route_output = None
        self._action_graph = None
        self._action_output = None
        self._speculative_graph = None
        self._speculative_output = None
        self._dflash_verify_graph = None
        self._gdn_graph_backup = None
        self._backup_physical_tokens = None
        self._text_decoder_graph.reset()
        self._lifecycle.invalidate()
