"""Greedy MTP drafting and target verification in the eviction graph runtime."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import torch

from ora.inference.trtllm._runtime import (
    _restricted_token_scores,
    _select_guarded_action_token,
    _select_token_index,
    _shared_lm_head_projector,
)
from ora.inference.trtllm.graph_runner import (
    GraphRunResult,
    MixedTurnRunResult,
    Qwen35XdofGraphRunner,
    _text_candidates,
)
from ora.inference.trtllm.turn_protocol import TurnKind


@dataclass
class _Operation:
    graph: torch.cuda.CUDAGraph
    inputs: tuple[torch.Tensor, ...]
    output: Any


@dataclass
class _TextChoice:
    token: torch.Tensor
    token_id: int
    forced: bool = False


class CudaMTPExecutor:
    """Own fixed-shape draft, verification, observation and projection graphs."""

    def __init__(self, model: Any, session: Any, *, capacity_tokens: int) -> None:
        if session.mtp is None:
            raise ValueError("MTP execution requires an MTP-enabled session")
        self.model = model
        self.session = session
        self.capacity_tokens = capacity_tokens
        self._operations: dict[Any, _Operation] = {}
        self.capture_count = 0
        self.target_forward_calls = 0
        self.target_token_evaluations = 0
        self._storage_generation: tuple[int, int] | None = None

    def reset(self) -> None:
        """Release graph references before session storage is replaced."""
        if self._operations:
            torch.cuda.synchronize()
        self._operations.clear()
        self._storage_generation = None

    def _prepare(self, device: torch.device) -> None:
        cache = self.session.attention_cache
        self.session.enable_single_token_graph(capacity_tokens=self.capacity_tokens, device=device)
        self.session.mtp.enable_decode_graph(capacity_tokens=self.capacity_tokens, device=device)
        generation = (cache.storage_generation, self.session.mtp.storage_generation)
        if self._storage_generation is not None and self._storage_generation != generation:
            self.reset()
        self._storage_generation = generation

    def _run(
        self,
        key: Any,
        inputs: tuple[torch.Tensor, ...],
        forward: Callable[..., Any],
        *,
        prepare: Callable[[], None] | None = None,
        stateful: bool = False,
    ) -> Any:
        operation = self._operations.get(key)
        if operation is None:
            buffers = tuple(value.detach().clone() for value in inputs)
            snapshot = (
                self.session.snapshot_for_graph_capture(max_turn_tokens=0, allow_open_turn=True) if stateful else None
            )
            try:
                if prepare is not None:
                    prepare()
                forward(*buffers)
                torch.cuda.synchronize()
            finally:
                if snapshot is not None:
                    self.session.restore_after_graph_capture(snapshot)
            try:
                if prepare is not None:
                    prepare()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    output = forward(*buffers)
            finally:
                if snapshot is not None:
                    self.session.restore_after_graph_capture(snapshot)
            operation = _Operation(graph, buffers, output)
            self._operations[key] = operation
            self.capture_count += 1
        for buffer, value in zip(operation.inputs, inputs, strict=True):
            buffer.copy_(value)
        if prepare is not None:
            prepare()
        operation.graph.replay()
        return operation.output

    def action_choice(
        self,
        hidden: torch.Tensor,
        allowed_ids: Sequence[int],
        *,
        prefix: Sequence[torch.Tensor],
        previous_action_token_ids: torch.Tensor | None,
        action_repeat_slot: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Capture restricted greedy selection with a graph-local repeat intervention."""
        allowed = tuple(allowed_ids)
        language_model = getattr(self.model, "llm", self.model)
        guarded = previous_action_token_ids is not None
        inputs = (hidden[-1:],)
        if guarded:
            prefix_ids = torch.stack(tuple(prefix)) if prefix else previous_action_token_ids.new_empty((0,))
            inputs += (prefix_ids, previous_action_token_ids, action_repeat_slot)

        def forward(value: torch.Tensor, *guard_inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            ids, scores = _restricted_token_scores(language_model.lm_head, value, allowed)
            intervened = torch.zeros((), dtype=torch.bool, device=value.device)
            if guarded:
                selected_prefix, previous, repeat_slot = guard_inputs
                selected = _select_guarded_action_token(
                    scores,
                    ids,
                    list(selected_prefix.unbind()),
                    previous,
                    repeat_slot,
                    intervened,
                    0.0,
                    0,
                )
            else:
                selected = ids[_select_token_index(scores, 0.0, 0)]
            return selected.reshape(()), intervened

        return self._run(("action_choice", allowed, len(prefix) if guarded else 0, guarded), inputs, forward)

    def project(
        self, hidden: torch.Tensor, allowed_ids: Sequence[int] | None
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Return canonical token IDs and scores from the target's shared head."""
        ids = None if allowed_ids is None else tuple(allowed_ids)
        language_model = getattr(self.model, "llm", self.model)

        def forward(value: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor]:
            if ids is None:
                return None, self.model.eviction_full_scores_from_hidden(value)
            return _restricted_token_scores(language_model.lm_head, value, ids)

        return self._run(("project", ids), (hidden[-1:],), forward)

    def text_candidates(
        self,
        hidden: torch.Tensor,
        *,
        stop_token_id: int,
        text_vocabulary_size: int | None,
        task_done_token_id: int | None,
        excluded_token_id: int | None,
    ) -> torch.Tensor:
        """Capture shared-head projection and greedy candidates for each supplied row."""
        language_model = getattr(self.model, "llm", self.model)
        key = (
            "text_candidates",
            hidden.shape[0],
            stop_token_id,
            text_vocabulary_size,
            task_done_token_id,
            excluded_token_id,
        )

        def forward(value: torch.Tensor) -> torch.Tensor:
            scores = _shared_lm_head_projector(language_model.lm_head).full_scores_rows(language_model.lm_head, value)
            return torch.stack(
                [
                    _text_candidates(
                        row.unsqueeze(0),
                        stop_token_id,
                        0.0,
                        0,
                        text_vocabulary_size=text_vocabulary_size,
                        task_done_token_id=task_done_token_id,
                        excluded_token_id=excluded_token_id,
                    )
                    for row in scores
                ]
            )

        return self._run(key, (hidden,), forward)

    def draft(self, known_token: torch.Tensor) -> torch.Tensor:
        """Evaluate one provisional MTP slot without committing its context."""
        self._prepare(known_token.device)
        return self._run(
            "draft",
            (known_token.reshape(1),),
            self.session.mtp.draft,
            prepare=lambda: self.session.mtp.prepare_decode_graph_append(token_count=1),
        )

    def verify(self, tokens: torch.Tensor) -> torch.Tensor:
        """Evaluate two proposed target inputs and retain both recurrent frontiers."""
        if tokens.shape != (2,):
            raise ValueError("MTP verification requires exactly two tokens")
        self._require_target_capacity(2)
        self._prepare(tokens.device)
        self.session.prepare_verification(token_count=2)
        positions = (
            (torch.arange(2, device=tokens.device, dtype=torch.long) + self.session.positions.next_position)
            .view(1, 1, 2)
            .expand(3, 1, 2)
        )

        def forward(ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
            with self.session.verification(), self.session.mtp.suspend_observation():
                return self.model.eviction_append(
                    self.session, input_ids=ids, position_ids=positions, mrope_span=2
                ).hidden_states

        hidden = self._run(
            "verify",
            (tokens, positions),
            forward,
            prepare=lambda: self.session.prepare_decode_graph_append(token_count=2),
            stateful=True,
        )
        self.target_forward_calls += 1
        self.target_token_evaluations += 2
        return hidden

    def commit(self, tokens: torch.Tensor, hidden: torch.Tensor, count: int, *, observe_mtp: bool = True) -> None:
        """Commit a verified target prefix and optionally its aligned MTP context.

        Omitted observations require eviction before any subsequent draft.
        """
        if count not in (1, 2):
            raise ValueError("verified prefix must contain one or two tokens")
        position = self.session.positions.next_position
        self.session.commit_verification_prefix(count, graph_replay=True)
        if not observe_mtp:
            return
        positions = (torch.arange(count, device=tokens.device, dtype=torch.long) + position).view(1, 1, count)
        positions = positions.expand(3, 1, count)

        def forward(ids: torch.Tensor, target_hidden: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
            embeddings = self.model.text_embedding_layer(ids)
            self.session.mtp.observe(target_hidden, embeddings, positions)
            return target_hidden

        self._run(
            ("observe", count),
            (tokens[:count], hidden[:count], positions),
            forward,
            prepare=lambda: self.session.mtp.prepare_decode_graph_append(token_count=count),
            stateful=True,
        )
        self.session.mtp.record_observation_graph_replay(count, had_pending=True)

    def append(self, tokens: torch.Tensor, *, observe_mtp: bool = True) -> torch.Tensor:
        """Commit one boundary span with a single target append.

        Omitted observations require eviction before any subsequent draft.
        """
        tokens = tokens.reshape(-1)
        count = tokens.numel()
        if count == 0:
            raise ValueError("MTP boundary append requires at least one token")
        self._require_target_capacity(count)
        self._prepare(tokens.device)
        positions = (torch.arange(count, device=tokens.device) + self.session.positions.next_position).view(1, 1, count)
        positions = positions.expand(3, 1, count)

        def prepare() -> None:
            self.session.prepare_decode_graph_append(token_count=count)
            if observe_mtp:
                self.session.mtp.prepare_decode_graph_append(token_count=count)

        def forward(ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
            with nullcontext() if observe_mtp else self.session.mtp.suspend_observation():
                return self.model.eviction_append(
                    self.session, input_ids=ids, position_ids=positions, mrope_span=count
                ).hidden_states

        hidden = self._run(("append", count, observe_mtp), (tokens, positions), forward, prepare=prepare, stateful=True)
        self.session.record_decode_graph_replay(token_count=count)
        if observe_mtp:
            self.session.mtp.record_observation_graph_replay(count, had_pending=True)
        self.target_forward_calls += 1
        self.target_token_evaluations += count
        return hidden

    def _require_target_capacity(self, token_count: int) -> None:
        cache = self.session.attention_cache
        if cache.preserved_tokens + cache.transient_tokens + token_count > self.capacity_tokens:
            raise ValueError(f"MTP target append exceeds K/V capacity {self.capacity_tokens}")

    def disable(self) -> None:
        """Return caches to ordinary append mode before the next turn."""
        self.session.disable_single_token_graph()
        self.session.mtp.disable_decode_graph()


class Qwen35MTPGraphRunner(Qwen35XdofGraphRunner):
    """Run greedy text and action turns with one verified MTP proposal at a time."""

    def __init__(self, model: Any, **kwargs: Any) -> None:
        if kwargs.get("routing_cfg") is None:
            raise ValueError("MTP requires mixed-turn routing")
        if kwargs.get("dynamic_temperatures", False):
            raise ValueError("MTP requires fixed greedy temperatures")
        if kwargs.get("record_gripper_diagnostics", False):
            raise ValueError("MTP does not support gripper score diagnostics")
        if kwargs.get("session") is None:
            kwargs["session"] = model.open_eviction_session(recurrent=True, transactional=False, mtp=True)
        super().__init__(model, **kwargs)
        if self._text_temperature != 0 or self._action_temperature != 0:
            raise ValueError("MTP requires text_temperature=action_temperature=0")
        if self.session.mtp is None:
            raise ValueError("MTP runner requires an MTP-enabled session")
        self._mtp_executor = CudaMTPExecutor(model, self.session, capacity_tokens=self._text_graph_capacity)
        self._mtp_counts: Counter[str] = Counter()
        self._mtp_prefix_storage_generation: int | None = None

    @property
    def mtp_metrics(self) -> dict[str, int | float]:
        """Return proposal acceptance and target decode work, excluding prefill."""
        metrics: dict[str, int | float] = dict(self._mtp_counts)
        for kind in ("text", "action"):
            attempts = self._mtp_counts[f"{kind}.attempts"]
            if attempts:
                metrics[f"{kind}.acceptance"] = self._mtp_counts[f"{kind}.accepted"] / attempts
        metrics["target_forward_calls"] = self._mtp_executor.target_forward_calls
        metrics["target_token_evaluations"] = self._mtp_executor.target_token_evaluations
        metrics["decode_capture_count"] = self._mtp_executor.capture_count
        if self._mtp_executor.target_forward_calls:
            metrics["output_tokens_per_target_forward"] = (
                self._mtp_counts["committed_tokens"] / self._mtp_executor.target_forward_calls
            )
        return metrics

    def set_temperatures(self, *, text_temperature: float, action_temperature: float | torch.Tensor) -> None:
        """Validate greedy settings before executing a turn."""
        if isinstance(action_temperature, torch.Tensor):
            raise ValueError("MTP requires scalar zero temperatures")
        if text_temperature != 0 or action_temperature != 0:
            raise ValueError("MTP requires text_temperature=action_temperature=0")

    def warm(self) -> None:
        """Warm the prefix on a disposable MTP session."""
        original = self._session
        self._session = self.model.open_eviction_session(recurrent=True, transactional=False, mtp=True)
        try:
            turn_tokens = self._input_ids.numel() + self._action_token_count + len(self._action_trailing_token_ids)
            self._session.require_kv_capacity(turn_tokens)
            if self._input_ids.is_cuda:
                self._session.allocate_attention_storage(turn_tokens, max_sequence_tokens=self._text_graph_capacity)
                self._session.mtp.allocate_attention_storage(turn_tokens, max_sequence_tokens=self._text_graph_capacity)
            self._set_epoch_positions()
            self._route_forward()
            torch.cuda.synchronize()
        finally:
            self._session.close()
            self._session = original

    def _reserve_prefix_capacity(self) -> int:
        maximum = (
            self._input_ids.numel()
            + max(self._max_text_tokens, self._action_token_count)
            + max(len(self._text_trailing_token_ids), len(self._action_trailing_token_ids))
        )
        self._require_decode_capacity(maximum)
        self.session.require_kv_capacity(self._text_graph_capacity)
        # Realize both caches and the pending-anchor buffers before capture, including
        # sessions restored from a portable snapshot with no retained MTP pairs.
        self.session.allocate_attention_storage(self._text_graph_capacity)
        self.session.mtp.allocate_attention_storage(self._text_graph_capacity)
        return maximum

    def _prepare_prefix(self) -> None:
        if self.has_reusable_mixed_graphs():
            return
        if self.session.state.physical_tokens == 0:
            raise RuntimeError("capture_mixed() must initialize recurrent state")
        maximum = self._reserve_prefix_capacity()
        snapshot = self.session.snapshot_for_graph_capture(max_turn_tokens=maximum)
        try:
            self._set_epoch_positions()
            self._route_forward()
            torch.cuda.synchronize()
        finally:
            self.session.restore_after_graph_capture(snapshot)
        try:
            self._set_epoch_positions()
            self._prepare_capture()
            self._route_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._route_graph):
                self._route_output = self._route_forward()
        finally:
            self.session.restore_after_graph_capture(snapshot)
        self._lifecycle.captured()

    def prepare_mixed_graph(self, *, route_token_override: int) -> GraphRunResult:
        """Prepare prefix execution without consuming the episode's live state."""
        if self._routing_cfg is None or self._routing_cfg.route(route_token_override) is not TurnKind.ACTION:
            raise ValueError("MTP mixed preparation requires an action route")
        # Recurrent initialization belongs to the first committed prefix.
        if self.session.state.physical_tokens:
            self._prepare_prefix()
        return GraphRunResult(token_ids=torch.empty(0, dtype=torch.long, device=self._input_ids.device))

    def prepare_action_graph(self, *, route_token_override: int) -> GraphRunResult:
        """Prepare routed prefix execution."""
        return self.prepare_mixed_graph(route_token_override=route_token_override)

    def refresh_speculation_backup(self) -> None:
        """MTP verification owns its recurrent frontiers within each decode step."""

    def _action_select(self, hidden: torch.Tensor, prefix: list[torch.Tensor], *, authoritative: bool) -> torch.Tensor:
        slot = len(prefix)
        allowed = self._schedule[slot]
        selected, intervened = self._mtp_executor.action_choice(
            hidden,
            allowed,
            prefix=prefix,
            previous_action_token_ids=self._previous_action_token_ids,
            action_repeat_slot=self._action_repeat_slot,
        )
        if authoritative and self._previous_action_token_ids is not None:
            self._action_repeat_triggered.logical_or_(intervened)
        return selected.reshape(()).detach().clone()

    def _decode_action_mtp(
        self, first: torch.Tensor, on_action_ready: Callable[[tuple[int, ...]], None] | None
    ) -> torch.Tensor:
        self._require_decode_capacity(self._action_token_count + len(self._action_trailing_token_ids))
        selected: list[torch.Tensor] = []
        known = first.detach().clone().reshape(())
        final_append = None
        boundary_tokens = 2 if self._action_trailing_token_ids else 1
        while len(selected) < self._action_token_count:
            if len(selected) + 1 == self._action_token_count:
                selected.append(known)
                final_append = known
                self._mtp_counts["action.boundary_bypasses"] += 1
                break
            if self._action_trailing_token_ids and len(selected) + 2 == self._action_token_count:
                # The final code joins the trailing span, so consume its preceding code directly.
                hidden = self._mtp_executor.append(known, observe_mtp=False)
                selected.append(known)
                known = self._action_select(hidden, selected, authoritative=True)
                self._mtp_counts["action.final_proposal_bypasses"] += 1
                continue
            slot = len(selected) + 1
            proposal = self._action_select(self._mtp_executor.draft(known), [*selected, known], authoritative=False)
            inputs = torch.stack((known, proposal))
            hidden = self._mtp_executor.verify(inputs)
            target = self._action_select(hidden[:1], [*selected, known], authoritative=True)
            accepted = bool(target == proposal)
            count = 2 if accepted else 1
            # Action K/V is evicted at turn end; only future drafts need observations.
            remaining = self._action_token_count - len(selected) - count
            self._mtp_executor.commit(inputs, hidden, count, observe_mtp=remaining > boundary_tokens)
            self._mtp_counts["action.verifications"] += 1
            self._mtp_counts["action.attempts"] += 1
            self._mtp_counts[f"action.slot_{slot}.attempts"] += 1
            self._mtp_counts["action.accepted"] += int(accepted)
            self._mtp_counts[f"action.slot_{slot}.accepted"] += int(accepted)
            selected.append(known)
            if accepted:
                selected.append(proposal)
                if len(selected) < self._action_token_count:
                    known = self._action_select(hidden[1:], selected, authoritative=True)
            else:
                known = target
        self._mtp_counts["committed_tokens"] += len(selected)
        output = torch.stack(selected)
        if on_action_ready is not None:
            on_action_ready(tuple(output.tolist()))
        if final_append is not None:
            self._action_tail[0].copy_(final_append)
            tail = self._action_tail
        else:
            tail = self._action_tail[1:]
        if tail.numel():
            self._mtp_executor.append(tail, observe_mtp=False)
        return output

    def _require_decode_capacity(self, additional_tokens: int) -> None:
        cache = self.session.attention_cache
        if cache.preserved_tokens + cache.transient_tokens + additional_tokens > self._text_graph_capacity:
            raise ValueError(f"MTP decode exceeds K/V capacity {self._text_graph_capacity}")

    def _text_select(
        self,
        candidates: torch.Tensor,
        index: int,
        target_new_tokens: int | None,
        *,
        authoritative: bool = True,
    ) -> _TextChoice:
        selected = candidates[0]
        selected_id = int(selected)
        forced = False
        if selected_id != self._task_done_token_id and target_new_tokens is not None:
            if index + 1 == target_new_tokens:
                selected = torch.full_like(selected, self._text_stop_token_id)
                selected_id = self._text_stop_token_id
                forced = True
            elif selected_id == self._text_stop_token_id:
                selected = candidates[1]
                selected_id = int(selected)
                forced = True
        self._mtp_counts["text.forced_choices"] += int(forced and authoritative)
        return _TextChoice(selected.detach().clone().reshape(()), selected_id, forced)

    def _text_candidates(self, hidden: torch.Tensor) -> torch.Tensor:
        return self._mtp_executor.text_candidates(
            hidden,
            stop_token_id=self._text_stop_token_id,
            text_vocabulary_size=self._text_vocabulary_size,
            task_done_token_id=self._task_done_token_id,
            excluded_token_id=self._text_excluded_token_id,
        )

    def _decode_text_mtp(
        self,
        first: torch.Tensor,
        target_new_tokens: int | None,
        on_text_token: Callable[[int], None] | None,
    ) -> torch.Tensor:
        if target_new_tokens is not None and not 2 <= target_new_tokens <= self._max_text_tokens:
            raise ValueError("target_new_tokens must be within [2, max_text_tokens]")
        self._require_decode_capacity(self._max_text_tokens + len(self._text_trailing_token_ids))
        selected: list[torch.Tensor] = []
        known = _TextChoice(first.detach().clone().reshape(()), int(first))

        def publish(choice: _TextChoice) -> bool:
            selected.append(choice.token)
            token_id = choice.token_id
            if token_id == self._task_done_token_id:
                self.session.mark_task_done(token_id)
            else:
                self._mtp_counts["committed_tokens"] += 1
            if on_text_token is not None:
                on_text_token(token_id)
            return token_id in (self._text_stop_token_id, self._task_done_token_id)

        while len(selected) < self._max_text_tokens:
            known_id = known.token_id
            if known_id == self._task_done_token_id:
                publish(known)
                break
            if known_id == self._text_stop_token_id or len(selected) + 1 == self._max_text_tokens:
                self._mtp_executor.append(known.token)
                self._mtp_counts["text.boundary_bypasses"] += 1
                if publish(known):
                    break
                raise RuntimeError("MTP text decode reached max_text_tokens without a stop token")
            proposal = self._text_select(
                self._text_candidates(self._mtp_executor.draft(known.token))[0],
                len(selected) + 1,
                target_new_tokens,
                authoritative=False,
            )
            if proposal.token_id == self._task_done_token_id:
                hidden = self._mtp_executor.append(known.token)
                publish(known)
                known = self._text_select(self._text_candidates(hidden)[0], len(selected), target_new_tokens)
                self._mtp_counts["text.boundary_bypasses"] += 1
                continue
            inputs = torch.stack((known.token, proposal.token))
            hidden = self._mtp_executor.verify(inputs)
            candidates = self._text_candidates(hidden)
            target = self._text_select(candidates[0], len(selected) + 1, target_new_tokens)
            accepted = target.token_id == proposal.token_id
            self._mtp_executor.commit(inputs, hidden, 2 if accepted else 1)
            self._mtp_counts["text.verifications"] += 1
            if not (proposal.forced or target.forced):
                self._mtp_counts["text.attempts"] += 1
                self._mtp_counts["text.accepted"] += int(accepted)
            publish(known)
            if accepted:
                if publish(proposal):
                    break
                known = self._text_select(candidates[1], len(selected), target_new_tokens)
            else:
                known = target
        else:
            raise RuntimeError("MTP text decode reached max_text_tokens without a stop token")
        if self.session.state.task_done_token_id is None:
            for token_id in self._text_trailing_token_ids:
                self._mtp_executor.append(torch.tensor(token_id, dtype=torch.long, device=first.device))
        return torch.stack(selected)

    def capture_mixed(self, **kwargs: Any) -> MixedTurnRunResult:
        """Prepare and execute the first routed MTP turn."""
        self.session.require_active()
        if self._route_graph is not None:
            raise RuntimeError("mixed-turn graph is already captured")
        if self.session.state.turn_tokens:
            raise RuntimeError("cannot capture a mixed-turn graph while a turn is open")
        if self.session.state.physical_tokens == 0:
            self._reserve_prefix_capacity()
            self._set_epoch_positions()
            self._prepare_capture()
            self._route_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._route_graph):
                self._route_output = self._route_forward()
            self._route_graph.replay()
            self._lifecycle.captured()
            return self._run_mixed(prefix_committed=True, **kwargs)
        self._prepare_prefix()
        return self._run_mixed(**kwargs)

    def replay_mixed(
        self,
        *,
        input_ids: torch.Tensor,
        pixel_values: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        mrope_span: int | None = None,
        **kwargs: Any,
    ) -> MixedTurnRunResult:
        """Execute a routed turn using the current prefix capture."""
        self.refresh_graph_validity()
        self._lifecycle.require_valid()
        self._prepare_replay_inputs(input_ids, pixel_values, position_ids, mrope_span)
        return self._run_mixed(**kwargs)

    def _run_mixed(
        self,
        *,
        route_token_override: int | None = None,
        target_text_tokens: int | None = None,
        on_route: Callable[[TurnKind, int], None] | None = None,
        on_text_token: Callable[[int], None] | None = None,
        on_action_ready: Callable[[tuple[int, ...]], None] | None = None,
        prefix_committed: bool = False,
    ) -> MixedTurnRunResult:
        self.session.require_active()
        if self.session.state.turn_tokens and not prefix_committed:
            raise RuntimeError("MTP turn requires a closed previous turn")
        self._set_epoch_positions()
        try:
            if not prefix_committed:
                self.session.validate_graph_replay(
                    token_count=self._logical_input_tokens,
                    mrope_span=self._prefix_mrope_span,
                    physical_token_count=self._physical_turn_tokens(self._logical_input_tokens),
                )
                self._route_graph.replay()
                self.session.record_graph_replay(
                    token_count=self._logical_input_tokens, mrope_span=self._prefix_mrope_span
                )
                self.session.mtp.record_observation_graph_replay(self._logical_input_tokens, had_pending=False)
            self._override_route_token(route_token_override)
            first = self._route_output.token_id.detach().clone()
            first_id = int(first)
            if first_id == self._task_done_token_id:
                result = self._finish_terminal_route(first, on_route)
                if prefix_committed:
                    self.invalidate_graphs()
                return result
            kind = self._routing_cfg.route(first_id)
            if on_route is not None:
                on_route(kind, first_id)
            if kind is TurnKind.ACTION:
                tokens = self._decode_action_mtp(first, on_action_ready)
            else:
                tokens = self._decode_text_mtp(first, target_text_tokens, on_text_token)
            self._mtp_executor.disable()
            self.session.finish_turn("evict" if kind is TurnKind.ACTION else "preserve")
            # The first capture also records zero-initialization of recurrent
            # storage. Future turns must capture against initialized state.
            if prefix_committed:
                self.invalidate_graphs()
            elif kind is TurnKind.TEXT:
                self._after_preserve()
            return MixedTurnRunResult(kind=kind, token_ids=tokens)
        except BaseException:
            self.session.close()
            raise

    def _prepare_capture(self) -> None:
        """Record both cache generations used by the prefix and its MTP observation."""
        super()._prepare_capture()
        self._mtp_prefix_storage_generation = self.session.mtp.storage_generation

    def refresh_graph_validity(self) -> bool:
        """Invalidate a prefix when either captured cache's storage moves."""
        if self._lifecycle.valid and self._mtp_prefix_storage_generation != self.session.mtp.storage_generation:
            self.invalidate_graphs()
        return super().refresh_graph_validity()

    def has_reusable_mixed_graphs(self) -> bool:
        """A valid prefix graph serves both routes through the MTP executor."""
        return self.refresh_graph_validity() and self._route_graph is not None

    def invalidate_graphs(self) -> None:
        """Release prefix and decode captures before their storage is reused."""
        self._mtp_executor.reset()
        self._mtp_prefix_storage_generation = None
        super().invalidate_graphs()
