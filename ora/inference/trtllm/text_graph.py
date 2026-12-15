"""Single-token CUDA capture for the Qwen3.5 recurrent text runtime."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch


class CudaTextGraph:
    """Retain one text graph while recurrent and K/V storage addresses remain valid."""

    def __init__(
        self,
        model: Any,
        session: Any,
        *,
        capacity_tokens: int,
        project_scores: Callable[[torch.Tensor], torch.Tensor] | None = None,
        project_hidden_states: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        if capacity_tokens <= 0:
            raise ValueError("text graph capacity must be positive")
        self.model = model
        self.session = session
        self.capacity_tokens = capacity_tokens
        self._project_scores = project_scores
        self._project_hidden_states = project_hidden_states
        self.capture_count = 0
        self._graph: torch.cuda.CUDAGraph | None = None
        self.reset()

    def reset(self) -> None:
        """Release captured references before replacing or resetting session storage."""
        if isinstance(self._graph, torch.cuda.CUDAGraph):
            torch.cuda.synchronize(self._token.device)
        self._graph = None
        self._token = None
        self._positions = None
        self._scores = None
        self._full_scores = None
        self._storage_generation = None

    def append(self, token_id: torch.Tensor) -> torch.Tensor:
        """Commit one token to GDN/K/V and return its next-token scores."""
        if token_id.device.type == "cuda":
            torch.cuda.set_device(token_id.device)
        cache = self.session.attention_cache
        if cache.preserved_tokens + cache.transient_tokens + 1 > self.capacity_tokens:
            raise ValueError(f"text append exceeds K/V capacity {self.capacity_tokens}")
        if (
            self._graph is None
            or not cache.single_token_graph_enabled
            or self._storage_generation != cache.storage_generation
        ):
            self.session.enable_single_token_graph(capacity_tokens=self.capacity_tokens, device=token_id.device)
        if self._graph is not None and self._storage_generation != cache.storage_generation:
            self.reset()

        if self._graph is None:
            self._token = token_id.detach().clone().reshape(())
            self._positions = torch.full(
                (3, 1, 1),
                self.session.positions.next_position,
                dtype=torch.long,
                device=token_id.device,
            )
            snapshot = self.session.snapshot_for_graph_capture(max_turn_tokens=1, allow_open_turn=True)
            try:
                self.session.prepare_single_token_graph_append()
                warmed = self.model.eviction_append(
                    self.session,
                    input_ids=self._token.reshape(1),
                    position_ids=self._positions,
                    mrope_span=1,
                )
                # Warm the forward and shared head without drawing a token.
                self._project(warmed.hidden_states)
                torch.cuda.synchronize()
            finally:
                self.session.restore_after_graph_capture(snapshot)
                self.session.prepare_single_token_graph_append()
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph):
                appended = self.model.eviction_append(
                    self.session,
                    input_ids=self._token.reshape(1),
                    position_ids=self._positions,
                    mrope_span=1,
                )
                scores = self._project(appended.hidden_states)
                self._full_scores = scores
                self._scores = scores if self._project_scores is None else self._project_scores(scores)
            # Capture advances Python session metadata once. Replay commits the
            # captured GPU mutation; later replays advance metadata explicitly.
            self._graph.replay()
            torch.cuda.synchronize()
            self._storage_generation = cache.storage_generation
            self.capture_count += 1
        else:
            self._token.copy_(token_id.reshape(()))
            self._positions.fill_(self.session.positions.next_position)
            self.session.prepare_single_token_graph_append()
            self._graph.replay()
            self.session.record_single_token_graph_replay()
        return self._scores

    def _project(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Project hidden rows through the selected vocabulary head."""
        if self._project_hidden_states is not None:
            return self._project_hidden_states(hidden_states)
        return self.model.eviction_full_scores_from_hidden(hidden_states)

    @property
    def full_scores(self) -> torch.Tensor:
        """Full-vocabulary logits of the latest append (a graph output, overwritten by the next replay)."""
        if self._project_hidden_states is not None:
            raise RuntimeError("full-vocabulary logits are unavailable with a custom hidden-state projector")
        if self._full_scores is None:
            raise RuntimeError("no text append has run")
        return self._full_scores

    def disable(self) -> None:
        """Leave graph K/V mode before an ordinary prefix append or turn boundary."""
        self.session.disable_single_token_graph()
