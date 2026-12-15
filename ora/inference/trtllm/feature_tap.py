"""Target decoder-layer features for drafters that condition on the target's own hidden states.

A DFlash-style drafter reads the residual-stream outputs of a few target layers for every row the target keeps in
full attention. ``TargetFeatureTap`` copies those layer outputs into one fixed buffer during every model append of a
session, so captured CUDA graphs keep writing to stable addresses. It holds the rows of the latest append only;
whoever needs them (a drafter's context ingest, or a recorder) reads them before the next append overwrites them.

``TextTurnObserver`` receives a text turn's rows in order: the turn's prefix (its observation and prompt rows), then
every row the turn appends after routing (generated tokens, then trailing control tokens). Text turns are the turns
the eviction runtime preserves, so a session's observed rows are exactly the target's kept stream.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import torch

# z-lab's Qwen3.5-9B DFlash drafter conditions on these decoder layers of the 32-layer target.
DEFAULT_DRAFTER_TARGET_LAYERS = (1, 5, 9, 13, 17, 21, 25, 29)


class TargetFeatureTap:
    """Fixed-address copy of selected decoder-layer outputs for the rows of the latest append."""

    def __init__(
        self,
        layer_ids: Sequence[int],
        *,
        hidden_size: int,
        max_rows: int,
        device: torch.device | str,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        if not layer_ids or len(set(layer_ids)) != len(layer_ids):
            raise ValueError("layer_ids must be non-empty and unique")
        if max_rows <= 0 or hidden_size <= 0:
            raise ValueError("max_rows and hidden_size must be positive")
        self.layer_ids = tuple(int(layer_id) for layer_id in layer_ids)
        self._slots = {layer_id: slot for slot, layer_id in enumerate(self.layer_ids)}
        self.buffer = torch.zeros(max_rows, len(self.layer_ids), hidden_size, dtype=dtype, device=device)
        self.prefix = PreservedPrefixFeatures()

    @property
    def max_rows(self) -> int:
        return self.buffer.shape[0]

    def capture(self, layer_id: int, residual: torch.Tensor) -> None:
        """Copy one layer's residual-stream output (``[rows, hidden]``, first ``max_rows`` rows) if it is tapped.

        Runs inside every append, eager or captured into a CUDA graph, so the buffer always holds the latest
        executed append, whichever way it ran.
        """
        slot = self._slots.get(layer_id)
        if slot is not None:
            rows = min(residual.shape[0], self.max_rows)
            self.buffer[:rows, slot].copy_(residual[:rows])

    def features(self, rows: int) -> torch.Tensor:
        """``[rows, layers, hidden]`` view of the latest append's first ``rows`` rows."""
        if rows > self.max_rows:
            raise RuntimeError(f"tap holds at most {self.max_rows} rows, {rows} requested")
        return self.buffer[:rows]


@runtime_checkable
class TextTurnObserver(Protocol):
    """Receives one session's text-turn rows while the turn decodes."""

    def start_turn(self, kind: str) -> None:
        """Start an ``"opening"``, ``"chat"``, ``"observation"``, or ``"assistant_prefill"`` turn."""

    def begin_text_turn(self, prefix_token_ids: torch.Tensor, tap: TargetFeatureTap) -> None:
        """The turn's prefix rows are in ``tap`` (rows ``[0, len(prefix_token_ids))``)."""

    def append_text_rows(
        self,
        token_ids: torch.Tensor,
        tap: TargetFeatureTap,
        *,
        generated: bool,
        next_token_scores: torch.Tensor | None = None,
    ) -> None:
        """One append of ``token_ids`` rows, in ``tap``; ``next_token_scores`` are its last row's full logits."""

    def end_text_turn(self, *, task_done: bool) -> None:
        """The turn's rows are complete; ``task_done`` ends the episode instead."""

    def close(self) -> None:
        """The episode ended (session reset or close)."""


class PreservedPrefixFeatures:
    """Deliver a session's kept prefix appends before the feature tap is overwritten.

    One admitted turn can prefill several preserved segments before routing its final prefix rows.
    The observer begins once and receives subsequent prefix chunks as context rows. Drafter offsets
    address the compact kept stream, including earlier chunks of a segment awaiting preservation.
    """

    def __init__(self) -> None:
        self._observer_started = False

    def start_turn(self, observer: TextTurnObserver | None, kind: str) -> None:
        """Start prefix delivery for an admitted turn, before any eager prefill."""
        self._observer_started = False
        if observer is not None:
            observer.start_turn(kind)

    def ingest(self, session: Any, token_ids: torch.Tensor, *, start: int) -> None:
        """Deliver this append's kept prefix rows at their compact context offset."""
        tap = session.feature_tap
        drafter = getattr(session, "text_drafter", None)
        if drafter is not None:
            if drafter.rows < start:
                raise RuntimeError(f"drafter holds {drafter.rows} context rows, the target preserves {start}")
            drafter.truncate(start)
            drafter.ingest(start, tap.features(token_ids.numel()))
        observer = getattr(session, "text_turn_observer", None)
        if observer is not None:
            if self._observer_started:
                observer.append_text_rows(token_ids, tap, generated=False)
            else:
                observer.begin_text_turn(token_ids, tap)
                self._observer_started = True
