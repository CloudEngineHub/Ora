"""Unified text/action turn-routing contracts for Qwen3.5 deployment."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum


class TurnKind(str, Enum):
    """Assistant turn type selected by its first generated token."""

    ACTION = "action"
    TEXT = "text"


@dataclass(frozen=True)
class TurnRoutingCfg:
    """Legal first tokens and fixed action schedule for one checkpoint."""

    think_token_id: int
    text_stop_token_id: int
    action_allowed_ids_per_slot: tuple[tuple[int, ...], ...]
    max_text_tokens: int = 512
    task_done_token_id: int | None = None

    def __post_init__(self) -> None:
        if self.think_token_id < 0:
            raise ValueError("think_token_id must be non-negative")
        if self.text_stop_token_id < 0:
            raise ValueError("text_stop_token_id must be non-negative")
        if self.max_text_tokens <= 0:
            raise ValueError("max_text_tokens must be positive")
        if not self.action_allowed_ids_per_slot:
            raise ValueError("action schedule must contain at least one slot")
        for slot, allowed_ids in enumerate(self.action_allowed_ids_per_slot):
            if not allowed_ids:
                raise ValueError(f"action slot {slot} has no allowed token IDs")
            if any(token_id < 0 for token_id in allowed_ids):
                raise ValueError(f"action slot {slot} contains a negative token ID")
        if self.think_token_id in self.action_allowed_ids_per_slot[0]:
            raise ValueError("think_token_id overlaps the first action-token slot")
        if self.task_done_token_id is not None:
            if type(self.task_done_token_id) is not int or self.task_done_token_id < 0:
                raise ValueError("task_done_token_id must be a non-negative integer or None")
            if self.task_done_token_id in (self.think_token_id, self.text_stop_token_id):
                raise ValueError("task_done_token_id overlaps a text control token")
            if any(self.task_done_token_id in slot for slot in self.action_allowed_ids_per_slot):
                raise ValueError("task_done_token_id overlaps the action-token window")

    @property
    def first_token_ids(self) -> tuple[int, ...]:
        """Legal text, action, and configured task-completion starts."""
        ids = (self.think_token_id, *self.action_allowed_ids_per_slot[0])
        return ids if self.task_done_token_id is None else (*ids, self.task_done_token_id)

    @property
    def action_token_count(self) -> int:
        """Fixed number of generated tokens in an action turn."""
        return len(self.action_allowed_ids_per_slot)

    def route(self, first_token_id: int) -> TurnKind:
        """Classify one bare-assistant continuation from its first token."""
        if first_token_id == self.think_token_id or (
            self.task_done_token_id is not None and first_token_id == self.task_done_token_id
        ):
            return TurnKind.TEXT
        if first_token_id in self.action_allowed_ids_per_slot[0]:
            return TurnKind.ACTION
        raise ValueError(f"token {first_token_id} is not a legal text/action turn start")

    def validate_action_tokens(self, token_ids: Sequence[int]) -> None:
        """Require one token from every fixed action-schedule slot."""
        if len(token_ids) != self.action_token_count:
            raise ValueError(f"action turn emitted {len(token_ids)} tokens; expected {self.action_token_count}")
        for slot, (token_id, allowed_ids) in enumerate(zip(token_ids, self.action_allowed_ids_per_slot, strict=True)):
            if token_id not in allowed_ids:
                raise ValueError(f"action token {token_id} is invalid for slot {slot}")

    def validate_text_tokens(self, token_ids: Sequence[int]) -> None:
        """Require a bounded text turn ending on its learned stop token."""
        if len(token_ids) > self.max_text_tokens:
            raise ValueError(f"text turn emitted {len(token_ids)} tokens; limit is {self.max_text_tokens}")
        stops = (
            (self.text_stop_token_id,)
            if self.task_done_token_id is None
            else (self.text_stop_token_id, self.task_done_token_id)
        )
        if not token_ids or token_ids[-1] not in stops:
            raise ValueError(f"text turn did not terminate with stop token {self.text_stop_token_id}")
        if any(token_id in stops for token_id in token_ids[:-1]):
            raise ValueError("text turn contains tokens after its stop token")

    def validate_generated_turn(self, token_ids: Sequence[int]) -> TurnKind:
        """Validate one complete generated turn against configured bounds."""
        if not token_ids:
            raise ValueError("generated turn must contain at least one token")
        kind = self.route(token_ids[0])
        if kind is TurnKind.ACTION:
            self.validate_action_tokens(token_ids)
        else:
            self.validate_text_tokens(token_ids)
        return kind
