"""Request-local Qwen3.5 token constraints for batched SGLang generation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Sequence

import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator


@dataclass(frozen=True)
class ProtocolDecision:
    """One prediction's support and whether it is forced context."""

    kind: str
    allowed_token_ids: tuple[int, ...]
    forced: bool = False


class Qwen35SglangProtocolCfg(BaseModel):
    """Immutable checkpoint token protocol sent with each serving request.

    Attributes:
        vocabulary_size: Number of valid checkpoint tokenizer rows.
        text_vocabulary_size: Exclusive upper bound for ordinary text rows.
        think_token_id: Route token starting a reasoning turn.
        stop_token_id: End-of-turn token, sampled in text and forced after actions.
        done_token_id: Optional task-completion control token.
        action_schedule: Allowed token IDs for each fixed-length action slot.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    vocabulary_size: int = Field(gt=0)
    text_vocabulary_size: int = Field(gt=0)
    think_token_id: int = Field(ge=0)
    stop_token_id: int = Field(ge=0)
    done_token_id: int | None = Field(default=None, ge=0)
    action_schedule: tuple[tuple[int, ...], ...]

    @model_validator(mode="after")
    def validate_protocol(self) -> Qwen35SglangProtocolCfg:
        if self.text_vocabulary_size > self.vocabulary_size:
            raise ValueError("Text vocabulary must fit inside the checkpoint vocabulary.")
        if not self.action_schedule or any(not slot for slot in self.action_schedule):
            raise ValueError("Action generation requires nonempty fixed token supports.")
        controls = [self.think_token_id, self.stop_token_id]
        if self.done_token_id is not None:
            controls.append(self.done_token_id)
        if len(set(controls)) != len(controls):
            raise ValueError("Protocol control tokens must be distinct.")
        if self.think_token_id >= self.text_vocabulary_size or self.stop_token_id >= self.text_vocabulary_size:
            raise ValueError("Reasoning and end-of-turn tokens must belong to the text vocabulary.")
        for slot in self.action_schedule:
            if len(set(slot)) != len(slot):
                raise ValueError("Action supports must not contain duplicate token IDs.")
            if set(slot).intersection(controls):
                raise ValueError("Action supports must not contain protocol control tokens.")
        token_ids = [*controls, *(token for slot in self.action_schedule for token in slot)]
        if any(type(token) is not int or not 0 <= token < self.vocabulary_size for token in token_ids):
            raise ValueError("Protocol tokens must be valid checkpoint vocabulary rows.")
        return self

    @cached_property
    def route(self) -> ProtocolDecision:
        tokens = (self.think_token_id, *self.action_schedule[0])
        if self.done_token_id is not None:
            tokens = (*tokens, self.done_token_id)
        return ProtocolDecision("route", tokens)

    @cached_property
    def text(self) -> ProtocolDecision:
        tokens = tuple(range(self.text_vocabulary_size))
        if self.done_token_id is not None and self.done_token_id >= self.text_vocabulary_size:
            tokens = (*tokens, self.done_token_id)
        return ProtocolDecision("text", tokens)

    def decision(self, output_ids: Sequence[int]) -> ProtocolDecision:
        """Select support from this request's generated prefix without mutation."""
        if not output_ids:
            return self.route
        first, last, count = output_ids[0], output_ids[-1], len(output_ids)
        if first == self.think_token_id:
            if last == self.stop_token_id or last == self.done_token_id:
                raise ValueError("Generation continued after a terminal text token.")
            if not 0 <= last < self.text_vocabulary_size:
                raise ValueError("The reasoning prefix contains an invalid text token.")
            return self.text
        if first not in self.action_schedule[0]:
            raise ValueError("Generation continued after a terminal or invalid route.")
        if count > len(self.action_schedule):
            raise ValueError("Generation continued after the action suffix.")
        if last not in self.action_schedule[count - 1]:
            raise ValueError("The generated action token violates its slot support.")
        if count == len(self.action_schedule):
            return ProtocolDecision("forced_action_stop", (self.stop_token_id,), forced=True)
        return ProtocolDecision(f"action:{count}", self.action_schedule[count])


class Qwen35ProtocolLogitProcessor:
    """Apply hard supports using SGLang's per-request generated token histories.

    The processor never advances a shared counter: batch compaction, repeated
    calls and interleaving read the current request prefix. Masks retain allowed
    logits unchanged, so SGLang's subsequent temperature and normalization
    produce the distribution recorded for replay. The forced action stop must
    be recorded as context, excluded from policy decisions and virtual timing.
    """

    supports_uncommitted_output_ids = False

    def __init__(self) -> None:
        self._protocols: dict[str, Qwen35SglangProtocolCfg] = {}
        self._masks: dict[tuple[str, str, torch.device, int], torch.Tensor] = {}

    @classmethod
    def to_str(cls) -> str:
        """Serialize through the serving environment's declared dill dependency."""
        import dill

        return json.dumps({"callable": dill.dumps(cls).hex()})

    def __call__(self, logits: torch.Tensor, custom_param_list: list[dict[str, Any]]) -> torch.Tensor:
        if logits.ndim != 2 or len(custom_param_list) != logits.shape[0]:
            raise ValueError("Each serving logit row requires its own protocol parameters.")
        masks = []
        for params in custom_param_list:
            encoded = params["one_model_protocol"]
            protocol = self._protocols.get(encoded)
            if protocol is None:
                protocol = Qwen35SglangProtocolCfg.model_validate_json(encoded)
                self._protocols[encoded] = protocol
            if logits.shape[-1] < protocol.vocabulary_size:
                raise ValueError("Serving logits do not cover the checkpoint vocabulary.")
            decision = protocol.decision(params["__req__"].output_ids)
            key = (encoded, decision.kind, logits.device, logits.shape[-1])
            mask = self._masks.get(key)
            if mask is None:
                mask = torch.ones(logits.shape[-1], device=logits.device, dtype=torch.bool)
                indices = torch.tensor(decision.allowed_token_ids, device=logits.device, dtype=torch.long)
                mask[indices] = False
                self._masks[key] = mask
            masks.append(mask)
        return logits.masked_fill_(torch.stack(masks), -torch.inf)
