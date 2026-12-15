"""Per-session configuration for the policy server."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ora.rl.rollout.sglang_protocol import Qwen35SglangProtocolCfg


class Qwen35SglangSessionCfg(BaseModel):
    """Token protocol, sampling distribution, image geometry and episode budgets."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    protocol: Qwen35SglangProtocolCfg
    temperature: float = Field(default=1.0, ge=1e-6)
    max_text_tokens: int = Field(default=512, gt=0)
    max_context_tokens: int = Field(default=16_384, gt=0)
    max_chronological_tokens: int = Field(default=131_072, gt=0)
    newline_token_id: int = Field(ge=0)
    image_token_id: int = Field(ge=0)
    hidden_size: int = Field(gt=0)
    capture_visual_features: bool = True

    @model_validator(mode="after")
    def validate_budget(self) -> Qwen35SglangSessionCfg:
        if self.max_text_tokens < len(self.protocol.action_schedule) + 1:
            raise ValueError("The generation budget must fit every action slot and its forced stop.")
        if max(self.newline_token_id, self.image_token_id) >= self.protocol.vocabulary_size:
            raise ValueError("Observation and suffix tokens must belong to the checkpoint vocabulary.")
        return self
