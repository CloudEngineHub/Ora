"""Checkpoint configuration for action-token inference."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal

from pydantic import AfterValidator, Field, SerializeAsAny, field_validator, model_validator

from ora.models.base_module import NormType
from ora.models.qwen3_5.vlm_model import Qwen3_5ArchSource, Qwen3_5ModelCfg
from ora.models.tokenizers import (
    ActionTokenizerCfg,
    BinningStateTokenizerCfg,
    FASTActionTokenizerCfg,
    StateTokenizerCfg,
)


def _local_arch_source(value: str) -> str:
    if value != "." and not (Path(value).is_absolute() and (Path(value) / "config.json").is_file()):
        raise ValueError("Local architecture source must be a checkpoint directory containing config.json")
    return value


class Qwen3_5ActionModelCfg(Qwen3_5ModelCfg):
    """Tokenizer, normalization and action scheduling for a released policy."""

    arch_source: Qwen3_5ArchSource | Annotated[str, AfterValidator(_local_arch_source)] = "Qwen/Qwen3.5-9B"
    adapter_cls: ClassVar[type]  # set at end of adapter.py
    slug: ClassVar[str] = "qwen3_5_action"
    state_tokenizer: SerializeAsAny[StateTokenizerCfg] = Field(default_factory=BinningStateTokenizerCfg)
    action_tokenizer: SerializeAsAny[ActionTokenizerCfg] = Field(default_factory=FASTActionTokenizerCfg)
    control_tokens: tuple[str, ...] = ()
    action_protocol: Literal["direct_action_v1"]
    trained_replan_stride: int | None = Field(default=None, gt=0)
    trained_action_start_offset_steps: int = Field(default=0, ge=0)
    action_norm_type: NormType = "quantile"
    state_norm_type: NormType = "quantile"
    max_action_steps: int = 16

    @field_validator("control_tokens", mode="before")
    @classmethod
    def _coerce_control_tokens_tuple(cls, value):
        # checkpoint config.yaml round-trip: JSON serializes the tuple as a
        # list, and strict mode would reject it on model_validate
        return tuple(value) if isinstance(value, list) else value

    @field_validator("control_tokens")
    @classmethod
    def _validate_control_tokens(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        from ora.models.qwen3_vl_action.action_content import validate_control_tokens

        validate_control_tokens(value)
        return value

    @property
    def emitted_action_horizon(self) -> int | None:
        """Fixed action rows emitted by the configured tokenizer, when defined."""
        return self.action_tokenizer.emitted_action_horizon

    @classmethod
    def resolve_checkpoint_artifacts(cls, checkpoint_dir: Path, config: dict[str, Any]) -> dict[str, Any]:
        """Resolve tokenizer-owned paths against a portable checkpoint."""
        config = super().resolve_checkpoint_artifacts(checkpoint_dir, config)
        if config.get("arch_source") == ".":
            config["arch_source"] = str(checkpoint_dir.resolve(strict=True))
        action_tokenizer_config = config.get("action_tokenizer")
        if not isinstance(action_tokenizer_config, dict):
            return config
        action_tokenizer = ActionTokenizerCfg.model_validate(action_tokenizer_config)
        config["action_tokenizer"] = action_tokenizer.resolve_artifacts(checkpoint_dir, action_tokenizer_config)
        return config

    @model_validator(mode="after")
    def _check_action_serving_contract(self):
        self.validate_action_serving_contract()
        return self

    def validate_action_serving_contract(self) -> None:
        """Recheck tokenizer normalization, rollout cadence, and action-offset invariants."""
        self._validate_control_tokens(self.control_tokens)
        tokenizer_norm_type = getattr(self.action_tokenizer, "norm_type", None)
        if tokenizer_norm_type is not None and tokenizer_norm_type != self.action_norm_type:
            raise ValueError(
                f"action_norm_type={self.action_norm_type!r} does not match "
                f"action_tokenizer.norm_type={tokenizer_norm_type!r}."
            )

        emitted_horizon = self.emitted_action_horizon
        if emitted_horizon is None and self.trained_action_start_offset_steps:
            raise ValueError("trained_action_start_offset_steps requires a fixed emitted action horizon")
        if (
            emitted_horizon is not None
            and self.trained_replan_stride is not None
            and self.trained_replan_stride != emitted_horizon
        ):
            raise ValueError(
                f"trained_replan_stride={self.trained_replan_stride} does not match "
                f"the fixed emitted_action_horizon={emitted_horizon}."
            )
        if emitted_horizon is not None and self.trained_action_start_offset_steps > emitted_horizon:
            raise ValueError(
                "trained_action_start_offset_steps must not exceed the fixed "
                f"emitted_action_horizon={emitted_horizon}, got "
                f"{self.trained_action_start_offset_steps}."
            )
        supports_offset = getattr(self.action_tokenizer, "supports_action_start_offset", None)
        if callable(supports_offset) and not supports_offset(self.trained_action_start_offset_steps):
            raise ValueError(
                "trained_action_start_offset_steps="
                f"{self.trained_action_start_offset_steps} is outside the action tokenizer's "
                f"supported range {self.action_tokenizer.expected_action_start_offset_range}."
            )
