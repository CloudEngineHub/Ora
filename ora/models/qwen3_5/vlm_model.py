"""Checkpoint configuration used by the Qwen3.5 inference adapter."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from pydantic import Field, model_validator

from ora.models.base_module import BaseModuleCfg

if TYPE_CHECKING:
    from transformers import Qwen3_5Config

Qwen3_5ArchSource = Literal[
    "Qwen/Qwen3.5-0.8B",
    "Qwen/Qwen3.5-2B",
    "Qwen/Qwen3.5-4B",
    "Qwen/Qwen3.5-9B",
    "Qwen/Qwen3.5-27B",
]


class Qwen3_5ModelCfg(BaseModuleCfg):
    """Text and vision settings required to render checkpoint inputs."""

    slug: ClassVar[str] = "qwen3_5"
    arch_source: Qwen3_5ArchSource = "Qwen/Qwen3.5-9B"
    max_token_len: int = Field(default=8192, gt=0)
    min_pixels: int = Field(default=65536, gt=0)
    max_pixels: int = Field(default=16777216, gt=0)
    attn_implementation: str = "flash_attention_2"
    preserve_thinking: Literal[True] = True
    eviction: bool = False

    def video_token_estimator(self):
        """Count video vision tokens using the configured processor's parameters."""
        from ora.models.qwen3_5.adapter_utils import get_video_token_estimator

        return get_video_token_estimator(self.arch_source).model_copy()

    def get_hf_config(self) -> "Qwen3_5Config":
        """Build the HF ``Qwen3_5Config`` from ``arch_source``.

        Issues an HF metadata fetch; no weights are downloaded. Sets
        ``attn_implementation`` so the built model uses the configured backend.
        """
        from transformers import Qwen3_5Config

        return Qwen3_5Config.from_pretrained(self.arch_source, attn_implementation=self.attn_implementation)

    def get_tokenizer(self):
        """Return the HF tokenizer for ``arch_source``."""
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(self.arch_source)

    def get_chat_template(self) -> str:
        """Return the canonical project Qwen3.5 chat template."""
        from importlib.resources import files

        return (files("ora.models.qwen3_5.chat_templates") / "qwen3_5.jinja").read_text()

    @model_validator(mode="before")
    @classmethod
    def _read_legacy_config(cls, data):
        if not isinstance(data, dict):
            return data
        # Earlier checkpoints also stored optimizer, objective and native decoder settings.
        obsolete = {
            "ce_weight",
            "fm_weight",
            "discard_mtp",
            "mtp_training",
            "master_weight_dtype",
            "freeze_vision_tower",
            "full_attention_checkpoint_every",
            "linear_attention_checkpoint_every",
            "vision_block_checkpoint_every",
            "gdn_fp32_inputs",
            "action_history_masking",
            "loss_category_scales",
            "eviction_decode_cached",
            "eviction_decode_fp32_recurrent",
            "action_sampling_temperature",
            "action_sampling_top_k",
        }
        return {key: value for key, value in data.items() if key not in obsolete}

    @classmethod
    def resolve_checkpoint_artifacts(cls, checkpoint_dir: Path, config: dict[str, Any]) -> dict[str, Any]:
        if config.get("attn_implementation") == "kernels-community/flash-attn":
            config["attn_implementation"] = "flash_attention_2"
        return config
