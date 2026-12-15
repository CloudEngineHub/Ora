"""Qwen3.5 input processing for image, text and video inference."""

from __future__ import annotations

from ora.data.types import BaseObservation
from ora.models.base_adapter import BaseModelAdapter
from ora.models.qwen3_5.adapter_utils import (
    create_qwen3_5_processor,
    encode_special_token_ids,
    encode_vision_boundary_token_ids,
    get_image_stats,
)
from ora.models.qwen3_5.vlm_model import Qwen3_5ModelCfg


class Qwen3_5ModelAdapter(BaseModelAdapter):
    """Convert structured messages and camera frames into a generation prefix."""

    cfg: Qwen3_5ModelCfg

    def __init__(self, cfg: Qwen3_5ModelCfg) -> None:
        super().__init__(cfg)
        self._processor = None
        # Resolve architecture config + image stats once (HF metadata fetches).
        self._hf_config = cfg.get_hf_config()
        self._image_stats = get_image_stats(cfg.arch_source, cfg.min_pixels, cfg.max_pixels)
        self._special_ids: tuple[int, int, int, int] | None = None
        self._vision_boundary_ids: tuple[int, int] | None = None
        # Chat-template override resolved once (reads a vendored .jinja off disk);
        # immutable for the run, so keep it out of the per-sample worker path.
        self._chat_template = cfg.get_chat_template()

    @property
    def render_kwargs(self) -> dict:
        """Preserve historical reasoning and explicit action-turn framing."""
        return {"chat_template": self._chat_template}

    @property
    def processor(self):
        if self._processor is None:
            self._processor = create_qwen3_5_processor(self.cfg.arch_source, self.cfg.min_pixels, self.cfg.max_pixels)
        return self._processor

    @property
    def text_vocabulary_size(self) -> int:
        """Number of tokenizer rows available for language generation."""
        return len(self.processor.tokenizer)

    def _get_special_token_ids(self) -> tuple[int, int, int, int]:
        if self._special_ids is None:
            self._special_ids = encode_special_token_ids(self.processor.tokenizer)
        return self._special_ids

    def _get_vision_boundary_token_ids(self) -> tuple[int, int]:
        if self._vision_boundary_ids is None:
            self._vision_boundary_ids = encode_vision_boundary_token_ids(self.processor.tokenizer)
        return self._vision_boundary_ids

    def prepare_text_prefix(self, obs: BaseObservation, *, enable_thinking: bool = False) -> dict:
        """Prepare an open language turn with the training video eviction layout.

        Args:
            obs: Conversation ending with a user message and bound image/video content.
            enable_thinking: Whether to open a reasoning turn.

        Returns:
            Unbatched native model inputs, including gapped positions and eviction metadata.
        """
        from ora.models.qwen3_5.text_prefix import build_text_prefix

        prepared = BaseObservation(
            kind=obs.kind,
            messages=obs.messages,
            metadata={**obs.metadata, "enable_thinking": True},
        )
        return build_text_prefix(
            prepared,
            processor=self.processor,
            spatial_merge_size=self._hf_config.vision_config.spatial_merge_size,
            image_token_id=self._hf_config.image_token_id,
            video_token_id=self._hf_config.video_token_id,
            max_token_len=self.cfg.max_token_len,
            max_position_embeddings=self._hf_config.text_config.max_position_embeddings,
            special_token_ids=self._get_special_token_ids(),
            vision_boundary_token_ids=self._get_vision_boundary_token_ids(),
            **self.render_kwargs,
            eviction=self.cfg.eviction,
            generation_enable_thinking=enable_thinking,
        )


Qwen3_5ModelCfg.adapter_cls = Qwen3_5ModelAdapter
