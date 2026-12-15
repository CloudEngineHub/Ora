"""Runtime adapter for Qwen3.5 robot action tokens."""

from __future__ import annotations

import torch

from ora.data.types import BaseAction, BaseObservation
from ora.models.base_adapter import (
    FMVLAAdapter,
    reject_video_content,
)
from ora.models.qwen3_5.adapter import Qwen3_5ModelAdapter
from ora.models.qwen3_5.adapter_utils import (
    convert_messages_for_template,
    tokenize_vl_input,
)
from ora.models.qwen3_5_action.config import Qwen3_5ActionModelCfg
from ora.models.qwen3_vl.vision_utils import normalize_uint8_pixels
from ora.models.qwen3_vl_action.action_content import (
    action_vocab_layout,
    convert_action_content,
    convert_state_content,
    decode_action_tokens,
    drop_trailing_assistant_turn,
    register_action_tokens,
    register_control_tokens,
)


class Qwen3_5ActionModelAdapter(Qwen3_5ModelAdapter):
    """Encode policy observations and decode action tokens for real-time serving."""

    cfg: Qwen3_5ActionModelCfg

    def __init__(self, cfg: Qwen3_5ActionModelCfg) -> None:
        super().__init__(cfg)
        self._state_tokenizer = cfg.state_tokenizer.tokenizer_cls(cfg.state_tokenizer)
        self._action_tokenizer = cfg.action_tokenizer.tokenizer_cls(cfg.action_tokenizer)
        self._action_tokenizer.prepare()
        # Resolve the vocab layout ONCE here — action_vocab_layout calls
        # cfg.get_tokenizer() (a fresh AutoTokenizer.from_pretrained), so it must
        # never run in a per-sample path.
        self._base_tokenizer_len, self._num_action_tokens = action_vocab_layout(cfg)
        self._tokens_registered = False

    @property
    def processor(self):
        # Register action tokens (then control tokens, contiguous after them)
        # the first time the (lazy) processor is built — in-worker, so every
        # worker's tokenizer carries them. Idempotent.
        proc = super().processor
        if not self._tokens_registered:
            register_action_tokens(
                proc.tokenizer,
                self._num_action_tokens,
                self.cfg.control_tokens,
                base_tokenizer_len=self._base_tokenizer_len,
            )
            register_control_tokens(
                proc.tokenizer,
                self.cfg.control_tokens,
                num_action_tokens=self._num_action_tokens,
            )
            self._tokens_registered = True
        return proc

    @property
    def text_vocabulary_size(self) -> int:
        """Language vocabulary boundary before registered action tokens."""
        return self._base_tokenizer_len

    def _prepare_decode_inputs(
        self,
        obs: BaseObservation,
        model: torch.nn.Module,
        *,
        enable_thinking: bool,
        is_action_generation: bool = False,
        normalize_pixels: bool = True,
    ) -> tuple[dict, int]:
        """Render a robot observation for decoding and move its image and token tensors to the device."""
        reject_video_content(obs, "Qwen3.5 action inference")
        cfg = self.cfg
        proc = self.processor
        messages = convert_state_content(obs.messages, self._state_tokenizer, cfg.state_norm_type)
        messages = convert_action_content(
            messages,
            self._action_tokenizer,
            cfg.action_norm_type,
            obs.embodiment_id,
        )
        # Drop the trailing assistant turn (the future-action target); reopened below
        # via add_generation_prompt. Shared rule — see drop_trailing_assistant_turn.
        messages = drop_trailing_assistant_turn(messages)
        template_messages = convert_messages_for_template(messages)

        pil_images = obs.collect_images() or None
        processor_output = tokenize_vl_input(
            proc,
            template_messages,
            pil_images,
            tools=obs.metadata.get("tools"),
            enable_thinking=enable_thinking,
            add_generation_prompt=True,
            is_action_generation=is_action_generation,
            **self.render_kwargs,
        )
        input_ids = processor_output.input_ids
        attention_mask = processor_output.attention_mask
        mm_token_type_ids = processor_output.mm_token_type_ids
        pixel_values = processor_output.pixel_values
        image_grid_thw = processor_output.image_grid_thw
        from ora.models.qwen3_5.multimodal import validate_processor_output

        validate_processor_output(
            processor_output,
            spatial_merge_size=self._hf_config.vision_config.spatial_merge_size,
            placeholder_token_ids={
                "image": self._hf_config.image_token_id,
                "video": self._hf_config.video_token_id,
            },
        )
        device = next(model.parameters()).device
        input_ids = input_ids.unsqueeze(0)
        attention_mask = attention_mask.unsqueeze(0)
        mm_token_type_ids = mm_token_type_ids.unsqueeze(0)
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        mm_token_type_ids = mm_token_type_ids.to(device)
        if image_grid_thw is not None:
            image_grid_thw = image_grid_thw.to(device)
        if pixel_values is not None:
            assert pixel_values.dtype == torch.uint8, (
                f"pixel_values must be uint8 (adapter contract); got {pixel_values.dtype}"
            )
            pixel_values = pixel_values.to(device)
            if normalize_pixels:
                mean, std = self._image_stats
                pixel_values = normalize_uint8_pixels(pixel_values, torch.bfloat16, mean, std)

        gen_inputs = dict(
            input_ids=input_ids,
            attention_mask=attention_mask,
            mm_token_type_ids=mm_token_type_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
        )
        return gen_inputs, input_ids.shape[1]

    def _finalize_action(
        self, token_ids: list[int], action_stats: dict, return_token_text: bool
    ) -> BaseAction | tuple[BaseAction, str]:
        """Decode a validated action-token span into a physical ``BaseAction``.

        ``decode_action_tokens`` (de-tokenize) → ``_denormalize`` → ``BaseAction``. When
        ``return_token_text`` is set, also return the exact ``<|action_i|>`` string the model
        emitted, decoded with skip_special_tokens=False so the registered action tokens (added
        as special) round-trip; the multi-turn driver appends this verbatim as the acted
        assistant turn so the next step's prefix matches this decode.
        """
        base_len, num_action_tokens = self._base_tokenizer_len, self._num_action_tokens
        norm_chunk = decode_action_tokens(token_ids, base_len, num_action_tokens, self._action_tokenizer)
        denorm = FMVLAAdapter._denormalize(norm_chunk, self.cfg.action_norm_type, action_stats)
        action = BaseAction(
            actions=torch.from_numpy(denorm),
            action_mask=torch.ones(denorm.shape, dtype=torch.bool),
        )
        if return_token_text:
            action_token_text = self.processor.tokenizer.decode(token_ids, skip_special_tokens=False)
            return action, action_token_text
        return action


Qwen3_5ActionModelCfg.adapter_cls = Qwen3_5ActionModelAdapter
