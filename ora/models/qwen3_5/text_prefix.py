"""Build the token, vision, and attention layout for an open Qwen3.5 chat turn."""

from __future__ import annotations

import torch

from ora.data.types import BaseObservation, DegenerateSampleError
from ora.models.qwen3_5.adapter_utils import (
    convert_messages_for_template,
    extract_turn_spans,
    tokenize_vl_input,
    validate_eviction_render_capabilities,
)
from ora.models.qwen3_5.eviction import validate_message_lifespans
from ora.models.qwen3_5.mrope import compute_mrope_positions, validate_mrope_position_range
from ora.models.qwen3_5.multimodal import (
    validate_processor_output,
    video_patch_token_intervals,
)
from ora.models.tool_calls import ToolCallParseError


class ChatPrefixTooLong(ValueError):
    """An inference prefix can be rendered again with fewer video frames."""

    def __init__(self, actual_tokens: int, max_tokens: int):
        self.actual_tokens = actual_tokens
        super().__init__(
            f"chat prefix has {actual_tokens} tokens, exceeding max_token_len={max_tokens}; "
            "start a new conversation or reduce the video's sampling rate"
        )


def build_text_prefix(
    obs: BaseObservation,
    *,
    processor,
    spatial_merge_size: int,
    image_token_id: int,
    video_token_id: int,
    max_token_len: int,
    max_position_embeddings: int,
    special_token_ids: tuple[int, int, int, int],
    vision_boundary_token_ids: tuple[int, int] | None = None,
    chat_template: str | None = None,
    eviction: bool = False,
    generation_enable_thinking: bool = False,
) -> dict:
    """Render historical turns and compile the text, image and video prefix for generation."""
    if obs.kind != "vlm" or not obs.messages or obs.messages[-1]["role"] != "user":
        raise ValueError("a generation prompt requires a language conversation ending with a user message")
    message_roles = [message["role"] for message in obs.messages] + ["assistant"]
    attention_lifespans = [message.get("attention_lifespan") for message in obs.messages] + [None]
    validate_message_lifespans(attention_lifespans)
    has_finite_lifespan = any(lifespan is not None for lifespan in attention_lifespans)
    tools = obs.metadata.get("tools")
    video_entries: list[tuple[int, dict]] = []
    for message_index, message in enumerate(obs.messages):
        message_videos = [content for content in message["content"] if content["type"] == "video"]
        if eviction and message_videos:
            if message["role"] != "user":
                raise ValueError("Qwen3.5 video eviction is supported only on user-message videos")
            if len(message_videos) != 1:
                raise ValueError("Qwen3.5 video eviction supports exactly one video per user message")
            if message.get("attention_lifespan") is not None:
                raise ValueError(
                    "video-patch eviction cannot be combined with finite attention_lifespan on the same message"
                )
        video_entries.extend((message_index, content) for content in message_videos)
    has_video_patch_eviction = eviction and bool(video_entries)
    has_nontrivial_eviction = has_finite_lifespan or has_video_patch_eviction
    if has_nontrivial_eviction and not eviction:
        raise ValueError("finite attention_lifespan requires Qwen3.5 eviction=True")
    if has_nontrivial_eviction:
        from ora.models.qwen3_5.eviction import validate_message_lifespan_layout

        validate_eviction_render_capabilities(obs.messages, tools)
        validate_message_lifespan_layout(message_roles, attention_lifespans)

    try:
        messages = convert_messages_for_template(obs.messages)
    except ToolCallParseError as exc:
        raise DegenerateSampleError(f"invalid tool-call payload: {exc}") from exc
    pil_images = obs.collect_images() or None
    # Preserve actual frame times when rendering temporal-patch labels.
    video_contents = obs.video_contents()
    pil_videos = obs.collect_videos() or None
    video_timestamps = [vc["timestamps"] for vc in video_contents] if pil_videos else None
    enable_thinking = obs.metadata.get("enable_thinking", False)
    processor_output = tokenize_vl_input(
        processor,
        messages,
        pil_images,
        pil_videos=pil_videos,
        video_timestamps=video_timestamps,
        tools=tools,
        enable_thinking=enable_thinking,
        chat_template=chat_template,
        add_generation_prompt=True,
        generation_enable_thinking=generation_enable_thinking,
    )
    token_type_runs = validate_processor_output(
        processor_output,
        spatial_merge_size=spatial_merge_size,
        placeholder_token_ids={
            "image": image_token_id,
            "video": video_token_id,
        },
    )
    input_ids = processor_output.input_ids
    if input_ids.shape[0] > max_token_len:
        raise ChatPrefixTooLong(input_ids.shape[0], max_token_len)
    attention_mask = processor_output.attention_mask
    mm_token_type_ids = processor_output.mm_token_type_ids
    pixel_values = processor_output.pixel_values
    image_grid_thw = processor_output.image_grid_thw
    pixel_values_videos = processor_output.pixel_values_videos
    video_grid_thw = processor_output.video_grid_thw
    patch_intervals_by_message: dict[int, tuple[tuple[int, int], ...]] = {}
    if has_video_patch_eviction:
        if vision_boundary_token_ids is None:
            raise ValueError("vision_boundary_token_ids are required for video-patch eviction")
        if video_grid_thw is None:
            raise ValueError("video-patch eviction input produced no video_grid_thw")
        patch_groups = video_patch_token_intervals(
            input_ids,
            token_type_runs,
            video_grid_thw,
            vision_boundary_token_ids,
        )
        if len(patch_groups) != len(video_entries):
            raise ValueError(
                f"processed video groups ({len(patch_groups)}) do not match source videos ({len(video_entries)})"
            )
        for (message_index, _content), intervals in zip(video_entries, patch_groups, strict=True):
            patch_intervals_by_message[message_index] = intervals

    # 3D MRoPE position ids on CPU (avoids torch.compile graph break in forward). Under eviction
    # these are OVERWRITTEN below with the gapped layout (computed after truncation, inside the
    # eviction block), so skip the standard walk here to avoid double-computing MRoPE per sample.
    position_ids = (
        None
        if eviction and has_nontrivial_eviction
        else compute_mrope_positions(
            input_ids,
            mm_token_type_ids,
            image_grid_thw,
            spatial_merge_size,
            video_grid_thw=video_grid_thw,
            token_type_runs=token_type_runs,
        )
    )

    model_input = {
        "input_ids": input_ids,
        "pixel_values": pixel_values,
        "image_grid_thw": image_grid_thw,
        "pixel_values_videos": pixel_values_videos,
        "video_grid_thw": video_grid_thw,
        "mm_token_type_ids": mm_token_type_ids,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
    }
    if eviction:
        if not has_nontrivial_eviction:
            # All-zero steps retain the entire causal prefix.
            model_input["eviction_step_ids"] = torch.zeros_like(input_ids)
            model_input["eviction_preserved"] = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            from ora.models.qwen3_5.eviction import (
                apply_message_lifespans,
                apply_video_patch_keep_last,
                token_step_preserved,
            )
            from ora.models.qwen3_5.mrope import gapped_mrope_positions

            turns = extract_turn_spans(
                input_ids,
                special_token_ids,
                message_roles=message_roles,
            )
            turns = apply_message_lifespans(turns, attention_lifespans)
            layout = (
                apply_video_patch_keep_last(turns, patch_intervals_by_message) if patch_intervals_by_message else turns
            )
            step_t, pres_t = token_step_preserved(layout)
            model_input["eviction_step_ids"] = torch.tensor(step_t, dtype=torch.long)
            model_input["eviction_preserved"] = torch.tensor(pres_t, dtype=torch.bool)
            position_ids = gapped_mrope_positions(
                layout,
                mm_token_type_ids,
                image_grid_thw,
                spatial_merge_size,
                video_grid_thw=video_grid_thw,
                token_type_runs=token_type_runs,
            )
            model_input["position_ids"] = position_ids
    validate_mrope_position_range(model_input["position_ids"], max_position_embeddings)
    return model_input
