"""Render structured Qwen3.5 messages and preprocess their vision inputs."""

from __future__ import annotations

import json
from functools import lru_cache
from importlib.metadata import version
from typing import Any

import torch

from ora.data.types import Content, DegenerateSampleError, Message, ReasoningContent, TextContent
from ora.models.qwen3_5.multimodal import QWEN3_5_MODALITY_SPEC_BY_NAME, Qwen3_5ProcessorOutput
from ora.models.tool_calls import parse_tool_calls

_LEGACY_VIDEO_PROCESSOR = tuple(int(part) for part in version("transformers").split(".")[:2]) == (5, 5)

# Qwen's smart resize rejects images outside this aspect ratio.
_MAX_IMAGE_ASPECT_RATIO = 200.0


def convert_spatial_content(messages: list[Message]) -> list[Message]:
    """Convert spatial content to Qwen3.5 grounding JSON.

    Qwen3.5 grounds with plain-text JSON (no special tokens) in [0, 1000]
    relative coords:
      BboxContent  -> {"bbox_2d": [x1, y1, x2, y2], "label": ...}
      PointContent -> {"point_2d": [x, y], "label": ...}
      PathContent  -> {"path_2d": [[x1, y1], [x2, y2], ...], "label": ...}

    Surface form follows the run's ``inline`` flag:

    - ``inline=True`` (the mid-sentence CoT form, e.g. the XDOF interleaved corpus):
      each object renders as its OWN single-backtick span ``` `{"point_2d": [x, y],
      "label": ...}` ```, spliced into the prose. This is byte-identical to how the
      labeler authored it — the labels carry one backtick-wrapped object per grounding,
      NOT a merged array, even when several sit in one clause (they are joined by prose,
      which is separate ``text`` parts). Inline groundings therefore do NOT group.
    - ``inline`` absent/False (a standalone detection answer, e.g. the grounding
      cookbook): a run of consecutive objects groups into ONE ````json``-fenced array.

    A run flushes when the ``span`` OR the ``inline`` form changes, or a non-spatial
    part intervenes. Coordinates are rounded to ints; ``label`` and ``camera`` are
    included per-object when present and omitted when absent/None — ``camera`` renders
    inside the object (``{"point_2d": …, "label": …, "camera": "base_0_rgb"}``), the
    view the coordinate names, which the expander labels each image with too.

    Args:
        messages: Raw conversation with structured grounding parts.
    """
    converted: list[Message] = []
    for msg in messages:
        new_content: list[Content] = []
        buffer: list[dict] = []  # pending spatial objects to flush as one JSON array
        # The sub-span the buffered run belongs to, read from the grounding item's
        # `span` (set by the reader). A grounding is lowered to text IN PLACE, so a
        # reasoning-span coordinate must emit a `reasoning` part and an answer
        # coordinate a plain `text` part — otherwise `convert_messages_for_template`,
        # which buckets by part TYPE, would sort a reasoning coordinate into the answer
        # and splice the thinking shut around it. Reading the span off the item (rather
        # than inferring from a neighbouring part) is what makes the two cases
        # distinguishable at all: they parse to identical part lists otherwise.
        buffer_span: str | None = None
        # The surface form the buffered run renders in (from the item's `inline`
        # flag). Held per-run beside `buffer_span` because inline and block are
        # different renders — a run switching form must flush, not merge.
        buffer_inline: bool = False

        def emit(text: str) -> None:
            if buffer_span == "reasoning":
                new_content.append(ReasoningContent(type="reasoning", text=text))
            else:
                new_content.append(TextContent(type="text", text=text))

        def flush() -> None:
            if not buffer:
                return
            # ensure_ascii=False: Qwen3.5 grounds with raw UTF-8 labels (it is
            # multilingual); escaping non-ASCII to \uXXXX would train an
            # off-distribution surface form.
            if buffer_inline:
                # One single-backtick span PER object, spliced into the prose — the
                # authored mid-sentence form. Inline groundings never merge into an
                # array (the labeler wrote one backtick-wrapped object each), so emit
                # each buffered object as its own part.
                for obj in buffer:
                    emit("`" + json.dumps(obj, ensure_ascii=False) + "`")
            else:
                emit("```json\n" + json.dumps(buffer, ensure_ascii=False) + "\n```")
            buffer.clear()

        for part in msg["content"]:
            if part["type"] in ("bbox", "point", "path"):
                span = part.get("span")
                inline = bool(part.get("inline"))
                # A run may not straddle a span OR surface-form boundary — flush the
                # open run first if either differs from the pending one.
                if buffer and (span != buffer_span or inline != buffer_inline):
                    flush()
                buffer_span = span
                buffer_inline = inline
                if part["type"] == "bbox":
                    x1, y1, x2, y2 = part["bbox"]
                    obj: dict = {"bbox_2d": [round(x1), round(y1), round(x2), round(y2)]}
                elif part["type"] == "point":
                    x, y = part["point"]
                    obj = {"point_2d": [round(x), round(y)]}
                else:
                    obj = {"path_2d": [[round(x), round(y)] for x, y in part["path"]]}
                if part.get("label") is not None:
                    obj["label"] = part["label"]
                # The view the coordinate was measured in, when the item names one. Rendered
                # into the object (the form the labeler authored — camera inside the {...}), so
                # a multi-view observation's grounding resolves to its camera. The expander
                # labels each image by this same episode-local key, so the reference binds.
                if part.get("camera") is not None:
                    obj["camera"] = part["camera"]
                buffer.append(obj)
            else:
                flush()
                new_content.append(part)
        flush()
        # Preserve message-level policy metadata (loss, attention_lifespan) while
        # replacing only the lowered content.
        converted.append({**msg, "content": new_content})
    return converted


# ---------------------------------------------------------------------------
# Agentic content conversion (reasoning / tool calls / tool outputs)
# ---------------------------------------------------------------------------


def validate_eviction_render_capabilities(messages: list[Message], tools: object | None) -> None:
    """Reject chat structures whose rendered turns cannot be mapped for eviction."""
    if tools:
        raise ValueError(
            "nontrivial context eviction does not support a tools preamble "
            "(it renders an implicit system turn with no source-message mapping)"
        )
    if any(message["role"] == "tool" for message in messages):
        raise ValueError("nontrivial context eviction does not support tool-role messages")


def convert_messages_for_template(messages: list[Message]) -> list[dict]:
    """Convert ``BaseObservation`` messages to Qwen3.5 chat-template input dicts.

    The Qwen3.5 chat template reads **structured message fields**, not inline
    content parts, for agentic content:

    - ``ReasoningContent`` → ``message["reasoning_content"]`` (rendered inside
      ``<think>...</think>``).
    - ``ToolCallContent`` → ``message["tool_calls"]`` as a list of
      ``{"type": "function", "function": {"name", "arguments"}}`` (rendered as
      ``<tool_call><function=...>`` blocks). ``ToolCallContent.text`` accepts
      OpenAI-style JSON arrays or newline-separated
      ``function_name(keyword=value)`` calls; both are parsed here.
    - ``ToolOutputContent`` → the message's content string (the template wraps
      a ``"tool"``-role turn in ``<tool_response>...</tool_response>``).

    Text and spatial (bbox/point/path) parts are first lowered to text via
    ``convert_spatial_content``. The result is a list of plain dicts suitable
    for ``tokenizer.apply_chat_template``.

    """
    spatial_lowered = convert_spatial_content(messages)

    out: list[dict] = []
    for msg in spatial_lowered:
        role = msg["role"]
        is_action_turn = msg.get("is_action_turn", False)
        if is_action_turn and role != "assistant":
            raise ValueError("Message['is_action_turn']=True is valid only for assistant turns")
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls: list[dict] = []

        for part in msg["content"]:
            ptype = part["type"]
            if ptype == "text":
                text_parts.append(part["text"])
            elif ptype == "image":
                # Image placeholder — apply_chat_template expands it from the
                # processor's image inputs; keep it as a content entry.
                placeholder = QWEN3_5_MODALITY_SPEC_BY_NAME["image"].placeholder
                text_parts.append(f"<|vision_start|>{placeholder}<|vision_end|>")
            elif ptype == "video":
                # Video placeholder — the pretrained checkpoint's expected video
                # rendering, emitted identically to the image branch. The processor
                # rewrites the inner ``<|video_pad|>`` into the per-temporal-patch stream
                # ``<t><|vision_start|><|video_pad|>*seqlen<|vision_end|>`` (one block
                # per temporal patch, timestamp text interleaved), so this outer wrap
                # stays and the processor expands the pad.
                placeholder = QWEN3_5_MODALITY_SPEC_BY_NAME["video"].placeholder
                text_parts.append(f"<|vision_start|>{placeholder}<|vision_end|>")
            elif ptype == "reasoning":
                reasoning_parts.append(part["text"])
            elif ptype == "tool_call":
                parsed_calls = parse_tool_calls(part["text"])
                tool_calls.extend(parsed_calls)
            elif ptype == "tool_output":
                text_parts.append(part["text"])
            else:
                raise ValueError(f"convert_messages_for_template: unhandled content type {ptype!r}")

        entry: dict = {"role": role, "content": "".join(text_parts)}
        if is_action_turn:
            if reasoning_parts or tool_calls:
                raise ValueError("an action turn cannot also carry reasoning or tool calls")
            entry["is_action_turn"] = True
        if reasoning_parts:
            entry["reasoning_content"] = "".join(reasoning_parts)
        if tool_calls:
            entry["tool_calls"] = tool_calls
        out.append(entry)

    return out


# ---------------------------------------------------------------------------
# Processor factory
# ---------------------------------------------------------------------------


def _shared_vision_stats(proc) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return shared image/video normalization stats, requiring exact agreement."""
    image_stats = (tuple(proc.image_processor.image_mean), tuple(proc.image_processor.image_std))
    video_stats = (tuple(proc.video_processor.image_mean), tuple(proc.video_processor.image_std))
    if image_stats != video_stats:
        raise ValueError(
            "Qwen3.5 fused vision normalization requires identical image/video mean and std; "
            f"got image={image_stats}, video={video_stats}"
        )
    return image_stats


def create_qwen3_5_processor(arch_source: str, min_pixels: int, max_pixels: int):
    """Create a Qwen3.5 processor configured for uint8 pixel passthrough.

    Disables rescaling and normalization in both the image and video
    processors so ``pixel_values`` / ``pixel_values_videos`` stay uint8 through
    collation / pin_memory / H2D. Normalization happens on GPU in the model
    forward.

    """
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(arch_source, min_pixels=min_pixels, max_pixels=max_pixels)
    proc.image_processor.do_rescale = False
    proc.image_processor.do_normalize = False
    # Same uint8 passthrough for decoded video frames (S2 emits uint8 (T,3,H,W)).
    proc.video_processor.do_rescale = False
    proc.video_processor.do_normalize = False
    _shared_vision_stats(proc)
    return proc


@lru_cache(maxsize=8)
def get_video_token_estimator(arch_source: str):
    """Read video resize and patch parameters from the configured processor."""
    from transformers import AutoVideoProcessor

    from ora.data.token_budget import VideoTokenEstimator

    processor = AutoVideoProcessor.from_pretrained(arch_source)
    return VideoTokenEstimator(
        family="qwen_vl",
        patch_size=processor.patch_size,
        spatial_merge_size=processor.merge_size,
        temporal_patch_size=processor.temporal_patch_size,
        min_pixels=processor.size["shortest_edge"],
        max_pixels=processor.size["longest_edge"],
    )


def get_image_stats(arch_source: str, min_pixels: int, max_pixels: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the shared ``(image_mean, image_std)`` for image/video patches."""
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(arch_source, min_pixels=min_pixels, max_pixels=max_pixels)
    return _shared_vision_stats(proc)


# ---------------------------------------------------------------------------
# Image-token estimation (decode-free)
# ---------------------------------------------------------------------------


def encode_special_token_ids(tokenizer) -> tuple[int, int, int, int]:
    """Encode chat-template special tokens and return ``(im_start, im_end, assistant, nl)``."""
    im_start = tokenizer.encode("<|im_start|>", add_special_tokens=False)
    im_end = tokenizer.encode("<|im_end|>", add_special_tokens=False)
    assistant = tokenizer.encode("assistant", add_special_tokens=False)
    nl = tokenizer.encode("\n", add_special_tokens=False)
    assert len(im_start) == 1, f"Expected '<|im_start|>' as single token, got {im_start}"
    assert len(im_end) == 1, f"Expected '<|im_end|>' as single token, got {im_end}"
    assert len(assistant) == 1, f"Expected 'assistant' as single token, got {assistant}"
    assert len(nl) == 1, f"Expected '\\n' as single token, got {nl}"
    return (im_start[0], im_end[0], assistant[0], nl[0])


def encode_vision_boundary_token_ids(tokenizer) -> tuple[int, int]:
    """Encode and return ``(vision_start, vision_end)`` boundary token ids."""
    vision_start = tokenizer.encode("<|vision_start|>", add_special_tokens=False)
    vision_end = tokenizer.encode("<|vision_end|>", add_special_tokens=False)
    assert len(vision_start) == 1, f"Expected '<|vision_start|>' as single token, got {vision_start}"
    assert len(vision_end) == 1, f"Expected '<|vision_end|>' as single token, got {vision_end}"
    return (vision_start[0], vision_end[0])


# ---------------------------------------------------------------------------
# Eviction turn boundaries
# ---------------------------------------------------------------------------


def extract_turn_spans(
    input_ids: torch.Tensor,
    special_ids: tuple[int, int, int, int],
    message_roles: list[str] | None = None,
) -> "list":
    """Identify each rendered chat turn using its header and source role."""
    from ora.models.qwen3_5.eviction import Turn

    im_start_id, _im_end_id, assistant_token_id, nl_id = special_ids
    ids = input_ids.tolist()
    n = len(ids)
    if n == 0:
        return []
    if ids[0] != im_start_id:
        raise ValueError(
            f"turn stream must open with <|im_start|> (id={im_start_id}); got {ids[0]} — the "
            f"Qwen3.5 chat stream has no BOS, so token 0 is the first turn header."
        )

    # header start index + role for each turn, in order
    starts: list[int] = []
    roles: list[str] = []
    i = 0
    while i < n:
        if ids[i] == im_start_id and i + 2 < n and ids[i + 2] == nl_id:
            starts.append(i)
            roles.append("assistant" if ids[i + 1] == assistant_token_id else "user")
            i += 3
            continue
        i += 1

    if message_roles is not None:
        if len(message_roles) != len(starts):
            raise ValueError(
                f"message_roles has {len(message_roles)} values but the tokenized stream "
                f"contains {len(starts)} message spans"
            )
        invalid_roles = [role for role in message_roles if role not in ("system", "user", "assistant")]
        if invalid_roles:
            raise ValueError(f"message_roles contains unsupported roles {invalid_roles!r}")
        roles = list(message_roles)

    turns = []
    for k, (start, role) in enumerate(zip(starts, roles)):
        end = starts[k + 1] if k + 1 < len(starts) else n  # span to next header (or stream end)
        turns.append(Turn(role=role, start=start, end=end))
    return turns


def tokenize_vl_input(
    proc,
    messages: list[Message],
    pil_images: list | None,
    pil_videos: list | None = None,
    video_timestamps: list | None = None,
    tools: list[dict] | None = None,
    enable_thinking: bool | None = None,
    chat_template: str | None = None,
    add_generation_prompt: bool = False,
    is_action_generation: bool = False,
    generation_enable_thinking: bool | None = None,
) -> Qwen3_5ProcessorOutput:
    """Apply chat template (via tokenizer) + image/video preprocessing + tokenization.

    Args:
        proc: Qwen3.5 ``AutoProcessor`` instance.
        messages: Template-ready message dicts from
            ``convert_messages_for_template`` (spatial lowered, agentic
            reasoning/tool fields lifted).
        pil_images: PIL Images, or None if text-only.
        pil_videos: Pre-sampled video clips as ``(T, 3, H, W)`` uint8 tensors
            (one per ``video`` content item, in message order), or None. These
            are the frames the loader already sampled; the processor consumes
            them as-is (``do_sample_frames=False``) and does NOT resample.
        video_timestamps: Per-frame time in seconds relative to the clip window
            start (one ``(T,)`` sequence per clip, parallel to ``pil_videos``),
            as bound by the loader from the container's real presentation times.
            Drives the ``<X.X seconds>`` text the processor interleaves: the
            processor's ``frames_indices / fps`` timestamp path is fed
            ``frames_indices = timestamps`` with ``fps = 1.0`` so the emitted
            per-temporal-patch labels reproduce these true (drift-correct) times
            rather than an idealized ``k / rate`` cadence — the supervision then
            matches the frame content even for variable-frame-rate sources.
            Required whenever ``pil_videos`` is set; length must equal ``T``.
        tools: OpenAI-format function-schema array (agentic SFT). Forwarded to
            ``apply_chat_template`` so the prompt carries the ``# Tools`` system
            block (the template's ``{%- if tools %}`` no-ops on None).
        enable_thinking: Per-document reasoning on/off flag, forwarded to
            ``apply_chat_template``. The Qwen3.5 project template renders an
            empty think scaffold for language turns when false and preserves
            authored reasoning when true. None uses the template's default.
        chat_template: optional template-string override forwarded to
            ``apply_chat_template``. ``None`` uses the tokenizer's stock template
            (which drops non-final ``<think>``). Qwen3.5 adapters pass the
            canonical project template.
        add_generation_prompt: Open a final assistant turn for generation.
        is_action_generation: Open an action-output assistant turn without a
            language think scaffold. Used only with ``add_generation_prompt``.
        generation_enable_thinking: Optional thinking setting for only the open
            assistant turn. Historical turns retain ``enable_thinking``.

    Returns:
        Named, immutable single-sample processor output. Token tensors have no
        batch dimension and vision payloads retain their per-modality grids.
    """
    # The chat template lives on the tokenizer, not the processor.
    template_kwargs: dict[str, Any] = {}
    if tools is not None:
        template_kwargs["tools"] = tools
    if enable_thinking is not None:
        template_kwargs["enable_thinking"] = enable_thinking
    if chat_template is not None:
        template_kwargs["chat_template"] = chat_template
    if is_action_generation:
        template_kwargs["is_action_generation"] = True
    text = proc.tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=add_generation_prompt and generation_enable_thinking is None,
        **template_kwargs,
    )
    if generation_enable_thinking is not None:
        if not add_generation_prompt or is_action_generation:
            raise ValueError("generation_enable_thinking requires an open language generation prompt")
        prompt_kwargs = {**template_kwargs, "enable_thinking": generation_enable_thinking}
        probe = [{"role": "user", "content": ""}]
        closed = proc.tokenizer.apply_chat_template(probe, tokenize=False, add_generation_prompt=False, **prompt_kwargs)
        opened = proc.tokenizer.apply_chat_template(probe, tokenize=False, add_generation_prompt=True, **prompt_kwargs)
        if not opened.startswith(closed):
            raise ValueError("the chat template's generation prompt must append to the rendered conversation")
        text += opened[len(closed) :]

    if pil_images:
        # Pre-filter images HF's smart_resize would reject (aspect ratio > 200):
        # raise DegenerateSampleError so the iterable dataloader skips the sample
        # without terminating the worker. Some VLM
        # corpora carry pathological banner/strip images (e.g. 204:1).
        for img in pil_images:
            w, h = img.size
            if min(w, h) == 0:
                raise DegenerateSampleError(f"image has a zero dimension (undefined aspect ratio); size={img.size}")
            if max(w, h) / min(w, h) > _MAX_IMAGE_ASPECT_RATIO:
                raise DegenerateSampleError(
                    f"image aspect ratio {max(w, h) / min(w, h):.1f} exceeds the "
                    f"smart_resize cap ({_MAX_IMAGE_ASPECT_RATIO:.0f}); size={img.size}"
                )

    # Video preprocessing metadata. The frames are pre-sampled, so tell the
    # processor NOT to resample (``do_sample_frames=False``). The processor stamps
    # each temporal patch at ``frames_indices / fps`` seconds; we hand it the
    # loader's true per-frame timestamps as ``frames_indices`` with ``fps = 1.0``,
    # so the emitted ``<X.X seconds>`` text reproduces those drift-correct times
    # (window-relative, 0 == clip start) instead of an idealized cadence. Only the
    # timestamp text depends on this — the pixel/grid path ignores frames_indices
    # under ``do_sample_frames=False``.
    if pil_videos and _LEGACY_VIDEO_PROCESSOR:
        # Retain the document's outer video wrapper around the processed temporal patches.
        placeholder = "<|vision_start|><|video_pad|><|vision_end|>"
        text = text.replace(placeholder, f"<|vision_start|>{placeholder}<|vision_end|>")
    proc_kwargs: dict[str, Any] = {"text": [text], "return_tensors": "pt"}
    if pil_images:
        proc_kwargs["images"] = pil_images
    if pil_videos:
        if video_timestamps is None or len(video_timestamps) != len(pil_videos):
            raise ValueError(
                f"tokenize_vl_input: video_timestamps ({None if video_timestamps is None else len(video_timestamps)}) "
                f"must be provided with one per-frame timestamp sequence per video ({len(pil_videos)})."
            )
        video_metadata = []
        for v, ts in zip(pil_videos, video_timestamps, strict=True):
            frame_times = ts.tolist() if hasattr(ts, "tolist") else list(ts)
            if len(frame_times) != int(v.shape[0]):
                raise ValueError(
                    f"tokenize_vl_input: video_timestamps length ({len(frame_times)}) "
                    f"must equal the frame count T ({int(v.shape[0])})."
                )
            video_metadata.append({"total_num_frames": int(v.shape[0]), "fps": 1.0, "frames_indices": frame_times})
        proc_kwargs["videos"] = pil_videos
        proc_kwargs["video_metadata"] = video_metadata
        proc_kwargs["do_sample_frames"] = False

    # The processor is where a malformed text field surfaces: a lone UTF-16
    # surrogate (U+D800–U+DFFF, e.g. mojibake from a bad emoji re-encode) renders
    # fine through apply_chat_template but is not UTF-8-encodable, so the fast
    # tokenizer's Rust encode_batch rejects it with a TypeError ("TextEncodeInput
    # must be Union[...]"). Re-raise that (and any processor ValueError) as
    # DegenerateSampleError so the iterable dataloader skips just this sample,
    # while any other error still propagates as a genuine contract bug.
    try:
        inputs = proc(**proc_kwargs)
    except (ValueError, TypeError) as e:
        raise DegenerateSampleError(f"processor rejected sample: {e}") from e

    return Qwen3_5ProcessorOutput.from_processor_mapping(inputs)
