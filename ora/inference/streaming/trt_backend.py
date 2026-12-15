"""Qwen3.5 TRT eviction backend for the streaming session actor."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
import math
import os
import sys
import tempfile
import time
import weakref
from collections import OrderedDict
from collections.abc import AsyncGenerator, Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from PIL import Image

from ora.data.norm_stats import EmbodimentNormStats
from ora.data.types import (
    BaseAction,
    BaseObservation,
    ImageContent,
    Message,
    ReasoningContent,
    RobotStateContent,
    TextContent,
)
from ora.inference.chat_video_sampling import DEFAULT_MAX_DECODED_BYTES, VideoEstimateQuery, plan_chat_video
from ora.inference.streaming.backend import (
    BackendActionResult,
    BackendDebugEvent,
    BackendEvent,
    BackendRouteEvent,
    BackendTaskDoneEvent,
    BackendTextDeltaEvent,
    EpisodeContext,
    Route,
    StreamingAssistantPrefill,
    StreamingBackendSession,
    StreamingChat,
    StreamingObservation,
)
from ora.inference.streaming.image_resize import install_exact_cuda_resize, resize_bicubic_antialias_uint8
from ora.inference.streaming.latency import trace_latency
from ora.inference.trtllm.feature_tap import DEFAULT_DRAFTER_TARGET_LAYERS, TargetFeatureTap, TextTurnObserver
from ora.inference.trtllm.graph_runner import Qwen35XdofGraphRunner
from ora.inference.trtllm.turn_protocol import TurnKind, TurnRoutingCfg
from ora.models.base_adapter import FMVLAAdapter
from ora.models.qwen3_5.mrope import compute_mrope_positions
from ora.models.qwen3_vl.vision_utils import normalize_uint8_pixels
from ora.models.qwen3_vl_action.action_content import ROBOT_TASK_DONE_TOKEN

DEFAULT_CONTEXT_TOKENS = 16384


# Every TRT turn runs on this one thread. A thread's first cuDNN call creates its cuDNN handle, which allocates
# device memory; inside CUDA-graph capture that allocation fails (CUDNN_STATUS_INTERNAL_ERROR_DEVICE_ALLOCATION_FAILED,
# then cudaErrorStreamCaptureInvalidated). asyncio.to_thread could hand a capturing turn to a never-used pool thread.
_TURN_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qwen35-trt-turn")


# Attention workspaces are process-wide, one per launch configuration; every live session's runners may use them.
_LIVE_SESSIONS: weakref.WeakSet = weakref.WeakSet()


def _release_unused_workspaces() -> None:
    """Free attention workspaces whose row count no live session's cached runner still uses."""
    attention = sys.modules.get("ora.inference.trtllm.paged_context_attention")
    if attention is not None:
        # A runner's long appends are its padded or exact prefix rows.
        attention.release_workspaces(
            keep_rows={runner.input_capacity for session in _LIVE_SESSIONS for runner in session._runners.values()}
        )


async def _on_turn_thread(fn: Callable[[], None]) -> None:
    await asyncio.get_running_loop().run_in_executor(_TURN_EXECUTOR, fn)


def _exit_on_lost_context(exc: BaseException) -> None:
    """A sticky CUDA error (device-side assert, illegal address) poisons this process's context: every later session
    would fail too. Exit (70) once the error has reached the client; playground.sh restarts the server."""
    print(f"TRT_CUDA_CONTEXT_LOST {type(exc).__name__}: {str(exc).splitlines()[0]}; exiting for a restart", flush=True)
    asyncio.get_running_loop().call_later(1.0, os._exit, 70)


def _direct_reply_start(ids: torch.Tensor, tokenizer) -> int:
    """Leave the last token of Qwen's closed reasoning block for the forced text route."""
    suffix = tokenizer.encode("<think>\n\n</think>\n\n", add_special_tokens=False)
    if ids[-len(suffix) :].tolist() != suffix:
        raise ValueError("direct reply prefix must end with the native empty reasoning block")
    return suffix[-1]


@dataclass(frozen=True)
class PreparedTrtTurn:
    """One tokenized observation turn ready for a graph runner."""

    input_ids: torch.Tensor
    pixel_values: torch.Tensor
    image_grid_thw: torch.Tensor
    position_ids: torch.Tensor
    mrope_span: int | None = None
    capture_key: tuple[Any, ...] | None = None
    graph_layout_key: tuple[Any, ...] | None = None
    raw_pixel_values: torch.Tensor | None = None
    mm_token_type_ids: torch.Tensor | None = None
    reply_start_token_id: int | None = None

    @property
    def shape_key(self) -> tuple[Any, ...]:
        """Stable graph-bucket identity for one prepared observation."""
        if self.capture_key is not None:
            return self.capture_key
        relative_positions = self.position_ids.detach().to("cpu")
        relative_positions = relative_positions - relative_positions.min()
        digest = hashlib.sha256(relative_positions.contiguous().numpy().tobytes()).hexdigest()
        return (
            self.input_ids.numel(),
            tuple(self.pixel_values.shape),
            tuple(self.image_grid_thw.detach().to("cpu").reshape(-1).tolist()),
            digest,
        )

    @property
    def runner_key(self) -> tuple[Any, ...]:
        """Graph identity with variable trailing state text removed when available."""
        return self.shape_key if self.graph_layout_key is None else self.graph_layout_key


@dataclass(frozen=True)
class _ObservationLayout:
    prefix_input_ids: torch.Tensor
    suffix_input_ids: torch.Tensor
    prefix_mm_token_type_ids: torch.Tensor
    suffix_mm_token_type_ids: torch.Tensor
    image_grid_thw: torch.Tensor


class TrtObservationEncoder(Protocol):
    """Convert one wire observation into checkpoint-faithful TRT tensors."""

    def prepare(
        self,
        observation: StreamingObservation,
        *,
        prompt: str | None,
    ) -> PreparedTrtTurn:
        """Prepare one user turn followed by a bare assistant generation prompt."""

    def prepare_capacity(
        self,
        observation: StreamingObservation,
        *,
        prompt: str | None,
    ) -> PreparedTrtTurn:
        """Prepare the maximum-width state rendering for this visual layout."""

    def prepare_chat(
        self,
        chat: StreamingChat,
        *,
        prompt: str | None,
        include_observation: bool,
    ) -> PreparedTrtTurn:
        """Prepare authored text with a snapshot only at a conversation boundary."""

    def prepare_chat_capacity(
        self,
        chat: StreamingChat,
        *,
        prompt: str | None,
        include_observation: bool,
    ) -> PreparedTrtTurn:
        """Prepare the maximum-width state rendering of an authored chat turn."""

    def prepare_media_chat(self, chat: StreamingChat, *, prompt: str | None, token_budget: int) -> dict[str, Any]:
        """Prepare an uploaded-media language prefix with optional robot observations."""

    def close(self) -> None:
        """Release encoder-owned worker resources."""


class TrtActionDecoder(Protocol):
    """Decode action token IDs into model-native physical actions."""

    def decode(self, token_ids: Sequence[int]) -> np.ndarray:
        """Return an ``(action_horizon, action_dim)`` float32 array."""


def chat_input_capacity(token_count: int) -> int:
    """Padded prefix capacity for an operator-chat turn: 64-token multiples on a 2^(1/4) geometric ladder.

    Any chat length maps to a bucket at most ~19% larger, so turns of similar length share one captured
    runner without bounding the length a chat may have.
    """
    if token_count <= 0:
        raise ValueError("token_count must be positive")
    if token_count <= 64:
        return 64
    step = math.ceil(4 * math.log2(token_count / 64))
    while True:
        capacity = 64 * math.ceil(64 * 2 ** (step / 4) / 64)
        if capacity >= token_count:
            return capacity
        step += 1


class _DeviceAnchor(torch.nn.Module):
    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.empty((), device=device), requires_grad=False)


_LOGGER = logging.getLogger(__name__)


class Qwen35AdapterObservationEncoder:
    """Reuse the Qwen3.5 action adapter's training-format lowering and tokenization."""

    def __init__(
        self,
        adapter: Any,
        norm_stats: EmbodimentNormStats,
        *,
        camera_keys: Sequence[str],
        embodiment_id: str,
        device: torch.device | str,
        enable_promptless_fast_path: bool = False,
    ) -> None:
        self._adapter = adapter
        self._state_stats = norm_stats.state
        self._camera_keys = tuple(camera_keys)
        self._embodiment_id = embodiment_id
        self._device = torch.device(device)
        self._enable_promptless_fast_path = enable_promptless_fast_path
        self._anchor = _DeviceAnchor(torch.device("cpu") if enable_promptless_fast_path else self._device)
        self._observation_layouts: OrderedDict[tuple[Any, ...], _ObservationLayout] = OrderedDict()
        # Per camera shape, the CUDA path verified identical to the CPU processor: a direct-layout route
        # (grid and patch geometry), "processor" for the processor on CUDA tensors, or "cpu".
        self._cuda_image_shapes: dict[tuple[int, ...], Any] = {}
        self._layouts: OrderedDict[tuple[Any, ...], tuple[Any, ...]] = OrderedDict()
        self._image_executor = (
            ThreadPoolExecutor(
                max_workers=len(self._camera_keys),
                thread_name_prefix="qwen35-image",
            )
            if enable_promptless_fast_path
            else None
        )
        # Processor kwargs depend only on static processor configuration; merging validates them anew.
        self._image_kwargs: dict[str, Any] | None = None

    def _state_text(self, observation: StreamingObservation) -> str:
        norm = FMVLAAdapter._normalize(
            observation.state,
            self._adapter.cfg.state_norm_type,
            self._state_stats,
        )
        state = self._adapter._state_tokenizer.encode(norm)
        return f"State: {state};"

    def _observation_content(self, observation: StreamingObservation) -> list:
        """Build the camera and state prefix shared by robot and uploaded-media turns."""
        if len(observation.images) != len(self._camera_keys):
            raise ValueError(
                f"observation has {len(observation.images)} images; "
                f"expected {len(self._camera_keys)} for {self._camera_keys}"
            )
        content = []
        for camera_key, image in zip(self._camera_keys, observation.images, strict=True):
            content.append(TextContent(type="text", text=f"{camera_key}: "))
            content.append(ImageContent(type="image", image=Image.fromarray(image), key=camera_key))
        if observation.proprioception_enabled:
            content.append(
                RobotStateContent(type="robot_state", state=torch.tensor(observation.state), stats=self._state_stats)
            )
        return content

    @staticmethod
    def _find_unique_span(sequence: torch.Tensor, subsequence: torch.Tensor) -> tuple[int, int] | None:
        width = subsequence.numel()
        matches = [
            start
            for start in range(sequence.numel() - width + 1)
            if torch.equal(sequence[start : start + width], subsequence)
        ]
        if len(matches) != 1:
            return None
        return matches[0], matches[0] + width

    @staticmethod
    def _observation_layout_key(observation: StreamingObservation, prompt: str | None) -> tuple[Any, ...]:
        return prompt, tuple(image.shape for image in observation.images)

    def _cache_observation_layout(
        self,
        observation: StreamingObservation,
        input_ids: torch.Tensor,
        mm_token_type_ids: torch.Tensor,
        image_grid_thw: torch.Tensor,
        pixel_values: torch.Tensor,
        *,
        prompt: str | None,
    ) -> None:
        tokenizer = self._adapter.processor.tokenizer
        state_ids = torch.tensor(
            tokenizer.encode(self._state_text(observation), add_special_tokens=False),
            dtype=input_ids.dtype,
        )
        span = self._find_unique_span(input_ids, state_ids)
        state_marker = torch.tensor(tokenizer.encode("State:", add_special_tokens=False), dtype=input_ids.dtype)
        marker_span = self._find_unique_span(input_ids, state_marker)
        # The sensor state must be unambiguous even when the prompt quotes a different state value.
        if span is None or marker_span is None or span[0] != marker_span[0]:
            return
        start, end = span
        if torch.count_nonzero(mm_token_type_ids[start:end]).item() != 0:
            raise RuntimeError("state text overlaps multimodal token rows")
        parallel_pixels, parallel_grid = self._process_images(observation)
        if not torch.equal(parallel_pixels.to(pixel_values.device), pixel_values) or not torch.equal(
            parallel_grid, image_grid_thw
        ):
            raise RuntimeError("parallel observation image preprocessing changed processor output")
        key = self._observation_layout_key(observation, prompt)
        self._observation_layouts[key] = _ObservationLayout(
            prefix_input_ids=input_ids[:start].clone(),
            suffix_input_ids=input_ids[end:].clone(),
            prefix_mm_token_type_ids=mm_token_type_ids[:start].clone(),
            suffix_mm_token_type_ids=mm_token_type_ids[end:].clone(),
            image_grid_thw=image_grid_thw.clone(),
        )
        self._observation_layouts.move_to_end(key)
        while len(self._observation_layouts) > 8:
            self._observation_layouts.popitem(last=False)

    def _process_images(self, observation: StreamingObservation) -> tuple[torch.Tensor, torch.Tensor]:
        if self._image_executor is None:
            raise RuntimeError("observation image executor is disabled")
        processor = self._adapter.processor
        if self._image_kwargs is None:
            self._image_kwargs = processor._merge_kwargs(
                processor.valid_processor_kwargs,
                tokenizer_init_kwargs=processor.tokenizer.init_kwargs,
                return_tensors="pt",
            )["images_kwargs"]
        if self._device.type == "cuda":
            processed = [self._process_image_cuda(image) for image in observation.images]
        else:
            futures = [
                self._image_executor.submit(
                    processor.image_processor,
                    images=[Image.fromarray(image)],
                    **self._image_kwargs,
                )
                for image in observation.images
            ]
            processed = [future.result() for future in futures]
        return (
            torch.cat([item["pixel_values"] for item in processed], dim=0),
            torch.cat([item["image_grid_thw"].to(dtype=torch.long) for item in processed], dim=0),
        )

    def _process_image_cuda(self, image: np.ndarray) -> dict[str, torch.Tensor]:
        """Resize and patchify one HWC uint8 camera image on the GPU, identically to the CPU processor."""
        image_processor = self._adapter.processor.image_processor
        if not self._cuda_image_shapes:
            install_exact_cuda_resize(image_processor)
        shape = tuple(image.shape)
        route = self._cuda_image_shapes.get(shape)
        if route == "cpu" or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            return image_processor(images=[Image.fromarray(image)], **self._image_kwargs)
        # pinned staging + async copy: a pageable upload blocks this thread until the GPU (time-shared with the
        # scheduler process) runs it, which serializes concurrent robots' preparation
        staged = torch.empty(image.shape, dtype=torch.uint8, pin_memory=True)
        staged.numpy()[...] = image
        pixels = staged.to(self._device, non_blocking=True).permute(2, 0, 1)
        if isinstance(route, tuple):
            return self._patchify_cuda(pixels, *route)
        processed = image_processor(images=[pixels], device=self._device, **self._image_kwargs)
        processed = {
            "pixel_values": processed["pixel_values"],
            "image_grid_thw": processed["image_grid_thw"].to("cpu"),
        }
        if route is None:
            # Each new camera shape is checked once against the CPU processor. The direct layout replays the
            # processor's resize-and-patchify; whichever CUDA path matches exactly serves the shape from then on.
            reference = image_processor(images=[Image.fromarray(image)], **self._image_kwargs)

            def identical(candidate: dict[str, torch.Tensor]) -> bool:
                return torch.equal(candidate["pixel_values"].cpu(), reference["pixel_values"]) and torch.equal(
                    candidate["image_grid_thw"], reference["image_grid_thw"]
                )

            grid = reference["image_grid_thw"]
            direct_route = (grid.clone(), *self._patch_geometry(grid))
            if identical(self._patchify_cuda(pixels, *direct_route)):
                self._cuda_image_shapes[shape] = direct_route
            elif identical(processed):
                self._cuda_image_shapes[shape] = "processor"
            else:
                self._cuda_image_shapes[shape] = "cpu"
                _LOGGER.warning("CUDA image preprocessing differs from the CPU processor for %s; using CPU", shape)
                return reference
        return processed

    def _patch_geometry(self, grid: torch.Tensor) -> tuple[int, int, int]:
        processor = self._adapter.processor.image_processor
        patch = self._image_kwargs.get("patch_size") or processor.patch_size
        temporal = self._image_kwargs.get("temporal_patch_size") or processor.temporal_patch_size
        merge = self._image_kwargs.get("merge_size") or processor.merge_size
        return patch, temporal, merge

    @staticmethod
    def _patchify_cuda(
        pixels: torch.Tensor, grid: torch.Tensor, patch: int, temporal: int, merge: int
    ) -> dict[str, torch.Tensor]:
        """The processor's resize and patch layout for one channels-first uint8 image already on the GPU."""
        _, grid_h, grid_w = (int(value) for value in grid[0])
        resized = resize_bicubic_antialias_uint8(pixels, (grid_h * patch, grid_w * patch))
        frames = resized.unsqueeze(0).expand(temporal, -1, -1, -1)
        channels = frames.shape[1]
        patches = frames.reshape(
            1, temporal, channels, grid_h // merge, merge, patch, grid_w // merge, merge, patch
        ).permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
        return {
            "pixel_values": patches.reshape(grid_h * grid_w, channels * temporal * patch * patch),
            "image_grid_thw": grid,
        }

    def _finalize_prepared(
        self,
        *,
        input_ids_cpu: torch.Tensor,
        mm_token_type_ids: torch.Tensor,
        pixel_values: torch.Tensor,
        image_grid_thw_cpu: torch.Tensor,
    ) -> PreparedTrtTurn:
        pixel_shape = tuple(pixel_values.shape)
        grid_rows = tuple(image_grid_thw_cpu.reshape(-1).tolist())
        # Positions and graph keys depend only on the modality layout and image grids, never on token values,
        # so each exact layout is derived once.
        layout_key = (mm_token_type_ids.contiguous().numpy().tobytes(), grid_rows, pixel_shape)
        layout = self._layouts.get(layout_key)
        if layout is None:
            layout = self._derive_layout(input_ids_cpu, mm_token_type_ids, image_grid_thw_cpu, pixel_shape, grid_rows)
            self._layouts[layout_key] = layout
            while len(self._layouts) > 64:
                self._layouts.popitem(last=False)
        else:
            self._layouts.move_to_end(layout_key)
        relative_positions, grid_device, mrope_span, capture_key, graph_layout_key = layout
        mean, std = self._adapter._image_stats
        normalized_pixels = normalize_uint8_pixels(
            pixel_values.to(self._device),
            torch.bfloat16,
            mean,
            std,
        )
        return PreparedTrtTurn(
            input_ids=input_ids_cpu.to(self._device),
            pixel_values=normalized_pixels,
            image_grid_thw=grid_device.clone(),
            position_ids=relative_positions.clone(),
            mrope_span=mrope_span,
            capture_key=capture_key,
            graph_layout_key=graph_layout_key,
            raw_pixel_values=pixel_values,
            mm_token_type_ids=mm_token_type_ids,
        )

    def _derive_layout(
        self,
        input_ids_cpu: torch.Tensor,
        mm_token_type_ids: torch.Tensor,
        image_grid_thw_cpu: torch.Tensor,
        pixel_shape: tuple[int, ...],
        grid_rows: tuple[int, ...],
    ) -> tuple[torch.Tensor, torch.Tensor, int, tuple[Any, ...], tuple[Any, ...]]:
        """Device positions and grids, M-RoPE span and graph keys for one modality layout."""
        position_ids_cpu = compute_mrope_positions(
            input_ids_cpu,
            mm_token_type_ids,
            image_grid_thw_cpu,
            spatial_merge_size=self._adapter._hf_config.vision_config.spatial_merge_size,
        ).unsqueeze(1)
        relative_positions = position_ids_cpu - position_ids_cpu.min()
        mrope_span = int(relative_positions.max()) + 1
        layout_digest = hashlib.sha256(
            mm_token_type_ids.contiguous().numpy().tobytes() + relative_positions.contiguous().numpy().tobytes()
        ).hexdigest()
        capture_key = (input_ids_cpu.numel(), pixel_shape, grid_rows, mrope_span, layout_digest)
        multimodal_rows = (mm_token_type_ids != 0).nonzero(as_tuple=False).reshape(-1)
        graph_layout_key = (
            pixel_shape,
            grid_rows,
            tuple(multimodal_rows.tolist()),
            tuple(mm_token_type_ids.index_select(0, multimodal_rows).tolist()),
        )
        return (
            relative_positions.to(self._device),
            image_grid_thw_cpu.to(self._device),
            mrope_span,
            capture_key,
            graph_layout_key,
        )

    def _prepare_observation_fast(
        self, observation: StreamingObservation, layout: _ObservationLayout
    ) -> PreparedTrtTurn:
        state_ids = torch.tensor(
            self._adapter.processor.tokenizer.encode(
                self._state_text(observation),
                add_special_tokens=False,
            ),
            dtype=torch.int32,
        )
        input_ids_cpu = torch.cat(
            (
                layout.prefix_input_ids,
                state_ids,
                layout.suffix_input_ids,
            )
        )
        mm_token_type_ids = torch.cat(
            (
                layout.prefix_mm_token_type_ids,
                torch.zeros(state_ids.numel(), dtype=layout.prefix_mm_token_type_ids.dtype),
                layout.suffix_mm_token_type_ids,
            )
        )
        pixel_values, image_grid_thw_cpu = self._process_images(observation)
        if not torch.equal(image_grid_thw_cpu, layout.image_grid_thw):
            raise ValueError("observation image preprocessing changed the cached image grid")
        return self._finalize_prepared(
            input_ids_cpu=input_ids_cpu,
            mm_token_type_ids=mm_token_type_ids,
            pixel_values=pixel_values,
            image_grid_thw_cpu=image_grid_thw_cpu,
        )

    def prepare(
        self,
        observation: StreamingObservation,
        *,
        prompt: str | None,
    ) -> PreparedTrtTurn:
        """Lower one observation through the same adapter path used for training."""
        return self._prepare(observation, prompt=prompt)

    def prepare_chat(
        self,
        chat: StreamingChat,
        *,
        prompt: str | None,
        include_observation: bool,
    ) -> PreparedTrtTurn:
        """Place sensors before the first authored turn; retain text-only followups."""
        return self._prepare(
            chat.observation,
            prompt=prompt,
            text=chat.text,
            include_observation=include_observation,
            enable_thinking=chat.enable_thinking,
        )

    def prepare_chat_capacity(
        self,
        chat: StreamingChat,
        *,
        prompt: str | None,
        include_observation: bool,
    ) -> PreparedTrtTurn:
        """Render q99 state only when this turn introduces a snapshot."""
        if include_observation and chat.observation.proprioception_enabled:
            chat = replace(
                chat,
                observation=replace(
                    chat.observation,
                    state=np.asarray(self._state_stats["q99"], dtype=np.float32),
                ),
            )
        return self.prepare_chat(chat, prompt=prompt, include_observation=include_observation)

    def prepare_media_chat(self, chat: StreamingChat, *, prompt: str | None, token_budget: int) -> dict[str, Any]:
        """Decode an upload and render its checkpoint-native language prefix."""
        from ora.inference.qwen3_5_video_chat import decode_chat_video
        from ora.models.qwen3_5.text_prefix import ChatPrefixTooLong
        from ora.models.qwen3_vl_action.action_content import convert_state_content

        content = [] if chat.observation is None else self._observation_content(chat.observation)
        if chat.observation is not None:
            content = convert_state_content(
                [Message(role="user", content=content)],
                self._adapter._state_tokenizer,
                self._adapter.cfg.state_norm_type,
            )[0]["content"]
        text = f"{prompt}\n{chat.text}" if prompt else chat.text

        def prepare(media=None):
            parts = [*content, *([] if media is None else [media]), TextContent(type="text", text=text)]
            messages = [Message(role="user", content=parts)]
            observation = BaseObservation(kind="vlm", messages=messages)
            prepared = self._adapter.prepare_text_prefix(observation, enable_thinking=chat.enable_thinking)
            if not self._adapter.cfg.eviction:
                prepared["eviction_step_ids"] = torch.zeros_like(prepared["input_ids"])
                prepared["eviction_preserved"] = torch.ones_like(prepared["input_ids"], dtype=torch.bool)
            return prepared

        attachment = chat.attachment
        prepared = None
        if attachment is not None:
            if attachment.kind == "image":
                with Image.open(io.BytesIO(attachment.data)) as image:
                    if image.width * image.height * 3 > DEFAULT_MAX_DECODED_BYTES:
                        raise ValueError(f"decoded image exceeds the {DEFAULT_MAX_DECODED_BYTES}-byte media limit")
                    prepared = prepare(ImageContent(type="image", image=image.convert("RGB")))
            else:
                limit = min(token_budget, self._adapter.cfg.max_token_len)
                fixed_tokens = prepare()["input_ids"].numel()
                available = limit - fixed_tokens
                if available <= 0:
                    raise ValueError("not enough remaining context for the observation, video and prompt")
                estimator = self._adapter.cfg.video_token_estimator()
                # Qwen renders a timestamp and two delimiters for each temporal patch.
                framing = len(
                    self._adapter.processor.tokenizer.encode(
                        "<0.0 seconds><|vision_start|><|vision_end|>", add_special_tokens=False
                    )
                )
                with tempfile.TemporaryDirectory(prefix="streaming-video-") as directory:
                    path = Path(directory) / ("upload" + Path(attachment.name).suffix)
                    path.write_bytes(attachment.data)
                    options = attachment.sampling_options()
                    for attempt in range(3):
                        video = decode_chat_video(
                            str(path),
                            self._adapter.cfg,
                            token_budget=available,
                            tokens_per_timestamp=framing,
                            max_decoded_bytes=DEFAULT_MAX_DECODED_BYTES,
                            strict_video_token_budget=True,
                            **options,
                        )
                        # Bound frames and presentation timestamps own the decoded input.
                        del video["url"]
                        try:
                            prepared = prepare(video)
                            actual = prepared["input_ids"].numel()
                        except ChatPrefixTooLong as exc:
                            actual = exc.actual_tokens
                        if actual <= limit:
                            break
                        frames, _, height, width = video["frames"].shape
                        if frames == 1 or attempt == 2:
                            raise ValueError("not enough remaining context for the observation, video and prompt")
                        visual = estimator.video_tokens(frames, height, width)
                        groups = math.ceil(frames / estimator.temporal_patch_size)
                        framing = max(framing, math.ceil((actual - fixed_tokens - visual - 2) / groups))
                        # Replan from metadata using the measured overhead, then try one frame
                        # if variable presentation timestamps still disagree with the estimate.
                        options["max_frames"] = frames - 1 if attempt == 0 else 1
                        prepared = None
                        del video
        if prepared is None:
            prepared = prepare()
        if prepared["input_ids"].numel() > token_budget:
            raise ValueError("not enough remaining context for the observation, attachment and prompt")
        return prepared

    def _prepare(
        self,
        observation: StreamingObservation,
        *,
        prompt: str | None,
        text: str | None = None,
        include_observation: bool = True,
        enable_thinking: bool = True,
    ) -> PreparedTrtTurn:
        if include_observation and len(observation.images) != len(self._camera_keys):
            raise ValueError(
                f"observation has {len(observation.images)} images; "
                f"expected {len(self._camera_keys)} for {self._camera_keys}"
            )
        cache_layout = (
            self._enable_promptless_fast_path
            and text is None
            and include_observation
            and observation.proprioception_enabled
        )
        if cache_layout:
            layout_key = self._observation_layout_key(observation, prompt)
            layout = self._observation_layouts.get(layout_key)
            if layout is not None:
                self._observation_layouts.move_to_end(layout_key)
                return self._prepare_observation_fast(observation, layout)
        content = self._observation_content(observation) if include_observation else []
        if prompt:
            content.append(TextContent(type="text", text=prompt))
        if text is not None:
            content.append(TextContent(type="text", text=f"\n{text}" if prompt else text))
        obs = BaseObservation(
            kind="vla",
            messages=[Message(role="user", content=content)],
            embodiment_id=self._embodiment_id,
        )
        obs.metadata["enable_thinking"] = enable_thinking
        model_input, _prompt_len = self._adapter._prepare_decode_inputs(
            obs,
            self._anchor,
            enable_thinking=enable_thinking,
            is_action_generation=enable_thinking,
            normalize_pixels=False,
        )
        input_ids_cpu = model_input["input_ids"].reshape(-1).to(device="cpu", dtype=torch.int32)
        mm_token_type_ids = model_input["mm_token_type_ids"].reshape(-1).to("cpu")
        reply_start = None
        if not enable_thinking:
            reply_start = _direct_reply_start(input_ids_cpu, self._adapter.processor.tokenizer)
            input_ids_cpu = input_ids_cpu[:-1]
            mm_token_type_ids = mm_token_type_ids[:-1]
        image_grid_thw = model_input["image_grid_thw"]
        pixel_values = model_input["pixel_values"]
        if include_observation:
            if image_grid_thw is None or pixel_values is None:
                raise ValueError("Qwen3.5 XDOF observation turns require image_grid_thw and pixel_values")
            image_grid_thw_cpu = image_grid_thw.to("cpu")
        else:
            if image_grid_thw is not None or pixel_values is not None:
                raise ValueError("text-only chat turns must not contain image tensors")
            image_grid_thw_cpu = torch.empty((0, 3), dtype=torch.long)
            pixel_values = torch.empty(0, dtype=torch.uint8)
        if cache_layout:
            self._cache_observation_layout(
                observation,
                input_ids_cpu,
                mm_token_type_ids,
                image_grid_thw_cpu,
                pixel_values,
                prompt=prompt,
            )
        prepared = self._finalize_prepared(
            input_ids_cpu=input_ids_cpu,
            mm_token_type_ids=mm_token_type_ids,
            pixel_values=pixel_values,
            image_grid_thw_cpu=image_grid_thw_cpu,
        )
        return replace(prepared, reply_start_token_id=reply_start) if reply_start is not None else prepared

    def prepare_capacity(
        self,
        observation: StreamingObservation,
        *,
        prompt: str | None,
    ) -> PreparedTrtTurn:
        """Render the maximum-width state tokenization for this visual layout."""
        if not observation.proprioception_enabled:
            return self.prepare(observation, prompt=prompt)
        capacity_observation = replace(
            observation,
            state=np.asarray(self._state_stats["q99"], dtype=np.float32),
        )
        prepared = self.prepare(capacity_observation, prompt=prompt)
        layout = self._observation_layouts.get(self._observation_layout_key(observation, prompt))
        if not self._enable_promptless_fast_path or layout is None:
            return prepared
        tokenizer = self._adapter.processor.tokenizer
        state_dim = len(self._state_stats["mean"])
        state_prefix_tokens = len(tokenizer.encode("State: ", add_special_tokens=False))
        middle_tokens = max(len(tokenizer.encode(f"{bin_id} ", add_special_tokens=False)) for bin_id in range(256))
        final_tokens = max(len(tokenizer.encode(f"{bin_id};", add_special_tokens=False)) for bin_id in range(256))
        state_capacity = state_prefix_tokens + (state_dim - 1) * middle_tokens + final_tokens
        input_capacity = layout.prefix_input_ids.numel() + state_capacity + layout.suffix_input_ids.numel()
        if input_capacity < prepared.input_ids.numel():
            raise RuntimeError("derived state-token capacity is smaller than q99 rendering")
        return replace(
            prepared,
            input_ids=prepared.input_ids.new_zeros(input_capacity),
            position_ids=prepared.position_ids.new_zeros((*prepared.position_ids.shape[:-1], input_capacity)),
        )

    def close(self) -> None:
        """Release observation image preprocessing workers."""
        if self._image_executor is not None:
            self._image_executor.shutdown(wait=True)


class Qwen35AdapterActionDecoder:
    """Delegate token decoding and denormalization to the canonical action adapter."""

    def __init__(
        self,
        adapter: Any,
        norm_stats: EmbodimentNormStats,
        *,
        device: torch.device | str = "cpu",
    ) -> None:
        self._adapter = adapter
        self._action_stats = norm_stats.action
        self._adapter._action_tokenizer.configure_decode_device(device)

    def decode(self, token_ids: Sequence[int]) -> np.ndarray:
        """Decode and denormalize one complete fixed action-token schedule."""
        action = self._adapter._finalize_action(
            list(token_ids),
            self._action_stats,
            False,
        )
        if not isinstance(action, BaseAction):
            raise TypeError("action adapter returned token text when only BaseAction was requested")
        return action.actions.float().cpu().numpy().astype(np.float32, copy=False)


@dataclass(frozen=True)
class Qwen35TrtBackendCfg:
    """Runtime settings that do not belong to checkpoint tokenization."""

    temperature: float | None = None
    top_k: int | None = None
    text_temperature: float | None = None
    text_top_k: int | None = None
    action_temperature: float | None = None
    action_top_k: int | None = None
    allow_recurrent_approximation: bool = False
    fixed_capacity_state_padding: bool = False
    promptless_fast_path: bool = True
    max_cached_runners: int = 4
    max_cached_runner_tokens: int = 16384
    prevent_repeated_action_turns: bool = False
    adaptive_action_temperature: bool = True
    mtp: bool = False
    max_text_tokens: int = 512
    text_graph_capacity: int = DEFAULT_CONTEXT_TOKENS
    gripper_diagnostics_path: str | None = None
    gripper_state_noise: float = 0.0
    gripper_state_noise_seed: int = 42
    action_decoder_device: str = "cpu"
    allowed_input_lengths: frozenset[int] | None = None
    # DFlash speculative text decoding: the drafter checkpoint dir. Its context cache holds the target's whole
    # context window (text_graph_capacity rows), so speculation runs wherever plain decoding does.
    text_drafter: str | None = None
    # Keep a closed episode's session (K/V storage, recurrent state, runners and their captured graphs) and start
    # the next episode on it, instead of rebuilding and recapturing everything.
    reuse_sessions: bool = False
    drafter_precision: str = "fp8-row"

    def media_chat_budget(self, preserved_tokens: int = 0) -> int:
        """Reserve the reply and its four framing tokens before fitting an attachment."""
        return self.text_graph_capacity - preserved_tokens - self.max_text_tokens - 4

    def __post_init__(self) -> None:
        if self.temperature is not None:
            if self.text_temperature is not None or self.action_temperature is not None:
                raise ValueError("legacy temperature cannot be combined with route-specific temperatures")
            object.__setattr__(self, "text_temperature", float(self.temperature))
            object.__setattr__(self, "action_temperature", float(self.temperature))
        else:
            object.__setattr__(
                self,
                "text_temperature",
                0.0 if self.text_temperature is None else float(self.text_temperature),
            )
            object.__setattr__(
                self,
                "action_temperature",
                0.05 if self.action_temperature is None else float(self.action_temperature),
            )
        if self.top_k is not None:
            if self.text_top_k is not None or self.action_top_k is not None:
                raise ValueError("legacy top_k cannot be combined with route-specific top-k values")
            object.__setattr__(self, "text_top_k", self.top_k)
            object.__setattr__(self, "action_top_k", self.top_k)
        else:
            object.__setattr__(self, "text_top_k", 10 if self.text_top_k is None else self.text_top_k)
            object.__setattr__(self, "action_top_k", 25 if self.action_top_k is None else self.action_top_k)
        if self.adaptive_action_temperature and not 0 <= self.action_temperature <= 1:
            raise ValueError("action_temperature must be in [0, 1] when adaptive_action_temperature is enabled")
        for name in ("text_temperature", "action_temperature"):
            value = getattr(self, name)
            assert value is not None
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        for name in ("text_top_k", "action_top_k"):
            value = getattr(self, name)
            assert value is not None
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.mtp:
            if self.text_temperature != 0 or self.action_temperature != 0:
                raise ValueError("MTP decoding requires text_temperature=0 and action_temperature=0")
            if self.adaptive_action_temperature:
                raise ValueError("MTP decoding requires adaptive_action_temperature=False")
            if self.gripper_diagnostics_path is not None:
                raise ValueError("MTP decoding does not support gripper diagnostics")
            if self.text_drafter is not None:
                raise ValueError("MTP decoding and a DFlash text drafter are separate speculative decoders; use one")
            if self.reuse_sessions:
                # A session's rewind restarts its stream in place but keeps the MTP head's cache and pending anchor.
                raise ValueError("MTP decoding does not support reuse_sessions")
        if not math.isfinite(self.gripper_state_noise) or not 0 <= self.gripper_state_noise <= 1:
            raise ValueError("gripper_state_noise must be in [0,1]")
        decoder_device = torch.device(self.action_decoder_device)
        if decoder_device.type not in {"cpu", "cuda"}:
            raise ValueError("action_decoder_device must select CPU or CUDA")
        object.__setattr__(self, "action_decoder_device", str(decoder_device))
        if self.max_text_tokens <= 0:
            raise ValueError("max_text_tokens must be positive")
        if self.text_graph_capacity <= self.max_text_tokens:
            raise ValueError("text_graph_capacity must exceed max_text_tokens")
        if self.allowed_input_lengths is not None and (
            not self.allowed_input_lengths or any(length <= 0 for length in self.allowed_input_lengths)
        ):
            raise ValueError("allowed_input_lengths must contain positive lengths")


class Qwen35TrtStreamingBackend:
    """Open isolated streaming sessions over one loaded TRT model engine."""

    supports_decode_options_override = True
    supports_proprioception_options = True
    supports_chat_attachments = True
    supports_assistant_prefill = True
    supports_chat_attachments_with_observation = True
    supports_chat_video_sampling = True
    supports_chat_reasoning_override = True

    @property
    def action_temperature_max(self) -> float | None:
        """Upper bound for action-temperature overrides, or no upper bound."""
        if self.config.mtp:
            return 0.0
        return 1.0 if self.config.adaptive_action_temperature else None

    def __init__(
        self,
        model: Any,
        adapter: Any,
        norm_stats: EmbodimentNormStats,
        *,
        camera_keys: Sequence[str],
        embodiment_id: str,
        device: torch.device | str = "cuda",
        config: Qwen35TrtBackendCfg | None = None,
        text_turn_observer_factory: Callable[[EpisodeContext], TextTurnObserver] | None = None,
        packed_draft_linears: dict[str, torch.nn.Module] | None = None,
    ) -> None:
        config = config or Qwen35TrtBackendCfg()
        if not config.allow_recurrent_approximation:
            raise ValueError("recurrent TRT serving is experimental and requires allow_recurrent_approximation=True")
        if config.mtp:
            model.validate_mtp_execution()
        self._model = model
        self._adapter = adapter
        self._norm_stats = norm_stats
        self._text_turn_observer_factory = text_turn_observer_factory
        self._drafter_weights = None
        self._idle_sessions: list[Qwen35TrtStreamingSession] = []
        self._camera_keys = tuple(camera_keys)
        self._embodiment_id = embodiment_id
        self._device = torch.device(device)
        if self._device.type == "cuda" and self._device.index is None:
            self._device = torch.device("cuda", torch.cuda.current_device())
        self.config = config
        if config.text_drafter is not None:
            if text_turn_observer_factory is not None:
                raise ValueError("a text drafter and a text-turn observer cannot share one session")
            from ora.inference.trtllm.dflash import DFlashDrafterWeights

            self._drafter_weights = DFlashDrafterWeights.load(
                config.text_drafter,
                lm_head=model.llm.lm_head.weight,
                device=self._device,
                precision=config.drafter_precision,
                packed_linears=packed_draft_linears,
            )
        self._action_decoder = Qwen35AdapterActionDecoder(
            self._adapter,
            self._norm_stats,
            device=self.config.action_decoder_device,
        )
        tokenizer = self._adapter.processor.tokenizer
        im_end_ids = tokenizer.encode("<|im_end|>", add_special_tokens=False)
        if len(im_end_ids) != 1:
            raise ValueError("im_end marker must encode to one token")
        schedule = self._adapter._action_tokenizer.generation_schedule(
            self._adapter._base_tokenizer_len,
            im_end_ids[0],
            self._adapter.cfg.max_action_steps,
        )
        if schedule.cyclic or schedule.emits_stop:
            raise ValueError("TRT streaming requires a fixed action-token schedule")
        self._action_decoder.decode(tuple(slot[0] for slot in schedule.allowed_ids_per_slot))

    def estimate_chat_video(self, query: VideoEstimateQuery) -> dict[str, int]:
        """Preview attachment-only cost on this checkpoint before an episode is opened."""
        estimator = self._adapter.cfg.video_token_estimator()
        plan = plan_chat_video(
            estimator,
            token_budget=min(self.config.media_chat_budget(), self._adapter.cfg.max_token_len),
            max_decoded_bytes=DEFAULT_MAX_DECODED_BYTES,
            **query.plan_args(),
        )
        height, width = estimator.resized_size(plan.frames, *(plan.resize_to or (query.height, query.width)))
        padded_frames = math.ceil(plan.frames / estimator.temporal_patch_size) * estimator.temporal_patch_size
        return dict(frames=plan.frames, padded_frames=padded_frames, width=width, height=height, tokens=plan.tokens)

    async def open_session(self, context: EpisodeContext) -> "Qwen35TrtStreamingSession":
        """Open one episode-scoped recurrent/KV session."""
        if context.action_space_id != self._embodiment_id:
            raise ValueError(
                f"stream action_space_id={context.action_space_id!r} does not match "
                f"backend embodiment_id={self._embodiment_id!r}"
            )
        if self._idle_sessions:
            session = self._idle_sessions.pop()
            session.restart(context)
            return session
        encoder = Qwen35AdapterObservationEncoder(
            self._adapter,
            self._norm_stats,
            camera_keys=self._camera_keys,
            embodiment_id=self._embodiment_id,
            device=self._device,
            enable_promptless_fast_path=self.config.promptless_fast_path,
        )
        return Qwen35TrtStreamingSession(
            self._model,
            self._adapter,
            encoder,
            self._action_decoder,
            context,
            config=self.config,
            device=self._device,
            text_turn_observer_factory=self._text_turn_observer_factory,
            drafter_weights=self._drafter_weights,
            retire=self._idle_sessions.append if self.config.reuse_sessions else None,
        )


class Qwen35TrtStreamingSession(StreamingBackendSession):
    """Stream route/text/action events from one TRT eviction session."""

    def __init__(
        self,
        model: Any,
        adapter: Any,
        encoder: TrtObservationEncoder,
        action_decoder: TrtActionDecoder,
        context: EpisodeContext,
        *,
        config: Qwen35TrtBackendCfg,
        runner_cls: type[Qwen35XdofGraphRunner] | None = None,
        device: torch.device | None = None,
        text_turn_observer_factory: Callable[[EpisodeContext], TextTurnObserver] | None = None,
        drafter_weights: Any | None = None,
        retire: Callable[[Qwen35TrtStreamingSession], None] | None = None,
    ) -> None:
        self._retire = retire
        self._model = model
        self._adapter = adapter
        self._encoder = encoder
        self._action_decoder = action_decoder
        self._context = context
        self._config = config
        if runner_cls is None:
            if config.mtp:
                from ora.inference.trtllm.mtp_graph import Qwen35MTPGraphRunner

                runner_cls = Qwen35MTPGraphRunner
            else:
                runner_cls = Qwen35XdofGraphRunner
        self._runner_cls = runner_cls
        self._device = device
        self._session = model.open_eviction_session(
            recurrent=True,
            transactional=False,
            **({"mtp": True} if config.mtp else {}),
        )
        self._text_turn_observer_factory = text_turn_observer_factory
        if text_turn_observer_factory is not None or drafter_weights is not None:
            # A drafter conditions on the target layers it was trained with; the observer records the default ones.
            layer_ids = (
                DEFAULT_DRAFTER_TARGET_LAYERS if drafter_weights is None else drafter_weights.config.target_layer_ids
            )
            target_layers = int(model.llm.model.num_hidden_layers)
            if not all(0 <= layer_id < target_layers for layer_id in layer_ids):
                raise ValueError(
                    f"drafter target_layer_ids {layer_ids} must be layers of the {target_layers}-layer target"
                )
            self._session.feature_tap = TargetFeatureTap(
                layer_ids,
                hidden_size=int(model.config.hidden_size),
                max_rows=config.max_cached_runner_tokens,
                device=device or "cuda",
            )
        if text_turn_observer_factory is not None:
            self._session.text_turn_observer = text_turn_observer_factory(context)
        if drafter_weights is not None:
            from ora.inference.trtllm.dflash import DFlashDrafter

            self._session.text_drafter = DFlashDrafter(
                drafter_weights,
                embed_tokens=model.llm.model.embed_tokens.weight,
                lm_head=model.llm.lm_head.weight,
                capacity_rows=config.text_graph_capacity,
            )
        # Least recently used last; every runner shares this session's K/V, so cached graphs stay valid.
        self._runners: OrderedDict[tuple[Any, ...], Qwen35XdofGraphRunner] = OrderedDict()
        _LIVE_SESSIONS.add(self)
        self._opening = True
        self._operator_chat_active = False
        self._closed = False
        self._close_task: asyncio.Task[None] | None = None
        self._terminal = False
        self._inference_task: asyncio.Task[None] | None = None
        self._previous_action_token_ids: torch.Tensor | None = None
        self._action_repeat_slot: torch.Tensor | None = None
        self._next_action_temperature: torch.Tensor | None = None
        self._last_action_base_temperature: float | None = None
        self._gripper_diagnostics = None
        self._gripper_noise_rng = np.random.default_rng(config.gripper_state_noise_seed)

        tokenizer = adapter.processor.tokenizer
        think_ids = tokenizer.encode("<think>", add_special_tokens=False)
        im_end_ids = tokenizer.encode("<|im_end|>", add_special_tokens=False)
        newline_ids = tokenizer.encode("\n", add_special_tokens=False)
        if len(think_ids) != 1 or len(im_end_ids) != 1 or len(newline_ids) != 1:
            raise ValueError("think, im_end, and newline markers must each encode to one token")
        self._think_token_id = think_ids[0]
        self._text_stop_token_id = im_end_ids[0]
        self._newline_token_id = newline_ids[0]
        self._task_done_token_id = None
        if ROBOT_TASK_DONE_TOKEN in getattr(adapter.cfg, "control_tokens", ()):
            vocab = tokenizer.get_vocab()
            if ROBOT_TASK_DONE_TOKEN not in vocab:
                raise ValueError("configured task-done token is missing from the tokenizer vocabulary")
            self._task_done_token_id = vocab[ROBOT_TASK_DONE_TOKEN]
            if tokenizer.encode(ROBOT_TASK_DONE_TOKEN, add_special_tokens=False) != [self._task_done_token_id]:
                raise ValueError("configured task-done token must encode to its exact vocabulary ID")
            action_start = adapter._base_tokenizer_len
            action_end = action_start + adapter._action_tokenizer.vocab_size
            if action_start <= self._task_done_token_id < action_end:
                raise ValueError("task_done_token_id overlaps the action-token window")
        schedule = adapter._action_tokenizer.generation_schedule(
            adapter._base_tokenizer_len,
            self._text_stop_token_id,
            adapter.cfg.max_action_steps,
        )
        if schedule.cyclic or schedule.emits_stop:
            raise ValueError("TRT streaming requires a fixed action-token schedule")
        self._schedule = tuple(tuple(slot) for slot in schedule.allowed_ids_per_slot)
        self._routing_cfg = TurnRoutingCfg(
            think_token_id=self._think_token_id,
            text_stop_token_id=self._text_stop_token_id,
            action_allowed_ids_per_slot=self._schedule,
            max_text_tokens=config.max_text_tokens,
            task_done_token_id=self._task_done_token_id,
        )
        self._display_control_ids = {
            self._think_token_id,
            self._text_stop_token_id,
        }

    def _cached_runner(self, key: tuple[Any, ...]) -> Qwen35XdofGraphRunner | None:
        runner = self._runners.get(key)
        if runner is not None:
            self._runners.move_to_end(key)
        return runner

    def _cache_runner(self, key: tuple[Any, ...], runner: Qwen35XdofGraphRunner) -> None:
        self._runners[key] = runner
        self._runners.move_to_end(key)

    def _make_room(self, input_tokens: int, *, keep: tuple[Any, ...] | None = None) -> None:
        """Evict least recently used runners until one more of ``input_tokens`` rows fits the cache.

        Captured graphs hold activation memory in proportion to their input rows, so the cache is bounded by
        total rows as well as by count; a runner too large for the budget evicts every other one but ``keep``.
        """
        for key in list(self._runners):
            cached_tokens = sum(runner.input_capacity for runner in self._runners.values())
            if (
                len(self._runners) < self._config.max_cached_runners
                and cached_tokens + input_tokens <= self._config.max_cached_runner_tokens
            ):
                break
            if key != keep:
                self._evict_runner(key)

    def _bucket_fits_kv(self, bucket: int) -> bool:
        """Whether a padded prefix of ``bucket`` rows plus the action tail fits the session's free K/V rows."""
        available = self._session.available_kv_rows()
        if available is None:
            available = self._config.text_graph_capacity
        tail = len(self._schedule) + 2  # action codes, then the turn's stop and newline tokens
        return bucket + tail <= available

    def _evict_runner(self, key: tuple[Any, ...]) -> None:
        evicted = self._runners.pop(key, None)
        if evicted is None:
            return
        evicted.invalidate_graphs()
        _release_unused_workspaces()

    def _clear_runners(self) -> None:
        """Drop every cached runner and its graphs, then free workspaces no live session still needs."""
        for runner in self._runners.values():
            runner.invalidate_graphs()
        self._runners.clear()
        _release_unused_workspaces()

    def _build_runner(
        self,
        prepared: PreparedTrtTurn,
        *,
        text_temperature: float,
        text_top_k: int,
        action_temperature: float,
        action_top_k: int,
        input_capacity: int | None,
        operator_chat: bool = False,
    ) -> Qwen35XdofGraphRunner:
        runner = self._runner_cls(
            self._model,
            input_ids=prepared.input_ids,
            pixel_values=prepared.pixel_values,
            image_grid_thw=prepared.image_grid_thw,
            position_ids=prepared.position_ids,
            input_mrope_span=prepared.mrope_span,
            allowed_token_ids_per_slot=self._schedule,
            routing_cfg=replace(
                self._routing_cfg,
                task_done_token_id=None,
                think_token_id=(
                    self._think_token_id if prepared.reply_start_token_id is None else prepared.reply_start_token_id
                ),
            )
            if operator_chat
            else self._routing_cfg,
            text_stop_token_id=self._text_stop_token_id,
            text_vocabulary_size=self._adapter.text_vocabulary_size,
            text_excluded_token_id=self._task_done_token_id if operator_chat else None,
            text_trailing_token_ids=(self._newline_token_id,),
            action_trailing_token_ids=(
                self._text_stop_token_id,
                self._newline_token_id,
            ),
            text_temperature=text_temperature,
            text_top_k=text_top_k,
            action_temperature=action_temperature,
            action_top_k=action_top_k,
            dynamic_temperatures=not self._config.mtp,
            record_gripper_diagnostics=self._config.gripper_diagnostics_path is not None,
            prevent_repeated_action_turns=self._config.prevent_repeated_action_turns,
            input_capacity=input_capacity,
            max_text_tokens=self._config.max_text_tokens,
            text_graph_capacity=self._config.text_graph_capacity,
            session=self._session,
        )
        runner.warm()
        return runner

    def infer(self, observation: StreamingObservation) -> AsyncGenerator[BackendEvent, None]:
        """Stream one regular observation turn."""
        return self._infer(observation)

    def infer_chat(self, chat: StreamingChat) -> AsyncGenerator[BackendEvent, None]:
        """Stream an operator reply forced through the text route."""
        return self._infer(chat.observation, chat=chat)

    def _prepare_next_observation_runner(
        self,
        observation: StreamingObservation,
        *,
        text_temperature: float,
        text_top_k: int,
        action_temperature: float,
        action_top_k: int,
        effective_action_temperature: float | torch.Tensor,
        keep: tuple[Any, ...] | None = None,
    ) -> None:
        """Prepare a matching ordinary observation's graphs without consuming live state.

        Reuse requires matching multimodal layout and graph decoding options, including top-k.
        Exact-shape mode also requires the same input token count. Enable
        ``fixed_capacity_state_padding`` to cover changing proprioception token widths within
        one visual layout; other layout or decoding-option changes can require capture again.
        """
        prepared = self._encoder.prepare(observation, prompt=None)
        prepared_key = prepared.runner_key if self._config.fixed_capacity_state_padding else prepared.shape_key
        runner_key = (*prepared_key, False, text_top_k, action_top_k)
        runner = self._cached_runner(runner_key)
        if runner is None:
            input_capacity = None
            if self._config.fixed_capacity_state_padding:
                capacity = self._encoder.prepare_capacity(observation, prompt=None)
                if capacity.runner_key != prepared.runner_key:
                    raise ValueError("capacity observation changed the multimodal graph layout")
                input_capacity = capacity.input_ids.numel()
            self._make_room(
                prepared.input_ids.numel() if input_capacity is None else input_capacity,
                keep=keep,
            )
            runner = self._build_runner(
                prepared,
                text_temperature=text_temperature,
                text_top_k=text_top_k,
                action_temperature=action_temperature,
                action_top_k=action_top_k,
                input_capacity=input_capacity,
            )
            self._cache_runner(runner_key, runner)
        runner.set_temperatures(text_temperature=text_temperature, action_temperature=effective_action_temperature)
        # Cursor-addressed graphs survive the preserved turn; capture only what is missing.
        if not runner.has_reusable_mixed_graphs():
            runner.invalidate_graphs()
            runner.load_inputs(
                input_ids=prepared.input_ids,
                pixel_values=prepared.pixel_values,
                position_ids=prepared.position_ids,
                mrope_span=prepared.mrope_span,
            )
            runner.prepare_mixed_graph(route_token_override=self._schedule[0][0])

    async def prefill_assistant(self, prefill: StreamingAssistantPrefill) -> tuple[int, ...]:
        """Preserve an externally authored upcoming plan without decoding a reply."""
        if self._closed or self._terminal:
            raise RuntimeError("assistant prefill requires an active TRT episode")
        if self._inference_task is not None and not self._inference_task.done():
            raise RuntimeError("assistant prefill requires an idle TRT session")
        token_ids = None
        failure: BaseException | None = None

        def run() -> None:
            nonlocal token_ids, failure
            try:
                if self._device is not None and self._device.type == "cuda":
                    torch.cuda.set_device(self._device)
                token_ids = self._prefill_assistant_sync(prefill)
            except BaseException as exc:
                failure = exc

        task = asyncio.create_task(_on_turn_thread(run), name="qwen35-trt-assistant-prefill")
        self._inference_task = task
        try:
            await asyncio.shield(task)
        finally:
            if not task.done():
                await asyncio.shield(task)
        if failure is not None:
            raise failure
        assert token_ids is not None
        return token_ids

    def _authored_assistant_suffix(self, reasoning: str) -> tuple[int, ...]:
        """Render a complete assistant suffix using the checkpoint's native template."""
        from ora.models.qwen3_5.adapter_utils import convert_messages_for_template

        tokenizer = self._adapter.processor.tokenizer
        payload_ids = tokenizer.encode(reasoning, add_special_tokens=False)
        special_ids = set(tokenizer.all_special_ids)
        for marker in ("<think>", "</think>", "<|im_start|>", "<|im_end|>", ROBOT_TASK_DONE_TOKEN):
            marker_ids = tokenizer.encode(marker, add_special_tokens=False)
            if len(marker_ids) == 1:
                special_ids.add(marker_ids[0])
        if any(token_id in special_ids or token_id >= self._adapter.text_vocabulary_size for token_id in payload_ids):
            raise ValueError("authored reasoning must contain literal text without special or action tokens")
        messages = convert_messages_for_template(
            [
                Message(role="user", content=[TextContent(type="text", text="observation")]),
                Message(role="assistant", content=[ReasoningContent(type="reasoning", text=reasoning)]),
            ]
        )
        bare = tokenizer.apply_chat_template(
            messages[:1],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
            is_action_generation=True,
            **self._adapter.render_kwargs,
        )
        complete = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=True,
            **self._adapter.render_kwargs,
        )
        bare_ids = tokenizer.encode(bare, add_special_tokens=False)
        complete_ids = tokenizer.encode(complete, add_special_tokens=False)
        if not complete.startswith(bare) or complete_ids[: len(bare_ids)] != bare_ids:
            raise ValueError("authored assistant template must extend the bare assistant header")
        suffix = tuple(complete_ids[len(bare_ids) :])
        if (
            not suffix
            or suffix[0] != self._think_token_id
            or suffix[-2:]
            != (
                self._text_stop_token_id,
                self._newline_token_id,
            )
        ):
            raise ValueError("authored assistant must have the canonical thinking and turn closure")
        # Generated text budgets count the stop token; the trailing newline is appended separately.
        if len(suffix) - 1 > self._config.max_text_tokens:
            raise ValueError("authored assistant exceeds max_text_tokens")
        return suffix

    @torch.inference_mode()
    def _prefill_assistant_sync(self, prefill: StreamingAssistantPrefill) -> tuple[int, ...]:
        from ora.inference.qwen3_5_trt_chat import embed_multimodal_prefix
        from ora.inference.streaming.gripper_state_noise import perturb_gripper_state
        from ora.inference.streaming.proprioception import apply_training_state_noise
        from ora.inference.trtllm._runtime import temporary_fixed_grid_vision

        session = self._session
        session.require_active()
        if session.state.turn_tokens or session.attention_cache.transient_tokens:
            raise RuntimeError("assistant prefill requires a completed preceding turn")
        suffix = self._authored_assistant_suffix(prefill.reasoning)
        observation = perturb_gripper_state(
            prefill.observation, self._config.gripper_state_noise, self._gripper_noise_rng
        )
        observation = apply_training_state_noise(observation, self._context)
        prepared = self._encoder.prepare(observation, prompt=self._context.prompt if self._opening else "")
        suffix_ids = prepared.input_ids.new_tensor(suffix)
        ids = torch.cat((prepared.input_ids, suffix_ids))
        prefix_span = int(prepared.position_ids.max()) + 1 if prepared.mrope_span is None else prepared.mrope_span
        suffix_positions = torch.arange(
            prefix_span, prefix_span + len(suffix), dtype=prepared.position_ids.dtype, device=ids.device
        ).expand(3, 1, -1)
        positions = torch.cat((prepared.position_ids, suffix_positions), dim=-1) + session.positions.preserved_end
        span = prefix_span + len(suffix)
        if session.attention_cache.preserved_tokens + ids.numel() > self._config.text_graph_capacity:
            raise ValueError("assistant prefill exceeds fixed K/V capacity")
        if session.positions.preserved_end + span > self._adapter._hf_config.text_config.max_position_embeddings:
            raise ValueError("assistant prefill exceeds the trained MRoPE position range")
        if prepared.raw_pixel_values is None:
            raise ValueError("assistant prefill requires the encoder's raw image patches")
        # The shared vision boundary validates canonical payloads on CPU before encoding.
        model_input = {
            "input_ids": ids,
            "pixel_values": prepared.raw_pixel_values.cpu(),
            "image_grid_thw": prepared.image_grid_thw.cpu(),
            "pixel_values_videos": None,
            "video_grid_thw": None,
        }

        # Eager appends replace the speculative graph's recurrent-state assumptions.
        self._clear_runners()
        session.disable_single_token_graph()
        session.require_kv_capacity(self._config.text_graph_capacity)
        with temporary_fixed_grid_vision(self._model, prepared.image_grid_thw):
            embeddings = embed_multimodal_prefix(self._model, self._adapter, model_input, device=ids.device)
        tap = getattr(session, "feature_tap", None)
        observer = getattr(session, "text_turn_observer", None)
        if tap is not None:
            tap.prefix.start_turn(observer, "assistant_prefill")
        chunk_rows = ids.numel() if tap is None else tap.max_rows
        kept_start = session.attention_cache.preserved_tokens
        for begin in range(0, ids.numel(), chunk_rows):
            end = min(begin + chunk_rows, ids.numel())
            self._model.eviction_append(
                session,
                inputs_embeds=embeddings[begin:end],
                position_ids=positions[:, :, begin:end],
                mrope_span=span if end == ids.numel() else 0,
            )
            if tap is not None:
                tap.prefix.ingest(session, ids[begin:end], start=kept_start + begin)
        session.finish_turn("preserve")
        if observer is not None:
            observer.end_text_turn(task_done=False)
        text_temperature = (
            observation.text_temperature
            if observation.text_temperature is not None
            else (observation.temperature if observation.temperature is not None else self._config.text_temperature)
        )
        action_temperature = (
            observation.action_temperature
            if observation.action_temperature is not None
            else (observation.temperature if observation.temperature is not None else self._config.action_temperature)
        )
        text_top_k = (
            observation.text_top_k
            if observation.text_top_k is not None
            else (observation.top_k if observation.top_k is not None else self._config.text_top_k)
        )
        action_top_k = (
            observation.action_top_k
            if observation.action_top_k is not None
            else (observation.top_k if observation.top_k is not None else self._config.action_top_k)
        )
        self._prepare_next_observation_runner(
            observation,
            text_temperature=text_temperature,
            text_top_k=text_top_k,
            action_temperature=action_temperature,
            action_top_k=action_top_k,
            effective_action_temperature=action_temperature,
        )
        if self._device is not None and self._device.type == "cuda":
            torch.cuda.synchronize(self._device)
        self._opening = False
        self._operator_chat_active = False
        return suffix

    async def _infer(
        self,
        observation: StreamingObservation | None,
        *,
        chat: StreamingChat | None = None,
    ) -> AsyncGenerator[BackendEvent, None]:
        """Run one blocking TRT turn in a worker thread while streaming callbacks."""
        if self._closed:
            raise RuntimeError("TRT streaming session is closed")
        if self._terminal:
            raise RuntimeError("TRT episode is terminal after task_done; reset is required")
        loop = asyncio.get_running_loop()
        observation_seq = None if observation is None else observation.observation_seq
        events: asyncio.Queue[BackendEvent | BaseException | object] = asyncio.Queue()
        sentinel = object()

        def emit(event: BackendEvent) -> None:
            if isinstance(event, BackendActionResult):
                trace_latency(
                    "action_ready",
                    self._context.session_id,
                    observation_seq,
                    timing=dict(event.timing),
                )
            loop.call_soon_threadsafe(events.put_nowait, event)

        def run() -> None:
            trace_latency("worker_started", self._context.session_id, observation_seq)
            try:
                if self._device is not None and self._device.type == "cuda":
                    torch.cuda.set_device(self._device)
                if chat is None:
                    self._infer_sync(observation, emit)
                else:
                    self._infer_chat_sync(chat, emit)
            except BaseException as exc:
                loop.call_soon_threadsafe(events.put_nowait, exc)
            finally:
                trace_latency("worker_finished", self._context.session_id, observation_seq)
                loop.call_soon_threadsafe(events.put_nowait, sentinel)

        trace_latency("worker_submitted", self._context.session_id, observation_seq)
        task = asyncio.create_task(
            _on_turn_thread(run),
            name=f"qwen35-trt-turn-{observation_seq}",
        )
        self._inference_task = task
        try:
            while True:
                event = await events.get()
                if event is sentinel:
                    break
                if isinstance(event, BaseException):
                    raise event
                if isinstance(event, BackendActionResult):
                    trace_latency("action_dequeued", self._context.session_id, observation_seq)
                yield event
            await asyncio.shield(task)
        finally:
            if not task.done():
                await asyncio.shield(task)

    @torch.inference_mode()
    def _infer_sync(
        self,
        observation: StreamingObservation,
        emit: Callable[[BackendEvent], None],
    ) -> None:
        self._infer_turn_sync(observation, emit)

    @torch.inference_mode()
    def _infer_chat_sync(
        self,
        chat: StreamingChat,
        emit: Callable[[BackendEvent], None],
    ) -> None:
        self._infer_turn_sync(chat.observation, emit, chat=chat)

    def _prepare_media_prefix(self, chat: StreamingChat, *, prompt: str | None) -> PreparedTrtTurn:
        """Append media with training lifetimes, leaving the assistant header open."""
        from ora.inference.qwen3_5_trt_chat import embed_multimodal_prefix
        from ora.inference.qwen3_5_video_chat import eviction_step_ranges
        from ora.inference.trtllm._runtime import temporary_fixed_grid_vision
        from ora.models.qwen3_5.multimodal import (
            expand_canonical_grid_thw,
            vision_inputs_from_flat_kwargs,
        )

        session = self._session
        cache = session.attention_cache
        if session.state.turn_tokens or cache.transient_tokens:
            raise RuntimeError("chat media requires a completed preceding turn")
        reserve = self._config.max_text_tokens + 4  # Header tail, route, and assistant closure.
        budget = self._config.media_chat_budget(cache.preserved_tokens)
        if budget <= 0:
            raise ValueError("not enough remaining context for a chat reply")
        prepared = self._encoder.prepare_media_chat(chat, prompt=prompt, token_budget=budget)
        ids = prepared["input_ids"]
        reply_start = None
        if chat.enable_thinking:
            scaffold = self._adapter.processor.tokenizer.encode("<think>\n", add_special_tokens=False)
            if ids[-len(scaffold) :].tolist() != scaffold:
                raise ValueError("language chat prefix must end with the open thinking scaffold")
            end = ids.numel() - len(scaffold)
        else:
            reply_start = _direct_reply_start(ids, self._adapter.processor.tokenizer)
            end = ids.numel() - 1
        # The last prefill token is the graph input. The forced route then opens
        # reasoning or completes the native closed block before sampling prose.
        if end < 2 or not bool(prepared["attention_mask"].all()):
            raise ValueError("media chat requires an unpadded open assistant prefix")
        positions = prepared["position_ids"][:, :end] + session.positions.preserved_end
        ranges = eviction_step_ranges(
            prepared["eviction_step_ids"][: end - 1],
            prepared["eviction_preserved"][: end - 1],
        )
        if not ranges[-1][2]:
            raise ValueError("the open assistant prefix must have preserved K/V lifetime")
        if int(positions.max()) + reserve >= self._adapter._hf_config.text_config.max_position_embeddings:
            raise ValueError("chat reply exceeds the trained MRoPE position range")
        kept = cache.preserved_tokens
        for begin, stop, preserved in ranges:
            needed = kept + stop - begin + (reserve if stop == end - 1 else 0)
            if needed > self._config.text_graph_capacity:
                raise ValueError("chat prefill/reply exceeds fixed K/V capacity")
            if preserved:
                kept += stop - begin
        tail_position = positions[:, -1]
        if not bool((tail_position == int(positions[:, :-1].max()) + 1).all()):
            raise ValueError("assistant header must follow the prepared media positions contiguously")

        self._clear_runners()
        session.disable_single_token_graph()
        session.require_kv_capacity(self._config.text_graph_capacity)
        visions = vision_inputs_from_flat_kwargs(prepared)
        geometry = nullcontext()
        if visions:
            grids = torch.cat([expand_canonical_grid_thw(vision.spec, vision.grid_thw) for vision in visions])
            geometry = temporary_fixed_grid_vision(self._model, grids.to(self._device))
        with geometry:
            embeddings = embed_multimodal_prefix(self._model, self._adapter, prepared, device=self._device)
        tap = getattr(session, "feature_tap", None)
        for begin, stop, preserved in ranges:
            span = int(positions[:, begin:stop].max()) + 1 - session.positions.next_position
            chunk_rows = stop - begin if tap is None else tap.max_rows
            kept_start = cache.preserved_tokens
            for chunk_begin in range(begin, stop, chunk_rows):
                chunk_end = min(chunk_begin + chunk_rows, stop)
                self._model.eviction_append(
                    session,
                    inputs_embeds=embeddings[chunk_begin:chunk_end],
                    position_ids=positions[:, chunk_begin:chunk_end].unsqueeze(1).to(self._device),
                    # Explicit media positions can repeat across chunks. Advance the lifetime
                    # segment's frontier only after all of its rows have been consumed.
                    mrope_span=span if chunk_end == stop else 0,
                )
                if preserved and tap is not None:
                    tap.prefix.ingest(session, ids[chunk_begin:chunk_end], start=kept_start + chunk_begin - begin)
            session.finish_turn("preserve" if preserved else "evict")
        if session.positions.next_position != int(tail_position[0]):
            raise RuntimeError("media prefill did not reach the assistant header position")
        return PreparedTrtTurn(
            input_ids=ids[end - 1 : end].to(device=self._device, dtype=torch.int32),
            pixel_values=torch.empty(0, dtype=torch.bfloat16, device=self._device),
            image_grid_thw=torch.empty((0, 3), dtype=torch.long, device=self._device),
            position_ids=torch.zeros((3, 1, 1), dtype=torch.long, device=self._device),
            mrope_span=1,
            reply_start_token_id=reply_start,
        )

    @torch.inference_mode()
    def _infer_turn_sync(
        self,
        observation: StreamingObservation | None,
        emit: Callable[[BackendEvent], None],
        *,
        chat: StreamingChat | None = None,
    ) -> None:
        if self._terminal:
            raise RuntimeError("TRT episode is terminal after task_done; reset is required")
        text_temperature = (
            (chat.text_temperature if chat.text_temperature is not None else self._config.text_temperature)
            if observation is None
            else observation.text_temperature
            if observation.text_temperature is not None
            else (observation.temperature if observation.temperature is not None else self._config.text_temperature)
        )
        action_temperature = (
            self._config.action_temperature
            if observation is None
            else observation.action_temperature
            if observation.action_temperature is not None
            else (observation.temperature if observation.temperature is not None else self._config.action_temperature)
        )
        if self._config.mtp and (text_temperature != 0 or action_temperature != 0):
            raise ValueError("MTP decoding requires text_temperature=0 and action_temperature=0")
        started = time.perf_counter()
        prepare_started = started
        prompt = self._context.prompt if self._opening else ""
        from ora.inference.streaming.gripper_state_noise import perturb_gripper_state

        model_observation = (
            None
            if observation is None
            else perturb_gripper_state(observation, self._config.gripper_state_noise, self._gripper_noise_rng)
        )
        if observation is not None and self._config.gripper_state_noise and self._config.gripper_diagnostics_path:
            path = Path(self._config.gripper_diagnostics_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a") as stream:
                stream.write(
                    json.dumps(
                        {
                            "type": "gripper_state_noise",
                            "session_id": self._context.session_id,
                            "observation_seq": observation.observation_seq,
                            "capture_time_ns": observation.capture_time_ns,
                            "time": time.time(),
                            "amplitude": self._config.gripper_state_noise,
                            "seed": self._config.gripper_state_noise_seed,
                            "measured": observation.state[[9, 19]].tolist(),
                            "model_input": model_observation.state[[9, 19]].tolist(),
                        }
                    )
                    + "\n"
                )
        from ora.inference.streaming.proprioception import apply_training_state_noise

        if model_observation is not None:
            model_observation = apply_training_state_noise(model_observation, self._context)
        include_observation = chat is None or not self._operator_chat_active
        model_chat = None if chat is None else replace(chat, observation=model_observation)
        tap = getattr(self._session, "feature_tap", None)
        if tap is not None:
            tap.prefix.start_turn(
                getattr(self._session, "text_turn_observer", None),
                "opening" if self._opening else "chat" if chat is not None else "observation",
            )
        media_tail = None
        if observation is None or (model_chat is not None and model_chat.attachment is not None):
            if model_chat is None:
                raise ValueError("a turn without robot observation must be operator chat")
            media_tail = self._prepare_media_prefix(model_chat, prompt=prompt)

        def prepare_turn(*, capacity: bool = False) -> PreparedTrtTurn:
            if media_tail is not None:
                return media_tail
            if model_chat is None:
                prepare = self._encoder.prepare_capacity if capacity else self._encoder.prepare
                return prepare(model_observation, prompt=prompt)
            prepare = self._encoder.prepare_chat_capacity if capacity else self._encoder.prepare_chat
            return prepare(
                model_chat,
                prompt=prompt,
                include_observation=include_observation,
            )

        prepared = prepare_turn()
        if chat is not None and not chat.enable_thinking and prepared.reply_start_token_id is None:
            raise ValueError("encoder did not prepare the direct reply prefix")
        prepare_ms = (time.perf_counter() - prepare_started) * 1000.0
        if (
            chat is None
            and self._config.allowed_input_lengths is not None
            and prepared.input_ids.numel() not in self._config.allowed_input_lengths
        ):
            raise ValueError(
                f"prepared input length {prepared.input_ids.numel()} is outside "
                f"the configured graph buckets {sorted(self._config.allowed_input_lengths)}"
            )
        text_top_k = (
            (chat.text_top_k if chat.text_top_k is not None else self._config.text_top_k)
            if observation is None
            else observation.text_top_k
            if observation.text_top_k is not None
            else (observation.top_k if observation.top_k is not None else self._config.text_top_k)
        )
        effective_action_temperature = action_temperature
        if self._config.adaptive_action_temperature:
            if not 0 <= action_temperature <= 1:
                raise ValueError("action_temperature must be in [0, 1] when adaptive_action_temperature is enabled")
            if self._last_action_base_temperature == action_temperature:
                assert self._next_action_temperature is not None
                effective_action_temperature = self._next_action_temperature
            else:
                effective_action_temperature = torch.tensor(
                    action_temperature, dtype=torch.float32, device=prepared.input_ids.device
                )
        action_top_k = (
            self._config.action_top_k
            if observation is None
            else observation.action_top_k
            if observation.action_top_k is not None
            else (observation.top_k if observation.top_k is not None else self._config.action_top_k)
        )
        input_capacity = None
        bucket = None if chat is None else chat_input_capacity(prepared.input_ids.numel())
        if bucket is not None and not self._bucket_fits_kv(bucket):
            # A padded runner writes its whole bucket into K/V; near a full context only the exact length fits.
            bucket = None
        if (
            bucket is not None
            and not self._config.fixed_capacity_state_padding
            and (2 * bucket <= self._config.max_cached_runner_tokens)
        ):
            # Operator text varies freely; a padded bucket keyed by multimodal layout serves every length.
            # Chats too long to stay cached run at their exact length instead of paying for padding.
            input_capacity = bucket
            prepared_key = (*prepared.runner_key, input_capacity)
        elif self._config.fixed_capacity_state_padding:
            prepared_key = prepared.runner_key
        else:
            prepared_key = prepared.shape_key
        runner_key = (
            *prepared_key,
            chat is not None
            if prepared.reply_start_token_id is None
            else ("direct_reply", prepared.reply_start_token_id),
            text_top_k,
            action_top_k,
        )
        runner = self._cached_runner(runner_key)
        runner_setup_started = time.perf_counter()
        if self._config.fixed_capacity_state_padding and (
            runner is None or chat is not None or prepared.input_ids.numel() > runner.input_capacity
        ):
            capacity_prepared = prepare_turn(capacity=True)
            if capacity_prepared.runner_key != prepared.runner_key:
                raise ValueError("capacity observation changed the multimodal graph layout")
            input_capacity = max(capacity_prepared.input_ids.numel(), prepared.input_ids.numel())
            if runner is not None and input_capacity > runner.input_capacity:
                runner = None
        if runner is None:
            if self._config.fixed_capacity_state_padding:
                # A larger capacity replaces its layout's runner.
                self._evict_runner(runner_key)
            self._make_room(prepared.input_ids.numel() if input_capacity is None else input_capacity)
            runner = self._build_runner(
                prepared,
                text_temperature=text_temperature,
                text_top_k=text_top_k,
                action_temperature=action_temperature,
                action_top_k=action_top_k,
                input_capacity=input_capacity,
                operator_chat=chat is not None,
            )
            self._cache_runner(runner_key, runner)
        runner.set_temperatures(text_temperature=text_temperature, action_temperature=effective_action_temperature)
        if self._config.prevent_repeated_action_turns:
            runner.set_previous_action_tokens(self._previous_action_token_ids, repeat_slot=self._action_repeat_slot)
        runner_setup_ms = (time.perf_counter() - runner_setup_started) * 1000.0

        route_token_id: int | None = None
        route_kind: TurnKind | None = None
        action_published = False
        action_timing: dict[str, float] = {}
        text_token_ids: list[int] = []
        emitted_text = ""
        emitted_token_count = 0

        def on_route(kind: TurnKind, token_id: int) -> None:
            nonlocal route_token_id, route_kind
            if self._terminal:
                return
            if self._task_done_token_id is not None and token_id == self._task_done_token_id:
                self._terminal = True
                emit(BackendTaskDoneEvent(token_id=token_id))
                return
            if chat is not None and kind is not TurnKind.TEXT:
                raise RuntimeError("operator chat selected the action route")
            route_token_id = token_id
            route_kind = kind
            emit(
                BackendRouteEvent(
                    route=Route.ACTION if kind is TurnKind.ACTION else Route.TEXT,
                    token_id=token_id,
                )
            )

        prefix_token_pending = prepared.reply_start_token_id

        def on_text_token(token_id: int) -> None:
            nonlocal emitted_text, emitted_token_count, prefix_token_pending
            if prefix_token_pending is not None:
                if token_id != prefix_token_pending:
                    raise RuntimeError("direct reply did not start at the native answer boundary")
                prefix_token_pending = None
                return
            if self._terminal:
                return
            if self._task_done_token_id is not None and token_id == self._task_done_token_id:
                self._terminal = True
                emit(BackendTaskDoneEvent(token_id=token_id))
                return
            if token_id in self._display_control_ids:
                return
            text_token_ids.append(token_id)
            decoded = self._adapter.processor.tokenizer.decode(
                text_token_ids,
                skip_special_tokens=False,
            )
            stable = decoded.rstrip("\ufffd")
            if not stable.startswith(emitted_text):
                return
            delta = stable[len(emitted_text) :]
            if delta:
                emitted_text = stable
                emit(
                    BackendTextDeltaEvent(
                        token_ids=tuple(text_token_ids[emitted_token_count:]),
                        text=delta,
                    )
                )
                emitted_token_count = len(text_token_ids)

        def publish_action(token_ids: tuple[int, ...], graph_ms: float) -> None:
            nonlocal action_published
            if action_published:
                raise RuntimeError("action result was already published")
            if route_token_id is None:
                raise RuntimeError("action result completed without a route token")
            if self._terminal or chat is not None or route_kind is not TurnKind.ACTION:
                raise RuntimeError("action result requires an accepted action route")
            if len(token_ids) != len(self._schedule):
                raise RuntimeError(
                    f"action result has {len(token_ids)} tokens; expected schedule length {len(self._schedule)}"
                )
            if token_ids[0] != route_token_id:
                raise RuntimeError("action result slot 0 differs from the emitted route token")
            for slot, (token_id, allowed_ids) in enumerate(zip(token_ids, self._schedule, strict=True)):
                if token_id not in allowed_ids:
                    raise RuntimeError(f"action result slot {slot} token {token_id} is outside the schedule")
            decode_started = time.perf_counter()
            actions = self._action_decoder.decode(token_ids)
            decode_ms = (time.perf_counter() - decode_started) * 1000.0
            diagnostic_ms = 0.0
            if self._config.gripper_diagnostics_path is not None:
                from ora.inference.streaming.gripper_diagnostics import GripperDiagnostics

                diagnostic_started = time.perf_counter()
                if self._gripper_diagnostics is None:
                    self._gripper_diagnostics = GripperDiagnostics(
                        self._config.gripper_diagnostics_path, self._schedule, self._action_decoder.decode
                    )
                scores, retained = runner.gripper_diagnostic_tensors
                self._gripper_diagnostics.record(
                    session_id=self._context.session_id,
                    observation=observation,
                    token_ids=token_ids,
                    scores=scores.float().cpu().numpy(),
                    retained=retained.cpu().numpy(),
                    temperature=float(effective_action_temperature),
                    top_k=action_top_k,
                    actions=actions,
                    model_state=model_observation.state,
                    noise_amplitude=self._config.gripper_state_noise,
                )
                diagnostic_ms = (time.perf_counter() - diagnostic_started) * 1000.0
            action_timing.update(
                prepare_ms=prepare_ms,
                runner_setup_ms=runner_setup_ms,
                graph_ms=graph_ms,
                decode_ms=decode_ms,
                gripper_diagnostic_ms=diagnostic_ms,
                total_ms=(time.perf_counter() - started) * 1000.0,
            )
            emit(BackendActionResult(token_ids=token_ids, actions=actions, timing=action_timing))
            action_published = True

        def on_action_ready(token_ids: tuple[int, ...]) -> None:
            publish_action(token_ids, (time.perf_counter() - graph_started) * 1000.0)

        graph_started = time.perf_counter()
        action_callback = {"on_action_ready": on_action_ready} if self._config.gripper_diagnostics_path is None else {}
        route_token_override = None
        if self._opening or chat is not None:
            route_token_override = (
                self._think_token_id if prepared.reply_start_token_id is None else prepared.reply_start_token_id
            )
        if runner.refresh_graph_validity():
            result = runner.replay_mixed(
                input_ids=prepared.input_ids,
                pixel_values=prepared.pixel_values,
                position_ids=prepared.position_ids,
                mrope_span=prepared.mrope_span,
                route_token_override=route_token_override,
                on_route=on_route,
                on_text_token=on_text_token,
                **action_callback,
            )
        else:
            runner.load_inputs(
                input_ids=prepared.input_ids,
                pixel_values=prepared.pixel_values,
                position_ids=prepared.position_ids,
                mrope_span=prepared.mrope_span,
            )
            result = runner.capture_mixed(
                route_token_override=route_token_override,
                on_route=on_route,
                on_text_token=on_text_token,
                **action_callback,
            )
        graph_ms = (time.perf_counter() - graph_started) * 1000.0
        self._opening = False
        if self._terminal:
            return

        if action_published and result.kind is not TurnKind.ACTION:
            raise RuntimeError("published action completed through the text route")
        if result.kind is TurnKind.TEXT:
            text = self._adapter.processor.tokenizer.decode(
                text_token_ids,
                skip_special_tokens=False,
            )
            if not text.startswith(emitted_text):
                raise RuntimeError("incremental tokenizer output changed an already-emitted text prefix")
            delta = text[len(emitted_text) :]
            if delta:
                emit(
                    BackendTextDeltaEvent(
                        token_ids=tuple(text_token_ids[emitted_token_count:]),
                        text=delta,
                    )
                )
            if chat is not None:
                self._operator_chat_active = True
                return
            self._prepare_next_observation_runner(
                model_observation,
                text_temperature=text_temperature,
                text_top_k=text_top_k,
                action_temperature=action_temperature,
                action_top_k=action_top_k,
                effective_action_temperature=effective_action_temperature,
                keep=runner_key,
            )
            return
        if chat is not None:
            raise RuntimeError("operator chat completed through the action route")
        if not action_published:
            publish_action(tuple(int(token_id) for token_id in result.token_ids.tolist()), graph_ms)
        previous_repeat_slot = self._action_repeat_slot
        repeated = None
        if self._config.prevent_repeated_action_turns or self._config.adaptive_action_temperature:
            previous_action_token_ids = result.token_ids.detach().clone()
            action_repeat_slot = (
                runner.next_action_repeat_slot() if self._config.prevent_repeated_action_turns else None
            )
            if self._config.adaptive_action_temperature or self._context.debug_fields:
                if self._previous_action_token_ids is None:
                    repeated = torch.zeros((), dtype=torch.bool, device=result.token_ids.device)
                elif self._config.prevent_repeated_action_turns:
                    repeated = runner.action_repeat_triggered
                else:
                    repeated = (result.token_ids == self._previous_action_token_ids).all()
            if self._config.adaptive_action_temperature:
                self._next_action_temperature = torch.where(
                    repeated,
                    (effective_action_temperature + 0.1).clamp(max=1.0),
                    (effective_action_temperature - 0.1).clamp(min=action_temperature),
                )
                self._last_action_base_temperature = action_temperature
            self._previous_action_token_ids = previous_action_token_ids
            self._action_repeat_slot = action_repeat_slot
        self._operator_chat_active = False
        if self._context.debug_fields:
            # Copy diagnostics only after publishing actions and finalizing model state.
            mtp_debug = {f"mtp.{key}": value for key, value in runner.mtp_metrics.items()} if self._config.mtp else {}
            guard = self._config.prevent_repeated_action_turns
            adaptive = self._config.adaptive_action_temperature
            last_slot = len(self._schedule) - 1
            current_slot = last_slot if previous_repeat_slot is None else previous_repeat_slot
            values = [
                effective_action_temperature,
                self._next_action_temperature if adaptive else effective_action_temperature,
                current_slot if guard else 0,
                self._action_repeat_slot if guard else 0,
                repeated if repeated is not None else False,
            ]
            used_temp, next_temp, used_slot, next_slot, repeat_attempted = torch.stack(
                [torch.as_tensor(value, dtype=torch.float32, device=result.token_ids.device) for value in values]
            ).tolist()
            turn_ms = (time.perf_counter() - started) * 1000.0
            emit(
                BackendDebugEvent(
                    fields={
                        **mtp_debug,
                        **{f"server.{key}": value for key, value in action_timing.items() if key != "total_ms"},
                        "server.action_inference_ms": action_timing["total_ms"],
                        "server.turn_ms": turn_ms,
                        "server.finalize_ms": turn_ms - action_timing["total_ms"],
                        # host-side ints, read after finalize: the context kept (as SGLang's field), all tokens the
                        # session has run (prompt + generated), and this turn's action tokens
                        "server.resident_tokens": int(self._session.attention_cache.preserved_tokens),
                        "server.physical_tokens": int(self._session.state.physical_tokens),
                        "server.action_tokens": int(result.token_ids.numel()),
                        "anti_stall.guard_enabled": guard,
                        "anti_stall.guard_position": int(used_slot) + 1 if guard else None,
                        "anti_stall.next_guard_position": int(next_slot) + 1 if guard else None,
                        "anti_stall.guard_tier": len(self._schedule) - int(used_slot) if guard else None,
                        "anti_stall.next_guard_tier": len(self._schedule) - int(next_slot) if guard else None,
                        "anti_stall.repeat_attempted": bool(repeat_attempted) if repeated is not None else None,
                        "anti_stall.adaptive_temperature_enabled": adaptive,
                        "anti_stall.base_action_temperature": action_temperature,
                        "anti_stall.action_temperature": used_temp,
                        "anti_stall.next_action_temperature": next_temp,
                    },
                )
            )

    async def reset(self) -> None:
        """Reset all recurrent, K/V, graph, and opening-prompt state."""
        if self._closed:
            raise RuntimeError("TRT streaming session is closed")
        if self._inference_task is not None:
            await asyncio.shield(self._inference_task)
        if self._device is not None and self._device.type == "cuda":
            torch.cuda.synchronize(self._device)
        self._session.reset()
        self._clear_runners()
        drafter = getattr(self._session, "text_drafter", None)
        if drafter is not None:
            drafter.reset()
        if self._text_turn_observer_factory is not None:
            self._session.text_turn_observer.close()
            self._session.text_turn_observer = self._text_turn_observer_factory(self._context)
        self._opening = True
        self._operator_chat_active = False
        self._terminal = False
        self._previous_action_token_ids = None
        self._action_repeat_slot = None
        self._next_action_temperature = None
        self._last_action_base_temperature = None

    def _rewind(self) -> None:
        """Empty this session for the next episode on the same storage; runners and graphs stay captured."""
        # Turn state is created under inference mode; zeroing it in place must be too.
        with torch.inference_mode():
            self._session.rewind()
            drafter = getattr(self._session, "text_drafter", None)
            if drafter is not None:
                drafter.rewind()
        if self._text_turn_observer_factory is not None:
            self._session.text_turn_observer.close()
            self._session.text_turn_observer = None

    def restart(self, context: EpisodeContext) -> None:
        """Start a new episode on a retired session: exactly the state a freshly opened session has."""
        if not self._closed:
            raise RuntimeError("only a closed, retired session can restart")
        self._context = context
        self._closed = False
        self._close_task = None
        self._inference_task = None
        self._opening = True
        self._operator_chat_active = False
        self._terminal = False
        self._previous_action_token_ids = None
        self._action_repeat_slot = None
        self._next_action_temperature = None
        self._last_action_base_temperature = None
        self._gripper_diagnostics = None
        self._gripper_noise_rng = np.random.default_rng(self._config.gripper_state_noise_seed)
        if self._text_turn_observer_factory is not None:
            self._session.text_turn_observer = self._text_turn_observer_factory(context)

    async def close(self) -> None:
        """Release the episode-scoped TRT state."""
        if self._close_task is None:
            self._closed = True
            self._close_task = asyncio.create_task(self._close(), name="qwen35-trt-session-close")
        await asyncio.shield(self._close_task)

    async def _close(self) -> None:
        if self._inference_task is not None:
            await asyncio.shield(self._inference_task)
        if self._device is not None and self._device.type == "cuda":
            try:
                torch.cuda.synchronize(self._device)
            except getattr(torch, "AcceleratorError", RuntimeError) as exc:
                _exit_on_lost_context(exc)
                raise
        if self._retire is not None:
            self._rewind()
            self._retire(self)
            return
        _LIVE_SESSIONS.discard(self)
        self._clear_runners()
        if self._text_turn_observer_factory is not None:
            self._session.text_turn_observer.close()
            self._session.text_turn_observer = None
        self._session.close()
        close_encoder = getattr(self._encoder, "close", None)
        if close_encoder is not None:
            close_encoder()


__all__ = [
    "PreparedTrtTurn",
    "Qwen35AdapterActionDecoder",
    "Qwen35AdapterObservationEncoder",
    "Qwen35TrtBackendCfg",
    "Qwen35TrtStreamingBackend",
    "Qwen35TrtStreamingSession",
    "TrtActionDecoder",
    "TrtObservationEncoder",
]
