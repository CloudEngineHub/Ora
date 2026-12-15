"""Video/text chat over the experimental recurrent Qwen3.5 TRT runtime."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import threading
import time
from collections.abc import Iterator
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch

from ora.data.types import BaseObservation
from ora.inference.qwen3_5_video_chat import eviction_step_ranges, sample_text_token
from ora.inference.trtllm.text_graph import CudaTextGraph
from ora.models.qwen3_5.multimodal import (
    expand_canonical_grid_thw,
    validate_vision_input,
    vision_inputs_from_flat_kwargs,
)
from ora.models.qwen3_vl.vision_utils import normalize_uint8_pixels


def embed_multimodal_prefix(
    model: Any,
    adapter: Any,
    model_input: dict,
    *,
    device: str | torch.device,
) -> torch.Tensor:
    """Embed a complete fresh prefix, normalizing and scattering its image/video patches."""
    ids = model_input["input_ids"].to(device)
    embeddings = model.text_embedding_layer(ids)
    if not isinstance(embeddings, torch.Tensor):
        raise TypeError("TRT text embedding layer must return a tensor")
    if embeddings.ndim != 2 or embeddings.shape[0] != ids.numel() or not embeddings.is_floating_point():
        raise ValueError("TRT text embeddings must be floating-point token-major rows")
    visions = vision_inputs_from_flat_kwargs(model_input)
    if not visions:
        return embeddings
    for vision in visions:
        validate_vision_input(vision)
    mean, std = adapter._image_stats
    pixels = torch.cat([vision.pixel_values for vision in visions]).to(device)
    pixels = normalize_uint8_pixels(pixels, model.mm_encoder.visual.patch_embed.proj.weight.dtype, mean, std)
    grids = torch.cat([expand_canonical_grid_thw(vision.spec, vision.grid_thw) for vision in visions]).to(device)
    features = model.mm_encoder.encode_batched(pixels, grids)
    if not isinstance(features, torch.Tensor):
        raise TypeError("TRT encode_batched must return a vision embedding tensor")
    merge_area = adapter._hf_config.vision_config.spatial_merge_size**2
    feature_count = sum(vision.pixel_values.shape[0] // merge_area for vision in visions)
    if features.shape != (feature_count, embeddings.shape[1]):
        raise ValueError(
            f"TRT vision embedding shape {tuple(features.shape)} must match ({feature_count}, {embeddings.shape[1]})"
        )
    if not features.is_floating_point() or features.device != embeddings.device:
        raise ValueError("TRT vision embeddings must be floating-point rows on the text embedding device")
    features = features.to(embeddings.dtype)
    offset = 0
    for vision in visions:
        count = vision.pixel_values.shape[0] // merge_area
        placeholder_id = getattr(adapter._hf_config, vision.spec.token_id_config_attr)
        indices = (model_input["input_ids"] == placeholder_id).nonzero().flatten().to(device)
        if indices.numel() != count:
            raise ValueError(f"{vision.modality} placeholder count differs from its merged patch count")
        embeddings = embeddings.index_copy(0, indices, features[offset : offset + count])
        offset += count
    if offset != features.shape[0]:
        raise ValueError("TRT vision embeddings do not match canonical patch metadata")
    return embeddings


def _load_chat_cfg(engine_checkpoint: Path):
    from ora.models.qwen3_5_action.config import Qwen3_5ActionModelCfg
    from ora.utils.class_path import resolve_class

    hf_config = json.loads((engine_checkpoint / "config.json").read_text())
    from ora.inference.checkpoint import native_config

    metadata, filename = native_config(hf_config)
    if not isinstance(metadata, dict) or metadata.get("path") != filename:
        raise ValueError("engine native config must reference its colocated Ora config")
    config_path = engine_checkpoint / metadata["path"]
    if config_path.is_symlink() or not config_path.resolve(strict=True).is_relative_to(
        engine_checkpoint.resolve(strict=True)
    ):
        raise ValueError("engine native configuration must be a regular checkpoint-root file")
    with config_path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if metadata.get("sha256") != digest:
        raise ValueError("engine native configuration SHA-256 mismatch")
    raw = json.loads(config_path.read_text())
    if raw.get("arch_source") != ".":
        raise ValueError("engine native configuration must use the colocated model/tokenizer architecture")
    cfg_cls = resolve_class(raw["class_path"])
    if not issubclass(cfg_cls, Qwen3_5ActionModelCfg):
        raise TypeError("Ora engine chat requires the engine's Qwen3_5ActionModelCfg")
    resolved = cfg_cls.resolve_checkpoint_artifacts(engine_checkpoint, copy.deepcopy(raw))
    resolved["arch_source"] = str(engine_checkpoint.resolve(strict=True))
    resolved["pretrained"] = None
    if "pretrained_backbone" in cfg_cls.model_fields:
        resolved["pretrained_backbone"] = None
    cfg = cfg_cls.model_validate(resolved)
    if hf_config.get("model_type") != "qwen3_5" or not cfg.eviction:
        raise ValueError("Ora engine chat requires a dense eviction-trained Qwen3.5 engine")
    if hf_config["text_config"].get("num_experts", 0):
        raise ValueError("Ora engine chat requires a dense Qwen3.5 engine")
    return cfg


def _load_engine(checkpoint: Path, *, max_context_tokens: int, precision: str | None = None):
    """Use the serving entry point's validated batch-one TRT loading settings."""
    from ora.inference.trtllm._runtime import Qwen35EvictionRuntime

    Qwen35EvictionRuntime()
    from tensorrt_llm._torch.pyexecutor.model_engine import PyTorchModelEngine
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
    from tensorrt_llm.mapping import Mapping

    from ora.inference.checkpoint import policy_precision
    from ora.inference.packed_weights import trt_checkpoint_loader

    args = TorchLlmArgs(
        model=str(checkpoint),
        backend="pytorch",
        checkpoint_format="HF",
        dtype="auto",
        max_batch_size=1,
        max_input_len=1024,
        max_seq_len=max_context_tokens,
        max_num_tokens=1024,
        encoder_max_num_tokens=2048,
        cuda_graph_config=None,
        disable_overlap_scheduler=True,
        enable_autotuner=False,
        trust_remote_code=True,
    )
    engine = PyTorchModelEngine(
        model_path=str(checkpoint),
        checkpoint_loader=trt_checkpoint_loader(checkpoint),
        llm_args=args,
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
    )
    if (precision or policy_precision(checkpoint)) in ("fp8", "mixed"):
        from ora.inference.trtllm.single_row_gemm import (
            install_single_row_fp8_weights,
            install_single_row_fusions,
            install_single_row_gemm,
        )

        decoder = engine.model.llm.model
        install_single_row_gemm(decoder)
        install_single_row_fusions(decoder)
        install_single_row_fp8_weights(decoder, all_rows=True)
    return engine


def _tensor_identity(value: torch.Tensor) -> tuple:
    if value.device.type != "cpu":
        raise ValueError("chat bound vision and adapter metadata must be on CPU")
    return (tuple(value.shape), str(value.dtype), hashlib.sha256(value.contiguous().numpy()).digest())


def _vision_identity(obs: BaseObservation, model_input: dict) -> tuple:
    bound = []
    for message in obs.messages:
        for part in message["content"]:
            if part["type"] == "image":
                image = part["image"]
                bound.append(
                    ("image", image.mode, image.size, hashlib.sha256(image.tobytes()).digest(), part.get("mask", True))
                )
            elif part["type"] == "video":
                bound.append(
                    (
                        "video",
                        _tensor_identity(part["frames"]),
                        _tensor_identity(part["timestamps"]),
                        part["window"],
                        part.get("fps"),
                        part.get("url"),
                    )
                )
    processed = tuple(
        (vision.modality, _tensor_identity(vision.pixel_values), _tensor_identity(vision.grid_thw))
        for vision in vision_inputs_from_flat_kwargs(model_input)
    )
    return tuple(bound), processed


class TrtVideoChat:
    """Serialize text requests with one active conversation's recurrent GDN/K/V cache."""

    def __init__(
        self,
        adapter: Any,
        model: Any,
        *,
        device: str | torch.device = "cuda",
        max_context_tokens: int = 16_384,
        allow_recurrent_approximation: bool = False,
        strict_video_token_budget: bool = False,
        video_token_budget: int = 16_384,
    ) -> None:
        if not allow_recurrent_approximation:
            raise ValueError(
                "TRT recurrent precision and greedy equality are not guaranteed; "
                "set allow_recurrent_approximation=True explicitly"
            )
        if not adapter.cfg.eviction:
            raise ValueError("TRT video chat requires an eviction-enabled native adapter")
        if max_context_tokens <= 0:
            raise ValueError("max_context_tokens must be positive")
        if video_token_budget <= 0:
            raise ValueError("video_token_budget must be positive")
        self.adapter = adapter
        self.model = model
        self.device = torch.device(device)
        self.max_context_tokens = max_context_tokens
        self.strict_video_token_budget = strict_video_token_budget
        self.video_token_budget = video_token_budget
        self._lock = threading.Lock()
        self._session = model.open_eviction_session(recurrent=True, transactional=False)
        self._session.require_kv_capacity(max_context_tokens)
        self._graph = CudaTextGraph(model, self._session, capacity_tokens=max_context_tokens)
        self._prefill_workspace = (
            torch.empty(0, dtype=torch.int8, device=self.device) if self.device.type == "cuda" else None
        )
        tokenizer = adapter.processor.tokenizer
        self._im_end_id = adapter._get_special_token_ids()[1]
        self._suffix = tokenizer.encode("\n", add_special_tokens=False)
        if not self._suffix:
            raise ValueError("the canonical assistant newline must tokenize to at least one token")
        self._text_vocabulary_size = adapter.text_vocabulary_size
        self._cached_ids = None
        self._cached_positions = None
        self._cached_preserved = None
        self._cached_types = None
        self._cached_steps = None
        self._cached_vision = None
        self.last_diagnostics: dict = {}

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: str | Path,
        *,
        device: str | torch.device = "cuda",
        max_input_tokens: int = 65_536,
        max_context_tokens: int = 16_384,
        allow_recurrent_approximation: bool = False,
        strict_video_token_budget: bool = False,
        video_token_budget: int = 16_384,
        precision: str | None = None,
    ) -> TrtVideoChat:
        """Load a converted TRT export and its persisted native adapter contract."""
        if not allow_recurrent_approximation:
            raise ValueError("experimental TRT video chat requires allow_recurrent_approximation=True")
        selected_device = torch.device(device)
        if selected_device.type != "cuda":
            raise ValueError("TRT checkpoint loading requires a CUDA device")
        if max_input_tokens <= 0:
            raise ValueError("max_input_tokens must be positive")
        cfg = _load_chat_cfg(Path(checkpoint))
        cfg = cfg.model_copy(update={"max_token_len": max_input_tokens})
        adapter = cfg.adapter_cls(cfg)
        with torch.cuda.device(selected_device):
            engine = _load_engine(Path(checkpoint), max_context_tokens=max_context_tokens, precision=precision)
            chat = cls(
                adapter,
                engine.model,
                device=torch.device("cuda", torch.cuda.current_device()),
                max_context_tokens=max_context_tokens,
                allow_recurrent_approximation=True,
                strict_video_token_budget=strict_video_token_budget,
                video_token_budget=video_token_budget,
            )
        chat._engine = engine
        return chat

    def decode_video(self, path: str, max_decoded_bytes: int):
        """Decode a budgeted upload through the shared native video helper."""
        from ora.inference.qwen3_5_video_chat import decode_chat_video

        return decode_chat_video(
            path,
            self.adapter.cfg,
            token_budget=self.video_token_budget,
            max_decoded_bytes=max_decoded_bytes,
            strict_video_token_budget=self.strict_video_token_budget,
        )

    def _reset(self) -> None:
        self._graph.reset()
        self._session.reset()
        self._session.require_kv_capacity(self.max_context_tokens)
        self._cached_ids = self._cached_positions = self._cached_preserved = self._cached_types = None
        self._cached_steps = None
        self._cached_vision = None

    def reset(self) -> None:
        """Drop the active conversation and its captured request storage."""
        with self._lock:
            self._reset()
            self.last_diagnostics = {}

    def _synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _validate_prefix_capacity(
        self, ranges: list[tuple[int, int, bool]], *, start: int, input_tokens: int, max_new_tokens: int
    ) -> None:
        kept = self._session.attention_cache.preserved_tokens
        transient = self._session.attention_cache.transient_tokens
        for begin, end, preserved in ranges:
            if end <= start:
                continue
            count = end - max(begin, start)
            needed = kept + transient + count
            if end == input_tokens:
                needed += max_new_tokens + 1 + len(self._suffix)
            if needed > self.max_context_tokens:
                raise ValueError(f"chat prefill/reply exceeds fixed K/V capacity {self.max_context_tokens}")
            if end < input_tokens:
                if preserved:
                    kept += transient + count
                transient = 0

    def _cache_matches(self, model_input: dict, vision_identity: tuple) -> bool:
        if self._cached_ids is None or self._cached_vision != vision_identity:
            return False
        count = self._cached_ids.numel()
        return (
            model_input["input_ids"].numel() > count
            and torch.equal(self._cached_ids, model_input["input_ids"][:count])
            and torch.equal(self._cached_positions, model_input["position_ids"][:, :count])
            and torch.equal(self._cached_preserved, model_input["eviction_preserved"][:count])
            and torch.equal(self._cached_types, model_input["mm_token_type_ids"][:count])
            and torch.equal(self._cached_steps, model_input["eviction_step_ids"][:count])
        )

    def _embed_prefix(self, model_input: dict, start: int) -> torch.Tensor:
        if start == 0:
            return embed_multimodal_prefix(self.model, self.adapter, model_input, device=self.device)
        ids = model_input["input_ids"][start:].to(self.device)
        embeddings = self.model.text_embedding_layer(ids)
        if not isinstance(embeddings, torch.Tensor):
            raise TypeError("TRT text embedding layer must return a tensor")
        if embeddings.ndim != 2 or embeddings.shape[0] != ids.numel() or not embeddings.is_floating_point():
            raise ValueError("TRT text embeddings must be floating-point token-major rows")
        vision_inputs_from_flat_kwargs(model_input)
        return embeddings

    @torch.inference_mode()
    def stream_text_deltas(
        self,
        obs: BaseObservation,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_k: int = 0,
        enable_thinking: bool = False,
        model_input: dict | None = None,
    ) -> Iterator[str]:
        """Yield stable text deltas and preserve a completed canonical assistant suffix."""
        from ora.inference.qwen3_5_video_chat import StableTextDecoder

        with self._lock:
            completed = False
            self.last_diagnostics = {}
            try:
                if type(max_new_tokens) is not int or max_new_tokens <= 0:
                    raise ValueError("max_new_tokens must be a positive integer")
                if not math.isfinite(temperature) or temperature < 0 or type(top_k) is not int or top_k < 0:
                    raise ValueError("temperature must be finite and nonnegative; top_k must be a nonnegative integer")
                if self.device.type == "cuda":
                    torch.cuda.set_device(self.device)
                started = time.perf_counter()
                prepared = (
                    self.adapter.prepare_text_prefix(obs, enable_thinking=enable_thinking)
                    if model_input is None
                    else model_input
                )
                if not bool(prepared["attention_mask"].all()):
                    raise ValueError("TRT chat requires an unpadded single-conversation prefix")
                positions = prepared["position_ids"]
                if int(positions.max()) + max_new_tokens + len(self._suffix) + 1 >= (
                    self.adapter._hf_config.text_config.max_position_embeddings
                ):
                    raise ValueError("reply exceeds the trained MRoPE position range")
                vision_identity = _vision_identity(obs, prepared)
                reused = self._cache_matches(prepared, vision_identity)
                start = self._cached_ids.numel() if reused else 0
                if not reused:
                    # Clear every attention and recurrent state in place. Independent
                    # benchmark questions can replay the same single-token CUDA graph.
                    self._session.rewind()
                ranges = eviction_step_ranges(prepared["eviction_step_ids"], prepared["eviction_preserved"])
                if not ranges[-1][2]:
                    raise ValueError("the open assistant prefix must have preserved K/V lifetime")
                self._validate_prefix_capacity(
                    ranges,
                    start=start,
                    input_tokens=prepared["input_ids"].numel(),
                    max_new_tokens=max_new_tokens,
                )
                embeddings = self._embed_prefix(prepared, start)
                for begin, end, preserved in ranges:
                    if end <= start:
                        continue
                    begin = max(begin, start)
                    resident = self._session.attention_cache
                    needed = resident.preserved_tokens + resident.transient_tokens + end - begin
                    if end == prepared["input_ids"].numel():
                        needed += max_new_tokens + 1 + len(self._suffix)
                    if needed > self.max_context_tokens:
                        raise ValueError(f"chat prefill/reply exceeds fixed K/V capacity {self.max_context_tokens}")
                    span = int(positions[:, begin:end].max()) + 1 - self._session.positions.next_position
                    workspace_scope = nullcontext()
                    if self._prefill_workspace is not None:
                        from ora.inference.trtllm.paged_context_attention import use_eager_workspace

                        workspace_scope = use_eager_workspace(self._prefill_workspace)
                    with workspace_scope:
                        appended = self.model.eviction_append(
                            self._session,
                            inputs_embeds=embeddings[begin - start : end - start],
                            position_ids=positions[:, begin:end].unsqueeze(1).to(self.device),
                            mrope_span=span,
                        )
                    if end < prepared["input_ids"].numel():
                        self._session.finish_turn("preserve" if preserved else "evict")
                del embeddings
                scores = self.model.eviction_full_scores_from_hidden(appended.hidden_states)
                self._synchronize()
                prefill_seconds = time.perf_counter() - started
                decode_started = time.perf_counter()
                paused_seconds = 0.0
                decoder = StableTextDecoder(self.adapter.processor.tokenizer, thinking=enable_thinking)
                generated: list[int] = []
                generated_positions: list[int] = []
                finish_reason = "length"
                for _ in range(max_new_tokens):
                    token = sample_text_token(
                        scores,
                        vocabulary_size=self._text_vocabulary_size,
                        temperature=temperature,
                        top_k=top_k,
                    ).reshape(())
                    token_id = int(token)
                    generated_positions.append(self._session.positions.next_position)
                    scores = self._graph.append(token)
                    generated.append(token_id)
                    if token_id == self._im_end_id:
                        finish_reason = "stop"
                        break
                    delta = decoder.push(token_id)
                    if delta:
                        paused_at = time.perf_counter()
                        yield delta
                        paused_seconds += time.perf_counter() - paused_at
                # Both EOS and length-limited replies become closed assistant
                # turns. Every closure token enters GDN and K/V before reuse.
                suffix = list(self._suffix)
                if generated[-1] != self._im_end_id:
                    suffix.insert(0, self._im_end_id)
                for token_id in suffix:
                    generated_positions.append(self._session.positions.next_position)
                    self._graph.append(torch.tensor(token_id, dtype=torch.long, device=self.device))
                self._graph.disable()
                self._session.finish_turn("preserve")
                tail = torch.tensor([*generated, *suffix], dtype=torch.long)
                self._cached_ids = torch.cat((prepared["input_ids"], tail))
                self._cached_positions = torch.cat(
                    (positions, torch.tensor(generated_positions, dtype=torch.long).expand(3, -1)), dim=-1
                )
                self._cached_preserved = torch.cat(
                    (prepared["eviction_preserved"], torch.ones_like(tail, dtype=torch.bool))
                )
                self._cached_types = torch.cat((prepared["mm_token_type_ids"], torch.zeros_like(tail)))
                self._cached_steps = torch.cat(
                    (prepared["eviction_step_ids"], prepared["eviction_step_ids"][-1].expand(tail.numel()))
                )
                self._cached_vision = vision_identity
                self._synchronize()
                self.last_diagnostics = {
                    "finish_reason": finish_reason,
                    "generated_tokens": len(generated) - (finish_reason == "stop"),
                    "prefill_seconds": prefill_seconds,
                    "decode_seconds": time.perf_counter() - decode_started - paused_seconds,
                    "cache_reused": reused,
                }
                delta = decoder.finish()
                if delta:
                    yield delta
                completed = True
            finally:
                if not completed:
                    self._reset()
                    self.last_diagnostics = {}
