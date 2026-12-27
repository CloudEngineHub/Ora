"""Configuration for Ora's native SGLang engine and released checkpoints."""

from __future__ import annotations

import atexit
import importlib.metadata
import json
import os
import tempfile
import tomllib
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

# The worker reserves six prompt positions. Leave room to finish a full turn.
_ENGINE_CONTEXT_HEADROOM = 7


def validate_serving_runtime() -> None:
    """Require the exact upstream Git build installed by the isolated environment."""
    project = Path(__file__).resolve().parents[3] / "envs/sglang/pyproject.toml"
    source = tomllib.loads(project.read_text())["tool"]["uv"]["sources"]["sglang"]
    dist = importlib.metadata.distribution("sglang")
    installed = json.loads(dist.read_text("direct_url.json") or "{}")
    if (
        installed.get("url") != source["git"]
        or installed.get("subdirectory") != source["subdirectory"]
        or installed.get("vcs_info", {}).get("commit_id") != source["rev"]
    ):
        raise ValueError(
            f"Expected upstream SGLang {source['rev']}. Reinstall with scripts/playground_setup.sh --sglang."
        )


def configure_engine_environment(*, vit_cuda_graph_default: bool = True) -> None:
    """Set up the environment inherited by SGLang workers before starting the engine."""
    os.environ.setdefault("SGLANG_VIT_ENABLE_CUDA_GRAPH", "1" if vit_cuda_graph_default else "0")
    # Camera frames change every step. Avoid hashing and caching their features.
    os.environ.setdefault("SGLANG_VLM_CACHE_SIZE_MB", "0")

    # FlashInfer links JIT kernels with -L$CUDA_HOME/lib64 -lcudart. The CUDA
    # wheel ships only the versioned runtime in lib. Keep the wheel read-only.
    home = os.environ.get("CUDA_HOME")
    if not home or (Path(home) / "lib64/libcudart.so").is_file():
        return
    cuda = importlib.metadata.distribution("nvidia-cuda-runtime").locate_file("nvidia/cu13")
    if Path(home).resolve() != cuda.resolve():
        return
    runtime = (cuda / "lib/libcudart.so.13").resolve(strict=True)
    paths = os.environ.get("LIBRARY_PATH", "").split(os.pathsep)
    if any((Path(p) / "libcudart.so").resolve() == runtime for p in paths if p):
        return
    links = tempfile.TemporaryDirectory(prefix="ora-cudart-")
    atexit.register(links.cleanup)
    (Path(links.name) / "libcudart.so").symlink_to(runtime)
    os.environ["LIBRARY_PATH"] = os.pathsep.join([links.name, *filter(None, paths)])


def hardware_settings(sm: int, *, nvfp4: bool) -> dict[str, Any]:
    """Upstream Ora streaming recipes, selected by CUDA compute capability."""
    if sm in (100, 103):
        return dict(
            attention_backend="trtllm_mha",
            linear_attn_prefill_backend="cutedsl",
            linear_attn_decode_backend="cutedsl",
            mm_attention_backend="fa4",
        )
    if sm >= 120:
        settings = dict(
            attention_backend="flashinfer",
            linear_attn_prefill_backend="triton",
            linear_attn_decode_backend="triton",
            mm_attention_backend="fa4",
            mm_feature_transport="cuda_vmm",
        )
        if nvfp4:
            settings["fp4_gemm_runner_backend"] = "flashinfer_cutedsl"
        return settings
    if sm == 90:
        return dict(
            attention_backend="fa3",
            linear_attn_prefill_backend="flashinfer",
            linear_attn_decode_backend="triton",
            mm_attention_backend="fa3",
        )
    return {}


class SglangServingCfg(BaseModel):
    """Shared engine settings for the playground and image chat."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    max_context_tokens: int = Field(default=16_384, gt=0)
    max_total_tokens: int = Field(default=262_144, gt=0)
    max_running_requests: int = Field(default=16, gt=0)
    mem_fraction_static: float = Field(default=0.8, gt=0, lt=1)
    chunked_prefill_size: int = 16_384
    random_seed: int = Field(default=970, ge=0)
    deterministic: bool = False

    @model_validator(mode="after")
    def validate_token_pool(self) -> SglangServingCfg:
        if self.max_total_tokens < self.max_context_tokens + _ENGINE_CONTEXT_HEADROOM:
            raise ValueError("The serving token pool must fit the logical context and engine headroom.")
        return self

    def engine_settings(
        self, checkpoint: Path, *, sm: int, precision: str | None = None, drafter: Path | None = None
    ) -> dict[str, Any]:
        from ora.inference.checkpoint import policy_precision

        settings = dict(
            model_path=str(checkpoint),
            host="127.0.0.1",
            dtype="bfloat16",
            tp_size=1,
            context_length=self.max_context_tokens + _ENGINE_CONTEXT_HEADROOM,
            mem_fraction_static=self.mem_fraction_static,
            max_total_tokens=self.max_total_tokens,
            max_running_requests=self.max_running_requests,
            chunked_prefill_size=self.chunked_prefill_size,
            mamba_radix_cache_strategy="extra_buffer",
            mamba_ssm_dtype="float32",
            mm_preprocessing_device="cuda",
            mm_feature_transport="cuda_ipc",
            mm_preprocess_cache_size_mb=0,
            enable_streaming_session=True,
            enable_deterministic_inference=self.deterministic,
            enable_custom_logit_processor=True,
            disable_overlap_schedule=True,
            cuda_graph_max_bs_decode=max(16, self.max_running_requests),
            random_seed=self.random_seed,
        )
        stored = policy_precision(checkpoint)
        if precision and precision != stored:
            if precision == "fp8" and stored in (None, "bf16"):
                settings["quantization"] = "fp8"  # Online conversion for BF16 sources.
            elif stored or precision != "bf16":
                raise ValueError(f"Cannot serve {stored or 'unmarked'} policy as {precision}")
        settings.update(hardware_settings(sm, nvfp4=stored == "mixed"))
        if self.deterministic:
            # The cookbook uses this separate recipe for session isolation.
            # In particular, deterministic inference rejects B200's trtllm_mha.
            settings.update(
                attention_backend="flashinfer" if sm >= 100 else "fa3",
                linear_attn_prefill_backend="triton",
                linear_attn_decode_backend="triton",
                mamba_radix_cache_strategy="no_buffer",
                page_size=1,
            )
        if drafter is not None:
            draft = json.loads((drafter / "config.json").read_text())
            block = draft["dflash_config"]["block_size"]
            if draft.get("architectures") != ["DFlash2DraftModel"] or not (
                draft.get("ora", {}).get("mask_embedding") or draft["dflash_config"].get("mask_embedding")
            ):
                raise ValueError("Use an original DFlash2DraftModel checkpoint with a standalone mask embedding.")
            # Spec v2 may allocate two extra draft blocks near the logical context limit.
            settings.update(
                speculative_algorithm="DFLASH",
                speculative_draft_model_path=str(drafter),
                speculative_num_draft_tokens=block,
            )
            settings["context_length"] += 2 * block
            settings["max_total_tokens"] += 2 * block * self.max_running_requests
        return settings
