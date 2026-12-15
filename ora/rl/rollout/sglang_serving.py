"""Pinned runtime and session settings for stateful SGLang serving."""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# The pinned worker reserves six context slots and rejects input at that limit.
# One further slot admits a final-token flush at the full logical context length.
_ENGINE_CONTEXT_HEADROOM = 7


def serving_runtime_identity() -> dict[str, Any]:
    """Read the declared serving inventory without auditing source contents."""
    root = Path(__file__).resolve().parents[3]
    return json.loads((root / "envs/sglang/patches/manifest.json").read_text())


def validate_serving_runtime(*, audit_files: bool = False) -> None:
    """Check the installed version and receipt, optionally auditing source bytes."""
    expected = serving_runtime_identity()
    if importlib.metadata.version("sglang") != expected["version"]:
        raise ValueError("The installed SGLang revision differs from the serving contract.")
    spec = importlib.util.find_spec("sglang")
    if spec is None or spec.origin is None:
        raise ImportError("SGLang is required in the isolated serving environment.")
    package = Path(spec.origin).parent
    receipt = json.loads((package / "one_model_patch.json").read_text())
    if receipt != {
        "state": "applied",
        "upstream_revision": expected["revision"],
        "patch_sha256": expected["sha256"],
        "files": {name: record["patched"] for name, record in expected["files"].items()},
    }:
        raise ValueError("The installed SGLang patch receipt differs from the serving contract.")
    if audit_files:
        patch = Path(__file__).resolve().parents[3] / "envs/sglang/patches" / expected["patch"]
        if hashlib.sha256(patch.read_bytes()).hexdigest() != expected["sha256"]:
            raise ValueError("The serving patch differs from its manifest.")
        for relative, record in expected["files"].items():
            path = package.parent / relative
            if hashlib.sha256(path.read_bytes()).hexdigest() != record["patched"]:
                raise ValueError(f"The installed serving source differs: {relative}.")


class SglangOutputIpcCfg(BaseModel):
    """Explicit native output encoding and finite socket ownership limits."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    format: Literal["pickle5-visual"] = "pickle5-visual"
    hwm: int = Field(default=8, gt=0, strict=True)
    send_timeout_ms: int = Field(default=10_000, ge=0, strict=True)
    wait_timeout_s: float = Field(default=10.0, gt=0, strict=True)


class SglangVisionTailGraphCfg(BaseModel):
    """Exact vision graph bounds retained across explicit reload generations."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    max_graphs: int = Field(default=64, gt=0, strict=True)
    max_input_tokens: int = Field(default=65_536, gt=0, strict=True)
    max_tensor_bytes: int = Field(default=1_610_612_736, gt=0, strict=True)
    warmups: int = Field(default=2, gt=0, strict=True)


class SglangServingCfg(BaseModel):
    """Engine allocation and numerical settings shared by server and clients."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    max_context_tokens: int = Field(default=16_384, gt=0)
    max_total_tokens: int = Field(default=262_144, gt=0)
    max_running_requests: int = Field(default=16, gt=0)
    mem_fraction_static: float = Field(default=0.7, gt=0, lt=1)
    chunked_prefill_size: int = Field(default=256, gt=0)
    prefill_decode_interval: int | None = Field(
        default=None,
        ge=0,
        strict=True,
        exclude_if=lambda value: value is None,
        description="Decode rounds after prefill; zero disables deferral. Omitted values use upstream defaults.",
    )
    prefill_decode_interval_min_bs: int | None = Field(
        default=None,
        ge=0,
        strict=True,
        exclude_if=lambda value: value is None,
        description="Minimum running batch for decode deferral; zero always applies an enabled interval.",
    )
    decode_cuda_graphs: bool = True
    prefill_cuda_graph_sizes: tuple[int, ...] = ()
    output_ipc: SglangOutputIpcCfg | None = Field(default=None, exclude_if=lambda value: value is None)
    vision_tail_graph: SglangVisionTailGraphCfg | None = Field(default=None, exclude_if=lambda value: value is None)
    attention_backend: Literal["fa3", "flashinfer"] = "fa3"
    random_seed: int = Field(default=970, ge=0)

    @model_validator(mode="after")
    def validate_token_pool(self) -> SglangServingCfg:
        if self.max_total_tokens < self.max_context_tokens + _ENGINE_CONTEXT_HEADROOM:
            raise ValueError("The serving token pool must fit the logical context and engine headroom.")
        if self.prefill_cuda_graph_sizes and (
            self.prefill_cuda_graph_sizes[0] <= 0
            or any(a >= b for a, b in zip(self.prefill_cuda_graph_sizes, self.prefill_cuda_graph_sizes[1:]))
        ):
            raise ValueError("Prefill graph sizes must be positive and strictly increasing.")
        return self

    def engine_settings(self, checkpoint: Path) -> dict[str, Any]:
        """Resolve every explicitly selected engine behavior for the pinned revision."""
        settings = {
            "model_path": str(checkpoint),
            "dtype": "bfloat16",
            "tp_size": 1,
            "context_length": self.max_context_tokens + _ENGINE_CONTEXT_HEADROOM,
            "mem_fraction_static": self.mem_fraction_static,
            "max_total_tokens": self.max_total_tokens,
            "max_running_requests": self.max_running_requests,
            "chunked_prefill_size": self.chunked_prefill_size,
            "page_size": 1,
            "mamba_radix_cache_strategy": "no_buffer",
            "mamba_ssm_dtype": "float32",
            "linear_attn_backend": "triton",
            "attention_backend": self.attention_backend,
            "enable_streaming_session": True,
            "enable_deterministic_inference": True,
            "enable_custom_logit_processor": True,
            "disable_overlap_schedule": True,
            "cuda_graph_backend_decode": "full" if self.decode_cuda_graphs else "disabled",
            "cuda_graph_backend_prefill": "breakable" if self.prefill_cuda_graph_sizes else "disabled",
            "cuda_graph_bs_decode": list(range(1, self.max_running_requests + 1)),
            "random_seed": self.random_seed,
        }
        if self.prefill_cuda_graph_sizes:
            settings["cuda_graph_bs_prefill"] = list(self.prefill_cuda_graph_sizes)
        if self.prefill_decode_interval is not None:
            settings["prefill_decode_interval"] = self.prefill_decode_interval
        if self.prefill_decode_interval_min_bs is not None:
            settings["prefill_decode_interval_min_bs"] = self.prefill_decode_interval_min_bs
        if self.output_ipc is not None:
            settings.update(
                one_model_output_ipc_format=self.output_ipc.format,
                one_model_output_ipc_hwm=self.output_ipc.hwm,
                one_model_output_ipc_send_timeout_ms=self.output_ipc.send_timeout_ms,
                one_model_output_ipc_wait_timeout_s=self.output_ipc.wait_timeout_s,
            )
        if self.vision_tail_graph is not None:
            settings.update(
                one_model_vision_tail_graph=True,
                one_model_vision_tail_max_graphs=self.vision_tail_graph.max_graphs,
                one_model_vision_tail_max_input_tokens=self.vision_tail_graph.max_input_tokens,
                one_model_vision_tail_max_tensor_bytes=self.vision_tail_graph.max_tensor_bytes,
                one_model_vision_tail_warmups=self.vision_tail_graph.warmups,
            )
        return settings
