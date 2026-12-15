"""Import and feature probes for the isolated TensorRT-LLM runtime."""

from __future__ import annotations

import importlib
import importlib.metadata
from dataclasses import dataclass
from types import ModuleType
from typing import Callable

STOCK_QWEN35_MODULE = "tensorrt_llm._torch.models.modeling_qwen3_5"
EVICTION_RUNTIME_MODULE = "ora.inference.trtllm._runtime"
EVICTION_RUNTIME_API_VERSION = 1


class TRTLLMCapabilityError(RuntimeError):
    """Raised when a required TensorRT-LLM capability is unavailable."""


@dataclass(frozen=True)
class Capability:
    """One probed runtime capability and its diagnostic."""

    available: bool
    detail: str


@dataclass(frozen=True)
class TRTLLMCapabilities:
    """Independent stock-model and ora-eviction capability results."""

    version: str | None
    runtime_import: Capability
    stock_dense_qwen35: Capability
    one_model_eviction: Capability


def stock_qwen35_symbols_available(module: ModuleType) -> bool:
    """Return whether the imported module exposes the stock dense Qwen3.5 path."""
    required = (
        "Qwen3_5VLModel",
        "Qwen3_5ForCausalLM",
        "Qwen3NextForCausalLM",
    )
    return all(hasattr(module, name) for name in required)


def eviction_runtime_symbols_available(module: ModuleType) -> bool:
    """Return whether a custom execution module implements the expected API."""
    return getattr(module, "EVICTION_RUNTIME_API_VERSION", None) == EVICTION_RUNTIME_API_VERSION and hasattr(
        module, "Qwen35EvictionRuntime"
    )


def probe_trtllm_capabilities(
    *,
    import_module: Callable[[str], ModuleType] = importlib.import_module,
    package_version: Callable[[str], str] = importlib.metadata.version,
) -> TRTLLMCapabilities:
    """Probe imports without making TensorRT-LLM a main-environment dependency."""
    try:
        version = package_version("tensorrt-llm")
    except importlib.metadata.PackageNotFoundError:
        version = None

    try:
        import_module("tensorrt_llm")
    except Exception as exc:
        unavailable = Capability(False, f"TensorRT-LLM import failed: {type(exc).__name__}: {exc}")
        return TRTLLMCapabilities(
            version=version,
            runtime_import=unavailable,
            stock_dense_qwen35=Capability(False, "stock support was not probed because the runtime import failed"),
            one_model_eviction=Capability(False, "eviction support was not probed because the runtime import failed"),
        )

    runtime_import = Capability(True, "TensorRT-LLM imported successfully")
    try:
        stock_module = import_module(STOCK_QWEN35_MODULE)
    except Exception as exc:
        stock = Capability(False, f"stock Qwen3.5 module import failed: {type(exc).__name__}: {exc}")
    else:
        stock = Capability(
            stock_qwen35_symbols_available(stock_module),
            "stock dense Qwen3.5 VL/causal registrations are present"
            if stock_qwen35_symbols_available(stock_module)
            else "stock Qwen3.5 module is missing the dense VL, causal, or Qwen3Next symbols",
        )

    try:
        eviction_module = import_module(EVICTION_RUNTIME_MODULE)
    except Exception as exc:
        eviction = Capability(
            False,
            "ora eviction execution module is unavailable: "
            f"{type(exc).__name__}: {exc}. Stock Qwen3.5 support does not satisfy the eviction contract.",
        )
    else:
        eviction = Capability(
            eviction_runtime_symbols_available(eviction_module),
            "ora eviction execution API is present"
            if eviction_runtime_symbols_available(eviction_module)
            else "ora eviction execution module has an incompatible API",
        )

    return TRTLLMCapabilities(
        version=version,
        runtime_import=runtime_import,
        stock_dense_qwen35=stock,
        one_model_eviction=eviction,
    )


def require_eviction_capability(capabilities: TRTLLMCapabilities) -> None:
    """Raise with the complete capability split when eviction execution is absent."""
    if capabilities.one_model_eviction.available:
        return
    raise TRTLLMCapabilityError(
        "TensorRT-LLM cannot execute the ora Qwen3.5 eviction contract. "
        f"runtime={capabilities.runtime_import.detail}; "
        f"stock_qwen3_5={capabilities.stock_dense_qwen35.detail}; "
        f"eviction={capabilities.one_model_eviction.detail}"
    )
