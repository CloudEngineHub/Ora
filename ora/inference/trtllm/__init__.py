"""TensorRT-LLM contracts for the custom Qwen3.5 eviction backend."""

from ora.inference.trtllm._runtime import (
    DenseSharedLMHeadProjector,
    SharedLMHeadProjector,
    install_shared_lm_head_projector,
)
from ora.inference.trtllm.capabilities import (
    Capability,
    TRTLLMCapabilities,
    TRTLLMCapabilityError,
    eviction_runtime_symbols_available,
    probe_trtllm_capabilities,
    require_eviction_capability,
    stock_qwen35_symbols_available,
)
from ora.inference.trtllm.graph_runner import (
    GraphRunResult,
    MixedTurnRunResult,
    Qwen35XdofGraphRunner,
)

__all__ = [
    "Capability",
    "DenseSharedLMHeadProjector",
    "GraphRunResult",
    "MixedTurnRunResult",
    "Qwen35XdofGraphRunner",
    "SharedLMHeadProjector",
    "TRTLLMCapabilities",
    "TRTLLMCapabilityError",
    "eviction_runtime_symbols_available",
    "install_shared_lm_head_projector",
    "probe_trtllm_capabilities",
    "require_eviction_capability",
    "stock_qwen35_symbols_available",
]
