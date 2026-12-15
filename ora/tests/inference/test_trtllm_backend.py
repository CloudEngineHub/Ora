"""Verify the TRT runtime capability probe."""

from types import ModuleType

import pytest

from ora.inference.trtllm import probe_trtllm_capabilities

pytestmark = pytest.mark.cpu


def test_capability_probe_separates_stock_model_from_custom_eviction():
    runtime = ModuleType("tensorrt_llm")
    stock = ModuleType("modeling_qwen3_5")
    stock.Qwen3_5VLModel = object
    stock.Qwen3_5ForCausalLM = object
    stock.Qwen3NextForCausalLM = object

    def import_module(name: str):
        if name == "tensorrt_llm":
            return runtime
        if name.endswith("modeling_qwen3_5"):
            return stock
        raise ModuleNotFoundError(name)

    capabilities = probe_trtllm_capabilities(
        import_module=import_module,
        package_version=lambda _name: "1.3.0rc25",
    )

    assert capabilities.runtime_import.available
    assert capabilities.stock_dense_qwen35.available
    assert not capabilities.one_model_eviction.available
