"""Retained MTP weight contract for the custom Qwen3.5 TensorRT runtime."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from safetensors import safe_open

MTP_METADATA = {
    "schema": "one-model.qwen3_5.mtp.v1",
    "num_hidden_layers": 1,
    "weight_dtype": "bfloat16",
}


def validate_mtp_execution_capability(
    *,
    retained_head: bool,
    target_dtype: Any,
    target_quantized: bool,
    runtime_modules: Iterable[Any] = (),
) -> None:
    """Require a retained head and the supported BF16 target execution path."""
    if not retained_head:
        raise ValueError("MTP decoding requires a checkpoint with a retained MTP head")
    if target_quantized or str(target_dtype).removeprefix("torch.") != "bfloat16":
        raise ValueError(
            "MTP execution requires an unquantized BF16 target; "
            f"got target_dtype={target_dtype!s}, target_quantized={target_quantized}"
        )
    if any(
        getattr(module, name, None) is not None
        for module in runtime_modules
        for name in ("_one_model_fp8_weight", "_one_model_fp8_fused_in_proj")
    ):
        raise ValueError("MTP execution requires an unquantized BF16 target; runtime FP8 row weights are installed")


def mtp_weight_shapes(text_config: Mapping[str, Any]) -> dict[str, tuple[int, ...]]:
    """Describe the checkpoint tensors of one shared-vocabulary MTP decoder."""
    if (
        text_config.get("model_type") != "qwen3_5_text"
        or type(text_config.get("mtp_num_hidden_layers")) is not int
        or text_config["mtp_num_hidden_layers"] != 1
        or text_config.get("mtp_use_dedicated_embeddings") is not False
        or text_config.get("attention_bias") is not False
        or text_config.get("attn_output_gate", True) is not True
    ):
        raise ValueError("MTP checkpoint requires one bias-free dense Qwen3.5 head with shared embeddings")
    dimensions = ("hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads", "head_dim")
    if any(type(text_config.get(name)) is not int or text_config[name] <= 0 for name in dimensions):
        raise ValueError("MTP checkpoint requires explicit positive attention and MLP dimensions")
    hidden = text_config["hidden_size"]
    intermediate = text_config["intermediate_size"]
    heads = text_config["num_attention_heads"]
    kv_heads = text_config["num_key_value_heads"]
    head_dim = text_config["head_dim"]
    if heads % kv_heads:
        raise ValueError("MTP checkpoint attention heads must be divisible by key/value heads")
    shapes = {
        "fc.weight": (hidden, 2 * hidden),
        "pre_fc_norm_embedding.weight": (hidden,),
        "pre_fc_norm_hidden.weight": (hidden,),
        "norm.weight": (hidden,),
        "layers.0.input_layernorm.weight": (hidden,),
        "layers.0.post_attention_layernorm.weight": (hidden,),
        "layers.0.mlp.gate_proj.weight": (intermediate, hidden),
        "layers.0.mlp.up_proj.weight": (intermediate, hidden),
        "layers.0.mlp.down_proj.weight": (hidden, intermediate),
        "layers.0.self_attn.q_proj.weight": (2 * heads * head_dim, hidden),
        "layers.0.self_attn.k_proj.weight": (kv_heads * head_dim, hidden),
        "layers.0.self_attn.v_proj.weight": (kv_heads * head_dim, hidden),
        "layers.0.self_attn.o_proj.weight": (hidden, heads * head_dim),
        "layers.0.self_attn.q_norm.weight": (head_dim,),
        "layers.0.self_attn.k_norm.weight": (head_dim,),
    }
    return shapes


def _validate_weights(
    inventory: Mapping[str, tuple[tuple[int, ...], str]],
    hf_config: Mapping[str, Any],
    *,
    prefix: str,
    retained: bool,
) -> None:
    actual = {name: value for name, value in inventory.items() if name.startswith(prefix)}
    if not retained:
        if actual:
            raise ValueError("MTP weights are present without retained-head metadata")
        return
    expected = {prefix + name: shape for name, shape in mtp_weight_shapes(hf_config["text_config"]).items()}
    missing = sorted(expected.keys() - actual.keys())
    unexpected = sorted(actual.keys() - expected.keys())
    if missing or unexpected:
        raise ValueError(f"MTP checkpoint key mismatch: missing={missing}, unexpected={unexpected}")
    for name, (shape, dtype) in actual.items():
        if shape != expected[name]:
            raise ValueError(f"MTP checkpoint shape mismatch for {name}: {shape} != {expected[name]}")
        if dtype != "BF16":
            raise ValueError(f"MTP checkpoint requires BF16 tensors, got {dtype} for {name}")


def validate_mtp_export(
    state: Mapping[str, Any],
    hf_config: dict[str, Any],
    *,
    prefix: str,
    retained: bool,
) -> None:
    """Validate exported tensors and attach the retained-head manifest."""
    inventory = {
        name: (tuple(tensor.shape), "BF16" if str(tensor.dtype) == "torch.bfloat16" else str(tensor.dtype))
        for name, tensor in state.items()
        if name.startswith(prefix)
    }
    _validate_weights(inventory, hf_config, prefix=prefix, retained=retained)
    if retained:
        hf_config["one_model_mtp"] = dict(MTP_METADATA)
    else:
        hf_config.pop("one_model_mtp", None)


def validate_mtp_checkpoint(
    checkpoint_dir: str | Path,
    *,
    require_execution: bool = False,
) -> dict[str, Any] | None:
    """Validate retained-head metadata and safetensors headers without loading weights."""
    checkpoint_dir = Path(checkpoint_dir)
    config = json.loads((checkpoint_dir / "config.json").read_text())
    metadata = config.get("one_model_mtp")
    if metadata is not None:
        if metadata != MTP_METADATA or any(
            type(metadata[name]) is not type(value) for name, value in MTP_METADATA.items()
        ):
            raise ValueError(f"unsupported one_model_mtp metadata: {metadata!r}")
    if require_execution:
        text = config.get("text_config", {})
        quantizations = (config.get("quantization_config") or {}, text.get("quantization_config") or {})
        validate_mtp_execution_capability(
            retained_head=metadata is not None,
            target_dtype=text.get("dtype", config.get("dtype")),
            target_quantized=any(
                any(
                    quantization.get(name) is not None for name in ("quant_algo", "quant_method", "kv_cache_quant_algo")
                )
                or bool(quantization.get("quantized_layers"))
                for quantization in quantizations
            ),
        )
    from ora.inference.checkpoint import native_config

    native_metadata, filename = native_config(config)
    if native_metadata:
        if native_metadata.get("path") != filename:
            raise ValueError("MTP checkpoint requires the canonical native config sidecar")
        native = json.loads((checkpoint_dir / filename).read_text())
        retained = not native.get("discard_mtp", True)
        if retained != (metadata is not None):
            raise ValueError("MTP retention disagrees between native config and one_model_mtp metadata")
    inventory = {}
    with safe_open(checkpoint_dir / "model.safetensors", framework="pt", device="cpu") as handle:
        for name in handle.keys():
            if name.startswith("mtp."):
                tensor = handle.get_slice(name)
                inventory[name] = (tuple(tensor.get_shape()), tensor.get_dtype())
    _validate_weights(inventory, config, prefix="mtp.", retained=metadata is not None)
    return metadata
