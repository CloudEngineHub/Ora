"""CPU integrity checks for retained TensorRT MTP checkpoint weights."""

import json

import pytest
import torch
from safetensors.torch import save_file

from ora.inference.trtllm.mtp_artifacts import (
    MTP_METADATA,
    mtp_weight_shapes,
    validate_mtp_checkpoint,
    validate_mtp_execution_capability,
    validate_mtp_export,
)

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize("attribute", ["_one_model_fp8_weight", "_one_model_fp8_fused_in_proj"])
def test_runtime_fp8_copies_reject_mtp_even_when_original_parameters_remain_bf16(attribute):
    model = torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16))
    validate_mtp_execution_capability(
        retained_head=True, target_dtype=torch.bfloat16, target_quantized=False, runtime_modules=model.modules()
    )
    setattr(model[0], attribute, (torch.empty(4, 4, dtype=torch.float8_e4m3fn), torch.ones(4)))
    assert model[0].weight.dtype == torch.bfloat16
    with pytest.raises(ValueError, match="runtime FP8 row weights are installed"):
        validate_mtp_execution_capability(
            retained_head=True, target_dtype=torch.bfloat16, target_quantized=False, runtime_modules=model.modules()
        )


def _head_config():
    return {
        "model_type": "qwen3_5_text",
        "mtp_num_hidden_layers": 1,
        "mtp_use_dedicated_embeddings": False,
        "attention_bias": False,
        "attn_output_gate": True,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
    }


def _checkpoint(path, *, retained=True):
    text = _head_config()
    state = {"backbone.weight": torch.ones(1, dtype=torch.bfloat16)}
    if retained:
        state.update(
            {f"mtp.{name}": torch.ones(shape, dtype=torch.bfloat16) for name, shape in mtp_weight_shapes(text).items()}
        )
    config = {"text_config": text, "dtype": "bfloat16"}
    validate_mtp_export(state, config, prefix="mtp.", retained=retained)
    (path / "config.json").write_text(json.dumps(config))
    save_file(state, path / "model.safetensors")
    return state, config


@pytest.mark.parametrize("retained", [False, True])
def test_header_validation_accepts_complete_head_and_legacy_headless_checkpoint(tmp_path, retained):
    _checkpoint(tmp_path, retained=retained)
    assert validate_mtp_checkpoint(tmp_path) == (MTP_METADATA if retained else None)


@pytest.mark.parametrize(
    "quantization",
    [
        {"quant_algo": "FP8"},
        {"quant_algo": "MIXED_PRECISION", "quantized_layers": {"model.layers.0.mlp.down_proj": {"quant_algo": "FP8"}}},
    ],
)
def test_fp8_retained_head_remains_valid_but_mtp_execution_rejects_before_weight_access(
    tmp_path, monkeypatch, quantization
):
    from ora.inference.trtllm import mtp_artifacts

    _, config = _checkpoint(tmp_path)
    config["quantization_config"] = quantization
    (tmp_path / "config.json").write_text(json.dumps(config))
    assert validate_mtp_checkpoint(tmp_path) == MTP_METADATA
    monkeypatch.setattr(mtp_artifacts, "safe_open", lambda *_args, **_kwargs: pytest.fail("weights accessed"))
    with pytest.raises(ValueError, match="unquantized BF16 target"):
        validate_mtp_checkpoint(tmp_path, require_execution=True)


def test_bf16_mtp_execution_requires_retained_head(tmp_path):
    _checkpoint(tmp_path)
    assert validate_mtp_checkpoint(tmp_path, require_execution=True) == MTP_METADATA
    _checkpoint(tmp_path, retained=False)
    with pytest.raises(ValueError, match="retained MTP head"):
        validate_mtp_checkpoint(tmp_path, require_execution=True)


@pytest.mark.parametrize("defect", ["missing", "partial", "extra", "shape", "dtype", "metadata", "headless_metadata"])
def test_rejects_inconsistent_head_before_loading_model(tmp_path, defect):
    state, config = _checkpoint(tmp_path)
    if defect == "missing":
        state = {name: value for name, value in state.items() if not name.startswith("mtp.")}
    elif defect == "partial":
        state.pop("mtp.norm.weight")
    elif defect == "extra":
        state["mtp.layers.1.input_layernorm.weight"] = torch.ones(16, dtype=torch.bfloat16)
    elif defect == "shape":
        state["mtp.fc.weight"] = state["mtp.fc.weight"][:, :-1].contiguous()
    elif defect == "dtype":
        state["mtp.fc.weight"] = state["mtp.fc.weight"].float()
    elif defect == "metadata":
        config["one_model_mtp"]["num_hidden_layers"] = 2
    else:
        config.pop("one_model_mtp")
    (tmp_path / "config.json").write_text(json.dumps(config))
    save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="MTP|one_model_mtp"):
        validate_mtp_checkpoint(tmp_path)


@pytest.mark.parametrize("retained", [False, True])
def test_native_sidecar_and_head_metadata_must_agree(tmp_path, retained):
    _, config = _checkpoint(tmp_path, retained=retained)
    config["one_model_native_config"] = {"path": "one_model_config.json"}
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "one_model_config.json").write_text(json.dumps({"discard_mtp": retained}))
    with pytest.raises(ValueError, match="retention disagrees"):
        validate_mtp_checkpoint(tmp_path)
