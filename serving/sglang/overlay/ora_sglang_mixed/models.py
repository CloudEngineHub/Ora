"""Native SGLang implementation of the playground mixed decoder and DFlash2 drafter."""

import json
import os
import re
import types
from pathlib import Path

import torch
from sglang.srt.layers.linear import LinearBase
from sglang.srt.layers.quantization.base_config import LinearMethodBase
from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4Config, ModelOptFp4LinearMethod
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.models.dflash import DFlash2DraftModel as NativeDraft
from sglang.srt.models.dflash import _radix_topk
from sglang.srt.models.qwen3_5 import Qwen3_5ForConditionalGeneration as NativeTarget
from torch import nn
from torch.nn import functional as F

from ora.inference.packed_weights import expand_row_weights
from ora.inference.trtllm import fp8_weights

from .nvfp4 import PackedLinear


class RowFP8(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.out_features, self.in_features = weight.shape
        packed, scale = fp8_weights.quantize_rows(weight)
        self.register_buffer("packed", packed)
        self.register_buffer("scale", scale)

    def forward(self, x):
        return fp8_weights.row_gemm(x, self.packed, self.scale)


class TargetRowMethod(LinearMethodBase):
    create_weights = UnquantizedLinearMethod.create_weights

    def process_weights_after_loading(self, layer):
        packed, scale = fp8_weights.quantize_rows(layer.weight)
        layer.weight = nn.Parameter(packed, requires_grad=False)
        layer.register_buffer("row_scale", scale)

    def apply(self, layer, x, bias=None):
        if bias is not None:
            raise ValueError("Mixed FP8 decoder projections carry no bias.")
        return fp8_weights.row_gemm(x, layer.weight, layer.row_scale)


class Qwen3_5ForConditionalGeneration(NativeTarget):
    def __init__(self, config, quant_config=None, prefix=""):
        if not isinstance(quant_config, ModelOptFp4Config) or not quant_config.is_awq:
            raise ValueError("Mixed target requires its serialized ModelOpt NVFP4_AWQ checkpoint.")
        if torch.cuda.get_device_capability()[0] not in (10, 11, 12):
            raise ValueError("Mixed NVFP4/FP8 requires a Blackwell GPU.")

        def method(config, layer, prefix):
            if isinstance(layer, (LinearBase, ParallelLMHead)):
                if re.search(r"(?:^|\.)layers\.\d+\.", prefix):
                    projection = prefix.rsplit(".", 1)[-1]
                    if projection in {"gate_up_proj", "down_proj"} and ".mlp." in prefix:
                        return ModelOptFp4LinearMethod(config)
                    if projection in {"qkv_proj", "o_proj", "in_proj_qkvz", "in_proj_ba", "out_proj"}:
                        return TargetRowMethod()
                return UnquantizedLinearMethod()
            return None

        quant_config.get_quant_method = types.MethodType(method, quant_config)
        super().__init__(config, quant_config=quant_config, prefix=prefix)
        self.ora_precision = getattr(config, "ora_precision", None)
        fp4 = [m for m in self.modules() if isinstance(getattr(m, "quant_method", None), ModelOptFp4LinearMethod)]
        fp8 = [m for m in self.modules() if isinstance(getattr(m, "quant_method", None), TargetRowMethod)]
        if (len(fp4), len(fp8)) != (64, 88) or any(m.quant_method.quant_mode != "w4a4" for m in fp4):
            raise ValueError(f"Unexpected Mixed target coverage: NVFP4 {len(fp4)}, row-FP8 {len(fp8)}")
        print("MIXED_TARGET_COVERAGE nvfp4_w4a4=64 rowfp8_w8a16=88 target_head=bf16", flush=True)

    def load_weights(self, weights):
        if self.ora_precision == "nvfp4":
            tensors = dict(weights)
            expand_row_weights(tensors)
            weights = tensors.items()
        return super().load_weights(weights)


class ParallelLinear(nn.Module):
    """Single-GPU linear with the pinned SGLang return convention."""

    def __init__(self, linear):
        super().__init__()
        self.linear = linear

    def forward(self, x):
        return self.linear(x), None


def query_fp8_forward(self, x):
    query = self.query_fp8(x)
    kv = F.linear(x, self.weight[self.query_size :])
    return torch.cat((query, kv), dim=-1), None


class DFlash2DraftModel(NativeDraft):
    def __setattr__(self, name, value):
        # The native DFLASH worker attaches the target head before CUDA graph capture.
        # Keep PR full-vocabulary semantics and the BF16 target-owned verification head.
        if name == "lm_head" and value is not None and getattr(self, "lm_head", None) is not value:
            if value.weight.dtype != torch.bfloat16 or not (0 < value.org_vocab_size <= value.weight.shape[0]):
                raise ValueError("Unsupported target head for DFLASH proposal scoring")
            self.proposal_head = RowFP8(value.weight[: value.org_vocab_size])
            print(
                f"MIXED_DRAFT_PROPOSAL rowfp8=1 dtype={self.proposal_head.packed.dtype} "
                f"org_vocab_size={value.org_vocab_size} top_k={self.candidate_selector.top_k}",
                flush=True,
            )
        super().__setattr__(name, value)

    def compute_candidates(self, hidden):
        logits = self.proposal_head(hidden)
        values, ids = _radix_topk(logits, self.candidate_selector.top_k)
        return ids.long(), self._transform_unary_logits(values)

    def load_weights(self, weights):
        serialized = getattr(self.config, "ora_precision", None) == "nvfp4"
        if serialized:
            tensors = dict(weights)
            packed_mlps = {}
            for i in range(len(self.layers)):
                for projection in ("gate_up_proj", "down_proj"):
                    prefix = f"layers.{i}.mlp.{projection}"
                    values = [
                        tensors.pop(f"{prefix}.{key}").to(self.fc.weight.device)
                        for key in ("packed_weight", "block_scale", "input_quant", "weight_quant")
                    ]
                    packed_mlps[prefix + ".weight"] = PackedLinear.from_packed(*values)
            expand_row_weights(tensors)
            weights = tensors.items()
        else:
            calibration_path = Path(os.environ["MIXED_DRAFT_CALIBRATION"])
            maxima = json.loads(calibration_path.read_text())["maxima"]
        result = super().load_weights(weights)
        used = set()
        for index, layer in enumerate(self.layers):
            for name in ("gate_up_proj", "down_proj"):
                key = f"layers.{index}.mlp.{name}.weight"
                linear = getattr(layer.mlp, name)
                packed = packed_mlps[key] if serialized else PackedLinear.from_draft(linear.weight, maxima[key])
                setattr(layer.mlp, name, ParallelLinear(packed))
                used.add(key)
            attn = layer.self_attn
            qkv = attn.qkv_proj
            if qkv.weight.shape[0] != attn.q_size + 2 * attn.kv_size or attn.q_size < 4096 or 2 * attn.kv_size >= 4096:
                raise ValueError("Unsupported mixed query and dense KV shapes.")
            # Preserve the dense stored K/V rows for the upstream context-KV loader and fused cache.
            qkv.query_size = attn.q_size
            qkv.query_fp8 = RowFP8(qkv.weight[: attn.q_size])
            qkv.forward = types.MethodType(query_fp8_forward, qkv)
            attn.o_proj = ParallelLinear(RowFP8(attn.o_proj.weight))
        self.fc = RowFP8(self.fc.weight)
        if used != set(packed_mlps if serialized else maxima) or len(self.layers) != 6:
            raise ValueError("Incomplete mixed drafter projection coverage.")
        print("MIXED_DRAFT_COVERAGE nvfp4_w4a4=12 rowfp8_w8a16=13 kv=bf16 proposal_attached_separately=1", flush=True)
        return result


EntryClass = [Qwen3_5ForConditionalGeneration, DFlash2DraftModel]
