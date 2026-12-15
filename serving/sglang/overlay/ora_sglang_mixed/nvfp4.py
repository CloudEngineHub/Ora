"""Calibrated NVFP4 MLPs for the DFlash2 drafter."""

import torch
from flashinfer import mm_fp4
from flashinfer.quantization.fp4_quantization import fp4_quantize
from torch import nn


class PackedLinear(nn.Module):
    def __init__(self, weight, block_scales, input_dequant, weight_dequant):
        super().__init__()
        assert weight.dtype == torch.uint8 and weight.ndim == 2
        assert block_scales.shape == (weight.shape[0], weight.shape[1] // 8)
        self.register_buffer("packed", weight.contiguous())
        self.register_buffer("weight_scales", block_scales.view(torch.uint8).contiguous())
        self.register_buffer("input_quant", input_dequant.reshape(1).float().reciprocal())
        self.register_buffer("alpha", (input_dequant * weight_dequant).reshape(1).float())

    @classmethod
    def from_packed(cls, packed, scales, input_quant, weight_quant):
        linear = cls(
            packed,
            scales.reshape(packed.shape[0], packed.shape[1] // 8),
            input_quant.reciprocal(),
            weight_quant.reciprocal(),
        )
        linear.input_quant = input_quant
        linear.alpha = (weight_quant * input_quant).reciprocal()
        return linear

    @classmethod
    def from_draft(cls, weights, activation_max):
        # E4M3 block scale range (448) times E2M1 data range (6).
        weight_quant = (2688 / weights.float().abs().amax().clamp_min(1e-8)).reshape(1)
        input_quant = weights.new_tensor([2688 / max(activation_max, 1e-8)], dtype=torch.float32)
        packed, swizzled = fp4_quantize(weights, weight_quant, sf_vec_size=16, is_sf_swizzled_layout=True)
        return cls.from_packed(packed, swizzled, input_quant, weight_quant)

    def forward(self, features):
        rows = features.reshape(-1, features.shape[-1]).contiguous()
        activations, scales = fp4_quantize(rows, self.input_quant, sf_vec_size=16, is_sf_swizzled_layout=True)
        out = mm_fp4(
            activations, self.packed.T, scales, self.weight_scales.T, self.alpha, torch.bfloat16, backend="cutlass"
        )
        return out.reshape(*features.shape[:-1], self.packed.shape[0])
