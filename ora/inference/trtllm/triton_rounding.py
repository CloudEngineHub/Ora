"""Rounding helpers shared by Triton kernels that must reproduce eager BF16 intermediates."""

from __future__ import annotations

import importlib

triton = importlib.import_module("triton")
tl = importlib.import_module("triton.language")


@triton.jit
def round_bf16(x):
    """Round FP32 ``x`` to the nearest-even BF16 value, kept in FP32.

    Integer arithmetic keeps the compiler from contracting the rounding into neighbouring
    multiplies and adds, which a float round trip through ``tl.bfloat16`` does not guarantee.
    """
    bits = x.to(tl.int32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
    return bits.to(tl.float32, bitcast=True)
