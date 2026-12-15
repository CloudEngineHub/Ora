"""Programmatic dependent launch (PDL) for the per-token Triton kernels.

A PDL launch lets a kernel's programs be scheduled while the previous kernel in the stream drains,
hiding the launch gap between back-to-back kernels inside CUDA graphs. Each kernel calls ``wait``
before its first read or write of global memory, which blocks until the previous grid has completed
and its writes are visible, and ``launch_dependents`` once its main loop is done, so the next grid's
programs only arrive for the final stores. Measured on H200, three chained 4096x4096 single-row GEMVs
take 19.1 instead of 20.1 us and a norm followed by two GEMVs 36.1 instead of 37.4 us.
"""

from __future__ import annotations

import importlib
from functools import lru_cache
from typing import Any

torch = importlib.import_module("torch")
triton = importlib.import_module("triton")
tl = importlib.import_module("triton.language")
_gdc = importlib.import_module("triton.language.extra.cuda")


@triton.jit
def wait(enabled: tl.constexpr):
    """Wait for the previous grid; emitted only when ``enabled`` (``griddepcontrol`` needs SM90 or newer)."""
    if enabled:
        _gdc.gdc_wait()


@triton.jit
def launch_dependents(enabled: tl.constexpr):
    """Let the next grid launch; emitted only when ``enabled``."""
    if enabled:
        _gdc.gdc_launch_dependents()


@lru_cache(maxsize=None)
def _supported(device_index: int) -> bool:
    return torch.cuda.get_device_capability(device_index) >= (9, 0)


def launch_options(tensor: Any) -> dict[str, bool]:
    """Launch options for a PDL-aware kernel whose operands live with ``tensor``.

    ``PDL`` is the kernel's compile-time switch: before SM90 the kernel is compiled without any ``griddepcontrol``
    instruction, and ``launch_pdl`` stays off.
    """
    enabled = tensor.is_cuda and _supported(tensor.device.index or 0)
    return {"launch_pdl": enabled, "PDL": enabled}


@lru_cache(maxsize=None)
def shared_memory(device_index: int = 0) -> int:
    """Bytes of shared memory a block of the GPU holds (H200: 232448, sm_120: 101376)."""
    driver = importlib.import_module("triton.runtime.driver").driver
    return driver.active.utils.get_device_properties(device_index)["max_shared_mem"]


_DEPTH: dict[tuple, int] = {}


def fit(kernel: Any) -> Any:
    """``kernel`` launched with the deepest load pipeline (``num_stages``) that fits the GPU's shared memory.

    The tunings ask for what an H200 block holds (227 KB); a block on sm_120 holds 99 KB. A shallower pipeline only
    prefetches less: the results are bit for bit the same. The depth found is kept per kernel and tile shape.
    """
    errors = importlib.import_module("triton.runtime.errors")

    class _Grid:
        def __getitem__(self, grid: Any) -> Any:
            def launch(*args: Any, num_stages: int, **options: Any) -> Any:
                key = (id(kernel), num_stages, *((k, v) for k, v in sorted(options.items()) if k.isupper() or k == "num_warps"))
                depth = _DEPTH.get(key, num_stages)
                while True:
                    try:
                        out = kernel[grid](*args, num_stages=depth, **options)
                    except errors.OutOfResources:
                        if depth == 1:
                            raise
                        depth -= 1
                        continue
                    _DEPTH[key] = depth
                    return out

            return launch

    return _Grid()
