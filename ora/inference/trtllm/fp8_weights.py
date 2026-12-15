"""Data-free FP8 weight-only streaming (W8A16) for single-row decoder linears.

Decode steps are bound by reading weights, so storing them in one byte instead of two cuts those steps. Each
weight row is stored as FP8 e4m3 with one FP32 scale, ``max|w_row| / 448``, computed from the weights alone (no
calibration data); the mean relative output error on Qwen3.5-9B decoder weights is 2.6%. Activations stay BF16
and accumulation stays FP32. FP8 values are exact in BF16, so the dequantization does not round. Measured on H200
against the BF16 GEMV: gate/up 47 -> 27.5 us, down 24.4 -> 14.6 us.
"""

from __future__ import annotations

import importlib
from typing import Any

torch = importlib.import_module("torch")
triton = importlib.import_module("triton")
tl = importlib.import_module("triton.language")
pdl = importlib.import_module("ora.inference.trtllm.pdl")

FP8_MAX = 448.0


def quantize_rows(weight: Any) -> tuple[Any, Any]:
    """Quantize ``weight`` [N, K] row-wise to FP8: ``(q [N, K], scale [N] FP32)`` with ``weight ~= q * scale``."""
    quantized = torch.empty(weight.shape, device=weight.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty(weight.shape[0], device=weight.device, dtype=torch.float32)
    # Row scales are independent. Bound the FP32 scratch even for a full-vocabulary output projection.
    for start in range(0, weight.shape[0], 256):
        batch = slice(start, start + 256)
        rows = weight[batch].detach().float()
        scale = rows.abs().amax(dim=1).clamp_min(torch.finfo(torch.float32).tiny) / FP8_MAX
        quantized[batch].copy_(rows / scale[:, None])
        scales[batch].copy_(scale)
    return quantized, scales


def dequantize_rows(quantized: Any, scale: Any) -> Any:
    return quantized.float() * scale[:, None]


@triton.jit
def _single_row_fp8_kernel(
    x_ptr, w_ptr, s_ptr, y_ptr, N, K, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, PDL: tl.constexpr
):
    pdl.wait(PDL)
    rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    row_mask = rows < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        cols = k0 + tl.arange(0, BLOCK_K)
        col_mask = cols < K
        w = tl.load(w_ptr + rows[:, None] * K + cols[None, :], mask=row_mask[:, None] & col_mask[None, :], other=0.0)
        x = tl.load(x_ptr + cols, mask=col_mask, other=0.0)
        acc += tl.sum(w.to(tl.float32) * x.to(tl.float32)[None, :], axis=1)
    pdl.launch_dependents(PDL)
    acc = acc * tl.load(s_ptr + rows, mask=row_mask, other=0.0)
    tl.store(y_ptr + rows, acc.to(tl.bfloat16), mask=row_mask)


@triton.jit
def _single_row_fp8_gate_up_silu_kernel(
    x_ptr, w_ptr, s_ptr, y_ptr, N, K, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, PDL: tl.constexpr
):
    # Rows [0, N) of the weight are the gate and [N, 2N) the up projection, as in TRT-LLM's gate_up_proj.
    pdl.wait(PDL)
    rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    row_mask = rows < N
    gate = tl.zeros((BLOCK_N,), dtype=tl.float32)
    up = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        cols = k0 + tl.arange(0, BLOCK_K)
        col_mask = cols < K
        mask = row_mask[:, None] & col_mask[None, :]
        x = tl.load(x_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)[None, :]
        w_gate = tl.load(w_ptr + rows[:, None] * K + cols[None, :], mask=mask, other=0.0)
        w_up = tl.load(w_ptr + (N + rows)[:, None] * K + cols[None, :], mask=mask, other=0.0)
        gate += tl.sum(w_gate.to(tl.float32) * x, axis=1)
        up += tl.sum(w_up.to(tl.float32) * x, axis=1)
    pdl.launch_dependents(PDL)
    gate = (gate * tl.load(s_ptr + rows, mask=row_mask, other=0.0)).to(tl.bfloat16).to(tl.float32)
    up = (up * tl.load(s_ptr + N + rows, mask=row_mask, other=0.0)).to(tl.bfloat16).to(tl.float32)
    tl.store(y_ptr + rows, (gate * tl.sigmoid(gate) * up).to(tl.bfloat16), mask=row_mask)


def _launch_config(n: int, k: int) -> tuple[int, int, int]:
    """Rows per program, reduction tile and warps for FP8 weights, measured on H200 decoder shapes."""
    if k >= 8192 or n <= 4096:
        return 16, 2048, 8
    return 16, 1024, 4


def single_row_gemm(x: Any, quantized: Any, scale: Any) -> Any:
    """``x @ (quantized * scale[:, None]).T`` for one BF16 row."""
    n, k = quantized.shape
    block_n, block_k, warps = _launch_config(n, k)
    y = torch.empty((1, n), dtype=torch.bfloat16, device=x.device)
    _single_row_fp8_kernel[(triton.cdiv(n, block_n),)](
        x, quantized, scale, y, n, k, BLOCK_N=block_n, BLOCK_K=block_k, num_warps=warps, **pdl.launch_options(x)
    )
    return y


def single_row_gate_up_silu(x: Any, quantized: Any, scale: Any) -> Any:
    """``silu(gate) * up`` for one BF16 row and an FP8 ``[gate; up]`` weight."""
    n, k = quantized.shape[0] // 2, quantized.shape[1]
    y = torch.empty((1, n), dtype=torch.bfloat16, device=x.device)
    _single_row_fp8_gate_up_silu_kernel[(triton.cdiv(n, 8),)](
        x, quantized, scale, y, n, k, BLOCK_N=8, BLOCK_K=1024, num_warps=4, **pdl.launch_options(x)
    )
    return y


@triton.jit
def _small_m_fp8_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    y_ptr,
    partial_ptr,
    arrival_ptr,
    M,
    N,
    K,
    x_stride,
    k_per_split,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT: tl.constexpr,
    PDL: tl.constexpr,
):
    # Every row of a short append shares each FP8 weight tile, streamed from HBM once. The tiles multiply in FP16:
    # FP8 e4m3 converts to FP16 in one instruction and exactly, BF16 activations within FP16's range convert exactly,
    # and products accumulate in FP32, so the result equals the BF16 tensor-core product.
    # With SPLIT > 1, program (n, s) reduces columns [s * k_per_split, (s + 1) * k_per_split) of K, so narrow outputs
    # still occupy every SM. Each writes its FP32 partial; the last of a column tile to arrive sums them in split
    # order (deterministic), scales, stores, and re-arms the tile's arrival counter for the next launch.
    pdl.wait(PDL)
    outputs = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    output_mask = outputs < N
    rows = tl.arange(0, BLOCK_M)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    k_start = tl.program_id(1) * k_per_split
    k_end = tl.minimum(k_start + k_per_split, K)
    for k0 in range(k_start, k_end, BLOCK_K):
        cols = k0 + tl.arange(0, BLOCK_K)
        col_mask = cols < k_end
        x = tl.load(
            x_ptr + rows[:, None] * x_stride + cols[None, :], mask=(rows < M)[:, None] & col_mask[None, :], other=0.0
        )
        w = tl.load(
            w_ptr + outputs[:, None] * K + cols[None, :], mask=output_mask[:, None] & col_mask[None, :], other=0.0
        )
        acc = tl.dot(x.to(tl.float16), tl.trans(w.to(tl.float16)), acc)
    pdl.launch_dependents(PDL)
    mask = (rows < M)[:, None] & output_mask[None, :]
    if SPLIT > 1:
        tile = rows[:, None] * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
        tile_partials = partial_ptr + tl.program_id(0) * SPLIT * BLOCK_M * BLOCK_N
        tl.store(tile_partials + tl.program_id(1) * BLOCK_M * BLOCK_N + tile, acc, cache_modifier=".cg")
        tl.debug_barrier()
        if tl.atomic_add(arrival_ptr + tl.program_id(0), 1, sem="acq_rel") == SPLIT - 1:
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for part in range(SPLIT):
                acc += tl.load(tile_partials + part * BLOCK_M * BLOCK_N + tile, cache_modifier=".cg")
            acc = acc * tl.load(s_ptr + outputs, mask=output_mask, other=0.0)[None, :]
            tl.store(y_ptr + rows[:, None] * N + outputs[None, :], acc.to(tl.bfloat16), mask=mask)
            tl.atomic_xchg(arrival_ptr + tl.program_id(0), 0)
    else:
        acc = acc * tl.load(s_ptr + outputs, mask=output_mask, other=0.0)[None, :]
        tl.store(y_ptr + rows[:, None] * N + outputs[None, :], acc.to(tl.bfloat16), mask=mask)


def _small_m_launch_config(n: int, k: int) -> tuple[int, int, int, int, int]:
    """Output columns per program, reduction tile, K splits, warps and stages, measured at 16 rows on H200 decoder
    shapes. Wide outputs already fill the GPU; narrow ones split K to reach ~512 programs."""
    if n >= 16384:
        return 64, 256, 1, 4, 3 if n >= 20480 else 4
    if k >= 12288:
        return 32, 256, 4, 2, 4
    return 64, 128, 8 if k >= 8192 else 4, 2, 3


# Split-K partials and arrival counters, per (device, stream): launches on one stream never overlap, and every
# launch leaves its counters at zero.
_SPLIT_K_SCRATCH: dict[tuple[Any, int], tuple[Any, Any]] = {}


def release_stream_scratch(device: Any, stream: int) -> None:
    """Release scratch after the stream's captured graphs and queued work have retired."""
    _SPLIT_K_SCRATCH.pop((device, stream), None)


def _split_k_scratch(device: Any, partials: int, tiles: int) -> tuple[Any, Any]:
    key = (device, torch.cuda.current_stream(device).cuda_stream)
    scratch = _SPLIT_K_SCRATCH.get(key)
    if scratch is None or scratch[0].numel() < partials or scratch[1].numel() < tiles:
        if scratch is not None:
            partials, tiles = max(partials, scratch[0].numel()), max(tiles, scratch[1].numel())
        scratch = (
            torch.empty(partials, dtype=torch.float32, device=device),
            torch.zeros(tiles, dtype=torch.int32, device=device),
        )
        _SPLIT_K_SCRATCH[key] = scratch
    return scratch


def small_m_gemm(x: Any, quantized: Any, scale: Any) -> Any:
    """``x @ (quantized * scale[:, None]).T`` for 2-16 BF16 rows, one pass over the FP8 weights.

    Activations must lie within FP16's range (``|x| < 65504``); decoder linear inputs are normalized or gated
    (on real episodes the largest seen is about 1.5e3). An out-of-range value becomes inf and fails loudly.
    """
    m, k = x.shape
    n = quantized.shape[0]
    block_n, block_k, split, warps, stages = _small_m_launch_config(n, k)
    tiles = triton.cdiv(n, block_n)
    k_per_split = triton.cdiv(triton.cdiv(k, split), block_k) * block_k
    # One split reads no scratch; ``x`` stands in for the unused pointers.
    partials, arrivals = _split_k_scratch(x.device, tiles * split * 16 * block_n, tiles) if split > 1 else (x, x)
    y = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    pdl.fit(_small_m_fp8_kernel)[(tiles, split)](
        x,
        quantized,
        scale,
        y,
        partials,
        arrivals,
        m,
        n,
        k,
        x.stride(0),
        k_per_split,
        BLOCK_M=16,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        SPLIT=split,
        num_warps=warps,
        num_stages=stages,
        **pdl.launch_options(x),
    )
    return y


@triton.jit
def _fp8_gemm_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    y_ptr,
    M,
    N,
    K,
    x_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    tiles_m = tl.cdiv(M, BLOCK_M)
    tiles_n = tl.cdiv(N, BLOCK_N)
    group = GROUP_M * tiles_n
    first_m = pid // group * GROUP_M
    group_m = tl.minimum(tiles_m - first_m, GROUP_M)
    tile_m = first_m + pid % group % group_m
    tile_n = pid % group // group_m
    rows = tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
    outputs = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
    row_mask = rows < M
    output_mask = outputs < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        cols = k0 + tl.arange(0, BLOCK_K)
        col_mask = cols < K
        x = tl.load(
            x_ptr + rows[:, None] * x_stride + cols[None, :], mask=row_mask[:, None] & col_mask[None, :], other=0.0
        )
        w = tl.load(
            w_ptr + outputs[:, None] * K + cols[None, :], mask=output_mask[:, None] & col_mask[None, :], other=0.0
        )
        acc = tl.dot(x, tl.trans(w.to(tl.bfloat16)), acc)
    acc = acc * tl.load(s_ptr + outputs, mask=output_mask, other=0.0)[None, :]
    tl.store(
        y_ptr + rows[:, None] * N + outputs[None, :], acc.to(tl.bfloat16), mask=row_mask[:, None] & output_mask[None, :]
    )


def _prefill_gemm(x, quantized, scale):
    """W8A16 prefill matrix multiplication; one FP32 scale per output channel."""
    rows, columns = x.shape
    outputs = quantized.shape[0]
    result = torch.empty((rows, outputs), dtype=torch.bfloat16, device=x.device)
    grid = (triton.cdiv(rows, 64) * triton.cdiv(outputs, 128),)
    _fp8_gemm_kernel[grid](
        x,
        quantized,
        scale,
        result,
        rows,
        outputs,
        columns,
        x.stride(0),
        BLOCK_M=64,
        BLOCK_N=128,
        BLOCK_K=64,
        GROUP_M=8,
        num_warps=4,
        num_stages=3,
    )
    return result


def row_gemm(x, weight, scale):
    rows = x.reshape(-1, x.shape[-1])
    if rows.stride(-1) != 1:
        rows = rows.contiguous()
    n = weight.shape[0]
    if rows.shape[0] == 1:
        result = single_row_gemm(rows, weight, scale)
    elif rows.shape[0] <= 16 and n >= 4096:
        result = small_m_gemm(rows, weight, scale)
    else:
        result = _prefill_gemm(rows, weight, scale)
    return result.reshape(*x.shape[:-1], n)
