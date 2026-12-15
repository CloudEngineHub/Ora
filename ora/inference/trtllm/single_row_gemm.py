"""Bandwidth-bound BF16 linear layers for short decode inputs on Hopper.

cuBLASLt serves ``[1, K] x [N, K]^T`` with split-K kernels plus a separate reduction and reaches
about 77% of H200 HBM bandwidth on Qwen3.5-9B's decoder shapes. One program per block of output
rows streams its weight rows once and reduces in FP32 registers, which reaches 84-90%.
"""

from __future__ import annotations

import contextlib
import contextvars
import importlib
from collections.abc import Iterator
from types import MethodType
from typing import Any

from tensorrt_llm._torch.modules.linear import Linear, UnquantizedLinearMethod

torch = importlib.import_module("torch")
triton = importlib.import_module("triton")
tl = importlib.import_module("triton.language")
round_bf16 = importlib.import_module("ora.inference.trtllm.triton_rounding").round_bf16
pdl = importlib.import_module("ora.inference.trtllm.pdl")
_FP8_ATTR = "_one_model_fp8_weight"
# Multi-row (2-16) appends read the FP8 copies only inside ``fp8_small_m_rows()``: speculative verification.
_FP8_SMALL_M = contextvars.ContextVar("one_model_fp8_small_m", default=False)


@contextlib.contextmanager
def fp8_small_m_rows() -> Iterator[None]:
    """Run 2-16 row appends on the FP8 weight copies, the precision single-row decode steps use."""
    token = _FP8_SMALL_M.set(True)
    try:
        yield
    finally:
        _FP8_SMALL_M.reset(token)


def _fp8_weights() -> Any:
    return importlib.import_module("ora.inference.trtllm.fp8_weights")


@triton.jit
def _single_row_gemm_kernel(x_ptr, w_ptr, y_ptr, N, K, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, PDL: tl.constexpr):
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
    tl.store(y_ptr + rows, acc.to(tl.bfloat16), mask=row_mask)


def _launch_config(n: int, k: int) -> tuple[int, int, int]:
    """Output rows per program, reduction tile and warps, measured on H200 decoder shapes."""
    if k >= 8192 or n <= 4096:
        return 8, 1024, 8
    return 16, 512, 4


def single_row_gemm(x: Any, weight: Any) -> Any:
    """Return ``x @ weight.T`` for one BF16 row ``x`` of shape ``[1, K]`` and contiguous ``weight``."""
    n, k = weight.shape
    block_n, block_k, warps = _launch_config(n, k)
    y = torch.empty((1, n), dtype=torch.bfloat16, device=x.device)
    _single_row_gemm_kernel[(triton.cdiv(n, block_n),)](
        x, weight, y, n, k, BLOCK_N=block_n, BLOCK_K=block_k, num_warps=warps, **pdl.launch_options(x)
    )
    return y


@triton.jit
def _single_row_gate_up_silu_kernel(
    x_ptr, w_ptr, y_ptr, N, K, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, PDL: tl.constexpr
):
    # Rows [0, N) of ``w`` are the gate and [N, 2N) the up projection. Both are rounded to BF16, as the
    # unfused projection stores them, before silu(gate) * up runs in FP32 like TRT-LLM's silu_and_mul.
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
    gate = round_bf16(gate)
    up = round_bf16(up)
    tl.store(y_ptr + rows, (gate * tl.sigmoid(gate) * up).to(tl.bfloat16), mask=row_mask)


def single_row_gate_up_silu(x: Any, weight: Any) -> Any:
    """Return ``silu(gate) * up`` of ``x @ weight.T`` for one BF16 row and a ``[gate; up]`` weight."""
    n, k = weight.shape[0] // 2, weight.shape[1]
    # Measured on H200 for the 9B MLP ([2 x 12288, 4096]), where sharing the unfused projection's
    # BLOCK_K makes the result equal single_row_gemm followed by silu_and_mul bit for bit.
    block_n, block_k, warps = 4, _launch_config(2 * n, k)[1], 2
    y = torch.empty((1, n), dtype=torch.bfloat16, device=x.device)
    _single_row_gate_up_silu_kernel[(triton.cdiv(n, block_n),)](
        x, weight, y, n, k, BLOCK_N=block_n, BLOCK_K=block_k, num_warps=warps, **pdl.launch_options(x)
    )
    return y


SMALL_M_MAX_ROWS = 16
_SMALL_M_MIN_OUTPUTS = 4096


@triton.jit
def _small_m_gemm_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    M,
    N,
    K,
    x_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PDL: tl.constexpr,
):
    # Every row of a short append shares each weight tile, which is streamed from HBM once.
    pdl.wait(PDL)
    outputs = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    rows = tl.arange(0, BLOCK_M)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        cols = k0 + tl.arange(0, BLOCK_K)
        col_mask = cols < K
        x = tl.load(
            x_ptr + rows[:, None] * x_stride + cols[None, :], mask=(rows < M)[:, None] & col_mask[None, :], other=0.0
        )
        w = tl.load(
            w_ptr + outputs[:, None] * K + cols[None, :], mask=(outputs < N)[:, None] & col_mask[None, :], other=0.0
        )
        acc = tl.dot(x, tl.trans(w), acc)
    pdl.launch_dependents(PDL)
    mask = (rows < M)[:, None] & (outputs < N)[None, :]
    tl.store(y_ptr + rows[:, None] * N + outputs[None, :], acc.to(tl.bfloat16), mask=mask)


def _small_m_launch_config(n: int, k: int) -> tuple[int, int, int, int]:
    """Output columns per program, reduction tile, warps and stages, measured at 8 rows on H200."""
    if k >= 8192:
        return 32, 512, 4, 4
    if n <= 4096:
        return 16, 512, 2, 3
    return 32, 128, 2, 4


def small_m_gemm(x: Any, weight: Any) -> Any:
    """Return ``x @ weight.T`` for 2-16 BF16 rows; tensor-core FP32 accumulation like cuBLAS, one weight pass."""
    m, k = x.shape
    n = weight.shape[0]
    block_n, block_k, warps, stages = _small_m_launch_config(n, k)
    y = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    pdl.fit(_small_m_gemm_kernel)[(triton.cdiv(n, block_n),)](
        x,
        weight,
        y,
        m,
        n,
        k,
        x.stride(0),
        BLOCK_M=SMALL_M_MAX_ROWS,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=warps,
        num_stages=stages,
        **pdl.launch_options(x),
    )
    return y


def _is_small_m_bf16(x: Any, weight: Any) -> bool:
    return (
        isinstance(x, torch.Tensor)
        and x.dim() == 2
        and 2 <= x.shape[0] <= SMALL_M_MAX_ROWS
        and weight.shape[0] >= _SMALL_M_MIN_OUTPUTS
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.stride(-1) == 1
        and weight.is_contiguous()
    )


def _is_single_bf16_row(x: Any, weight: Any) -> bool:
    return (
        isinstance(x, torch.Tensor)
        and x.dim() == 2
        and x.shape[0] == 1
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.stride(-1) == 1
        and weight.is_contiguous()
    )


class SingleRowBF16LinearMethod(UnquantizedLinearMethod):
    """Unquantized linear method streaming 1-16 row BF16 inputs through bandwidth-bound kernels.

    One row uses ``single_row_gemm``; 2-16 rows use ``small_m_gemm`` when there are at least 4096
    outputs (narrower projections stay on cuBLAS, which is faster there). Longer inputs use cuBLAS.
    """

    def apply(self, module: Any, input: Any, bias: Any) -> Any:
        weight = module.weight
        if bias is None and _is_single_bf16_row(input, weight):
            quantized = getattr(module, _FP8_ATTR, None)
            if quantized is not None:
                return _fp8_weights().single_row_gemm(input, *quantized)
            return single_row_gemm(input, weight)
        if bias is None and _is_small_m_bf16(input, weight):
            quantized = getattr(module, _FP8_ATTR, None)
            if quantized is not None and _FP8_SMALL_M.get():
                return _fp8_weights().small_m_gemm(input, *quantized)
            return small_m_gemm(input, weight)
        return super().apply(module, input, bias)


class RowFP8LinearMethod(SingleRowBF16LinearMethod):
    """Read the per-row FP8 weight copy for every decode, verify and prefill shape."""

    def apply(self, module: Any, input: Any, bias: Any) -> Any:
        return _fp8_weights().row_gemm(input, *getattr(module, _FP8_ATTR))


def install_single_row_gemm(module: Any) -> int:
    """Route every unquantized BF16 ``Linear`` under ``module`` through the single-row method."""
    installed = 0
    for submodule in module.modules():
        if (
            isinstance(submodule, Linear)
            and type(submodule.quant_method) is UnquantizedLinearMethod
            and submodule.weight.dtype == torch.bfloat16
        ):
            submodule.quant_method = SingleRowBF16LinearMethod()
            installed += 1
    return installed


def _single_row_bf16(linear: Any) -> bool:
    return type(linear.quant_method) is SingleRowBF16LinearMethod and getattr(linear, "bias", None) is None


def _fused_gated_mlp_forward(
    self: Any,
    x: Any,
    all_rank_num_tokens: Any = None,
    final_all_reduce_params: Any = None,
    lora_params: Any = None,
    **kwargs: Any,
) -> Any:
    if not lora_params and _is_single_bf16_row(x, self.gate_up_proj.weight):
        quantized = getattr(self.gate_up_proj, _FP8_ATTR, None)
        if quantized is not None:
            hidden = _fp8_weights().single_row_gate_up_silu(x, *quantized)
        else:
            hidden = single_row_gate_up_silu(x, self.gate_up_proj.weight)
        return self.down_proj(hidden, all_reduce_params=final_all_reduce_params, layer_idx=self.layer_idx)
    return type(self).forward(self, x, all_rank_num_tokens, final_all_reduce_params, lora_params, **kwargs)


def _fused_gdn_tokenwise_inputs(self: Any, hidden_states: Any) -> Any:
    weight = self._one_model_fused_in_proj
    quantized = getattr(self, "_one_model_fp8_fused_in_proj", None)
    # One pass over [Q|K|V|Z ; b|a] replaces the two projections TRT-LLM runs on separate streams; every projected
    # row retains these contiguous components.
    if _is_single_bf16_row(hidden_states, weight):
        projected = (
            single_row_gemm(hidden_states, weight)
            if quantized is None
            else _fp8_weights().single_row_gemm(hidden_states, *quantized)
        )
    elif _is_small_m_bf16(hidden_states, weight):
        # As the linears: a speculative verify reads the fused FP8 copy (b and a included) under the FP8 small-M
        # context, other short appends the BF16 weight.
        projected = (
            _fp8_weights().small_m_gemm(hidden_states, *quantized)
            if quantized is not None
            and (_FP8_SMALL_M.get() or isinstance(self.in_proj_qkvz.quant_method, RowFP8LinearMethod))
            else small_m_gemm(hidden_states, weight)
        )
    else:
        return type(self)._compute_tokenwise_inputs(self, hidden_states)
    qkvz_dim = self.in_proj_qkvz.weight.shape[0]
    heads = self.num_v_heads_per_tp
    mixed_qkv = projected[:, : self.conv_dim_per_tp]
    z = projected[:, self.conv_dim_per_tp : qkvz_dim].view(hidden_states.shape[0], heads, self.head_v_dim)
    b = projected[:, qkvz_dim : qkvz_dim + heads]
    a = projected[:, qkvz_dim + heads : qkvz_dim + 2 * heads]
    return mixed_qkv, z, a, b


@triton.jit
def _small_m_add_rms_norm_kernel(x_ptr, r_ptr, w_ptr, N, eps, GEMMA: tl.constexpr, BLOCK: tl.constexpr,
                                 PDL: tl.constexpr):  # fmt: skip
    # flashinfer's fused_add_rmsnorm arithmetic: the FP32 sum is stored rounded as the new residual and normalized
    # unrounded; only the order of the squared-sum reduction differs (results agree to the last bit or within one).
    pdl.wait(PDL)
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    live = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=live, other=0.0).to(tl.float32)
    x += tl.load(r_ptr + row * N + cols, mask=live, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, 0) / N + eps)
    w = tl.load(w_ptr + cols, mask=live, other=0.0).to(tl.float32)
    if GEMMA:
        w += 1.0
    pdl.launch_dependents(PDL)
    tl.store(r_ptr + row * N + cols, x.to(tl.bfloat16), mask=live)
    tl.store(x_ptr + row * N + cols, (x * rstd * w).to(tl.bfloat16), mask=live)


_NOT_PASSED = object()


def _small_m_rms_norm_forward(self: Any, hidden_states: Any, residual: Any = _NOT_PASSED, **kwargs: Any) -> Any:
    """TRT-LLM ``RMSNorm.forward``; verify appends (2-16 rows inside ``fp8_small_m_rows``) take one in-place
    add+RMSNorm launch instead of flashinfer's, which costs ~2x as much at a few rows in a graph."""
    if (
        _FP8_SMALL_M.get()
        and isinstance(residual, torch.Tensor)
        and not kwargs.get("return_norm_out")
        and hidden_states.dim() == 2
        and 2 <= hidden_states.shape[0] <= 16
        and hidden_states.dtype is torch.bfloat16
        and residual.dtype is torch.bfloat16
        and hidden_states.shape == residual.shape
        and hidden_states.is_contiguous()
        and residual.is_contiguous()
    ):
        n = hidden_states.shape[1]
        _small_m_add_rms_norm_kernel[(hidden_states.shape[0],)](
            hidden_states, residual, self.weight, n, self.variance_epsilon, GEMMA=self.use_gemma,
            BLOCK=triton.next_power_of_2(n), num_warps=8, **pdl.launch_options(hidden_states),
        )  # fmt: skip
        return hidden_states, residual
    if residual is _NOT_PASSED:
        return self._one_model_rms_norm_forward(hidden_states, **kwargs)
    return self._one_model_rms_norm_forward(hidden_states, residual, **kwargs)


def _install_small_m_norm(norm: Any) -> bool:
    """Route a flashinfer-path ``RMSNorm``'s verify appends to ``_small_m_add_rms_norm_kernel``."""
    rms_norm = importlib.import_module("tensorrt_llm._torch.modules.rms_norm")
    eligible = (
        rms_norm.IS_FLASHINFER_AVAILABLE
        and not norm.use_cuda_tile
        and not norm.is_nvfp4
        and not norm.return_hp_output
        and getattr(norm, "weight", None) is not None
        and not hasattr(norm, "_one_model_rms_norm_forward")
    )
    if eligible:
        norm._one_model_rms_norm_forward = norm.forward
        norm.forward = MethodType(_small_m_rms_norm_forward, norm)
    return eligible


def install_single_row_fusions(module: Any) -> tuple[int, int]:
    """Fuse short-append GDN input projections and single-row dense SwiGLU MLPs, and route the verify appends of
    flashinfer-path RMSNorms to one small-row add+RMSNorm launch.

    Call after ``install_single_row_gemm``. GDN ``in_proj_qkvz``/``in_proj_ba`` weights are moved into
    one buffer that both parameters view. Eligible 1-16-row inputs use the fused projection; other
    inputs retain the separate linears over those same weights. Returns the number of fused (GDN layers, MLPs).
    """
    rms_norm_cls = importlib.import_module("tensorrt_llm._torch.modules.rms_norm").RMSNorm
    gated_mlp_cls = importlib.import_module("tensorrt_llm._torch.modules.gated_mlp").GatedMLP
    gdn_cls = importlib.import_module("tensorrt_llm._torch.modules.mamba.gdn_mixer").Qwen3NextGatedDeltaNet
    functional = importlib.import_module("torch.nn.functional")
    gdn_layers = mlps = 0
    for submodule in module.modules():
        if (
            isinstance(submodule, gdn_cls)
            and _single_row_bf16(submodule.in_proj_qkvz)
            and _single_row_bf16(submodule.in_proj_ba)
            and submodule.attn_tp_size == 1
        ):
            qkvz, ba = submodule.in_proj_qkvz.weight, submodule.in_proj_ba.weight
            if 2 * submodule.num_v_heads_per_tp != ba.shape[0]:
                raise ValueError(f"unexpected in_proj_ba rows {ba.shape[0]}")
            fused = torch.cat((qkvz.data, ba.data))
            qkvz.data, ba.data = fused[: qkvz.shape[0]], fused[qkvz.shape[0] :]
            submodule._one_model_fused_in_proj = fused
            submodule._compute_tokenwise_inputs = MethodType(_fused_gdn_tokenwise_inputs, submodule)
            gdn_layers += 1
        elif (
            isinstance(submodule, gated_mlp_cls)
            and submodule.activation is functional.silu
            and submodule._is_plain_swiglu()
            and submodule.swiglu_limit is None
            and _single_row_bf16(submodule.gate_up_proj)
            and type(submodule.down_proj.quant_method) is SingleRowBF16LinearMethod
            and submodule.mapping.tp_size == 1
        ):
            submodule.forward = MethodType(_fused_gated_mlp_forward, submodule)
            mlps += 1
        elif isinstance(submodule, rms_norm_cls):
            _install_small_m_norm(submodule)
    return gdn_layers, mlps


def install_single_row_fp8_weights(module: Any, *, all_rows: bool = False) -> int:
    """Give each eligible decoder projection an FP8 weight-only copy.

    Call after ``install_single_row_gemm`` and ``install_single_row_fusions``. Decode and eligible short
    verify steps read the FP8 copy. Set ``all_rows`` to use it for every input shape including image prefill.
    Returns the number of quantized weights, counting a fused GDN projection as one.
    """
    fp8 = _fp8_weights()
    gdn_cls = importlib.import_module("tensorrt_llm._torch.modules.mamba.gdn_mixer").Qwen3NextGatedDeltaNet
    fused_parts: set[int] = set()
    count = 0
    for submodule in module.modules():
        if isinstance(submodule, gdn_cls) and hasattr(submodule, "_one_model_fused_in_proj"):
            quantized, scale = fp8.quantize_rows(submodule._one_model_fused_in_proj)
            submodule._one_model_fp8_fused_in_proj = (quantized, scale)
            # Row scales make the fused copy's row blocks each projection's own FP8 copy (for multi-row appends).
            split = submodule.in_proj_qkvz.weight.shape[0]
            setattr(submodule.in_proj_qkvz, _FP8_ATTR, (quantized[:split], scale[:split]))
            setattr(submodule.in_proj_ba, _FP8_ATTR, (quantized[split:], scale[split:]))
            fused_parts.update((id(submodule.in_proj_qkvz), id(submodule.in_proj_ba)))
            count += 1
    for submodule in module.modules():
        single_row = type(getattr(submodule, "quant_method", None)) is SingleRowBF16LinearMethod
        if single_row and getattr(submodule, "bias", None) is None and id(submodule) not in fused_parts:
            setattr(submodule, _FP8_ATTR, fp8.quantize_rows(submodule.weight))
            count += 1
        if all_rows and hasattr(submodule, _FP8_ATTR):
            submodule.quant_method = RowFP8LinearMethod()
    torch.cuda.empty_cache()
    return count
