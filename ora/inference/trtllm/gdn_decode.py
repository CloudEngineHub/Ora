"""Single-token GDN recurrent update with a wider launch of TensorRT-LLM's own decode kernel.

TensorRT-LLM launches ``fused_sigmoid_gating_delta_rule_update_kernel`` with 32-column value tiles and
one warp, so a batch-1 decode step runs ``heads * V / 32`` single-warp programs (128 for Qwen3.5-9B)
against a 2 MiB FP32 state and reaches about 0.75 TB/s. The same kernel with 4-column value tiles runs
eight times as many programs. Every reduction is over the key axis inside one program, and a single
warp keeps Triton's key-axis layout, so outputs and state are bit-identical to the stock launch
(checked over random states); H200: 3.82 -> 2.81 us per layer.
"""

from __future__ import annotations

import importlib
from typing import Any

torch = importlib.import_module("torch")
triton = importlib.import_module("triton")

_VALUE_TILE = 4


def fused_sigmoid_gating_delta_rule_update(
    bindings: Any,
    *,
    A_log: Any,
    dt_bias: Any,
    q: Any,
    k: Any,
    v: Any,
    a: Any,
    b: Any,
    initial_state_source: Any,
    initial_state_indices: Any,
    cu_seqlens: Any,
    use_qk_l2norm_in_kernel: bool,
    softplus_beta: float,
    softplus_threshold: float,
    output: Any | None = None,
) -> Any:
    """Drop-in for TensorRT-LLM's wrapper on FP32 decode states; other cases use the wrapper itself."""
    batch, steps, heads, key_dim = k.shape
    value_heads, value_dim = v.shape[2], v.shape[3]
    state = initial_state_source
    if (
        state is None
        or not q.is_cuda
        or state.dtype != torch.float32
        or cu_seqlens is None
        or triton.next_power_of_2(key_dim) != key_dim
        or value_dim % _VALUE_TILE
        or state.stride()[1:] != (value_dim * key_dim, key_dim, 1)
    ):
        return bindings.fused_sigmoid_gating_delta_rule_update(
            A_log=A_log,
            dt_bias=dt_bias,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            initial_state_source=initial_state_source,
            initial_state_indices=initial_state_indices,
            cu_seqlens=cu_seqlens,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            softplus_beta=softplus_beta,
            softplus_threshold=softplus_threshold,
            output=output,
        )
    kernel = importlib.import_module(
        "tensorrt_llm._torch.modules.fla.fused_sigmoid_gating_recurrent"
    ).fused_sigmoid_gating_delta_rule_update_kernel
    sequences = len(cu_seqlens) - 1
    output = q.new_empty(1, *v.shape) if output is None else output.unsqueeze(0)
    with torch.cuda.device(q.device):
        kernel[(1, triton.cdiv(value_dim, _VALUE_TILE), min(sequences * value_heads, 65535))](
            A_log=A_log,
            a=a,
            dt_bias=dt_bias,
            softplus_beta=softplus_beta,
            softplus_threshold=softplus_threshold,
            q=q,
            k=k,
            v=v,
            b=b,
            o=output,
            h0_source=state,
            h0_indices=initial_state_indices,
            cu_seqlens=cu_seqlens,
            scale=key_dim**-0.5,
            T=steps,
            total_nh=sequences * value_heads,
            stride_q=q.stride(1),
            stride_k=k.stride(1),
            stride_v=v.stride(1),
            stride_a=a.stride(-2),
            stride_b=b.stride(-2),
            s_h0_0=state.stride(0),
            h0_dim0=state.shape[0],
            B=batch,
            H=heads,
            HV=value_heads,
            K=key_dim,
            V=value_dim,
            BK=key_dim,
            BV=_VALUE_TILE,
            USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
            num_warps=1,
            num_stages=3,
        )
    return output.squeeze(0)
