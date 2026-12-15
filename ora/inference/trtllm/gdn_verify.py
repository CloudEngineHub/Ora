"""One kernel for a GDN layer's speculative verify input: causal convolution, SiLU, Q/K L2 normalization and gates.

A verify append's rows are drafts until the commit keeps a prefix, so the convolution reads the committed window and
leaves it untouched, and copies the rows' inputs aside; the commit rebuilds the window from both. Each program owns
one head over every appended row: query/key heads convolve, activate and normalize both their query and key
features; value heads convolve and activate their value features and also compute the decay gate and beta. The
arithmetic follows TensorRT-LLM's causal-convolution and post-convolution kernels (FP32 accumulation, the activation
rounded to the input dtype before normalization): on the real model's layers Q, V, gate and beta are bit-identical
and K differs by at most one BF16 ulp, from the order of the norm's FP32 sum.
"""

from __future__ import annotations

import importlib
from typing import Any

torch = importlib.import_module("torch")
triton = importlib.import_module("triton")
tl = importlib.import_module("triton.language")
pdl = importlib.import_module("ora.inference.trtllm.pdl")


@triton.jit
def _conv_silu(
    x_ptr,
    x_stride,
    state_ptr,
    w_ptr,
    bias_ptr,
    rows,
    features,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    """SiLU(causal conv) of ``features`` [D] over rows ``0..ROWS-1``, rounded to the input dtype: [ROWS, D]."""
    tokens = tl.arange(0, ROWS)
    live = tokens < rows
    acc = tl.zeros((ROWS, features.shape[0]), tl.float32)
    if HAS_BIAS:
        acc += tl.load(bias_ptr + features).to(tl.float32)[None, :]
    for tap in tl.static_range(WIDTH):
        # Tap ``tap`` of row t reads input row t - (WIDTH - 1) + tap; negative rows come from the committed window.
        source = tokens - (WIDTH - 1) + tap
        from_rows = tl.load(
            x_ptr + source[:, None] * x_stride + features[None, :], mask=(live & (source >= 0))[:, None], other=0.0
        )
        from_state = tl.load(
            state_ptr + features[None, :] * (WIDTH - 1) + (source + WIDTH - 1)[:, None],
            mask=(live & (source < 0))[:, None],
            other=0.0,
        )
        weight = tl.load(w_ptr + features * WIDTH + tap).to(tl.float32)
        acc += tl.where((source >= 0)[:, None], from_rows, from_state).to(tl.float32) * weight[None, :]
    activated = acc / (1.0 + tl.exp(-acc))
    return activated.to(x_ptr.dtype.element_ty)


@triton.jit
def _save_rows(x_ptr, x_stride, saved_ptr, saved_stride, rows, features, ROWS: tl.constexpr):
    """Copy input rows ``0..rows-1`` of ``features`` into the channel-major ``saved`` [channels, capacity]."""
    tokens = tl.arange(0, ROWS)
    live = (tokens < rows)[:, None]
    values = tl.load(x_ptr + tokens[:, None] * x_stride + features[None, :], mask=live, other=0.0)
    tl.store(saved_ptr + features[None, :] * saved_stride + tokens[:, None], values, mask=live)


@triton.jit
def _verify_conv_post_kernel(
    x_ptr,
    x_stride,
    state_ptr,
    w_ptr,
    bias_ptr,
    a_ptr,
    a_stride,
    b_ptr,
    b_stride,
    A_log_ptr,
    dt_bias_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    g_ptr,
    beta_ptr,
    saved_ptr,
    saved_stride,
    rows,
    l2_norm_eps,
    softplus_threshold,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    NUM_K_HEADS: tl.constexpr,
    NUM_V_HEADS: tl.constexpr,
    HEAD_K_DIM: tl.constexpr,
    HEAD_V_DIM: tl.constexpr,
    PDL: tl.constexpr,
):
    pdl.wait(PDL)
    head = tl.program_id(0)
    tokens = tl.arange(0, ROWS)
    live = tokens < rows
    if head < NUM_K_HEADS:
        dims = tl.arange(0, HEAD_K_DIM)
        query_features = head * HEAD_K_DIM + dims
        key_features = query_features + NUM_K_HEADS * HEAD_K_DIM
        _save_rows(x_ptr, x_stride, saved_ptr, saved_stride, rows, query_features, ROWS)
        _save_rows(x_ptr, x_stride, saved_ptr, saved_stride, rows, key_features, ROWS)
        q = _conv_silu(x_ptr, x_stride, state_ptr, w_ptr, bias_ptr, rows, query_features, ROWS, WIDTH, HAS_BIAS).to(
            tl.float32
        )
        k = _conv_silu(x_ptr, x_stride, state_ptr, w_ptr, bias_ptr, rows, key_features, ROWS, WIDTH, HAS_BIAS).to(
            tl.float32
        )
        q *= (1.0 / tl.sqrt(tl.sum(q * q, axis=1) + l2_norm_eps))[:, None]
        k *= (1.0 / tl.sqrt(tl.sum(k * k, axis=1) + l2_norm_eps))[:, None]
        out = tokens[:, None] * (NUM_K_HEADS * HEAD_K_DIM) + query_features[None, :]
        pdl.launch_dependents(PDL)
        tl.store(q_ptr + out, q, mask=live[:, None])
        tl.store(k_ptr + out, k, mask=live[:, None])
    else:
        value_head = head - NUM_K_HEADS
        dims = tl.arange(0, HEAD_V_DIM)
        features = 2 * NUM_K_HEADS * HEAD_K_DIM + value_head * HEAD_V_DIM + dims
        _save_rows(x_ptr, x_stride, saved_ptr, saved_stride, rows, features, ROWS)
        v = _conv_silu(x_ptr, x_stride, state_ptr, w_ptr, bias_ptr, rows, features, ROWS, WIDTH, HAS_BIAS)
        a = tl.load(a_ptr + tokens * a_stride + value_head, mask=live, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + tokens * b_stride + value_head, mask=live, other=0.0).to(tl.float32)
        gate_input = a + tl.load(dt_bias_ptr + value_head).to(tl.float32)
        softplus = tl.where(gate_input <= softplus_threshold, tl.log(1.0 + tl.exp(gate_input)), gate_input)
        g = -tl.exp(tl.load(A_log_ptr + value_head).to(tl.float32)) * softplus
        pdl.launch_dependents(PDL)
        tl.store(
            v_ptr + tokens[:, None] * (NUM_V_HEADS * HEAD_V_DIM) + (value_head * HEAD_V_DIM + dims)[None, :],
            v,
            mask=live[:, None],
        )
        tl.store(g_ptr + tokens * NUM_V_HEADS + value_head, g, mask=live)
        tl.store(beta_ptr + tokens * NUM_V_HEADS + value_head, tl.sigmoid(b), mask=live)


def verify_conv_post(
    mixed_qkv: Any,
    conv_state: Any,
    conv_weight: Any,
    conv_bias: Any,
    a: Any,
    b: Any,
    A_log: Any,
    dt_bias: Any,
    saved_rows: Any,
    *,
    num_k_heads: int,
    head_k_dim: int,
    num_v_heads: int,
    head_v_dim: int,
    l2_norm_eps: float = 1e-6,
    softplus_threshold: float = 20.0,
) -> tuple[Any, Any, Any, Any, Any]:
    """Q, K, V, decay gate and beta of verify rows ``mixed_qkv`` [rows, channels] (row-strided, unit feature stride)
    convolved after the committed window ``conv_state`` [1, channels, width - 1], which is left untouched; the
    input rows are also copied into ``saved_rows`` [channels, capacity] (contiguous) for the commit.

    Shapes as TensorRT-LLM's ``fused_gdn_post_conv``: Q/K ``[1, rows, num_k_heads, head_k_dim]`` and V
    ``[1, rows, num_v_heads, head_v_dim]`` in the input dtype, gate and beta ``[1, rows, num_v_heads]`` FP32.
    """
    rows, channels = mixed_qkv.shape
    width = conv_weight.shape[-1]
    if mixed_qkv.stride(1) != 1 or a.stride(1) != 1 or b.stride(1) != 1:
        raise ValueError("verify inputs need a unit feature stride")
    if conv_state.shape != (1, channels, width - 1) or not conv_state.is_contiguous():
        raise ValueError(f"expected a contiguous [1, {channels}, {width - 1}] convolution window")
    if saved_rows.shape[0] != channels or saved_rows.shape[1] < rows or not saved_rows.is_contiguous():
        raise ValueError(f"saved_rows must be a contiguous [{channels}, >= {rows}] buffer")
    weight = conv_weight.reshape(channels, width)
    if not weight.is_contiguous():
        raise ValueError("convolution weights must be contiguous")
    device = mixed_qkv.device
    q = torch.empty((1, rows, num_k_heads, head_k_dim), dtype=mixed_qkv.dtype, device=device)
    k = torch.empty_like(q)
    v = torch.empty((1, rows, num_v_heads, head_v_dim), dtype=mixed_qkv.dtype, device=device)
    g = torch.empty((1, rows, num_v_heads), dtype=torch.float32, device=device)
    beta = torch.empty((1, rows, num_v_heads), dtype=torch.float32, device=device)
    _verify_conv_post_kernel[(num_k_heads + num_v_heads,)](
        mixed_qkv,
        mixed_qkv.stride(0),
        conv_state,
        weight,
        weight if conv_bias is None else conv_bias,
        a,
        a.stride(0),
        b,
        b.stride(0),
        A_log,
        dt_bias,
        q,
        k,
        v,
        g,
        beta,
        saved_rows,
        saved_rows.stride(0),
        rows,
        l2_norm_eps,
        softplus_threshold,
        ROWS=triton.next_power_of_2(rows),
        WIDTH=width,
        HAS_BIAS=conv_bias is not None,
        NUM_K_HEADS=num_k_heads,
        NUM_V_HEADS=num_v_heads,
        HEAD_K_DIM=head_k_dim,
        HEAD_V_DIM=head_v_dim,
        num_warps=4,
        **pdl.launch_options(mixed_qkv),
    )
    return q, k, v, g, beta


@triton.jit
def _commit_conv_window_kernel(
    state_ptr, saved_ptr, saved_stride, accepted_ptr, channels, WIDTH: tl.constexpr, BLOCK: tl.constexpr
):
    channel = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.arange(0, triton.next_power_of_2(WIDTH - 1))
    live = (channel < channels)[:, None] & (slot < WIDTH - 1)[None, :]
    # The kept rows' window: entries (accepted + slot) of [committed window, saved rows], all loaded before the
    # store, so reading the window it overwrites is safe.
    source = tl.load(accepted_ptr).to(tl.int32) + slot[None, :]
    from_window = tl.load(state_ptr + channel[:, None] * (WIDTH - 1) + source, mask=live & (source < WIDTH - 1))
    from_rows = tl.load(
        saved_ptr + channel[:, None] * saved_stride + source - (WIDTH - 1), mask=live & (source >= WIDTH - 1)
    )
    tl.store(
        state_ptr + channel[:, None] * (WIDTH - 1) + slot[None, :],
        tl.where(source < WIDTH - 1, from_window, from_rows),
        mask=live,
    )


def commit_conv_window(conv_state: Any, saved_rows: Any, accepted_rows: Any) -> None:
    """Advance the committed window ``conv_state`` [1, channels, width - 1] over the first ``accepted_rows`` (device
    scalar) of the verify rows ``saved_rows`` [channels, capacity] that ``verify_conv_post`` saved, in place."""
    channels, width = conv_state.shape[1], conv_state.shape[2] + 1
    block = 1024
    _commit_conv_window_kernel[(triton.cdiv(channels, block),)](
        conv_state, saved_rows, saved_rows.stride(0), accepted_rows, channels, WIDTH=width, BLOCK=block, num_warps=4
    )


@triton.jit
def _verify_recurrence_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    g_ptr,
    beta_ptr,
    o_ptr,
    state_ptr,
    state_index_ptr,
    scale,
    ROWS: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    PDL: tl.constexpr,
):
    # The gated delta rule of TensorRT-LLM's fused recurrent update, step for step, with the row count fixed at
    # compile time: the unrolled steps issue every row's loads ahead of the recurrence. The state is read, never
    # written.
    pdl.wait(PDL)
    i_v, i_hv = tl.program_id(0), tl.program_id(1)
    i_h = i_hv // (HV // H)
    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    # State pool layout [slots, HV, V, K], K innermost.
    slot = tl.load(state_index_ptr)
    b_h = tl.load(state_ptr + slot * HV * V * K + i_hv * V * K + o_k[:, None] + o_v[None, :] * K).to(tl.float32)
    for t in tl.static_range(ROWS):
        b_q = tl.load(q_ptr + (t * H + i_h) * K + o_k).to(tl.float32) * scale
        b_k = tl.load(k_ptr + (t * H + i_h) * K + o_k).to(tl.float32)
        b_v = tl.load(v_ptr + (t * HV + i_hv) * V + o_v).to(tl.float32)
        b_h *= tl.exp(tl.load(g_ptr + t * HV + i_hv).to(tl.float32))
        b_v -= tl.sum(b_h * b_k[:, None], 0)
        b_v *= tl.load(beta_ptr + t * HV + i_hv).to(tl.float32)
        b_h += b_k[:, None] * b_v[None, :]
        if t == ROWS - 1:
            pdl.launch_dependents(PDL)
        tl.store(o_ptr + (t * HV + i_hv) * V + o_v, tl.sum(b_h * b_q[:, None], 0).to(o_ptr.dtype.element_ty))


def verify_recurrence(q: Any, k: Any, v: Any, g: Any, beta: Any, state: Any, state_index: Any) -> Any:
    """Outputs of the gated delta rule over verify rows from the committed state, which is left untouched.

    ``q``/``k`` ``[1, rows, H, K]``, ``v`` ``[1, rows, HV, V]``, ``g``/``beta`` ``[1, rows, HV]`` (contiguous, as
    ``verify_conv_post`` returns them); ``state`` the ``[slots, HV, V, K]`` pool and ``state_index`` its one-element
    slot. Returns ``[1, rows, HV, V]`` in ``q``'s dtype: the same values as TensorRT-LLM's fused recurrent update
    with ``disable_state_update=True`` (scale ``K ** -0.5``), bit for bit.
    """
    _, rows, heads, key_dim = q.shape
    value_heads, value_dim = v.shape[2], v.shape[3]
    for tensor in (q, k, v, g, beta, state):
        if not tensor.is_contiguous():
            raise ValueError("verify recurrence inputs must be contiguous")
    o = torch.empty((1, rows, value_heads, value_dim), dtype=q.dtype, device=q.device)
    block_v = 4
    _verify_recurrence_kernel[(triton.cdiv(value_dim, block_v), value_heads)](
        q,
        k,
        v,
        g,
        beta,
        o,
        state,
        state_index,
        key_dim**-0.5,
        ROWS=rows,
        H=heads,
        HV=value_heads,
        K=key_dim,
        V=value_dim,
        BV=block_v,
        num_warps=1,
        **pdl.launch_options(q),
    )
    return o


@triton.jit
def _commit_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    g_ptr,
    beta_ptr,
    state_ptr,
    state_index_ptr,
    accepted_ptr,
    window_ptr,
    saved_ptr,
    saved_stride,
    channels,
    ROWS: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    WIDTH: tl.constexpr,
    CHANNEL_BLOCK: tl.constexpr,
    PDL: tl.constexpr,
):
    # Programs [0, HV * V / BV) advance the recurrent state over the accepted rows (the delta rule step for step,
    # no outputs); the rest advance the convolution window, ``CHANNEL_BLOCK`` channels each.
    pdl.wait(PDL)
    pid = tl.program_id(0)
    accepted = tl.load(accepted_ptr).to(tl.int32)
    state_programs = HV * (V // BV)
    if pid < state_programs:
        i_hv, i_v = pid // (V // BV), pid % (V // BV)
        i_h = i_hv // (HV // H)
        o_k = tl.arange(0, K)
        o_v = i_v * BV + tl.arange(0, BV)
        slot = tl.load(state_index_ptr)
        p_h = state_ptr + slot * HV * V * K + i_hv * V * K + o_k[:, None] + o_v[None, :] * K
        b_h = tl.load(p_h).to(tl.float32)
        for t in range(0, accepted):
            b_k = tl.load(k_ptr + (t * H + i_h) * K + o_k).to(tl.float32)
            b_v = tl.load(v_ptr + (t * HV + i_hv) * V + o_v).to(tl.float32)
            b_h *= tl.exp(tl.load(g_ptr + t * HV + i_hv).to(tl.float32))
            b_v -= tl.sum(b_h * b_k[:, None], 0)
            b_v *= tl.load(beta_ptr + t * HV + i_hv).to(tl.float32)
            b_h += b_k[:, None] * b_v[None, :]
        pdl.launch_dependents(PDL)
        tl.store(p_h, b_h.to(state_ptr.dtype.element_ty))
    else:
        channel = (pid - state_programs) * CHANNEL_BLOCK + tl.arange(0, CHANNEL_BLOCK)
        slot_ids = tl.arange(0, triton.next_power_of_2(WIDTH - 1))
        live = (channel < channels)[:, None] & (slot_ids < WIDTH - 1)[None, :]
        source = accepted + slot_ids[None, :]
        from_window = tl.load(window_ptr + channel[:, None] * (WIDTH - 1) + source, mask=live & (source < WIDTH - 1))
        from_rows = tl.load(
            saved_ptr + channel[:, None] * saved_stride + source - (WIDTH - 1), mask=live & (source >= WIDTH - 1)
        )
        pdl.launch_dependents(PDL)
        tl.store(
            window_ptr + channel[:, None] * (WIDTH - 1) + slot_ids[None, :],
            tl.where(source < WIDTH - 1, from_window, from_rows),
            mask=live,
        )


def commit_verify_state(
    q: Any,
    k: Any,
    v: Any,
    g: Any,
    beta: Any,
    state: Any,
    state_index: Any,
    accepted_rows: Any,
    conv_state: Any,
    saved_rows: Any,
) -> None:
    """Advance a GDN layer's committed state over the first ``accepted_rows`` (device scalar) rows of its verify,
    in one launch: the recurrent ``state`` pool slot (bit for bit TensorRT-LLM's fused recurrent update over those
    rows) and the convolution window ``conv_state`` (``commit_conv_window``). Inputs as for ``verify_recurrence``
    and ``verify_conv_post``; the verify block's row count bounds ``accepted_rows``."""
    _, rows, heads, key_dim = q.shape
    value_heads, value_dim = v.shape[2], v.shape[3]
    channels, width = conv_state.shape[1], conv_state.shape[2] + 1
    block_v, channel_block = 8, 512
    state_programs = value_heads * triton.cdiv(value_dim, block_v)
    _commit_kernel[(state_programs + triton.cdiv(channels, channel_block),)](
        q,
        k,
        v,
        g,
        beta,
        state,
        state_index,
        accepted_rows,
        conv_state,
        saved_rows,
        saved_rows.stride(0),
        channels,
        ROWS=rows,
        H=heads,
        HV=value_heads,
        K=key_dim,
        V=value_dim,
        BV=block_v,
        WIDTH=width,
        CHANNEL_BLOCK=channel_block,
        num_warps=1,
        **pdl.launch_options(q),
    )
