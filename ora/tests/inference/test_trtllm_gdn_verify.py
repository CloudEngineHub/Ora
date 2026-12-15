"""Fused GDN verify convolution + post-convolution kernel against a direct torch formulation."""

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.gpu

K_HEADS, V_HEADS, K_DIM, V_DIM, WIDTH = 4, 8, 32, 32, 4


def _reference(x, state, weight, a, b, A_log, dt_bias):
    rows, channels = x.shape
    history = torch.cat((state[0].float(), x.t().float()), dim=1)
    conv = torch.stack([(history[:, t : t + WIDTH] * weight.float()).sum(-1) for t in range(rows)])
    activated = F.silu(conv).to(x.dtype).float()
    key_dim = K_HEADS * K_DIM
    q = F.normalize(activated[:, :key_dim].view(rows, K_HEADS, K_DIM), dim=-1, eps=0)
    k = F.normalize(activated[:, key_dim : 2 * key_dim].view(rows, K_HEADS, K_DIM), dim=-1, eps=0)
    v = activated[:, 2 * key_dim :].view(rows, V_HEADS, V_DIM)
    g = -A_log.float().exp() * F.softplus(a.float() + dt_bias.float())
    return q, k, v, g, torch.sigmoid(b.float())


@pytest.mark.parametrize("rows", [1, 5, 16])
def test_verify_conv_post_matches_the_direct_formulation(rows):
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from ora.inference.trtllm.gdn_verify import verify_conv_post

    torch.manual_seed(rows)
    channels = 2 * K_HEADS * K_DIM + V_HEADS * V_DIM
    projection = torch.randn(rows, channels + 64, device="cuda", dtype=torch.bfloat16)
    x = projection[:, :channels]  # a row-strided view, as the GDN input projection yields
    state = torch.randn(1, channels, WIDTH - 1, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(channels, 1, WIDTH, device="cuda", dtype=torch.bfloat16) * 0.5
    a = torch.randn(rows, V_HEADS, device="cuda", dtype=torch.bfloat16) * 3
    b = torch.randn(rows, V_HEADS, device="cuda", dtype=torch.bfloat16)
    A_log = torch.randn(V_HEADS, device="cuda")
    dt_bias = torch.randn(V_HEADS, device="cuda")
    saved = torch.zeros(channels, 16, device="cuda", dtype=torch.bfloat16)
    before = state.clone()
    q, k, v, g, beta = verify_conv_post(
        x, state, weight, None, a, b, A_log, dt_bias, saved,
        num_k_heads=K_HEADS, head_k_dim=K_DIM, num_v_heads=V_HEADS, head_v_dim=V_DIM,
    )  # fmt: skip
    rq, rk, rv, rg, rbeta = _reference(x, state, weight.view(channels, WIDTH), a, b, A_log, dt_bias)
    assert torch.equal(state, before), "the committed convolution window must stay untouched"
    assert torch.equal(saved[:, :rows], x.t()), "the verify rows' inputs are saved channel-major"
    torch.testing.assert_close(q[0].float(), rq, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(k[0].float(), rk, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(v[0].float(), rv, atol=0, rtol=0)
    torch.testing.assert_close(g[0], rg, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(beta[0], rbeta, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("accepted", [1, 2, 3, 7, 16])
def test_commit_conv_window_keeps_the_accepted_rows_window(accepted):
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from ora.inference.trtllm.gdn_verify import commit_conv_window

    torch.manual_seed(accepted)
    channels = 3000  # not a multiple of the channel block
    state = torch.randn(1, channels, WIDTH - 1, device="cuda", dtype=torch.bfloat16)
    saved = torch.randn(channels, 16, device="cuda", dtype=torch.bfloat16)
    expected = torch.cat((state[0], saved), dim=1)[:, accepted : accepted + WIDTH - 1].clone()
    commit_conv_window(state, saved, torch.tensor(accepted, device="cuda"))
    assert torch.equal(state[0], expected)


@pytest.mark.parametrize("rows", [1, 7, 16])
def test_verify_recurrence_equals_the_fused_recurrent_update(rows):
    """Bit for bit TensorRT-LLM's fused recurrent update with the state update disabled; the state is untouched."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    fused = pytest.importorskip("tensorrt_llm._torch.modules.fla.fused_recurrent")
    from ora.inference.trtllm.gdn_verify import verify_recurrence

    heads, value_heads, dim = 4, 8, 128
    torch.manual_seed(rows)
    q = F.normalize(torch.randn(1, rows, heads, dim, device="cuda"), dim=-1).bfloat16()
    k = F.normalize(torch.randn(1, rows, heads, dim, device="cuda"), dim=-1).bfloat16()
    v = torch.randn(1, rows, value_heads, dim, device="cuda").bfloat16()
    g = -torch.rand(1, rows, value_heads, device="cuda")
    beta = torch.rand(1, rows, value_heads, device="cuda")
    state = torch.randn(3, value_heads, dim, dim, device="cuda") * 0.1
    index = torch.tensor([2], dtype=torch.int32, device="cuda")
    before = state.clone()
    expected = fused.fused_recurrent_gated_delta_rule_update(
        q=q, k=k, v=v, g=g, beta=beta, initial_state_source=state, initial_state_indices=index,
        cu_seqlens=torch.tensor([0, rows], device="cuda"), use_qk_l2norm_in_kernel=False, disable_state_update=True,
    )  # fmt: skip
    assert torch.equal(verify_recurrence(q, k, v, g, beta, state, index), expected)
    assert torch.equal(state, before)


@pytest.mark.parametrize("accepted", [1, 5, 16])
def test_commit_verify_state_equals_the_fused_update_and_window(accepted):
    """The fused commit: recurrent state bit for bit TensorRT-LLM's update over the kept rows, window as the
    reference shift."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    fused = pytest.importorskip("tensorrt_llm._torch.modules.fla.fused_recurrent")
    from ora.inference.trtllm.gdn_verify import commit_verify_state

    rows, heads, value_heads, dim, channels = 16, 4, 8, 128, 3000
    torch.manual_seed(accepted)
    q = F.normalize(torch.randn(1, rows, heads, dim, device="cuda"), dim=-1).bfloat16()
    k = F.normalize(torch.randn(1, rows, heads, dim, device="cuda"), dim=-1).bfloat16()
    v = torch.randn(1, rows, value_heads, dim, device="cuda").bfloat16()
    g = -torch.rand(1, rows, value_heads, device="cuda")
    beta = torch.rand(1, rows, value_heads, device="cuda")
    state = torch.randn(2, value_heads, dim, dim, device="cuda") * 0.1
    index = torch.tensor([1], dtype=torch.int32, device="cuda")
    window = torch.randn(1, channels, WIDTH - 1, device="cuda", dtype=torch.bfloat16)
    saved = torch.randn(channels, rows, device="cuda", dtype=torch.bfloat16)
    expected_state = state.clone()
    fused.fused_recurrent_gated_delta_rule_update(
        q=q[:, :accepted], k=k[:, :accepted], v=v[:, :accepted], g=g[:, :accepted], beta=beta[:, :accepted],
        initial_state_source=expected_state, initial_state_indices=index,
        cu_seqlens=torch.tensor([0, accepted], device="cuda"), use_qk_l2norm_in_kernel=False,
        disable_output_calculation=True,
    )  # fmt: skip
    expected_window = torch.cat((window[0], saved), dim=1)[:, accepted : accepted + WIDTH - 1].clone()
    commit_verify_state(q, k, v, g, beta, state, index, torch.tensor(accepted, device="cuda"), window, saved)
    assert torch.equal(state, expected_state)
    assert torch.equal(window[0], expected_window)
