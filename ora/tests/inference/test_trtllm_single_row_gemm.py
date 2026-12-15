"""BF16 decoder kernels must match reference linears and preserve cuBLAS for appends over 16 rows."""

import contextlib

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.gpu
pytest.importorskip("tensorrt_llm")  # TensorRT-LLM kernels; skipped in the main environment


@pytest.mark.parametrize(("in_features", "out_features"), [(4096, 24576), (12288, 4096), (4096, 64), (777, 1000)])
@torch.inference_mode()
def test_single_row_linear_matches_cublas_eagerly_and_in_a_graph(in_features, out_features):
    from tensorrt_llm._torch.modules.linear import Linear, UnquantizedLinearMethod

    from ora.inference.trtllm.single_row_gemm import SingleRowBF16LinearMethod, install_single_row_gemm

    torch.manual_seed(3)
    linear = Linear(in_features, out_features, bias=False, dtype=torch.bfloat16).cuda()
    linear.weight.normal_(std=0.02)
    float_linear = Linear(in_features, out_features, bias=False, dtype=torch.float32).cuda()
    container = torch.nn.ModuleList([linear, float_linear])
    assert install_single_row_gemm(container) == 1
    assert type(linear.quant_method) is SingleRowBF16LinearMethod
    assert type(float_linear.quant_method) is UnquantizedLinearMethod

    row = torch.randn(1, in_features, device="cuda", dtype=torch.bfloat16)
    reference = F.linear(row.float(), linear.weight.float())
    tolerance = 4e-3 * reference.abs().max().item()
    torch.testing.assert_close(linear(row).float(), reference, atol=tolerance, rtol=0)

    # Strided rows (views into wider activations) read only their own columns.
    wide = torch.randn(1, 2 * in_features, device="cuda", dtype=torch.bfloat16)
    view = wide[:, in_features:]
    torch.testing.assert_close(
        linear(view).float(), F.linear(view.float(), linear.weight.float()), atol=tolerance, rtol=0
    )

    # Short appends of 2-16 rows stream the weight once with FP32 accumulation, as cuBLAS does.
    for count in (2, 8, 16):
        rows = torch.randn(count, in_features, device="cuda", dtype=torch.bfloat16)
        expected = F.linear(rows.float(), linear.weight.float())
        torch.testing.assert_close(linear(rows).float(), expected, atol=4e-3 * expected.abs().max().item(), rtol=0)
    # Longer inputs keep cuBLAS bit for bit.
    rows = torch.randn(17, in_features, device="cuda", dtype=torch.bfloat16)
    torch.testing.assert_close(linear(rows), F.linear(rows, linear.weight), atol=0, rtol=0)

    static = row.clone()
    linear(static)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = linear(static)
    for _ in range(3):
        static.normal_()
        graph.replay()
        torch.cuda.synchronize()
        expected = F.linear(static.float(), linear.weight.float())
        torch.testing.assert_close(output.float(), expected, atol=4e-3 * expected.abs().max().item(), rtol=0)


@pytest.mark.parametrize(("in_features", "intermediate"), [(4096, 12288), (777, 1000)])
@torch.inference_mode()
def test_gate_up_silu_matches_projection_then_silu_and_mul(in_features, intermediate):
    import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)

    from ora.inference.trtllm.single_row_gemm import single_row_gate_up_silu, single_row_gemm

    torch.manual_seed(intermediate)
    weight = torch.randn(2 * intermediate, in_features, device="cuda", dtype=torch.bfloat16) * 0.02
    for scale in (0.5, 4.0, 30.0):
        row = torch.randn(1, in_features, device="cuda", dtype=torch.bfloat16) * scale
        expected = torch.ops.trtllm.silu_and_mul(single_row_gemm(row, weight))
        fused = single_row_gate_up_silu(row, weight)
        if in_features == 4096:
            # The 9B shape shares the unfused projection's reduction order, so it matches exactly.
            assert torch.equal(fused, expected)
        else:
            torch.testing.assert_close(fused, expected, atol=2e-2 * expected.abs().max().item(), rtol=0)


def _gdn_layer(hidden: int, key_heads: int, value_heads: int, head_dim: int):
    from tensorrt_llm._torch.modules.linear import Linear
    from tensorrt_llm._torch.modules.mamba.gdn_mixer import Qwen3NextGatedDeltaNet
    from tensorrt_llm._torch.utils import EventType

    # Only the attributes the input projection reads; the full constructor needs a model config.
    layer = Qwen3NextGatedDeltaNet.__new__(Qwen3NextGatedDeltaNet)
    torch.nn.Module.__init__(layer)
    key_dim, value_dim = key_heads * head_dim, value_heads * head_dim
    layer.in_proj_qkvz = Linear(hidden, 2 * key_dim + 2 * value_dim, bias=False, dtype=torch.bfloat16).cuda()
    layer.in_proj_ba = Linear(hidden, 2 * value_heads, bias=False, dtype=torch.bfloat16).cuda()
    for linear in (layer.in_proj_qkvz, layer.in_proj_ba):
        linear.weight.normal_(std=0.02)
    layer.attn_tp_size = 1
    layer.conv_dim_per_tp = 2 * key_dim + value_dim
    layer.num_v_heads_per_tp = value_heads
    layer.head_v_dim = head_dim
    layer.event_dict = {key: torch.cuda.Event() for key in (EventType.Main, EventType.Attention)}
    layer.aux_stream = torch.cuda.Stream()
    return layer


@torch.inference_mode()
def test_fused_gdn_input_projection_matches_both_projections_and_shares_their_weights():
    from tensorrt_llm._torch.modules.gated_mlp import GatedMLP

    from ora.inference.trtllm.single_row_gemm import (
        install_single_row_fusions,
        install_single_row_gemm,
        single_row_gemm,
    )

    torch.manual_seed(0)
    layer = _gdn_layer(hidden=512, key_heads=4, value_heads=8, head_dim=32)
    mlp = GatedMLP(hidden_size=512, intermediate_size=768, bias=False, dtype=torch.bfloat16).cuda()
    mlp.gate_up_proj.weight.normal_(std=0.02)
    mlp.down_proj.weight.normal_(std=0.02)
    container = torch.nn.ModuleList([layer, mlp])
    rows = torch.randn(5, 512, device="cuda", dtype=torch.bfloat16)
    expected_rows = layer._compute_tokenwise_inputs(rows)
    expected_mlp_rows = mlp(rows)
    install_single_row_gemm(container)
    qkvz, ba = layer.in_proj_qkvz.weight.detach().clone(), layer.in_proj_ba.weight.detach().clone()
    assert install_single_row_fusions(container) == (1, 1)
    fused = layer._one_model_fused_in_proj
    assert layer.in_proj_qkvz.weight.data_ptr() == fused.data_ptr()
    assert layer.in_proj_ba.weight.data_ptr() == fused[qkvz.shape[0] :].data_ptr()
    assert torch.equal(layer.in_proj_qkvz.weight, qkvz) and torch.equal(layer.in_proj_ba.weight, ba)

    row = torch.randn(1, 512, device="cuda", dtype=torch.bfloat16)
    projected_qkvz, projected_ba = single_row_gemm(row, qkvz), single_row_gemm(row, ba)
    mixed_qkv, z, a, b = layer._compute_tokenwise_inputs(row)
    assert torch.equal(mixed_qkv, projected_qkvz[:, : layer.conv_dim_per_tp])
    assert torch.equal(z, projected_qkvz[:, layer.conv_dim_per_tp :].view(1, 8, 32))
    assert torch.equal(b, projected_ba[:, :8]) and torch.equal(a, projected_ba[:, 8:])
    # Narrow multi-row projections and the MLP execute over the shared weights.
    for actual, expected in zip(layer._compute_tokenwise_inputs(rows), expected_rows):
        assert torch.equal(actual, expected)
    assert torch.equal(mlp(rows), expected_mlp_rows)
    hidden = torch.ops.trtllm.silu_and_mul(single_row_gemm(row, mlp.gate_up_proj.weight))
    torch.testing.assert_close(mlp(row), single_row_gemm(hidden, mlp.down_proj.weight), atol=1e-2, rtol=0)


@pytest.mark.parametrize(("count", "column_stride"), [(2, 1), (3, 1), (16, 1), (17, 1), (2, 2)])
@torch.inference_mode()
def test_fused_gdn_small_append_projection_layout_reference_and_fallback(monkeypatch, count, column_stride):
    from ora.inference.trtllm import single_row_gemm as gemm

    torch.manual_seed(23)
    layer = _gdn_layer(hidden=512, key_heads=8, value_heads=16, head_dim=128)
    wide = torch.randn(count, 1024, device="cuda", dtype=torch.bfloat16)
    rows = wide[:, 512:] if column_stride == 1 else wide[:, ::2]
    original = layer._compute_tokenwise_inputs(rows)
    gemm.install_single_row_gemm(layer)
    assert gemm.install_single_row_fusions(layer) == (1, 0)
    qkvz_width = layer.in_proj_qkvz.weight.shape[0]
    calls = []
    kernel = gemm.small_m_gemm

    def project(inputs, weight):
        calls.append(inputs.shape[0])
        return kernel(inputs, weight)

    monkeypatch.setattr(gemm, "small_m_gemm", project)

    def check(actual):
        qkvz = F.linear(rows.float(), layer.in_proj_qkvz.weight.float())
        ba = F.linear(rows.float(), layer.in_proj_ba.weight.float())
        expected = (
            qkvz[:, : layer.conv_dim_per_tp],
            qkvz[:, layer.conv_dim_per_tp :].reshape(count, 16, 128),
            ba[:, 16:],
            ba[:, :16],
        )
        for value, reference in zip(actual, expected, strict=True):
            assert value.dtype == torch.bfloat16
            assert value.shape == reference.shape
            torch.testing.assert_close(value.float(), reference, atol=4e-3 * reference.abs().max().item(), rtol=0)

    actual = layer._compute_tokenwise_inputs(rows)
    check(actual)
    eligible = count <= gemm.SMALL_M_MAX_ROWS and column_stride == 1
    assert calls == ([count] if eligible else [])
    if not eligible:
        for value, expected in zip(actual, original, strict=True):
            assert torch.equal(value, expected)
        return
    assert all(value.stride(0) == qkvz_width + 32 for value in actual)
    if count == 2:
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = layer._compute_tokenwise_inputs(rows)
        for _ in range(2):
            rows.normal_()
            graph.replay()
            check(output)


@torch.inference_mode()
def test_single_row_fp8_weights_serve_single_rows_and_leave_longer_inputs_on_bf16(monkeypatch):
    from tensorrt_llm._torch.modules.gated_mlp import GatedMLP
    from tensorrt_llm._torch.modules.linear import Linear

    from ora.inference.trtllm import single_row_gemm as gemm
    from ora.inference.trtllm.fp8_weights import dequantize_rows
    from ora.inference.trtllm.single_row_gemm import (
        install_single_row_fp8_weights,
        install_single_row_fusions,
        install_single_row_gemm,
        small_m_gemm,
    )

    torch.manual_seed(11)
    layer = _gdn_layer(hidden=512, key_heads=4, value_heads=16, head_dim=128)
    mlp = GatedMLP(hidden_size=512, intermediate_size=768, bias=False, dtype=torch.bfloat16).cuda()
    projection = Linear(512, 4096, bias=False, dtype=torch.bfloat16).cuda()
    for weight in (mlp.gate_up_proj.weight, mlp.down_proj.weight, projection.weight):
        weight.normal_(std=0.02)
    container = torch.nn.ModuleList([layer, mlp, projection])
    install_single_row_gemm(container)
    install_single_row_fusions(container)
    assert install_single_row_fp8_weights(container) == 4  # fused GDN projection, gate/up, down, projection

    def reference(x, linear):
        return x.float() @ dequantize_rows(*linear._one_model_fp8_weight).T

    row = torch.randn(1, 512, device="cuda", dtype=torch.bfloat16)
    expected = reference(row, projection)
    torch.testing.assert_close(projection(row).float(), expected, atol=4e-3 * expected.abs().max().item(), rtol=0)
    fused = row.float() @ dequantize_rows(*layer._one_model_fp8_fused_in_proj).T
    mixed_qkv = layer._compute_tokenwise_inputs(row)[0]
    torch.testing.assert_close(
        mixed_qkv.float(), fused[:, : layer.conv_dim_per_tp], atol=4e-3 * fused.abs().max().item(), rtol=0
    )
    gate_up = reference(row, mlp.gate_up_proj)
    hidden = torch.nn.functional.silu(gate_up[:, :768].bfloat16().float()) * gate_up[:, 768:].bfloat16().float()
    expected_mlp = hidden.bfloat16().float() @ dequantize_rows(*mlp.down_proj._one_model_fp8_weight).T
    torch.testing.assert_close(mlp(row).float(), expected_mlp, atol=2e-2 * expected_mlp.abs().max().item(), rtol=0)
    # Two or more rows keep the BF16 weights.
    rows = torch.randn(8, 512, device="cuda", dtype=torch.bfloat16)
    monkeypatch.setattr(gemm, "_fp8_weights", lambda: pytest.fail("multi-row input used FP8 weights"))
    assert torch.equal(projection(rows), small_m_gemm(rows, projection.weight))
    expected_gdn = small_m_gemm(rows, layer._one_model_fused_in_proj)
    mixed_qkv, z, a, b = layer._compute_tokenwise_inputs(rows)
    qkvz_width = layer.in_proj_qkvz.weight.shape[0]
    assert torch.equal(mixed_qkv, expected_gdn[:, : layer.conv_dim_per_tp])
    assert torch.equal(z, expected_gdn[:, layer.conv_dim_per_tp : qkvz_width].view(8, 16, 128))
    assert torch.equal(b, expected_gdn[:, qkvz_width : qkvz_width + 16])
    assert torch.equal(a, expected_gdn[:, qkvz_width + 16 :])


@pytest.mark.gpu
@pytest.mark.parametrize("use_gemma", [False, True])
def test_verify_rows_take_the_small_m_add_rms_norm_and_decode_keeps_flashinfer(use_gemma):
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from tensorrt_llm._torch.modules.rms_norm import RMSNorm

    from ora.inference.trtllm.single_row_gemm import _install_small_m_norm, fp8_small_m_rows

    torch.manual_seed(0)
    norm = RMSNorm(hidden_size=4096, eps=1e-6, dtype=torch.bfloat16, use_gemma=use_gemma).cuda()
    with torch.no_grad():
        norm.weight.normal_(0, 0.1)
    reference = RMSNorm(hidden_size=4096, eps=1e-6, dtype=torch.bfloat16, use_gemma=use_gemma).cuda()
    reference.load_state_dict(norm.state_dict())
    assert _install_small_m_norm(norm) and not _install_small_m_norm(norm)

    def run(module, rows, verify):
        torch.manual_seed(rows)
        x = torch.randn(rows, 4096, device="cuda", dtype=torch.bfloat16) * 4
        r = torch.randn(rows, 4096, device="cuda", dtype=torch.bfloat16) * 30
        with fp8_small_m_rows() if verify else contextlib.nullcontext():
            return module(x, r)

    for rows, verify in ((16, False), (1, True)):  # decode and non-verify appends: the original path, bit for bit
        assert all(torch.equal(a, b) for a, b in zip(run(norm, rows, verify), run(reference, rows, verify)))
    for rows in (2, 16):
        (out, residual), (ref_out, ref_residual) = run(norm, rows, True), run(reference, rows, True)
        assert torch.equal(residual, ref_residual)
        mismatched = out != ref_out
        assert mismatched.float().mean() < 1e-3
        ulp = (ref_out.float().abs() * 2**-7).clamp_min(2**-133)
        assert ((out.float() - ref_out.float()).abs() <= ulp).all()
    x = torch.randn(4, 4096, device="cuda", dtype=torch.bfloat16)
    with fp8_small_m_rows():
        assert isinstance(norm(x), torch.Tensor) and norm(x.clone(), None)[1] is None
