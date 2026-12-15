"""Data-free FP8 row quantization: per-row scales from the weights alone, bounded reconstruction error."""

import pytest
import torch

pytest.importorskip("triton")  # the module also defines the Triton GEMV kernels


@pytest.mark.cpu
def test_quantization_is_bitwise_identical_across_row_batches():
    from ora.inference.trtllm.fp8_weights import FP8_MAX, quantize_rows

    weight = torch.randn(129, 513, dtype=torch.bfloat16).T
    weight[256].zero_()
    rows = weight.float()
    expected_scales = rows.abs().amax(dim=1).clamp_min(torch.finfo(torch.float32).tiny) / FP8_MAX
    expected = (rows / expected_scales[:, None]).to(torch.float8_e4m3fn)
    quantized, scales = quantize_rows(weight)
    assert torch.equal(quantized.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(scales, expected_scales)


@pytest.mark.cpu
def test_rows_round_trip_within_fp8_e4m3_precision_with_one_scale_per_row():
    from ora.inference.trtllm.fp8_weights import FP8_MAX, dequantize_rows, quantize_rows

    torch.manual_seed(0)
    weight = torch.randn(64, 256, dtype=torch.bfloat16) * torch.logspace(-3, 1, 64)[:, None].bfloat16()
    weight[5] = 0  # an all-zero row must not divide by zero
    quantized, scale = quantize_rows(weight)
    assert quantized.dtype == torch.float8_e4m3fn and quantized.shape == weight.shape
    assert scale.dtype == torch.float32 and scale.shape == (64,)
    # Each row's largest magnitude maps to the format's largest finite value.
    torch.testing.assert_close(quantized.float().abs().amax(dim=1)[torch.arange(64) != 5], torch.full((63,), FP8_MAX))
    restored = dequantize_rows(quantized, scale)
    assert torch.equal(restored[5], torch.zeros(256))
    # e4m3 keeps 3 mantissa bits: relative error per element is at most 2^-4 of the row's dynamic range.
    error = (restored - weight.float()).abs()
    assert torch.all(error <= weight.float().abs().amax(dim=1, keepdim=True) * 2**-4 + 1e-12)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="the FP8 GEMM kernels need CUDA")
@pytest.mark.parametrize("shape", [(1, 131), (7, 131), (2, 319, 131)])
def test_row_gemm_matches_fp8_reference_for_strided_inputs_and_partial_tiles(shape):
    from ora.inference.trtllm.fp8_weights import dequantize_rows, quantize_rows, row_gemm

    torch.manual_seed(42)
    weights, scale = quantize_rows(torch.randn(143, shape[-1], device="cuda", dtype=torch.bfloat16))
    x = torch.randn((*shape[:-1], 2 * shape[-1]), device="cuda", dtype=torch.bfloat16)[..., ::2]
    expected = x.double() @ dequantize_rows(weights, scale).double().T
    actual = row_gemm(x, weights, scale)
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual.double(), expected, rtol=6e-3, atol=1e-4)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="the FP8 GEMM kernels need CUDA")
@pytest.mark.parametrize(("rows", "n", "k"), [(2, 4096, 4096), (16, 24576, 4096), (11, 4096, 12288), (16, 1000, 640)])
def test_small_m_fp8_gemm_matches_the_dequantized_product(rows, n, k):
    from ora.inference.trtllm.fp8_weights import dequantize_rows, quantize_rows, small_m_gemm

    torch.manual_seed(rows)
    weight = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    x = (torch.randn(rows, k, device="cuda") * 30).bfloat16()
    quantized, scale = quantize_rows(weight)
    reference = x.double() @ dequantize_rows(quantized, scale).double().T
    result = small_m_gemm(x, quantized, scale).double()
    assert result.shape == (rows, n)
    # FP32 accumulation of exact products: only the final BF16 rounding remains.
    torch.testing.assert_close(result, reference, rtol=8e-3, atol=1e-2 * reference.abs().max().item())


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="the FP8 GEMM kernels need CUDA")
@pytest.mark.parametrize(("n", "k"), [(4096, 12288), (4096, 8192), (10240, 4096), (4096, 4096), (1000, 640)])
def test_split_k_small_m_gemm_is_deterministic_and_replays_in_a_graph(n, k):
    """Split-K shapes: identical results on every call and graph replay (the arrival counters re-arm)."""
    from ora.inference.trtllm.fp8_weights import _small_m_launch_config, quantize_rows, small_m_gemm

    assert n >= 16384 or _small_m_launch_config(n, k)[2] > 1
    torch.manual_seed(0)
    quantized, scale = quantize_rows(torch.randn(n, k, device="cuda", dtype=torch.bfloat16))
    x = torch.randn(16, k, device="cuda", dtype=torch.bfloat16)
    first = small_m_gemm(x, quantized, scale)
    for _ in range(3):
        assert torch.equal(small_m_gemm(x, quantized, scale), first)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = small_m_gemm(x, quantized, scale)
    for _ in range(3):
        captured.zero_()
        graph.replay()
        assert torch.equal(captured, first)
