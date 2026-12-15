"""Fused masked top-candidate text sampling must reproduce full-vocabulary masked sampling."""

import math

import pytest
import torch

from ora.inference.trtllm import graph_runner
from ora.inference.trtllm.text_sampling import MAX_TOP_K, masked_top_candidates, text_candidates

pytestmark = pytest.mark.gpu

VOCABULARY, TEXT, STOP, DONE, EXCLUDED = 252175, 248320, 248046, 250000, 2000


def _reference(scores, temperature, top_k, excluded=None):
    # Full-vocabulary masked path, bypassing the fused dispatch.
    return graph_runner._text_candidates(
        scores.cpu(),
        STOP,
        temperature.cpu(),
        top_k,
        text_vocabulary_size=TEXT,
        task_done_token_id=DONE,
        excluded_token_id=excluded,
    )


def _fused(scores, temperature, top_k, excluded=None):
    return text_candidates(
        scores, STOP, temperature, top_k, vocabulary_limit=TEXT, keep_token_id=DONE, excluded_token_id=excluded
    )


@pytest.mark.parametrize("top_k", [1, 10, MAX_TOP_K])
@pytest.mark.parametrize("excluded", [None, EXCLUDED])
def test_greedy_selection_matches_masked_argmax_exactly(top_k, excluded):
    generator = torch.Generator(device="cuda").manual_seed(top_k)
    zero = torch.tensor(0.0, device="cuda")
    for trial in range(50):
        scores = torch.randn(1, VOCABULARY, device="cuda", generator=generator) * 3
        if trial % 2:
            scores[0, STOP] = scores.max() + 1
        if trial % 3 == 0:
            scores[0, DONE] = scores.max() + 2
        if trial % 5 == 0:
            scores[0, TEXT + 7] = scores.max() + 3  # masked action row
        if excluded is not None and trial % 4 == 0:
            scores[0, excluded] = scores.max() + 4
        torch.testing.assert_close(
            text_candidates(
                scores, STOP, zero, top_k, vocabulary_limit=TEXT, keep_token_id=DONE, excluded_token_id=excluded
            ).cpu(),
            _reference(scores, zero, top_k, excluded),
            rtol=0,
            atol=0,
        )


def test_candidates_are_the_sorted_masked_top_scores():
    scores = torch.randn(1, VOCABULARY, device="cuda")
    values, indices = masked_top_candidates(scores, count=32, vocabulary_limit=TEXT, keep_token_id=DONE)
    masked = scores.clone()
    masked[0, TEXT:] = float("-inf")
    masked[0, DONE] = scores[0, DONE]
    expected = torch.topk(masked, 32).values.reshape(-1)
    torch.testing.assert_close(values, expected)
    assert torch.all(values[:-1] >= values[1:])
    torch.testing.assert_close(scores[0, indices], values)


@pytest.mark.parametrize(("temperature", "top_k"), [(0.7, 10), (1.0, 25)])
def test_sampling_frequencies_match_temperature_softmax_over_top_k(temperature, top_k):
    torch.manual_seed(0)
    scores = torch.randn(1, VOCABULARY, device="cuda") * 2
    scores[0, STOP] = scores.max() + 0.3
    tensor_temperature = torch.tensor(temperature, device="cuda")
    draws = 20000
    samples = torch.stack([_fused(scores, tensor_temperature, top_k) for _ in range(draws)]).cpu()
    masked = scores.clone().cpu()
    masked[0, TEXT:] = float("-inf")
    masked[0, DONE] = scores[0, DONE].cpu()
    for variant in range(2):
        variant_scores = masked.clone()
        if variant:
            variant_scores[0, STOP] = float("-inf")
        values, ids = torch.topk(variant_scores, top_k)
        probabilities = torch.softmax(values.reshape(-1) / temperature, dim=0)
        counts = torch.stack([(samples[:, variant] == token).sum() for token in ids.reshape(-1)]).double()
        assert counts.sum() == draws  # never outside the top-k support
        expected = probabilities.double() * draws
        chi_square = float(((counts - expected) ** 2 / expected).sum())
        # 99.9th percentile of chi-square with top_k - 1 degrees of freedom (Wilson-Hilferty).
        dof = top_k - 1
        bound = dof * (1 - 2 / (9 * dof) + 3.09 * math.sqrt(2 / (9 * dof))) ** 3
        assert chi_square < bound, (variant, chi_square, bound)


def test_fused_sampling_replays_in_a_graph_and_reads_live_temperature():
    scores = torch.randn(1, VOCABULARY, device="cuda")
    temperature = torch.tensor(0.0, device="cuda")
    _fused(scores, temperature, 10)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = _fused(scores, temperature, 10)
    graph.replay()
    torch.testing.assert_close(out.cpu(), _reference(scores, temperature, 10))
    temperature.fill_(1.5)
    seen = set()
    for _ in range(200):
        graph.replay()
        seen.add(int(out[0]))
    assert len(seen) > 1  # the captured graph samples at the new temperature


@pytest.mark.parametrize("top_k", [0, MAX_TOP_K + 1])
def test_unsupported_top_k_falls_back_to_full_vocabulary_sampling(monkeypatch, top_k):
    calls = []
    monkeypatch.setattr(
        graph_runner._load_text_sampling(), "text_candidates", lambda *args, **kwargs: calls.append(args)
    )
    scores = torch.randn(1, VOCABULARY, device="cuda")
    result = graph_runner._text_candidates(
        scores, STOP, torch.tensor(0.0, device="cuda"), top_k, text_vocabulary_size=TEXT, task_done_token_id=DONE
    )
    assert calls == [] and result.shape == (2,)


def test_single_row_lm_head_projection_matches_cublas():
    pytest.importorskip("tensorrt_llm")
    from types import SimpleNamespace

    from ora.inference.trtllm._runtime import DenseSharedLMHeadProjector

    torch.manual_seed(1)
    head = SimpleNamespace(weight=torch.randn(VOCABULARY, 4096, device="cuda", dtype=torch.bfloat16) * 0.02, bias=None)
    hidden = torch.randn(3, 4096, device="cuda", dtype=torch.bfloat16)
    fused = DenseSharedLMHeadProjector(single_row_gemm=True).full_scores(head, hidden)
    reference = DenseSharedLMHeadProjector().full_scores(head, hidden)
    assert fused.dtype == reference.dtype == torch.float32 and fused.shape == (1, VOCABULARY)
    torch.testing.assert_close(fused, reference, atol=4e-3 * reference.abs().max().item(), rtol=0)


@pytest.mark.parametrize("rows", [2, 16, 17])
def test_all_row_lm_head_projection_matches_cublas_and_replays(rows):
    pytest.importorskip("tensorrt_llm")
    from types import SimpleNamespace

    from ora.inference.trtllm._runtime import DenseSharedLMHeadProjector

    torch.manual_seed(rows)
    head = SimpleNamespace(weight=torch.randn(4099, 128, device="cuda", dtype=torch.bfloat16), bias=None)
    hidden = torch.randn(rows, 132, device="cuda", dtype=torch.bfloat16)[:, :128]
    projector = DenseSharedLMHeadProjector(single_row_gemm=True)
    projector.full_scores_rows(head, hidden)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        scores = projector.full_scores_rows(head, hidden)
    for _ in range(2):
        hidden.normal_()
        graph.replay()
        reference = torch.nn.functional.linear(hidden, head.weight).float()
        assert scores.shape == (rows, 4099) and scores.dtype == torch.float32
        torch.testing.assert_close(scores, reference, atol=4e-3 * reference.abs().max().item(), rtol=0)
