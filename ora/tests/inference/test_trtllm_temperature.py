"""Coverage for temperature sampling and graph text candidate selection."""

from __future__ import annotations

import pytest
import torch

from ora.inference.trtllm._runtime import _select_token_index
from ora.inference.trtllm.graph_runner import _text_candidates

pytestmark = pytest.mark.cpu


def test_zero_temperature_preserves_argmax_ties_and_rng():
    scores = torch.tensor([[3.0, 3.0, -float("inf")], [-2.0, 1.0, 0.0]])
    before = torch.random.get_rng_state().clone()

    selected = _select_token_index(scores, 0.0)

    assert selected.tolist() == [0, 1]
    assert torch.equal(torch.random.get_rng_state(), before)


@pytest.mark.parametrize("temperature", [-0.1, float("nan"), float("inf"), -float("inf")])
def test_sampling_rejects_invalid_temperature(temperature):
    with pytest.raises(ValueError, match="temperature"):
        _select_token_index(torch.tensor([[1.0, 2.0]]), temperature)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_sampling_respects_masks_and_compact_token_mapping(dtype):
    scores = torch.tensor([[0.0, -float("inf"), 0.0]], dtype=dtype).expand(4096, -1)
    allowed_ids = torch.tensor([19, 3, 811])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(43)
        selected = allowed_ids[_select_token_index(scores, 0.3)]

    assert set(selected.tolist()) == {19, 811}
    assert 0.45 < (selected == 19).float().mean().item() < 0.55


def test_temperature_scales_distribution_without_making_it_greedy():
    scores = torch.tensor([[0.0, 0.3]]).expand(8192, -1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        cold = _select_token_index(scores, 0.3)
        torch.manual_seed(17)
        warm = _select_token_index(scores, 1.0)

    cold_rate = cold.float().mean().item()
    warm_rate = warm.float().mean().item()
    assert abs(cold_rate - torch.sigmoid(torch.tensor(1.0)).item()) < 0.025
    assert abs(warm_rate - torch.sigmoid(torch.tensor(0.3)).item()) < 0.025
    assert cold_rate > warm_rate + 0.1


def test_greedy_text_candidates_preserve_existing_top_two_and_rng():
    scores = torch.tensor([[0.0, 4.0, 3.0, -1.0]])
    before = torch.random.get_rng_state().clone()

    candidates = _text_candidates(scores, stop_token_id=1, temperature=0.0, top_k=0)

    assert candidates.tolist() == [1, 2]
    assert torch.equal(torch.random.get_rng_state(), before)


def test_sampled_text_candidates_exclude_stop_without_mutating_scores():
    scores = torch.tensor([[-float("inf"), 0.0, -float("inf"), 0.0]])
    original = scores.clone()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(91)
        candidates = [_text_candidates(scores, stop_token_id=1, temperature=0.3, top_k=0) for _ in range(128)]

    assert {int(candidate[0]) for candidate in candidates} == {1, 3}
    assert all(int(candidate[1]) == 3 for candidate in candidates)
    torch.testing.assert_close(scores, original)


@pytest.mark.parametrize("temperature", [0.0, 0.3])
def test_text_candidates_admit_task_done_while_excluding_only_the_turn_stop(temperature):
    scores = torch.tensor([[-float("inf"), 10.0, 9.0, -float("inf")]])
    original = scores.clone()

    candidates = _text_candidates(scores, stop_token_id=1, temperature=temperature, top_k=1)

    assert candidates.tolist() == [1, 2]
    torch.testing.assert_close(scores, original)


@pytest.mark.parametrize("temperature,top_k", [(0.0, 0), (0.7, 0), (0.7, 1), (0.7, 2)])
def test_operator_text_masks_task_done_before_sampling_both_candidates(temperature, top_k):
    scores = torch.tensor([[-float("inf"), 2.0, 100.0, 1.0]])
    original = scores.clone()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(31)
        candidates = [
            _text_candidates(scores, stop_token_id=1, temperature=temperature, top_k=top_k, excluded_token_id=2)
            for _ in range(32)
        ]
    assert all(int(candidate[0]) in (1, 3) and int(candidate[1]) == 3 for candidate in candidates)
    torch.testing.assert_close(scores, original)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("temperature,top_k", [(0.0, 0), (0.7, 0), (0.7, 1), (0.7, 2)])
def test_text_vocabulary_masks_higher_action_and_control_logits_before_top_k(dtype, dynamic, temperature, top_k):
    scores = torch.tensor([[-float("inf"), 9.0, 8.0, 50.0, 60.0, 70.0, 80.0]], dtype=dtype)
    original = scores.clone()
    temperature = torch.tensor(temperature) if dynamic else temperature
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(31)
        candidates = [
            _text_candidates(scores, 1, temperature, top_k, text_vocabulary_size=3).tolist() for _ in range(16)
        ]

    assert all(selected in (1, 2) and non_stop == 2 for selected, non_stop in candidates)
    if top_k == 1:
        assert candidates == [[1, 2]] * 16
    torch.testing.assert_close(scores, original)
    assert scores.dtype == dtype


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("temperature", [0.0, 0.7])
@pytest.mark.parametrize("stop_wins", [False, True])
def test_bounded_text_vocabulary_retains_configured_task_done_and_im_end(dtype, dynamic, temperature, stop_wins):
    scores = torch.tensor([[-float("inf"), 6.0 if stop_wins else 3.0, 2.0, 50.0, 60.0, 5.0, 70.0]], dtype=dtype)
    original = scores.clone()
    temperature = torch.tensor(temperature) if dynamic else temperature

    candidates = _text_candidates(scores, 1, temperature, 1, text_vocabulary_size=3, task_done_token_id=5)

    assert candidates.tolist() == [1 if stop_wins else 5, 5]
    torch.testing.assert_close(scores, original)


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("temperature,top_k", [(0.0, 0), (0.7, 0), (0.7, 1), (0.7, 2)])
def test_bounded_operator_text_excludes_task_done_and_action_rows(dynamic, temperature, top_k):
    scores = torch.tensor([[-float("inf"), 3.0, 2.0, 50.0, 60.0, 100.0, 70.0]])
    original = scores.clone()
    temperature = torch.tensor(temperature) if dynamic else temperature
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(31)
        candidates = [
            _text_candidates(
                scores,
                1,
                temperature,
                top_k,
                text_vocabulary_size=3,
                task_done_token_id=5,
                excluded_token_id=5,
            ).tolist()
            for _ in range(16)
        ]

    assert all(selected in (1, 2) and non_stop == 2 for selected, non_stop in candidates)
    torch.testing.assert_close(scores, original)


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("top_k", [0, 1, 2])
def test_bounded_text_sampling_does_not_hide_nonfinite_allowed_logits(dynamic, top_k):
    temperature = torch.tensor(0.7) if dynamic else 0.7
    for token_id in (1, 5):
        scores = torch.tensor([[0.0, 1.0, 2.0, 50.0, 60.0, 3.0, 70.0]])
        scores[0, token_id] = float("nan")
        with pytest.raises(RuntimeError, match="selected logits|sampling probabilities"):
            _text_candidates(scores, 1, temperature, top_k, text_vocabulary_size=3, task_done_token_id=5)


def test_top_k_is_applied_after_masking():
    scores = torch.tensor([[0.0, 3.0, 2.0, -float("inf")]]).expand(128, -1)
    selected = _select_token_index(scores, 0.7, top_k=1)
    assert selected.unique().tolist() == [1]
    oversized = _select_token_index(scores, 0.0, top_k=99)
    assert oversized.unique().tolist() == [1]


def test_top_k_one_matches_greedy_tie_breaking_without_rng():
    scores = torch.ones(64, 8)
    before = torch.random.get_rng_state().clone()

    selected = _select_token_index(scores, temperature=1.0, top_k=1)

    assert selected.tolist() == [0] * 64
    assert torch.equal(torch.random.get_rng_state(), before)


def test_text_top_k_one_matches_greedy_tie_breaking_without_rng():
    scores = torch.ones(1, 8)
    before = torch.random.get_rng_state().clone()

    greedy = _text_candidates(scores, stop_token_id=0, temperature=0.0, top_k=0)
    sampled_top_one = _text_candidates(scores, stop_token_id=0, temperature=1.0, top_k=1)

    assert greedy.tolist() == [0, 1]
    assert torch.equal(sampled_top_one, greedy)
    assert torch.equal(torch.random.get_rng_state(), before)


@pytest.mark.parametrize("top_k", [-1, True, 1.5])
def test_sampling_rejects_invalid_top_k(top_k):
    with pytest.raises(ValueError, match="top_k"):
        _select_token_index(torch.tensor([[1.0, 2.0]]), 0.3, top_k=top_k)


def test_sampling_rejects_nonfinite_probability_distribution():
    with pytest.raises(RuntimeError, match="finite"):
        _select_token_index(torch.tensor([[float("nan"), 1.0]]), 0.3)


@pytest.mark.parametrize(
    ("scores", "temperature", "top_k"),
    [
        ([float("nan"), 1.0], 0.0, 0),
        ([float("nan"), 1.0], 1.0, 1),
        ([-float("inf"), -float("inf")], 0.0, 0),
        ([-float("inf"), -float("inf")], 1.0, 2),
    ],
)
def test_all_selection_paths_reject_invalid_scores(scores, temperature, top_k):
    with pytest.raises(RuntimeError, match="selected logits|sampling probabilities"):
        _select_token_index(torch.tensor([scores]), temperature, top_k=top_k)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_dynamic_temperature_changes_replayed_sampling(device):
    scores = torch.tensor([[0.0, 1.0, 2.0]], device=device).expand(256, -1)
    temperature = torch.tensor(0.0, device=device)
    if device == "cuda":
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                _select_token_index(scores, temperature, 2)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = _select_token_index(scores, temperature, 2)

        def sample():
            graph.replay()
            return result.clone()
    else:

        def sample():
            return _select_token_index(scores, temperature, 2)

    assert (sample() == 2).all()
    temperature.fill_(5.0)
    sampled = sample()
    assert (sampled == 1).any() and (sampled == 2).any()
    assert (sampled >= 1).all()
    temperature.zero_()
    assert (sample() == 2).all()


def test_dynamic_text_candidates_exclude_stop_at_zero_and_nonzero_temperature():
    temperature = torch.tensor(0.0)
    scores = torch.tensor([[0.0, 4.0, 1.0]])
    assert _text_candidates(scores, 1, temperature, 0).tolist() == [1, 2]
    temperature.fill_(1.0)
    for _ in range(20):
        assert _text_candidates(scores, 1, temperature, 0)[1] != 1


@pytest.mark.parametrize("top_k", [0, 1, 2, 10])
def test_dynamic_greedy_preserves_argmax_tie_order(top_k):
    scores = torch.ones(1, 8)
    assert _select_token_index(scores, torch.tensor(0.0), top_k).item() == 0


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_dynamic_top_k_one_preserves_greedy_tie_order_and_rng(device):
    scores = torch.ones(64, 8, device=device)
    temperature = torch.tensor(1.0, device=device)
    get_rng_state = torch.random.get_rng_state if device == "cpu" else torch.cuda.get_rng_state
    if device == "cuda":
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            selected = _select_token_index(scores, temperature, top_k=1)

        def sample():
            graph.replay()
            return selected.clone()

    else:

        def sample():
            return _select_token_index(scores, temperature, top_k=1)

    before = get_rng_state().clone()
    selected = sample()
    assert selected.tolist() == [0] * 64
    assert torch.equal(get_rng_state(), before)


def test_dynamic_text_top_k_one_preserves_greedy_tie_order_and_rng():
    scores = torch.ones(1, 8)
    temperature = torch.tensor(1.0)
    before = torch.random.get_rng_state().clone()

    candidates = _text_candidates(scores, stop_token_id=0, temperature=temperature, top_k=1)

    assert candidates.tolist() == [0, 1]
    assert torch.equal(torch.random.get_rng_state(), before)


def test_runner_temperature_update_keeps_graph_input_storage_and_validates_pair():
    from ora.inference.trtllm.graph_runner import Qwen35XdofGraphRunner

    runner = Qwen35XdofGraphRunner.__new__(Qwen35XdofGraphRunner)
    runner._dynamic_temperatures = True
    runner._text_temperature = torch.tensor(0.1)
    runner._action_temperature = torch.tensor(1.0)
    pointers = (runner._text_temperature.data_ptr(), runner._action_temperature.data_ptr())
    runner.set_temperatures(text_temperature=0.0, action_temperature=0.5)
    assert (runner._text_temperature.data_ptr(), runner._action_temperature.data_ptr()) == pointers
    assert runner._text_temperature.item() == 0.0
    assert runner._action_temperature.item() == 0.5
    with pytest.raises(ValueError, match="temperature"):
        runner.set_temperatures(text_temperature=0.8, action_temperature=float("nan"))
    assert runner._text_temperature.item() == 0.0
    assert runner._action_temperature.item() == 0.5
