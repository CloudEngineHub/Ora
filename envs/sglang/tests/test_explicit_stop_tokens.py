"""Termination and minimum-length masking share the request's stop membership."""

from types import SimpleNamespace

import msgspec
import pytest
import torch
from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.sampling.penaltylib.min_new_tokens import BatchedMinNewTokensPenalizer
from sglang.srt.sampling.penaltylib.orchestrator import BatchedPenalizerOrchestrator
from sglang.srt.sampling.sampling_params import SamplingParams


def request(token, *, explicit, min_new_tokens=0, ignore_eos=False):
    req = Req(
        rid="stop-membership",
        origin_input_text=None,
        origin_input_ids=[1, 2],
        sampling_params=SamplingParams(
            stop_token_ids={3},
            stop_token_ids_only=explicit,
            min_new_tokens=min_new_tokens,
            max_new_tokens=4,
            ignore_eos=ignore_eos,
        ),
        eos_token_ids={4},
        vocab_size=16,
    )
    req.tokenizer = SimpleNamespace(eos_token_id=5, additional_stop_token_ids={6})
    req.output_ids.append(token)
    return req


@pytest.mark.parametrize("token", [3, 4, 5, 6])
def test_default_termination_keeps_config_and_tokenizer_stops(token):
    req = request(token, explicit=False)
    assert req._check_token_based_finish([token])
    assert req.finished_len == 1


@pytest.mark.parametrize("token", [4, 5, 6])
def test_explicit_termination_preserves_non_protocol_eos(token):
    req = request(token, explicit=True)
    assert not req._check_token_based_finish([token])
    assert req.finished_reason is None


def test_explicit_termination_still_consumes_its_declared_terminal():
    req = request(3, explicit=True)
    assert req._check_token_based_finish([3])
    assert req.finished_len == 1


@pytest.mark.parametrize("kwargs", [{"ignore_eos": True, "stop_token_ids": {3}}, {"stop_token_ids": None}])
def test_conflicting_or_missing_stop_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError, match="requires explicit"):
        SamplingParams(stop_token_ids_only=True, **kwargs)


def test_explicit_mode_survives_sampling_metadata_roundtrip():
    params = SamplingParams(stop_token_ids_only=True, stop_token_ids={3})
    restored = msgspec.json.decode(msgspec.json.encode(params), type=SamplingParams)
    assert restored.stop_token_ids_only is True
    assert restored.stop_token_ids == {3}


@pytest.mark.parametrize("explicit", [False, True])
def test_positive_minimum_masks_exactly_the_tokens_that_terminate(explicit):
    req = request(1, explicit=explicit, min_new_tokens=2)
    batch = ScheduleBatch(reqs=[req], device="cpu")
    with BatchedPenalizerOrchestrator(
        vocab_size=16, batch=batch, penalizers={BatchedMinNewTokensPenalizer}
    ) as penalties:
        assert penalties.is_required
        original = torch.arange(16, dtype=torch.float32).unsqueeze(0) / 10
        expected_stops = {3} if explicit else {3, 4, 5, 6}
        expected = original.clone()
        expected[0, sorted(expected_stops)] = -torch.inf
        for generated in range(3):
            actual = original.clone()
            penalties.apply(actual)
            torch.testing.assert_close(actual, expected if generated < 2 else original)
            penalties.cumulate_output_tokens(torch.tensor([1]))

        for token in range(16):
            finished = request(token, explicit=explicit)._check_token_based_finish([token])
            assert finished == (token in expected_stops)
    assert not torch.cuda.is_initialized()


def test_mixed_stop_modes_keep_independent_masks_and_minimum_lengths():
    batch = ScheduleBatch(
        reqs=[
            request(1, explicit=True, min_new_tokens=1),
            request(1, explicit=False, min_new_tokens=2),
        ],
        device="cpu",
    )
    with BatchedPenalizerOrchestrator(
        vocab_size=16, batch=batch, penalizers={BatchedMinNewTokensPenalizer}
    ) as penalties:
        expected = torch.zeros(2, 16)
        expected[0, 3] = -torch.inf
        expected[1, [3, 4, 5, 6]] = -torch.inf
        actual = torch.zeros_like(expected)
        penalties.apply(actual)
        torch.testing.assert_close(actual, expected)
        penalties.cumulate_output_tokens(torch.tensor([1, 1]))
        actual.zero_()
        penalties.apply(actual)
        expected[0].zero_()
        torch.testing.assert_close(actual, expected)
    assert not torch.cuda.is_initialized()


def test_default_ignore_eos_retains_minimum_length_masking_and_disables_finishing():
    req = request(4, explicit=False, min_new_tokens=1, ignore_eos=True)
    batch = ScheduleBatch(reqs=[req], device="cpu")
    with BatchedPenalizerOrchestrator(
        vocab_size=16, batch=batch, penalizers={BatchedMinNewTokensPenalizer}
    ) as penalties:
        actual = torch.zeros(1, 16)
        penalties.apply(actual)
        expected = torch.zeros_like(actual)
        expected[0, [3, 4, 5, 6]] = -torch.inf
        torch.testing.assert_close(actual, expected)
        assert not req._check_token_based_finish([4])
