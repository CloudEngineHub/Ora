"""Termination and minimum-length masking share the request's stop membership."""

from types import SimpleNamespace

import msgspec
import pytest
from sglang.srt.managers.req import Req
from sglang.srt.sampling.penalties import _stop_token_ids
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
def test_minimum_length_and_termination_use_the_same_stop_set(explicit):
    req = request(1, explicit=explicit, min_new_tokens=2)
    stop_ids = set(_stop_token_ids(req, 16))
    assert stop_ids == ({3} if explicit else {3, 4, 5, 6})
    for token in range(16):
        finished = request(token, explicit=explicit)._check_token_based_finish([token])
        assert finished == (token in stop_ids)
