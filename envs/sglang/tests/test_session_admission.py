"""Pass eviction requests through the real scheduler request construction."""

from array import array
from types import SimpleNamespace

import pytest
from sglang.srt.managers.io_struct import SessionParams, TokenizedGenerateReqInput
from sglang.srt.mem_cache.common import touch_waiting_prefix
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.session.session_controller import Session


@pytest.mark.parametrize("keep", [0, 2])
def test_session_request_remains_compatible_with_scheduler_token_arrays(keep):
    session = Session(1000, "episode", streaming=True, attention_eviction=True)
    previous = session.eviction_state.prepare([10, 11], [[0, 1]] * 3, evict_to=keep, prefill_only=True)
    session.eviction_state.finish(previous, input_ids=[10, 11], output_ids=[], consumed_len=2)
    tokenized = TokenizedGenerateReqInput(
        rid="next-turn",
        input_text=None,
        input_ids=array("q", [20, 21]),
        input_embeds=None,
        mm_inputs=None,
        token_type_ids=None,
        sampling_params=SamplingParams(max_new_tokens=2),
        return_logprob=False,
        logprob_start_len=-1,
        top_logprobs_num=0,
        token_ids_logprob=None,
        stream=False,
        session_params=SessionParams(id="episode", mrope_positions=[[keep, keep + 1]] * 3),
    )
    req = session.create_req(tokenized, tokenizer=None, vocab_size=1000)
    req.output_ids.append(22)
    req.refresh_fill_ids()
    expected = [10, 11][:keep] + [20, 21, 22]
    assert list(req.full_untruncated_fill_ids) == expected
    touched = []
    cache = SimpleNamespace(swa_reprefill_tail_tokens=lambda req: 0, touch_prefix=touched.append)
    touch_waiting_prefix(req, cache)
    assert list(touched[0]) == expected
    assert req.eviction_request.physical_start == 2
