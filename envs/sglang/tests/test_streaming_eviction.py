"""Exercise the patched cache ownership with real CPU request records."""

from array import array
from types import MethodType, SimpleNamespace

import pytest
import torch
from sglang.srt.managers.schedule_batch import FINISH_ABORT, Req, ReqKvInfo
from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.session.session_controller import Session
from sglang.srt.session.streaming_session import StreamingSession


class Cache:
    page_size = 4

    def __init__(self):
        self.freed_pages = set()
        self.freed_states = []
        self.freed_rows = []
        self.req_to_token_pool = SimpleNamespace(
            free=self.free_row,
            mamba_allocator=SimpleNamespace(free=lambda indices: self.freed_states.extend(indices.tolist())),
        )

    def free_row(self, slot):
        self.freed_rows.append(slot.kv.req_pool_idx)
        slot.kv.req_pool_idx = None

    def unlock(self, lock):
        assert lock is None

    def free_kv_row(self, kv, segments):
        for start, end in segments:
            if start == end:
                continue
            for page in range(start // self.page_size, (end + self.page_size - 1) // self.page_size):
                assert page not in self.freed_pages, "An attention page was freed twice."
                self.freed_pages.add(page)

    def checkpoint_into_tree(self, *args, **kwargs):
        raise AssertionError("Private recurrent history must not publish a prefix.")


def request(session, *, length=9, keep=0):
    tokens = list(range(length))
    eviction = session.eviction_state.prepare(tokens, [tokens] * 3, evict_to=keep, prefill_only=True)
    req = SimpleNamespace(
        rid="test",
        session=session,
        eviction_request=eviction,
        origin_input_ids=array("q", tokens),
        origin_input_ids_unpadded=array("q", tokens),
        full_untruncated_fill_ids=array("q", tokens),
        output_ids=array("q"),
        finished_len=0,
        finished_reason=None,
        to_finish=None,
        kv=ReqKvInfo(
            req_pool_idx=7,
            kv_allocated_len=length,
            kv_committed_len=length,
            mamba_pool_idx=torch.tensor(2),
        ),
        lock=None,
        multimodal_inputs=None,
        swa_branching_seqlen=None,
        release_mm_inputs_on_abort=lambda: None,
    )
    req.detach_kv = MethodType(Req.detach_kv, req)
    session._inflight = True
    session._inflight_req = req
    return req


@pytest.mark.parametrize("keep", [0, 1, 3, 4, 5, 8, 9])
def test_page_tail_eviction_retains_state_until_session_close(keep):
    cache = Cache()
    streaming = StreamingSession(cache)
    session = Session(1000, "episode", streaming=True, attention_eviction=True)
    req = request(session, keep=keep)
    record = req.kv
    streaming.take(req)
    assert streaming.try_checkpoint(req, up_to=9)
    assert streaming.try_cache_finished_req(req)
    assert req.kv is not record
    assert streaming.slots["episode"].kv is record
    assert record.kv_committed_len == keep
    assert record.kv_allocated_len == keep
    assert record.mamba_pool_idx.item() == 2
    assert not cache.freed_states
    assert not cache.freed_rows
    assert session.eviction_state.physical_tokens == 9
    assert set(cache.freed_pages) == set(range((keep + 3) // 4, 3))
    streaming.release_session("episode")
    assert cache.freed_pages == {0, 1, 2}
    assert cache.freed_states == [2]
    assert cache.freed_rows == [7]


def test_zero_attention_prefix_lends_same_recurrent_slot():
    cache = Cache()
    streaming = StreamingSession(cache)
    session = Session(1000, "episode", streaming=True, attention_eviction=True)
    first = request(session, keep=0)
    streaming.take(first)
    streaming.try_cache_finished_req(first)
    slot = streaming.slots["episode"]
    next_req = request(session, length=1, keep=None)
    next_req.kv = ReqKvInfo()
    match = streaming.try_match_prefix(MatchPrefixParams(key=[], req=next_req))
    assert match.device_prefix_len == 0
    assert next_req.kv is slot.kv
    assert next_req.kv.mamba_pool_idx.item() == 2
    assert next_req.eviction_request.physical_start == 9


def test_aborted_consumed_request_invalidates_session():
    cache = Cache()
    streaming = StreamingSession(cache)
    session = Session(1000, "episode", streaming=True, attention_eviction=True)
    req = request(session)
    streaming.take(req)
    req.finished_reason = FINISH_ABORT("cancelled")
    assert not streaming.try_cache_finished_req(req)
    assert "episode" not in streaming.slots
    assert session.eviction_state.failed
    assert not session._inflight
    with pytest.raises(ValueError, match="failed"):
        session.eviction_state.prepare([10], [[0]] * 3, evict_to=None, prefill_only=True)


def test_rejected_concurrent_request_does_not_abort_active_history():
    cache = Cache()
    streaming = StreamingSession(cache)
    session = Session(1000, "episode", streaming=True, attention_eviction=True)
    active = request(session)
    streaming.take(active)
    rejected = SimpleNamespace(
        session=session,
        eviction_request=None,
        to_finish=FINISH_ABORT("already active"),
        release_mm_inputs_on_abort=lambda: None,
    )
    assert streaming.find_active_slot(rejected) is None
    assert rejected.session is None
    assert session._inflight
    assert not session.eviction_state.failed
    assert streaming.try_cache_finished_req(active)


def test_chunked_prefill_reuses_consumed_prefix_without_rewinding_state():
    cache = Cache()
    streaming = StreamingSession(cache)
    session = Session(1000, "episode", streaming=True, attention_eviction=True)
    req = request(session, length=9, keep=0)
    req.kv.kv_committed_len = req.kv.kv_allocated_len = 4
    streaming.take(req)
    assert session.eviction_state.committed_len == 0
    matched = streaming.try_match_prefix(MatchPrefixParams(key=list(range(8)), req=req))
    assert matched.device_prefix_len == 4
    assert req.kv.mamba_pool_idx.item() == 2
    req.kv.kv_committed_len = req.kv.kv_allocated_len = 9
    assert streaming.try_cache_finished_req(req)
    assert session.eviction_state.physical_tokens == 9
    assert session.eviction_state.committed_len == 0


def test_prefix_match_cannot_rewind_a_partially_consumed_request():
    streaming = StreamingSession(Cache())
    session = Session(1000, "episode", streaming=True, attention_eviction=True)
    req = request(session, length=9)
    req.kv.kv_committed_len = req.kv.kv_allocated_len = 4
    streaming.take(req)
    with pytest.raises(RuntimeError, match="cannot rewind"):
        streaming.try_match_prefix(MatchPrefixParams(key=list(range(3)), req=req))
