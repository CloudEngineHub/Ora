"""Streaming continuations must make progress when sessions own every row."""

from types import SimpleNamespace

import pytest
from sglang.srt.managers import scheduler as scheduler_module
from sglang.srt.managers.schedule_batch import Req, ReqKvInfo, ScheduleBatch
from sglang.srt.managers.schedule_policy import AddReqResult
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.session.session_controller import Session
from sglang.srt.session.streaming_session import SessionSlot, StreamingSession


class Admitted(Exception):
    pass


@pytest.mark.parametrize("new_request_first", [False, True])
@pytest.mark.parametrize("retained_tokens", [0, 8])
@pytest.mark.parametrize("previously_full", [False, True])
def test_full_pool_admits_continuation(new_request_first, retained_tokens, previously_full, monkeypatch):
    scheduler = object.__new__(scheduler_module.Scheduler)
    scheduler.req_to_token_pool = ReqToTokenPool(2, 32, "cpu", False)
    scheduler.tree_cache = SimpleNamespace(buffer_pipeline=None)
    scheduler.tree_cache.session = StreamingSession(scheduler.tree_cache)
    for index in range(2):
        kv = ReqKvInfo(kv_committed_len=retained_tokens, kv_allocated_len=retained_tokens)
        [kv.req_pool_idx] = scheduler.req_to_token_pool.alloc_rows(1)
        scheduler.tree_cache.session.slots[f"session-{index}"] = SessionSlot(kv=kv)
    assert scheduler.req_to_token_pool.available_size() == 0

    def request(name, session=None):
        req = Req(name, None, [1, 2], SamplingParams(max_new_tokens=0), vocab_size=16)
        req.session = session
        req.init_next_round_input = lambda cache: None
        return req

    continuing = request("flush", Session(32, "session-0", streaming=True))
    fresh = request("new")
    scheduler.waiting_queue = [fresh, continuing] if new_request_first else [continuing]
    scheduler.running_batch = ScheduleBatch(reqs=[], device="cpu", batch_is_full=previously_full)
    scheduler.grammar_manager = SimpleNamespace(has_waiting_grammars=lambda: False)
    scheduler.beam_coordinator = SimpleNamespace(pending_member_rows=lambda batch: 0)
    scheduler.policy = SimpleNamespace(calc_priority=lambda *args, **kwargs: None)
    scheduler.tp_worker = SimpleNamespace(model_runner=SimpleNamespace(attn_backend=SimpleNamespace()))
    scheduler.new_token_ratio_tracker = SimpleNamespace(current=1.0)
    scheduler.token_to_kv_pool_allocator = None
    scheduler.enable_priority_preemption = False
    scheduler.is_hybrid_swa = False
    scheduler.is_mixed_chunk = False
    scheduler.enable_lora = False
    scheduler.enable_hicache_storage = False
    scheduler.enable_lmcache = False
    scheduler.chunked_req = None
    scheduler.min_free_slots_delayer = None
    scheduler.dllm_config = None
    scheduler.truncation_align_size = None
    scheduler.processed_tokens_counter = 0
    scheduler.chunked_prefill_size = 256
    scheduler.page_size = 1
    scheduler.max_prefill_tokens = 256
    scheduler.max_prefill_bs = 2
    scheduler.max_running_requests = 2
    scheduler.priority_scheduling_preemption_threshold = 0

    class Adder:
        def __init__(self, *args, **kwargs):
            self.can_run_list = []

        def budget_state(self):
            return AddReqResult.CONTINUE

        def add_one_req(self, req, **kwargs):
            assert req is continuing, "A new request cannot allocate from the full pool."
            raise Admitted

    scheduler.get_prefill_adder_class = lambda: Adder
    monkeypatch.setattr(scheduler_module, "get_parallel", lambda: SimpleNamespace(pp_max_micro_batch_size=2))
    monkeypatch.setattr(scheduler_module, "get_schedule", lambda: SimpleNamespace(prefill_max_requests=None))
    monkeypatch.setattr(scheduler_module, "TEST_RETRACT", False)
    with pytest.raises(Admitted):
        scheduler._get_new_batch_prefill_raw(None, scheduler.running_batch)
    assert scheduler.req_to_token_pool.available_size() == 0


def test_borrowed_rows_do_not_expand_compute_capacity(monkeypatch):
    scheduler = object.__new__(scheduler_module.Scheduler)
    scheduler.req_to_token_pool = SimpleNamespace(available_size=lambda: 0)
    scheduler.running_batch = ScheduleBatch(reqs=[], device="cpu")
    scheduler.beam_coordinator = SimpleNamespace(pending_member_rows=lambda batch: 0)
    monkeypatch.setattr(scheduler_module, "get_parallel", lambda: SimpleNamespace(pp_max_micro_batch_size=2))
    assert scheduler.get_num_allocatable_reqs(0, num_held_rows=2) == 2
    assert scheduler.get_num_allocatable_reqs(1, num_held_rows=2) == 1
    assert scheduler.get_num_allocatable_reqs(2, num_held_rows=2) == 0
