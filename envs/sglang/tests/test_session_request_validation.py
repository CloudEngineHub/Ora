"""Exercise admission and cancellation through the installed scheduler."""

from array import array
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch
from sglang.srt.disaggregation.utils import DisaggregationMode
from sglang.srt.managers.io_struct import AbortReq, SessionParams, TokenizedGenerateReqInput
from sglang.srt.managers.schedule_batch import (
    FINISH_ABORT,
    FINISH_LENGTH,
    Modality,
    MultimodalDataItem,
    MultimodalInputs,
    ReqKvInfo,
    ScheduleBatch,
)
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.session.session_controller import Session, SessionController
from sglang.srt.session.streaming_session import StreamingSession
from test_streaming_eviction import Cache


def tokenized(rid, count, *, keep=None, media=None, session_id="episode", priority=None):
    return TokenizedGenerateReqInput(
        rid=rid,
        input_text=None,
        input_ids=array("q", range(10, 10 + count)),
        input_embeds=None,
        mm_inputs=media,
        token_type_ids=None,
        sampling_params=SamplingParams(max_new_tokens=0),
        return_logprob=False,
        logprob_start_len=-1,
        top_logprobs_num=0,
        token_ids_logprob=None,
        stream=False,
        priority=priority,
        session_params=SessionParams(
            id=session_id,
            mrope_positions=[list(range(count))] * 3,
            evict_attention_to=keep,
        ),
    )


def image(offsets):
    return MultimodalInputs(
        mm_items=[MultimodalDataItem(modality=Modality.IMAGE, offsets=offsets, feature=torch.ones(1))]
    )


@pytest.fixture
def scheduler(request):
    """Use real intake/queue/abort methods with CPU allocation and output boundaries."""
    runtime = ExitStack()
    request.addfinalizer(runtime.close)
    runtime.enter_context(get_context().override_server_args(disable_overlap_schedule=True))
    runtime.enter_context(get_parallel().override(tp_rank=0, pp_rank=0))
    scheduler = object.__new__(Scheduler)
    cache = Cache()
    cache.finished = []
    cache.finish = lambda handle, outcome: cache.finished.append((handle, outcome))
    cache.cache_controller = None
    cache.supports_prefix_sharing = lambda: False
    cache.session = StreamingSession(cache)
    cache.claim_kv_row = cache.session.try_cache_finished_req
    cache.supports_mamba = lambda: True
    cache.token_to_kv_pool_allocator = SimpleNamespace(page_size=4)

    def release_state(req, *, checkpointed):
        assert not checkpointed
        cache.req_to_token_pool.mamba_allocator.free(req.kv.mamba_pool_idx.unsqueeze(-1))
        req.kv.mamba_pool_idx = None

    cache.on_release = release_state
    cache.release_session = cache.session.release_session
    cache.release_radix_session = lambda session_id: None
    scheduler.tree_cache = cache
    scheduler.session_controller = SessionController(cache)
    scheduler.session_controller.sessions["episode"] = Session(128, "episode", streaming=True, attention_eviction=True)
    scheduler.enable_session_radix_cache = False
    scheduler.disaggregation_mode = DisaggregationMode.NULL
    scheduler.model_config = SimpleNamespace(vocab_size=128, hf_eos_token_id=None)
    scheduler.tokenizer = None
    scheduler.metrics_reporter = SimpleNamespace(enable_metrics=False)
    scheduler.kv_events_publisher = SimpleNamespace(enable_kv_cache_events=False)
    scheduler.dllm_config = None
    scheduler.spec_algorithm = SimpleNamespace(
        is_dflash_family=lambda: False, is_uno=lambda: False, is_none=lambda: True
    )
    scheduler._get_multimodal_inputs = lambda media: media
    scheduler.pad_input_ids_func = None
    scheduler._mm_processor = None
    scheduler.max_req_input_len = 128
    scheduler.max_req_len = 128
    scheduler.max_new_tokens_limit = None
    scheduler.max_total_num_tokens = 128
    scheduler.kv_shard_widening = 1
    scheduler.page_size = 4
    scheduler.sliding_window_size = None
    scheduler.chunked_prefill_size = 16
    scheduler.token_to_kv_pool_allocator = SimpleNamespace(
        max_new_tokens_for_memory=lambda input_len, requested, **kwargs: requested
    )
    scheduler.grammar_manager = SimpleNamespace(
        process_req_with_grammar=lambda req: False, abort_requests=lambda req: None
    )
    scheduler.enable_priority_scheduling = False
    scheduler.abort_on_priority_when_disabled = False
    scheduler.max_queued_requests = None
    scheduler.enable_hicache_storage = False
    scheduler.enable_lmcache = False
    scheduler.waiting_queue = []
    scheduler.processed_tokens_counter = 0
    scheduler.outputs = []
    scheduler.output_streamer = SimpleNamespace(
        stream_output=lambda reqs, return_logprob: scheduler.outputs.extend(reqs)
    )
    scheduler.send_abort_output = lambda abort, req: scheduler.outputs.append(abort)
    scheduler.beam_coordinator = SimpleNamespace(retire_group=lambda req: None)
    scheduler.chunked_req = None
    scheduler.mm_receiver = None
    scheduler.running_batch = ScheduleBatch(reqs=[], device="cpu")
    scheduler.last_batch = None
    scheduler.enable_continuous_input_polling = False
    return scheduler


def finish(scheduler, req):
    """Supply a consumed CPU KV record to the actual completion boundary."""
    streaming = scheduler.tree_cache.session
    req.refresh_fill_ids()
    if req.session.session_id in streaming.slots:
        if streaming.borrowed_slot(req) is None:
            streaming.try_match_prefix(MatchPrefixParams(key=list(req.origin_input_ids), req=req))
    else:
        req.kv = ReqKvInfo(req_pool_idx=7, mamba_pool_idx=torch.tensor(2))
        streaming.take(req)
    req.kv.kv_committed_len = req.kv.kv_allocated_len = len(req.origin_input_ids)
    req.finished_len = 0
    req.finished_reason = FINISH_LENGTH(0)
    assert streaming.try_cache_finished_req(req)


@pytest.mark.parametrize("with_history", [False, True])
def test_queued_cancellation_releases_only_unconsumed_reservation(scheduler, with_history):
    session = scheduler.session_controller.get("episode")
    if with_history:
        scheduler.handle_generate_request(tokenized("first", 5))
        finish(scheduler, scheduler.waiting_queue.pop())
    state = session.eviction_state
    history = state.input_ids, state.positions, state.physical_tokens, state.committed_len
    scheduler.handle_generate_request(tokenized("cancel", 2))
    cancelled = scheduler.waiting_queue[0]
    assert state._active is cancelled.eviction_request
    scheduler.abort_request(AbortReq(rid="cancel"))
    assert not scheduler.waiting_queue
    assert not session._inflight
    assert state._active is None
    assert session._inflight_req is None
    assert not state.failed
    assert (state.input_ids, state.positions, state.physical_tokens, state.committed_len) == history
    assert not scheduler.tree_cache.freed_pages
    assert not scheduler.tree_cache.freed_states
    scheduler.handle_generate_request(tokenized("retry", 2))
    retry = scheduler.waiting_queue[0]
    assert state._active is retry.eviction_request
    assert retry.eviction_request.physical_start == history[2]
    finish(scheduler, retry)


def test_queued_cancellation_after_prefix_borrow_discards_history_through_abort_path(scheduler):
    session = scheduler.session_controller.get("episode")
    scheduler.handle_generate_request(tokenized("first", 5))
    finish(scheduler, scheduler.waiting_queue.pop())
    scheduler.handle_generate_request(tokenized("cancel", 2))
    [req] = scheduler.waiting_queue
    scheduler.tree_cache.session.try_match_prefix(MatchPrefixParams(key=list(req.origin_input_ids), req=req))
    assert req.kv.holds_mamba
    scheduler.abort_request(AbortReq(rid="cancel"))
    assert not scheduler.waiting_queue
    assert isinstance(req.finished_reason, FINISH_ABORT)
    assert not session._inflight
    assert session.eviction_state._active is None
    assert session.eviction_state.failed
    assert session.eviction_state.physical_tokens == 5
    assert "episode" not in scheduler.tree_cache.session.slots
    assert scheduler.tree_cache.freed_states == [2]
    assert scheduler.tree_cache.freed_rows == [7]


def test_direct_sampling_rejection_releases_admitted_session_reservation(scheduler):
    session = scheduler.session_controller.get("episode")
    scheduler.handle_generate_request(tokenized("bad-mask", 5))
    req = scheduler.waiting_queue.pop()
    scheduler._reject_sampling_mask_request(req, "invalid sampling mask")
    assert not session._inflight
    assert session.eviction_state._active is None
    assert not session.eviction_state.failed
    assert scheduler.outputs == [req]
    assert isinstance(req.finished_reason, FINISH_ABORT)
    assert req.finished_reason.status_code == 400


@pytest.mark.parametrize("rejection", ["queue_limit", "priority"])
def test_rejected_concurrent_request_and_close_preserve_active_owner(scheduler, rejection):
    session = scheduler.session_controller.get("episode")
    scheduler.handle_generate_request(tokenized("owner", 5))
    owner = scheduler.waiting_queue.pop()
    owner.kv = ReqKvInfo(req_pool_idx=7, mamba_pool_idx=torch.tensor(2), kv_committed_len=3, kv_allocated_len=5)
    scheduler.tree_cache.session.take(owner)
    scheduler.running_batch.reqs = [owner]
    if rejection == "queue_limit":
        scheduler.max_queued_requests = 0
    else:
        scheduler.abort_on_priority_when_disabled = True
    scheduler.handle_generate_request(tokenized("rejected", 2, priority=1 if rejection == "priority" else None))
    assert not scheduler.waiting_queue
    assert session._inflight
    assert session._inflight_req is owner
    assert session.eviction_state._active is owner.eviction_request
    assert not session.eviction_state.failed
    scheduler.session_controller._close("episode")
    assert session.close_on_finish
    assert scheduler.session_controller.get("episode") is session
    assert scheduler.tree_cache.session.slots["episode"].kv is owner.kv
    assert not scheduler.tree_cache.freed_pages
    assert not scheduler.tree_cache.freed_states
    finish(scheduler, owner)
    scheduler.session_controller._close("episode")
    assert scheduler.session_controller.get("episode") is None
    assert scheduler.tree_cache.freed_states == [2]
    assert scheduler.tree_cache.freed_rows == [7]


@pytest.mark.parametrize("has_slot", [False, True])
def test_preaborted_owner_detaches_before_any_session_slot_is_lent(scheduler, has_slot):
    session = scheduler.session_controller.get("episode")
    if has_slot:
        scheduler.handle_generate_request(tokenized("first", 5))
        finish(scheduler, scheduler.waiting_queue.pop())
    scheduler.handle_generate_request(tokenized("rejected", 2))
    req = scheduler.waiting_queue.pop()
    req.set_finish_with_abort("invalid request")
    assert scheduler.tree_cache.session.find_active_slot(req) is None
    assert req.session is None
    assert not session._inflight
    assert session.eviction_state._active is None
    assert not session.eviction_state.failed
    assert not scheduler.tree_cache.freed_states


@pytest.mark.parametrize(
    ("media_route", "keep", "valid"),
    [
        *[("new", keep, keep not in (2, 3)) for keep in range(6)],
        *[("inherited", keep, keep not in (2, 3)) for keep in range(8)],
        *[("both", keep, keep not in (2, 3, 7, 8)) for keep in range(11)],
    ],
)
def test_resolved_media_cut_is_validated_before_queue_or_history_changes(scheduler, media_route, keep, valid):
    session = scheduler.session_controller.get("episode")
    inherited = None
    if media_route != "new":
        inherited = image([(1, 3)])
        scheduler.handle_generate_request(tokenized("history", 5, media=inherited))
        finish(scheduler, scheduler.waiting_queue.pop())
    current = image([(1, 3)]) if media_route != "inherited" else None
    count = 2 if media_route == "inherited" else 5
    state = session.eviction_state
    history = state.input_ids, state.positions, state.physical_tokens, state.committed_len
    scheduler.handle_generate_request(tokenized("cut", count, keep=keep, media=current))
    assert (state.input_ids, state.positions, state.physical_tokens, state.committed_len) == history
    assert not scheduler.tree_cache.freed_pages
    assert not scheduler.tree_cache.freed_states
    if current is not None and media_route == "both":
        assert current.mm_items[0].offsets == [(6, 8)]
    if not valid:
        assert not scheduler.waiting_queue
        [rejected] = scheduler.outputs
        assert isinstance(rejected.finished_reason, FINISH_ABORT)
        assert rejected.finished_reason.status_code == 400
        assert "split a multimodal item" in rejected.finished_reason.message
        assert state._active is None
        assert not state.failed
        assert not session._inflight
        if inherited is not None:
            assert inherited.mm_items[0].feature is not None
            assert inherited.mm_items[0].offsets == [(1, 3)]
        if current is not None:
            assert current.mm_items[0].feature is None
        scheduler.handle_generate_request(tokenized("valid-retry", 1))
        assert len(scheduler.waiting_queue) == 1
        return
    assert not scheduler.outputs
    [req] = scheduler.waiting_queue
    all_items = list(req.multimodal_inputs.mm_items)
    expected_kept = [item for item in all_items if item.offsets[-1][1] < keep]
    finish(scheduler, req)
    assert req.multimodal_inputs.mm_items == expected_kept
    assert state.committed_len == keep
    assert state.physical_tokens == history[2] + count
    for item in all_items:
        assert (item.feature is not None) == (item in expected_kept)


@pytest.mark.parametrize("offsets", [None, [], [(-1, 2)], [(1, 5)], [(3, 2)], [(1, 1), (3, 3)]])
def test_missing_invalid_or_disjoint_media_offsets_abort_before_execution(scheduler, offsets):
    session = scheduler.session_controller.get("episode")
    scheduler.handle_generate_request(tokenized("bad-offsets", 5, keep=2, media=image(offsets)))
    assert not scheduler.waiting_queue
    [req] = scheduler.outputs
    assert isinstance(req.finished_reason, FINISH_ABORT)
    assert session.eviction_state.physical_tokens == 0
    assert session.eviction_state._active is None
    assert not session.eviction_state.failed
    assert not scheduler.tree_cache.freed_pages
    assert not scheduler.tree_cache.freed_states
