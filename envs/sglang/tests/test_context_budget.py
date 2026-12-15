"""The pinned scheduler must admit the complete logical episode token budget."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from sglang.srt.managers import tp_worker
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.utils import validate_input_length
from sglang.srt.sampling.sampling_params import SamplingParams

from ora.rl.rollout.sglang_serving import SglangServingCfg


def scheduler_for(cfg, monkeypatch):
    settings = cfg.engine_settings(Path("/unused-checkpoint"))
    runner = SimpleNamespace(
        effective_logical_max_total_num_tokens=cfg.max_total_tokens,
        logical_max_total_num_tokens=cfg.max_total_tokens,
        token_to_kv_pool_allocator=None,
        max_running_requests=cfg.max_running_requests,
        forward_stream=None,
        req_to_token_pool=SimpleNamespace(size=cfg.max_running_requests, max_context_len=settings["context_length"]),
        token_to_kv_pool=SimpleNamespace(size=cfg.max_total_tokens),
    )
    worker = SimpleNamespace(
        model_runner=runner,
        model_config=SimpleNamespace(context_len=settings["context_length"]),
        dllm_algorithm=None,
        random_seed=cfg.random_seed,
        device="cpu",
    )
    monkeypatch.setattr(
        tp_worker,
        "get_schedule",
        lambda: SimpleNamespace(max_prefill_tokens=cfg.chunked_prefill_size, max_queued_requests=None),
    )
    # TP1 uses one KV shard. No GPU allocations are needed for these admission checks.
    monkeypatch.setattr(tp_worker, "page_interleave_shard_size", lambda allocator: 1)
    info = tp_worker.TpModelWorker.get_worker_info(worker)
    scheduler = object.__new__(Scheduler)
    scheduler.max_req_len = info[4]
    scheduler.max_req_input_len = info[5]
    scheduler.max_new_tokens_limit = None
    scheduler.max_total_num_tokens = cfg.max_total_tokens
    scheduler.kv_shard_widening = 1
    scheduler.page_size = 1
    scheduler.sliding_window_size = None
    scheduler.chunked_prefill_size = cfg.chunked_prefill_size
    # The pool is larger than one context; isolate the upstream context admission rules.
    scheduler.token_to_kv_pool_allocator = SimpleNamespace(
        max_new_tokens_for_memory=lambda input_len, max_new_tokens, **kwargs: max_new_tokens
    )
    return scheduler


@pytest.mark.parametrize("pool_capacity", [16_391, 262_144])
@pytest.mark.parametrize("remaining", [8, 64, 512, 2049])
def test_text_generation_retains_its_requested_budget_near_context_limit(monkeypatch, remaining, pool_capacity):
    cfg = SglangServingCfg(max_total_tokens=pool_capacity)
    scheduler = scheduler_for(cfg, monkeypatch)
    prompt_length = cfg.max_context_tokens - remaining
    requested = min(2048, remaining - 1)
    request = Req(
        "boundary-text",
        None,
        [1] * prompt_length,
        SamplingParams(max_new_tokens=requested),
        vocab_size=32,
    )
    assert validate_input_length(request, scheduler.max_req_input_len, False) is None
    scheduler.init_req_max_new_tokens(request)
    assert request.sampling_params.max_new_tokens == requested


@pytest.mark.parametrize("pool_capacity", [16_391, 262_144])
def test_full_context_final_token_flush_is_admitted(monkeypatch, pool_capacity):
    cfg = SglangServingCfg(max_total_tokens=pool_capacity)
    scheduler = scheduler_for(cfg, monkeypatch)
    request = Req(
        "boundary-flush",
        None,
        [1] * cfg.max_context_tokens,
        SamplingParams(max_new_tokens=0),
        vocab_size=32,
    )
    assert validate_input_length(request, scheduler.max_req_input_len, False) is None
    scheduler.init_req_max_new_tokens(request)
    assert request.sampling_params.max_new_tokens == 0
