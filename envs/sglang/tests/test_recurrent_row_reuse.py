"""Exercise real request-row allocation after all attention rows are evicted."""

from types import SimpleNamespace

import pytest
import torch
from sglang.srt.managers.schedule_batch import ReqKvInfo
from sglang.srt.mem_cache import memory_pool


@pytest.mark.parametrize("state", ["attention", "recurrent", "empty", "uncleared"])
def test_existing_row_requires_attention_or_initialized_recurrent_state(state):
    pool = memory_pool.ReqToTokenPool(2, 16, "cpu", False)
    req = SimpleNamespace(kv=ReqKvInfo())
    [row] = pool.alloc([req])
    generation = pool.req_generation.clone()
    if state == "attention":
        req.kv.kv_allocated_len = 3
    elif state in ("recurrent", "uncleared"):
        req.kv.mamba_pool_idx = torch.tensor(7)
        req.kv.mamba_needs_clear = state == "uncleared"
    if state in ("empty", "uncleared"):
        with pytest.raises(AssertionError, match="a reused row"):
            pool.alloc([req])
    else:
        assert pool.alloc([req]) == [row]
    assert pool.available_size() == 1
    torch.testing.assert_close(pool.req_generation, generation)
    pool.free(req)
    assert pool.available_size() == 2


def test_hybrid_allocation_reuses_state_without_allocating_or_clearing_it(monkeypatch):
    pool = object.__new__(memory_pool.HybridReqToTokenPool)
    memory_pool.ReqToTokenPool.__init__(pool, 2, 16, "cpu", False)
    pool.mamba_pool = SimpleNamespace(replayssm_spec_write_pos=None)
    pool.enable_mamba_extra_buffer = False
    pool.req_index_to_mamba_index_mapping = torch.zeros((3,), dtype=torch.int32)

    def forbidden_alloc(*args):
        raise AssertionError("A retained recurrent state must not be reallocated.")

    pool.mamba_allocator = SimpleNamespace(alloc=forbidden_alloc)
    monkeypatch.setattr(memory_pool, "async_h2d", lambda values, *, dtype, device: torch.tensor(values, dtype=dtype))
    [row] = pool.alloc_rows(1)
    req = SimpleNamespace(kv=ReqKvInfo(req_pool_idx=row, mamba_pool_idx=torch.tensor(7)))
    assert pool.alloc([req]) == [row]
    assert pool.req_index_to_mamba_index_mapping[row].item() == 7
    assert not req.kv.mamba_needs_clear
    assert pool.available_size() == 1
