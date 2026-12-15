"""Verification captures retain their cuBLAS workspace when other captures are destroyed."""

import gc
import weakref
from collections import OrderedDict
from types import MethodType, SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from ora.inference.trtllm.dflash import (
    DFlashDrafter,
    DFlashDrafterConfig,
    DFlashDrafterWeights,
    DFlashVerifyGraph,
)

pytestmark = pytest.mark.gpu


def _verify_graph(x, weight):
    # Exercise the production capture/rollback/launch lifecycle with a small cuBLAS operation.
    session = SimpleNamespace(
        positions=SimpleNamespace(next_position=0),
        attention_storage_generation=1,
        snapshot_for_graph_capture=lambda **kwargs: None,
        begin_verify=lambda rows: None,
        abort_verify=lambda: None,
        restore_after_graph_capture=lambda snapshot: None,
    )
    drafter = SimpleNamespace(
        device=x.device,
        config=SimpleNamespace(block_size=16),
        capacity_rows=32768,
        rows=0,
        anchor_token=torch.zeros((), dtype=torch.long, device=x.device),
        anchor_row=torch.zeros((), dtype=torch.long, device=x.device),
    )
    graph = DFlashVerifyGraph(
        None,
        session,
        drafter,
        lm_head=weight,
        top_k=10,
        vocabulary_limit=None,
        keep_token_id=None,
        excluded_token_id=None,
        stop_token_id=0,
        task_done_token_id=None,
    )
    graph.output = torch.empty(x.shape[0], weight.shape[0], device=x.device, dtype=x.dtype)

    def step(self):
        self.output.copy_(F.linear(x, weight))

    graph._step = MethodType(step, graph)
    return graph


@torch.inference_mode()
def test_verify_replay_survives_other_graph_destruction_and_bucket_retirement():
    pytest.importorskip("cuda.core")
    assert torch.cuda.is_available()
    torch.manual_seed(0)
    x = torch.randn(16, 4096, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(256, 4096, device="cuda", dtype=torch.bfloat16)
    expected = F.linear(x, weight)
    prefix = torch.cuda.CUDAGraph()
    with torch.cuda.graph(prefix):
        prefix_output = F.linear(x, weight)
    prefix.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(prefix_output, expected, rtol=0, atol=0)

    verification = _verify_graph(x, weight)
    verification.launch()
    captured = verification._graphs[16384]
    torch.cuda.synchronize()
    torch.testing.assert_close(verification.output, expected, rtol=0, atol=0)

    # Prefix eviction destroys a graph captured on PyTorch's shared capture stream.
    prefix.reset()
    del prefix, prefix_output
    torch.cuda.empty_cache()
    x.mul_(0.5)
    expected = F.linear(x, weight)
    verification.output.fill_(float("nan"))
    verification.launch()
    torch.cuda.synchronize()
    assert verification._graphs[16384] is captured
    torch.testing.assert_close(verification.output, expected, rtol=0, atol=0)
    del captured

    # Another sampling contract and a second context bucket can coexist and retire independently.
    peer = _verify_graph(x, weight)
    peer.launch()
    verification.drafter.rows = 16384
    verification.launch()
    assert set(verification._graphs) == {16384, 32768}
    torch.cuda.synchronize()
    peer.reset()
    del peer
    gc.collect()
    torch.cuda.empty_cache()
    for rows in (0, 16384):
        verification.drafter.rows = rows
        verification.output.fill_(float("nan"))
        verification.launch()
        torch.cuda.synchronize()
        torch.testing.assert_close(verification.output, expected, rtol=0, atol=0)

    verification.reset()
    verification.launch()
    torch.cuda.synchronize()
    torch.testing.assert_close(verification.output, expected, rtol=0, atol=0)


@torch.inference_mode()
def test_verify_capture_streams_are_unique_beyond_the_torch_stream_pool():
    pytest.importorskip("cuda.core")
    assert torch.cuda.is_available()
    x = torch.randn(16, 256, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(64, 256, device="cuda", dtype=torch.bfloat16)
    graphs = [_verify_graph(x, weight) for _ in range(40)]
    for graph in graphs:
        graph.launch()
    torch.cuda.synchronize()
    assert len({graph._capture_stream.cuda_stream for graph in graphs}) == len(graphs)
    for graph in graphs:
        graph.reset()


@torch.inference_mode()
def test_retiring_runner_families_preserves_shared_capture_and_releases_streams(monkeypatch):
    pytest.importorskip("cuda.core")
    assert torch.cuda.is_available()
    from ora.inference.streaming.trt_backend import Qwen35TrtBackendCfg, Qwen35TrtStreamingSession
    from ora.inference.trtllm.fp8_weights import _SPLIT_K_SCRATCH, _split_k_scratch
    from ora.inference.trtllm.graph_runner import Qwen35XdofGraphRunner

    x = torch.randn(16, 256, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(64, 256, device="cuda", dtype=torch.bfloat16)
    config = DFlashDrafterConfig(
        hidden_size=256,
        intermediate_size=256,
        num_layers=1,
        num_heads=1,
        num_kv_heads=1,
        head_dim=16,
        rms_norm_eps=1e-6,
        rope_theta=10000,
        sliding_window=None,
        sliding_layers=(False,),
        block_size=16,
        target_layer_ids=(0,),
    )
    drafter = DFlashDrafter(
        DFlashDrafterWeights(config=config, tensors={"fc.weight": weight}, fp8={}),
        embed_tokens=weight,
        lm_head=weight,
        capacity_rows=32768,
    )
    runtime = SimpleNamespace(
        text_drafter=drafter,
        positions=SimpleNamespace(next_position=0),
        attention_cache=SimpleNamespace(preserved_tokens=0),
        attention_storage_generation=1,
        feature_tap=SimpleNamespace(prefix=SimpleNamespace(ingest=lambda *args, **kwargs: None)),
        record_verify=lambda **kwargs: None,
        allocate_attention_storage=lambda capacity: None,
        snapshot_for_graph_capture=lambda **kwargs: None,
        begin_verify=lambda rows: None,
        abort_verify=lambda: None,
        restore_after_graph_capture=lambda snapshot: None,
    )
    model = SimpleNamespace(
        multimodal_token_ids=torch.tensor([], dtype=torch.long, device=x.device),
        llm=SimpleNamespace(lm_head=SimpleNamespace(weight=weight)),
    )

    def step(graph):
        # A real cuBLAS capture supplies one observable token through production launch/collect/decode.
        graph.result.zero_()
        graph.result[0].fill_(1)
        graph.result[1].fill_(2)
        graph.result[3].fill_(DFlashVerifyGraph.FINISH_STOP_COMPLETE)
        graph.result[4].copy_(F.linear(x, weight).float().sum().round().long())

    monkeypatch.setattr(DFlashVerifyGraph, "_step", step)
    session = object.__new__(Qwen35TrtStreamingSession)
    session._config = Qwen35TrtBackendCfg(max_cached_runners=2, max_cached_runner_tokens=128)
    session._runners = OrderedDict()
    retired = []

    def add_runner(key, top_k):
        session._make_room(64)
        # Check cleanup before another owned stream can reuse a retired CUDA stream handle.
        for graph_ref, capture_ref, stream_key in retired:
            assert graph_ref() is None and capture_ref() is None
            assert stream_key not in _SPLIT_K_SCRATCH
        runner = Qwen35XdofGraphRunner(
            model,
            input_ids=torch.tensor([1], device=x.device),
            position_ids=torch.zeros(3, 1, 1, dtype=torch.long, device=x.device),
            pixel_values=torch.empty(0, device=x.device),
            image_grid_thw=torch.empty(0, 3, dtype=torch.long, device=x.device),
            allowed_token_ids_per_slot=((1,),),
            input_capacity=64,
            text_stop_token_id=0,
            text_top_k=top_k,
            session=runtime,
        )
        session._cache_runner(key, runner)
        return runner

    def decode(runner):
        x.copy_(torch.randn_like(x))
        expected = int(F.linear(x, weight).float().sum().round())
        tokens = runner._decode_text_speculative(
            drafter, first_token_id=torch.tensor(1, device=x.device), on_text_token=None
        )
        runner._after_preserve()
        assert tokens.tolist() == [1, expected]

    def track_family(top_k):
        graph = next(graph for graph in drafter.graphs.values() if graph._sampling["top_k"] == top_k)
        with torch.cuda.stream(graph._capture_stream):
            _split_k_scratch(x.device, 128, 1)
        torch.cuda.synchronize()
        key = (x.device, graph._capture_stream.cuda_stream)
        assert key in _SPLIT_K_SCRATCH
        return weakref.ref(graph), weakref.ref(graph._graphs[16384]), key

    try:
        first = add_runner(0, 1)
        decode(first)
        shared, shared_capture, shared_stream_key = track_family(1)
        survivor = add_runner(1, 1)
        decode(survivor)
        session._evict_runner(0)
        assert len(drafter.graphs) == 1
        assert shared()._graphs[16384] is shared_capture()
        assert shared_stream_key in _SPLIT_K_SCRATCH
        for top_k in range(2, 9):
            session._cached_runner(1)
            current = add_runner(top_k, top_k)
            decode(current)
            retired.append(track_family(top_k))
            assert len(drafter.graphs) == len(session._runners) == 2
            for graph_ref, capture_ref, stream_key in retired[:-1]:
                assert graph_ref() is None and capture_ref() is None
            drafter.rewind()
            decode(survivor)
            assert shared()._graphs[16384] is shared_capture()

        session._evict_runner(1)
        assert shared() is None and shared_capture() is None
        assert shared_stream_key not in _SPLIT_K_SCRATCH
        decode(current)
        session._clear_runners()
        assert not drafter.graphs
        for graph_ref, capture_ref, stream_key in retired:
            assert graph_ref() is None and capture_ref() is None
            assert stream_key not in _SPLIT_K_SCRATCH
    finally:
        session._clear_runners()
        drafter.close()


@torch.inference_mode()
def test_verify_replay_survives_drafter_rewind_on_fixed_storage():
    pytest.importorskip("cuda.core")
    assert torch.cuda.is_available()
    x = torch.randn(16, 256, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(64, 256, device="cuda", dtype=torch.bfloat16)
    graph = _verify_graph(x, weight)
    drafter = graph.drafter
    drafter._keys = [x]
    drafter._values = [torch.ones_like(x)]
    drafter._ring_rows = torch.arange(16, device=x.device)
    drafter.graphs = {("target",): graph}
    graph.launch()
    torch.cuda.synchronize()
    captured = graph._graphs[16384]
    stream = graph._capture_stream
    generation = graph._storage_generation
    drafter.rows = 100

    DFlashDrafter.rewind(drafter)
    x.copy_(torch.randn_like(x))
    expected = F.linear(x, weight)
    graph.output.fill_(float("nan"))
    graph.launch()
    torch.cuda.synchronize()

    assert drafter.rows == 0
    assert graph._graphs[16384] is captured
    assert graph._capture_stream is stream and graph._storage_generation == generation
    torch.testing.assert_close(graph.output, expected, rtol=0, atol=0)
    graph.reset()
    drafter.graphs.clear()


@torch.inference_mode()
def test_failed_warmup_restores_state_before_returning_to_the_caller_stream():
    pytest.importorskip("cuda.core")
    assert torch.cuda.is_available()
    x = torch.randn(16, 256, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(64, 256, device="cuda", dtype=torch.bfloat16)
    peer = _verify_graph(x, weight)
    peer.launch()
    graph = _verify_graph(x, weight)
    graph.drafter.anchor_token.fill_(3)
    graph.drafter.anchor_row.fill_(5)
    state = torch.full((), 7, device=x.device, dtype=torch.long)
    observed = torch.empty(3, device=x.device, dtype=torch.long)
    expected = torch.tensor([3, 5, 7], device=x.device)
    graph.session.snapshot_for_graph_capture = lambda **kwargs: state.clone()
    graph.session.restore_after_graph_capture = lambda snapshot: state.copy_(snapshot)
    step = graph._step

    def fail_warmup(self):
        self.drafter.anchor_token.fill_(17)
        self.drafter.anchor_row.fill_(19)
        state.fill_(23)
        torch.cuda.current_stream().synchronize()
        # Leave restoration pending long enough for an unordered caller to observe the mutations.
        torch.cuda._sleep(50_000_000)
        raise RuntimeError("injected warmup failure")

    graph._step = MethodType(fail_warmup, graph)
    with pytest.raises(RuntimeError, match="injected warmup failure"):
        graph.launch()
    # Copy on the caller stream before any synchronization can conceal a missing dependency.
    for index, value in enumerate((graph.drafter.anchor_token, graph.drafter.anchor_row, state)):
        observed[index].copy_(value)
    torch.cuda.current_stream().synchronize()
    torch.testing.assert_close(observed, expected, rtol=0, atol=0)
    assert not graph._graphs

    graph._step = step
    graph.launch()
    peer.launch()
    torch.cuda.synchronize()
    expected_output = F.linear(x, weight)
    torch.testing.assert_close(graph.output, expected_output, rtol=0, atol=0)
    torch.testing.assert_close(peer.output, expected_output, rtol=0, atol=0)


@torch.inference_mode()
def test_retiring_verification_releases_its_stream_scratch():
    pytest.importorskip("cuda.core")
    assert torch.cuda.is_available()
    from ora.inference.trtllm.fp8_weights import _SPLIT_K_SCRATCH, _split_k_scratch

    x = torch.randn(16, 256, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(64, 256, device="cuda", dtype=torch.bfloat16)
    graph = _verify_graph(x, weight)
    graph.launch()
    with torch.cuda.stream(graph._capture_stream):
        _split_k_scratch(x.device, 128, 1)
    torch.cuda.synchronize()
    key = (x.device, graph._capture_stream.cuda_stream)
    assert key in _SPLIT_K_SCRATCH
    ref = weakref.ref(graph)
    del graph
    gc.collect()
    assert ref() is None
    assert key not in _SPLIT_K_SCRATCH
