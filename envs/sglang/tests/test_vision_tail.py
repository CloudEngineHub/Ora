"""CPU contracts using the installed vision forward, blocks and metadata."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace as NS

import pytest
import torch
from sglang.srt.layers.attention.vision import VisionAttentionMetadata, prepare_vision_attention_metadata
from sglang.srt.model_executor.one_model_vision_tail import (
    CudaExecutor,
    ExactTailCache,
    Limits,
    TailInputs,
    UnsupportedCapture,
    layout_key,
)
from sglang.srt.models import qwen3_vl
from sglang.srt.models.qwen3_vl import Qwen3_VisionBlock, Qwen3VLMoeVisionModel


class TinyAttention(torch.nn.Module):
    def forward(self, x, **kwargs):
        assert kwargs["forward_metadata"].cu_seqlens is kwargs["cu_seqlens"]
        return x / 8 + kwargs["rotary_pos_emb_cos"].reshape(1, -1, 4) / 16


class TinyMerger(torch.nn.Module):
    def __init__(self, offset):
        super().__init__()
        self.offset = offset

    def forward(self, x):
        return x.reshape(-1, 4, 4).mean(dim=1) + self.offset


class CloneInput(torch.nn.Module):
    def forward(self, x):
        return x.clone()


def tiny_model():
    model = torch.nn.Module()
    model.one_model_vision_tail = None
    model._one_model_forward_tail = Qwen3VLMoeVisionModel._one_model_forward_tail.__get__(model)
    model.register_parameter("fixed", torch.nn.Parameter(torch.zeros(()), requires_grad=False))
    model.hidden_size, model.spatial_merge_size, model.out_hidden_size = 4, 2, 12
    model.device, model.dtype = torch.device("cpu"), torch.bfloat16
    model.deepstack_visual_indexes = [0, 1]
    blocks = []
    for _ in range(2):
        block = object.__new__(Qwen3_VisionBlock)
        torch.nn.Module.__init__(block)
        block.norm1 = block.norm2 = block.mlp = torch.nn.Identity()
        block.attn = TinyAttention()
        blocks.append(block)
    model.blocks = torch.nn.ModuleList(blocks)
    model.merger = TinyMerger(3)
    model.deepstack_merger_list = torch.nn.ModuleList([TinyMerger(1), TinyMerger(2)])
    model.patch_embed = CloneInput()
    model._use_vectorized_pos_embed = lambda size: size >= 6
    model.fast_pos_embed_interpolate_from_list = lambda grids: torch.full(
        (sum(t * h * w for t, h, w in grids), 4), 0.125, dtype=model.dtype
    )
    model.fast_pos_embed_interpolate_vectorized = model.fast_pos_embed_interpolate_from_list
    model.rot_pos_emb = lambda grids: (
        torch.ones(sum(t * h * w for t, h, w in grids), 4, dtype=model.dtype),
        torch.zeros(sum(t * h * w for t, h, w in grids), 4, dtype=model.dtype),
    )
    return model


def inputs(grids=((1, 2, 4),), offset=0):
    lengths = [h * w for t, h, w in grids for _ in range(t)]
    total = sum(lengths)
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
    metadata = prepare_vision_attention_metadata(cu, device=torch.device("cpu"), flashinfer_max_seqlen=0)
    return TailInputs(
        (torch.arange(total * 4).reshape(total, 1, 4) / 32 + offset).bfloat16(),
        cu,
        torch.ones(total, 4, dtype=torch.bfloat16),
        torch.zeros(total, 4, dtype=torch.bfloat16),
        metadata,
        grids,
    )


@pytest.fixture
def cpu_cuda(monkeypatch):
    """Execute actual staging/lifetime code, replacing only CUDA scheduling."""
    stream = NS(wait_stream=lambda other: None, synchronize=lambda: None, cuda_stream=1)
    active = []
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kwargs: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda value: nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: NS())

    @contextmanager
    def graph_context(graph, **kwargs):
        active.append(graph)
        try:
            yield
        finally:
            active.pop()

    monkeypatch.setattr(torch.cuda, "graph", graph_context)
    executor = CudaExecutor()
    monkeypatch.setattr(executor, "check_stream", lambda value: stream)

    def wrap(tail, starts):
        def call(*args):
            starts.append(args[1].clone())
            result = tail(*args)
            if active:
                active[-1].replay = lambda: result.copy_(tail(*args))
            return result

        return call

    return executor, wrap


def test_actual_executor_restages_inplace_native_blocks_and_owns_returns(boundary, cpu_cuda):
    executor, wrap = cpu_cuda
    starts = []
    model, first = tiny_model(), inputs()
    pristine = first.x.clone()
    tail = wrap(boundary.tail, starts)
    cache = ExactTailCache(tail, model, VisionAttentionMetadata, executor=executor)
    expected = first.owned_copy().invoke(boundary.tail, model)
    result = cache.run(first)
    saved, cached_slice = result.clone(), result[:1]
    assert len(starts) == 3
    assert all(torch.equal(value, pristine) for value in starts)
    assert torch.equal(result, expected) and torch.equal(first.x, pristine)
    second = inputs(offset=1)
    output = cache.run(second)
    assert torch.equal(output, second.owned_copy().invoke(boundary.tail, model))
    assert torch.equal(result, saved) and torch.equal(cached_slice, saved[:1])
    assert output.data_ptr() != result.data_ptr()
    assert cache.captures == 1 and cache.replays == 2
    entry = next(iter(cache.entries.values()))
    assert entry.inputs.forward_metadata.cu_seqlens is entry.inputs.cu_seqlens
    assert entry.inputs.cu_seqlens.data_ptr() != first.cu_seqlens.data_ptr()


def test_ordered_geometry_separates_equal_token_and_partition_shapes():
    model = tiny_model()
    grids = [((1, 2, 4),), ((1, 4, 2),), ((1, 2, 4), (1, 4, 2)), ((1, 4, 2), (1, 2, 4))]
    keys = [layout_key(inputs(grid), model, VisionAttentionMetadata, Limits()) for grid in grids]
    assert len(set(keys)) == 4


@pytest.mark.parametrize(
    "field,value",
    [
        ("max_seqlen", torch.tensor(8)),
        ("max_seqlen", True),
        ("flashinfer_max_seqlen", torch.tensor(0)),
        ("sequence_lengths", torch.tensor([8])),
    ],
)
def test_reject_non_native_metadata_scalars_and_optional_layouts(field, value):
    value_inputs = inputs()
    setattr(value_inputs.forward_metadata, field, value)
    with pytest.raises(UnsupportedCapture, match="layout"):
        layout_key(value_inputs, tiny_model(), VisionAttentionMetadata, Limits())


@pytest.mark.parametrize("limit", [Limits(max_input_tokens=4), Limits(max_retained_tensor_bytes=1)])
def test_token_and_explicit_tensor_limits_fail_before_capture(boundary, limit):
    cache = ExactTailCache(boundary.tail, tiny_model(), VisionAttentionMetadata, limit)
    with pytest.raises(UnsupportedCapture):
        cache.run(inputs())
    assert cache.captures == 0


def test_entry_limit_and_frozen_weights(boundary, cpu_cuda):
    executor, wrap = cpu_cuda
    model = tiny_model()
    cache = ExactTailCache(wrap(boundary.tail, []), model, VisionAttentionMetadata, Limits(max_graphs=1), executor)
    cache.run(inputs())
    with pytest.raises(UnsupportedCapture, match="bound"):
        cache.run(inputs(((1, 4, 2),)))
    model.fixed.add_(1)
    with pytest.raises(UnsupportedCapture, match="weights changed"):
        cache.run(inputs())


def test_capture_failure_poisoned_without_native_fallback(boundary):
    def fail(*args):
        raise RuntimeError("unsupported captured operation")

    cache = ExactTailCache(boundary.tail, tiny_model(), VisionAttentionMetadata, executor=NS(create=fail))
    with pytest.raises(RuntimeError, match="unsupported captured"):
        cache.run(inputs())
    with pytest.raises(UnsupportedCapture, match="already failed"):
        cache.run(inputs())
    assert cache.captures == cache.replays == 0


def test_actual_stream_guard_rejects_nested_capture_and_stream_changes(monkeypatch):
    executor = CudaExecutor()
    value = NS(x=NS(device=torch.device("cuda:0")))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(UnsupportedCapture, match="Nested"):
        executor.check_stream(value)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: NS(cuda_stream=1))
    executor.check_stream(value)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: NS(cuda_stream=2))
    with pytest.raises(UnsupportedCapture, match="changed"):
        executor.check_stream(value)


@pytest.fixture
def boundary(monkeypatch):
    monkeypatch.setenv("SGLANG_VIT_ENABLE_CUDA_GRAPH", "false")
    monkeypatch.setattr(qwen3_vl, "get_mm", lambda: NS(mm_attention_backend="fa3"))
    return NS(tail=Qwen3VLMoeVisionModel._one_model_forward_tail)


@pytest.mark.parametrize("grids", [((1, 2, 4),), ((1, 2, 2),) * 6])
def test_native_forward_routes_same_prepared_inputs_to_selected_tail(boundary, monkeypatch, grids):
    model = tiny_model()
    raw = inputs(grids).x.squeeze(1)
    before = raw.clone()
    baseline = Qwen3VLMoeVisionModel.forward(model, raw, list(map(list, grids)))
    calls = []

    def run(*args):
        calls.append(args[-1])
        return boundary.tail(model, *args[:-1])

    model.one_model_vision_tail = NS(require_ready=lambda: None, run=run)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    selected = Qwen3VLMoeVisionModel.forward(model, raw, list(map(list, grids)))
    assert torch.equal(selected.view(torch.uint8), baseline.view(torch.uint8))
    assert torch.equal(raw, before)
    assert calls == [list(map(list, grids))]
    assert selected.shape == (raw.shape[0] // 4, 12)
    assert not torch.cuda.is_initialized()
