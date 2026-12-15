"""Eviction K/V in TRT-LLM's paged layout: Hopper context FMHA for appends over 256 rows, split-KV below."""

from types import SimpleNamespace

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from ora.inference.trtllm import _runtime as runtime
from ora.inference.trtllm._runtime import (
    GDNRecurrentCursor,
    PreservedTransientKVCache,
    Qwen35EvictionRuntimeSession,
)

pytestmark = pytest.mark.gpu
pytest.importorskip("tensorrt_llm")  # TensorRT-LLM kernels; skipped in the main environment

HEADS, KV_HEADS, HEAD_DIM = 16, 4, 256
WIDTH = (HEADS + 2 * KV_HEADS) * HEAD_DIM


class _IdentityRunner:
    token_dim = 0

    def empty_state(self):
        return runtime.GDNLayerRuntimeState()

    def clone_state(self, state):
        return runtime.GDNLayerRuntimeState(state.conv_state, state.recurrent_state)

    def run_recurrent(self, hidden_states, state, *, valid_token_count=None):
        return hidden_states


def _session(capacity):
    cache = PreservedTransientKVCache((3, 7), token_dim=0)
    session = Qwen35EvictionRuntimeSession({0: GDNRecurrentCursor(_IdentityRunner())}, cache, transactional=False)
    session.configure_attention_rows((KV_HEADS, HEAD_DIM), dtype=torch.bfloat16, device="cuda")
    if capacity is not None:
        session.allocate_attention_storage(capacity)
    return session


def _layers(monkeypatch):
    monkeypatch.setattr(runtime, "_load_all_reduce_params_cls", lambda: lambda **kwargs: None)
    split = (HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM)
    attention = SimpleNamespace(
        head_dim=HEAD_DIM,
        q_scaling=1.0,
        attn_output_gate=False,
        qkv_proj=lambda hidden: hidden,
        preprocess_qkv=lambda qkv, positions: (*qkv.split(split, dim=-1), None),
        split_qkv=lambda query, key, value: (query, key, value),
        o_proj=lambda value, **kwargs: value,
    )
    return [
        SimpleNamespace(self_attn=attention, layer_idx=layer_id, disable_attn_allreduce=True) for layer_id in (3, 7)
    ]


def _reference(qkv, history, rows):
    query = qkv[:, : HEADS * HEAD_DIM].view(rows, HEADS, HEAD_DIM)
    key, value = history
    live = key.shape[0]
    mask = torch.arange(live, device="cuda")[None, :] <= torch.arange(rows, device="cuda")[:, None] + live - rows
    with sdpa_kernel(SDPBackend.MATH):
        output = torch.nn.functional.scaled_dot_product_attention(
            query.float().transpose(0, 1)[None],
            key.float().transpose(0, 1)[None],
            value.float().transpose(0, 1)[None],
            attn_mask=mask,
            scale=HEAD_DIM**-0.5,
            enable_gqa=True,
        )
    return output.squeeze(0).transpose(0, 1).flatten(1)


@pytest.mark.parametrize("capacity", [8192, None], ids=["fixed", "grown"])
@torch.inference_mode()
def test_paged_appends_match_dense_attention_through_eviction(monkeypatch, capacity):
    torch.manual_seed(11)
    session = _session(capacity)
    cache = session.attention_cache
    # Lazily grown CUDA sessions use the same paged layout, reallocated as the sequence grows.
    assert (cache.paged_tables is not None and cache.capacity == 8192) if capacity else cache.capacity == 0
    layers = _layers(monkeypatch)
    histories = {layer.layer_idx: [] for layer in layers}

    def append(rows):
        qkv = torch.randn(rows, WIDTH, device="cuda", dtype=torch.bfloat16)
        outputs = []

        def forward():
            session.run_gdn_layer(0, qkv)
            for layer in layers:
                outputs.append(runtime._batch1_compact_attention(layer, qkv, None, session))
            return qkv

        session.execute_model_append(
            execution_token_count=rows, logical_token_count=rows, mrope_span=rows, callback=forward
        )
        for layer, output in zip(layers, outputs, strict=True):
            key = qkv[:, HEADS * HEAD_DIM : (HEADS + KV_HEADS) * HEAD_DIM].view(rows, KV_HEADS, HEAD_DIM)
            value = qkv[:, (HEADS + KV_HEADS) * HEAD_DIM :].view(rows, KV_HEADS, HEAD_DIM)
            histories[layer.layer_idx].append((key, value))
            history = [torch.cat(part) for part in zip(*histories[layer.layer_idx], strict=True)]
            torch.testing.assert_close(output.float(), _reference(qkv, history, rows), atol=0.02, rtol=0.02)
            # Row-order reads of the paged pool reproduce everything appended so far.
            resident_key, resident_value = cache.resident(layer.layer_idx)
            torch.testing.assert_close(resident_key, history[0], atol=0, rtol=0)
            torch.testing.assert_close(resident_value, history[1], atol=0, rtol=0)

    append(600)  # Hopper context FMHA, fresh prefix
    session.finish_turn("preserve")
    append(1)
    append(3)
    append(70)  # split-KV, 128-slot query tiles, over a cached prefix and an open turn
    append(300)  # context FMHA over a cached prefix and an open turn
    session.finish_turn("evict")
    for layer_id in histories:
        histories[layer_id] = histories[layer_id][:1]
    append(520)  # overwrites the evicted tail
    append(16)
    assert cache.paged_tables is not None and cache.capacity >= 1137


@torch.inference_mode()
def test_captured_paged_context_append_follows_the_device_cursor(monkeypatch):
    torch.manual_seed(5)
    session = _session(capacity=16384)
    cache = session.attention_cache
    layer = _layers(monkeypatch)[0]
    rows = 300
    qkv = torch.zeros(rows, WIDTH, device="cuda", dtype=torch.bfloat16)

    def forward():
        session.run_gdn_layer(0, qkv)
        output = runtime._batch1_compact_attention(layer, qkv, None, session)
        session.append_attention_layer(
            7, qkv[:, :1024].view(rows, KV_HEADS, HEAD_DIM), qkv[:, :1024].view(rows, KV_HEADS, HEAD_DIM)
        )
        return output

    def append():
        output, _ = session.execute_model_append(
            execution_token_count=rows, logical_token_count=rows, mrope_span=rows, callback=forward
        )
        return output

    # Eager append sizes the shared workspace; then capture with an empty prefix.
    append()
    session.finish_turn("evict")
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = append()
    session.finish_turn("evict")
    for preserved in (0, 2 * rows, 5 * rows):
        while cache.preserved_tokens < preserved:
            qkv.normal_()
            append()
            session.finish_turn("preserve")
        qkv.normal_()
        graph.replay()
        torch.cuda.synchronize()
        key, value = cache.resident(3) if cache.preserved_tokens else (None, None)
        prefix_key = qkv[:, HEADS * HEAD_DIM : (HEADS + KV_HEADS) * HEAD_DIM].view(rows, KV_HEADS, HEAD_DIM)
        prefix_value = qkv[:, (HEADS + KV_HEADS) * HEAD_DIM :].view(rows, KV_HEADS, HEAD_DIM)
        history = (
            [prefix_key, prefix_value]
            if key is None
            else [torch.cat((key, prefix_key)), torch.cat((value, prefix_value))]
        )
        torch.testing.assert_close(output.float(), _reference(qkv, history, rows), atol=0.02, rtol=0.02)
        # The runtime re-syncs the device cursor from host lengths after every replay.
        cache.sync_graph_cursor()


@torch.inference_mode()
def test_small_warmup_session_prepares_capture_on_a_full_window_pool(monkeypatch):
    layers = _layers(monkeypatch)
    rows = 300

    def append(session, qkv):
        def forward():
            session.run_gdn_layer(0, qkv)
            for layer in layers:
                runtime._batch1_compact_attention(layer, qkv, None, session)
            return qkv

        return session.execute_model_append(
            execution_token_count=rows, logical_token_count=rows, mrope_span=rows, callback=forward
        )

    # A disposable warm-up session holds one turn but shares the full window's launch configuration.
    warm = Qwen35EvictionRuntimeSession(
        {0: GDNRecurrentCursor(_IdentityRunner())}, PreservedTransientKVCache((3, 7), token_dim=0), transactional=False
    )
    warm.configure_attention_rows((KV_HEADS, HEAD_DIM), dtype=torch.bfloat16, device="cuda")
    warm.allocate_attention_storage(rows, max_sequence_tokens=131072)
    append(warm, torch.randn(rows, WIDTH, device="cuda", dtype=torch.bfloat16))
    torch.cuda.synchronize()

    session = Qwen35EvictionRuntimeSession(
        {0: GDNRecurrentCursor(_IdentityRunner())}, PreservedTransientKVCache((3, 7), token_dim=0), transactional=False
    )
    session.configure_attention_rows((KV_HEADS, HEAD_DIM), dtype=torch.bfloat16, device="cuda")
    session.allocate_attention_storage(131072)
    qkv = torch.randn(rows, WIDTH, device="cuda", dtype=torch.bfloat16)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        append(session, qkv)
    graph.replay()
    torch.cuda.synchronize()


@pytest.mark.parametrize("rows", [8, 64, 300])
@torch.inference_mode()
def test_non_finite_padding_rows_never_reach_live_attention(monkeypatch, rows):
    torch.manual_seed(13)
    session = _session(capacity=4096)
    layers = _layers(monkeypatch)
    live = rows - 3
    history = torch.randn(200, WIDTH, device="cuda", dtype=torch.bfloat16)
    padded = torch.randn(rows, WIDTH, device="cuda", dtype=torch.bfloat16)
    # Padded rows of real models can hold NaN (e.g. normalizing zeroed GDN operands).
    padded[live:] = float("nan")
    outputs = []

    def append(qkv, valid):
        def forward():
            session.run_gdn_layer(0, qkv)
            for layer in layers:
                outputs.append(runtime._batch1_compact_attention(layer, qkv, None, session))
            return qkv

        session.execute_model_append(
            execution_token_count=qkv.shape[0],
            logical_token_count=valid,
            valid_token_count=torch.tensor(valid, device="cuda", dtype=torch.int32),
            mrope_span=valid,
            callback=forward,
        )

    append(history, 200)
    outputs.clear()
    append(padded, live)
    key_cols = slice(HEADS * HEAD_DIM, (HEADS + KV_HEADS) * HEAD_DIM)
    value_cols = slice((HEADS + KV_HEADS) * HEAD_DIM, None)

    def kv(chunk, count):
        return (
            chunk[:count, key_cols].view(count, KV_HEADS, HEAD_DIM),
            chunk[:count, value_cols].view(count, KV_HEADS, HEAD_DIM),
        )

    # Live rows of the padded append itself never see its non-finite padding.
    so_far = [torch.cat(tensors) for tensors in zip(kv(history, 200), kv(padded, live), strict=True)]
    torch.testing.assert_close(outputs[0][:live].float(), _reference(padded[:live], so_far, live), atol=0.02, rtol=0.02)
    outputs.clear()
    # The next append attends over the padded append's slots only up to its live rows.
    follow = torch.randn(rows, WIDTH, device="cuda", dtype=torch.bfloat16)
    append(follow, rows)
    parts = [kv(history, 200), kv(padded, live), kv(follow, rows)]
    reference = [torch.cat(tensors) for tensors in zip(*parts, strict=True)]
    torch.testing.assert_close(outputs[0].float(), _reference(follow, reference, rows), atol=0.02, rtol=0.02)


@torch.inference_mode()
def test_larger_eager_appends_never_invalidate_captured_context_attention(monkeypatch):
    torch.manual_seed(17)
    session = _session(capacity=16384)
    layer = _layers(monkeypatch)[0]

    def append(qkv):
        rows = qkv.shape[0]

        def forward():
            session.run_gdn_layer(0, qkv)
            output = runtime._batch1_compact_attention(layer, qkv, None, session)
            session.append_attention_layer(
                7, qkv[:, :1024].view(rows, KV_HEADS, HEAD_DIM), qkv[:, :1024].view(rows, KV_HEADS, HEAD_DIM)
            )
            return output

        output, _ = session.execute_model_append(
            execution_token_count=rows, logical_token_count=rows, mrope_span=rows, callback=forward
        )
        return output

    small = torch.randn(300, WIDTH, device="cuda", dtype=torch.bfloat16)
    append(small)
    session.finish_turn("evict")
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = append(small)
    session.finish_turn("evict")
    # An eager append with more rows needs a larger workspace; it must not move the captured one.
    append(torch.randn(3000, WIDTH, device="cuda", dtype=torch.bfloat16))
    session.finish_turn("evict")
    small.normal_()
    graph.replay()
    torch.cuda.synchronize()
    key = small[:, HEADS * HEAD_DIM : (HEADS + KV_HEADS) * HEAD_DIM].view(300, KV_HEADS, HEAD_DIM)
    value = small[:, (HEADS + KV_HEADS) * HEAD_DIM :].view(300, KV_HEADS, HEAD_DIM)
    torch.testing.assert_close(captured.float(), _reference(small, [key, value], 300), atol=0.02, rtol=0.02)


def test_released_workspaces_keep_only_the_requested_launch_configurations():
    from ora.inference.trtllm import paged_context_attention as attention

    kept, dropped = attention._workspace("cuda", 300, 4096), attention._workspace("cuda", 3000, 4096)
    attention.release_workspaces(keep_rows={300})
    assert attention._workspace("cuda", 300, 4096) is kept
    assert attention._workspace("cuda", 3000, 4096) is not dropped


def test_eager_prefill_workspace_is_reused_without_replacing_a_graph_workspace():
    from ora.inference.trtllm import paged_context_attention as attention

    device = torch.device("cuda", torch.cuda.current_device())
    captured = attention._workspace(device, 300, 4096)
    eager = torch.empty(0, dtype=torch.int8, device=device)
    with attention.use_eager_workspace(eager):
        assert all(attention._workspace(device, rows, 4096) is eager for rows in (300, 301, 302, 300))
    assert attention._workspace(device, 300, 4096) is captured
