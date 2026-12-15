"""Small CUDA capture/replay regression for the recurrent text session."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from ora.inference.trtllm._runtime import GDNLayerRuntimeState, Qwen35EvictionRuntime
from ora.inference.trtllm.graph_runner import Qwen35XdofGraphRunner
from ora.inference.trtllm.text_graph import CudaTextGraph

pytestmark = pytest.mark.gpu


class _TinyRecurrentRunner:
    token_dim = 0

    def empty_state(self):
        return GDNLayerRuntimeState()

    def clone_state(self, state):
        if not state.initialized:
            return self.empty_state()
        return GDNLayerRuntimeState(state.conv_state.clone(), state.recurrent_state.clone())

    def run_recurrent(self, hidden, state):
        assert hidden.shape == (1, 4)
        if not state.initialized:
            state.conv_state = torch.zeros_like(hidden[0])
            state.recurrent_state = torch.zeros_like(hidden[0])
        state.conv_state.mul_(0.5).add_(hidden[0])
        state.recurrent_state.mul_(0.75).add_(state.conv_state * 0.125)
        return hidden + state.recurrent_state

    def run_chunk(self, hidden, state):
        raise AssertionError("the tiny text backend requires recurrent execution")


class _TinyTextBackend:
    def __init__(self, device):
        self.scales = torch.tensor([0.125, 0.25, 0.375, 0.5], device=device)
        self.head = torch.arange(1, 25, dtype=torch.float32, device=device).reshape(4, 6) / 32

    def eviction_append(self, session, *, input_ids, position_ids, mrope_span):
        embedded = input_ids.float().reshape(1, 1) * self.scales
        embedded = embedded + position_ids[0].float().reshape(1, 1) * 0.0625

        def forward():
            hidden = session.run_gdn_layer(0, embedded)
            key = hidden.reshape(1, 1, 1, 4)
            keys, values = session.append_attention_layer(1, key, key * 0.5 + 0.25)
            live = torch.arange(keys.shape[-2], device=keys.device)
            live = live < session.attention_cache.graph_resident_length
            keys = torch.where(live[None, None, :, None], keys, 0.0)
            values = torch.where(live[None, None, :, None], values, 0.0)
            return hidden + (keys.sum(dim=-2) + values.sum(dim=-2)).reshape(1, 4) * 0.03125

        hidden, _ = session.execute_model_append(
            execution_token_count=1,
            logical_token_count=1,
            mrope_span=mrope_span,
            callback=forward,
        )
        return SimpleNamespace(hidden_states=hidden)

    def eviction_full_scores_from_hidden(self, hidden):
        return hidden @ self.head


def _eager_append(model, session, token):
    result = model.eviction_append(
        session,
        input_ids=token.reshape(1),
        position_ids=torch.full((3, 1, 1), session.positions.next_position, dtype=torch.long, device=token.device),
        mrope_span=1,
    )
    return model.eviction_full_scores_from_hidden(result.hidden_states)


def _assert_sessions_equal(actual, expected):
    assert actual.state == expected.state
    assert actual.positions == expected.positions
    assert actual.attention_cache.preserved_tokens == expected.attention_cache.preserved_tokens
    assert actual.attention_cache.transient_tokens == expected.attention_cache.transient_tokens
    for left, right in zip(actual.attention_cache.resident(1), expected.attention_cache.resident(1), strict=True):
        assert left.is_cuda and right.is_cuda
        torch.testing.assert_close(left, right, rtol=1e-6, atol=1e-6)
    left = actual._gdn_cursors[0].snapshot()
    right = expected._gdn_cursors[0].snapshot()
    assert left.n_tokens == right.n_tokens == actual.state.physical_tokens
    for name in ("conv_state", "recurrent_state"):
        left_state, right_state = getattr(left.state, name), getattr(right.state, name)
        assert left_state.is_cuda and right_state.is_cuda
        torch.testing.assert_close(left_state, right_state, rtol=1e-6, atol=1e-6)


def _storage_addresses(session):
    state = session._gdn_cursors[0]._state
    return tuple(
        tensor.data_ptr() for tensor in (*session.attention_cache.resident(1), state.conv_state, state.recurrent_state)
    )


@torch.inference_mode()
def test_cuda_text_graph_matches_eager_across_capture_preserve_and_reset(monkeypatch):
    assert torch.cuda.is_available()
    device = torch.device("cuda:0")
    model = _TinyTextBackend(device)
    runtime = Qwen35EvictionRuntime(register_models=False)
    synchronize_calls = 0
    synchronize = torch.cuda.synchronize

    def track_synchronize(sync_device=None):
        nonlocal synchronize_calls
        synchronize_calls += 1
        synchronize(sync_device)

    monkeypatch.setattr(torch.cuda, "synchronize", track_synchronize)

    def open_session():
        return runtime.open_session_with_runners(
            gdn_runners={0: _TinyRecurrentRunner()},
            attention_layer_ids=(1,),
            recurrent=True,
            transactional=False,
        )

    captured, eager = open_session(), open_session()
    graph = CudaTextGraph(model, captured, capacity_tokens=16)

    def prime(prefix_token, open_token):
        for session in (captured, eager):
            _eager_append(model, session, torch.tensor(prefix_token, device=device))
            session.finish_turn("preserve")
            _eager_append(model, session, torch.tensor(open_token, device=device))
        torch.cuda.current_stream(device).synchronize()
        _assert_sessions_equal(captured, eager)

    def append_and_compare(token_id):
        before = synchronize_calls
        token = torch.tensor(token_id, dtype=torch.long, device=device)
        expected = _eager_append(model, eager, token)
        actual = graph.append(token)
        append_synchronizations = synchronize_calls - before
        torch.cuda.current_stream(device).synchronize()
        assert isinstance(graph._graph, torch.cuda.CUDAGraph)
        assert actual.is_cuda
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
        _assert_sessions_equal(captured, eager)
        return append_synchronizations

    prime(2, 3)
    # Capture retains explicit warmup and first-replay correctness barriers.
    assert append_and_compare(7) >= 2
    first_graph = graph._graph
    addresses = _storage_addresses(captured)
    first_scores = graph._scores.clone()
    assert graph.capture_count == 1
    assert captured.state.physical_tokens == 3
    assert captured.state.turn_tokens == 2
    for token_id in (11, 4):
        assert append_and_compare(token_id) == 0
        assert graph._graph is first_graph
        assert graph.capture_count == 1
        assert _storage_addresses(captured) == addresses
    assert not torch.equal(graph._scores, first_scores)

    graph.disable()
    for session in (captured, eager):
        session.finish_turn("preserve")
    _assert_sessions_equal(captured, eager)
    assert captured.attention_cache.preserved_tokens == 5
    assert captured.attention_cache.transient_tokens == 0
    assert captured.positions.next_position == 5
    # An ordinary prefix append reopens the next turn before the retained graph.
    for session in (captured, eager):
        _eager_append(model, session, torch.tensor(9, device=device))
    for token_id in (5, 13):
        assert append_and_compare(token_id) == 0
        assert graph._graph is first_graph
        assert graph.capture_count == 1
        assert _storage_addresses(captured) == addresses

    graph.disable()
    before = synchronize_calls
    graph.reset()
    assert synchronize_calls - before == 1
    for session in (captured, eager):
        session.reset()
        assert session.state.physical_tokens == session.state.turn_tokens == 0
        assert session.positions.next_position == 0
        assert session.attention_cache.resident(1) is None
    assert graph._graph is None
    prime(1, 4)
    assert append_and_compare(8) >= 2
    assert graph._graph is not first_graph
    assert graph.capture_count == 2
    assert append_and_compare(6) == 0
    assert graph.capture_count == 2


@torch.inference_mode()
def test_action_ready_event_publishes_current_replay_ids_before_graph_tail():
    assert torch.cuda.is_available()
    device = torch.device("cuda:0")
    runner = object.__new__(Qwen35XdofGraphRunner)
    runner._action_ready_tokens = torch.empty(5, dtype=torch.long, device=device)
    runner._action_ready_event = torch.cuda.Event(external=True)
    runner._action_ready_stream = torch.cuda.Stream(device=device)
    selected_ids = torch.zeros(5, dtype=torch.long, device=device)
    finalized_ids = torch.empty_like(selected_ids)
    graph_stream = torch.cuda.current_stream(device)
    tail_done = torch.cuda.Event()

    # Initialize event recording and the output stream's host-copy path before capture.
    runner._record_action_ready(selected_ids)
    runner._publish_ready_action(lambda _ids: None)
    graph_stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        runner._record_action_ready(selected_ids)
        selected_ids.fill_(-1)
        torch.cuda._sleep(1_000_000_000)
        finalized_ids.copy_(runner._action_ready_tokens)

    publications = []
    for replay in range(3):
        expected = tuple(100 + replay * 100 + slot for slot in range(5))
        selected_ids.copy_(torch.tensor(expected, dtype=torch.long))
        runner._action_ready_tokens.fill_(-2)
        finalized_ids.fill_(-3)
        graph_stream.synchronize()
        graph.replay()
        tail_done.record(graph_stream)

        def on_action_ready(token_ids):
            assert torch.cuda.current_stream(device) == runner._action_ready_stream
            assert token_ids == expected
            assert not tail_done.query()
            publications.append(token_ids)

        try:
            runner._publish_ready_action(on_action_ready)
        finally:
            tail_done.synchronize()
        assert tail_done.query()
        assert tuple(finalized_ids.tolist()) == expected
        assert selected_ids.tolist() == [-1] * 5
        assert publications == [tuple(100 + index * 100 + slot for slot in range(5)) for index in range(replay + 1)]
