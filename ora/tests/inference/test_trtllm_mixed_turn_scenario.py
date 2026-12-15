"""Mixed text/action acceptance contract for Qwen3.5 eviction serving."""

from __future__ import annotations

from contextlib import nullcontext
from types import MethodType, SimpleNamespace

import pytest
import torch

from ora.inference.trtllm._runtime import (
    GDNLayerRuntimeState,
    Qwen35EvictionAppendRequest,
    Qwen35EvictionRuntime,
    _Qwen35EvictionCausalLMAPI,
)
from ora.inference.trtllm.graph_runner import GraphLifecycle, Qwen35XdofGraphRunner, _text_candidates
from ora.inference.trtllm.turn_protocol import (
    TurnKind,
    TurnRoutingCfg,
)

pytestmark = pytest.mark.cpu


class _StampedGDNRunner:
    token_dim = 0

    def empty_state(self) -> GDNLayerRuntimeState:
        return GDNLayerRuntimeState()

    def clone_state(self, state: GDNLayerRuntimeState) -> GDNLayerRuntimeState:
        return GDNLayerRuntimeState(
            conv_state=None if state.conv_state is None else state.conv_state.clone(),
            recurrent_state=None if state.recurrent_state is None else state.recurrent_state.clone(),
        )

    def _run(self, hidden_states: torch.Tensor, state: GDNLayerRuntimeState) -> torch.Tensor:
        if not state.initialized:
            state.conv_state = torch.zeros(1)
            state.recurrent_state = torch.zeros(1)
        state.conv_state += hidden_states.shape[0]
        state.recurrent_state += hidden_states.sum()
        return hidden_states

    def run_chunk(self, hidden_states: torch.Tensor, state: GDNLayerRuntimeState) -> torch.Tensor:
        return self._run(hidden_states, state)

    def run_recurrent(self, hidden_states: torch.Tensor, state: GDNLayerRuntimeState) -> torch.Tensor:
        return self._run(hidden_states, state)


def _routing_cfg(action_tokens: int = 14) -> TurnRoutingCfg:
    return TurnRoutingCfg(
        think_token_id=42,
        text_stop_token_id=43,
        action_allowed_ids_per_slot=tuple((1000 + slot * 2, 1001 + slot * 2) for slot in range(action_tokens)),
    )


def _append_stamped(
    session,
    *,
    start: int,
    count: int,
) -> torch.Tensor:
    stamps = torch.arange(start, start + count, dtype=torch.float32)
    key = stamps.view(1, 1, count, 1)
    session.append(
        Qwen35EvictionAppendRequest(
            token_count=count,
            mrope_span=count,
            gdn_hidden_states={0: stamps.view(count, 1)},
            attention_key_values={1: (key, key + 0.5)},
        )
    )
    return stamps


def test_bare_assistant_routes_and_text_length_is_not_fixed():
    cfg = _routing_cfg()

    assert cfg.validate_generated_turn([42] + [7] * 30 + [43]) is TurnKind.TEXT
    assert cfg.validate_generated_turn([42] + [7] * 318 + [43]) is TurnKind.TEXT
    assert cfg.validate_generated_turn([allowed[0] for allowed in cfg.action_allowed_ids_per_slot]) is TurnKind.ACTION
    with pytest.raises(ValueError, match="did not terminate"):
        cfg.validate_generated_turn([42] + [7] * 31)
    with pytest.raises(ValueError, match="expected 14"):
        cfg.validate_generated_turn([1000, 1002])
    with pytest.raises(ValueError, match="not a legal"):
        cfg.validate_generated_turn([999])


def test_bare_assistant_rejects_ambiguous_first_token_vocabulary():
    with pytest.raises(ValueError, match="overlaps the first action-token slot"):
        TurnRoutingCfg(
            think_token_id=42,
            text_stop_token_id=43,
            action_allowed_ids_per_slot=((41, 42), (43, 44)),
        )


def test_task_done_is_optional_terminal_text_control_and_never_an_action():
    cfg = TurnRoutingCfg(
        think_token_id=42,
        text_stop_token_id=43,
        action_allowed_ids_per_slot=((1000,), (1001,)),
        task_done_token_id=99,
    )
    assert cfg.first_token_ids == (42, 1000, 99)
    assert cfg.validate_generated_turn([42, 7, 99]) is TurnKind.TEXT
    assert cfg.validate_generated_turn([99]) is TurnKind.TEXT
    assert cfg.validate_generated_turn([42, 7, 43]) is TurnKind.TEXT
    with pytest.raises(ValueError, match="after its stop token"):
        cfg.validate_generated_turn([42, 99, 7, 43])
    with pytest.raises(ValueError, match="invalid for slot"):
        cfg.validate_generated_turn([1000, 99])
    with pytest.raises(ValueError, match="not a legal"):
        _routing_cfg().route(99)
    assert 99 not in _routing_cfg().first_token_ids


@pytest.mark.parametrize("terminal_id", [-1, True, 42, 43, 1000, 1001])
def test_task_done_routing_rejects_invalid_ids_and_all_action_slot_collisions(terminal_id):
    with pytest.raises(ValueError, match="task_done_token_id"):
        TurnRoutingCfg(
            think_token_id=42,
            text_stop_token_id=43,
            action_allowed_ids_per_slot=((1000,), (1001,)),
            task_done_token_id=terminal_id,
        )


def _cpu_text_graph_runner(
    monkeypatch, *, capture, next_ids, task_done_token_id=99, non_stop_token_id=5, operator_chat=False
):
    session = Qwen35EvictionRuntime(register_models=False).open_session_with_runners(
        gdn_runners={0: _StampedGDNRunner()},
        attention_layer_ids=(1,),
        recurrent=True,
    )
    _append_stamped(session, start=0, count=1)
    session.enable_single_token_graph(capacity_tokens=32, device=torch.device("cpu"))
    runner = object.__new__(Qwen35XdofGraphRunner)
    runner._padded_prefix = False
    runner._session = session
    runner._previous_action_token_ids = None
    runner._task_done_token_id = None if operator_chat else task_done_token_id
    runner._text_excluded_token_id = task_done_token_id if operator_chat else None
    runner._text_stop_token_id = 43
    runner._max_text_tokens = 8
    runner._text_graph_capacity = 32
    runner._text_trailing_token_ids = (43, 44)
    runner._input_capacity = 1
    runner._text_temperature = 0.0
    runner._text_top_k = 0
    appended, projected = [], []

    def scores(token_id):
        projected.append(token_id)
        output = torch.full((1, 128), float("-inf"))
        output[0, next_ids[token_id]] = 1
        output[0, non_stop_token_id] = 0
        return output

    class TextDecoder:
        def append(self, token):
            nonlocal capture
            session.require_active()
            token_id = int(token)
            if capture:
                # First capture warms once before committing the token.
                appended.append(token_id)
                scores(token_id)
                capture = False
            appended.append(token_id)
            _append_stamped(session, start=session.state.physical_tokens, count=1)
            return _text_candidates(
                scores(token_id),
                43,
                runner._text_temperature,
                runner._text_top_k,
                excluded_token_id=runner._text_excluded_token_id,
            )

        def disable(self):
            session.disable_single_token_graph()

        def reset(self):
            pass

    runner._text_decoder_graph = TextDecoder()
    monkeypatch.setattr(torch.cuda, "graph", lambda graph: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    return runner, appended, projected


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("target_new_tokens", [None, 3, 7])
def test_graph_task_done_stops_before_terminal_append_and_suffix(monkeypatch, capture, target_new_tokens):
    runner, appended, projected = _cpu_text_graph_runner(monkeypatch, capture=capture, next_ids={42: 7, 7: 99})
    callbacks = []

    def on_token(token_id):
        if token_id == 99:
            assert runner.session.state.task_done_token_id == 99
        callbacks.append(token_id)

    result = runner._decode_text_graph(
        first_token_id=torch.tensor(42),
        target_new_tokens=target_new_tokens,
        on_text_token=on_token,
    )
    assert result.tolist() == callbacks == [42, 7, 99]
    assert appended == projected == ([42, 42, 7] if capture else [42, 7])
    assert not runner.session.attention_cache.single_token_graph_enabled
    with pytest.raises(RuntimeError, match="terminal.*reset"):
        runner._decode_text_graph(first_token_id=torch.tensor(42), target_new_tokens=None, on_text_token=on_token)
    assert callbacks == [42, 7, 99]
    runner.session.reset()
    assert runner.session.state.task_done_token_id is None


@pytest.mark.parametrize("capture", [True, False])
def test_graph_task_done_from_stop_excluding_candidate_ends_target_length_decode(monkeypatch, capture):
    runner, appended, projected = _cpu_text_graph_runner(
        monkeypatch, capture=capture, next_ids={42: 43}, non_stop_token_id=99
    )
    callbacks = []
    result = runner._decode_text_graph(
        first_token_id=torch.tensor(42), target_new_tokens=5, on_text_token=callbacks.append
    )
    assert result.tolist() == callbacks == [42, 99]
    assert appended == projected == ([42, 42] if capture else [42])
    assert runner.session.state.task_done_token_id == 99


@pytest.mark.parametrize("capture", [True, False])
def test_graph_unconfigured_terminal_keeps_legacy_text_stop_and_suffix(monkeypatch, capture):
    runner, appended, projected = _cpu_text_graph_runner(
        monkeypatch,
        capture=capture,
        next_ids={42: 99, 99: 43, 43: 7, 44: 7},
        task_done_token_id=None,
    )
    callbacks = []
    result = runner._decode_text_graph(
        first_token_id=torch.tensor(42), target_new_tokens=None, on_text_token=callbacks.append
    )
    assert result.tolist() == callbacks == [42, 99, 43]
    assert appended == projected == ([42, 42, 99, 43, 43, 44] if capture else [42, 99, 43, 43, 44])
    assert runner.session.state.task_done_token_id is None


@pytest.mark.parametrize("capture", [True, False])
def test_graph_first_terminal_never_launches_a_text_graph(monkeypatch, capture):
    runner, appended, projected = _cpu_text_graph_runner(monkeypatch, capture=capture, next_ids={})
    callbacks = []
    result = runner._decode_text_graph(
        first_token_id=torch.tensor(99), target_new_tokens=None, on_text_token=callbacks.append
    )
    assert result.tolist() == callbacks == [99]
    assert appended == projected == []
    assert runner.session.state.task_done_token_id == 99


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("operator_chat", [False, True])
def test_mixed_graph_terminal_route_respects_operator_text_policy(monkeypatch, capture, operator_chat):
    runner, appended, projected = _cpu_text_graph_runner(
        monkeypatch,
        capture=False,
        next_ids={42: 99, 7: 43, 43: 7, 44: 7},
        non_stop_token_id=7,
        operator_chat=operator_chat,
    )
    runner.session.disable_single_token_graph()
    runner.session.finish_turn("preserve")
    runner._routing_cfg = TurnRoutingCfg(42, 43, ((1000,),), task_done_token_id=None if operator_chat else 99)
    runner._input_ids = torch.tensor([1])
    runner._action_token_count = 1
    runner._action_trailing_token_ids = (43, 44)
    runner._route_graph = None
    runner._route_output = None
    runner._speculative_graph = None
    runner._lifecycle = GraphLifecycle()
    runner._logical_input_tokens = 1
    runner._prefix_mrope_span = 1
    runner._set_epoch_positions = runner.session.require_active
    runner._prepare_replay_inputs = lambda *_args: runner.session.require_active()
    callbacks = []

    class RouteGraph:
        def replay(self):
            pass

    monkeypatch.setattr(torch.cuda, "CUDAGraph", RouteGraph)

    def route_forward():
        _append_stamped(runner.session, start=1, count=1)
        return SimpleNamespace(token_id=torch.tensor(99))

    runner._route_forward = route_forward

    def on_route(kind, token_id):
        assert runner.session.state.task_done_token_id == (None if operator_chat else 99)
        callbacks.append((kind, token_id))

    text_tokens = []
    kwargs = dict(
        route_token_override=42,
        on_route=on_route,
        on_text_token=text_tokens.append,
    )
    if capture:
        result = runner.capture_mixed(**kwargs)
    else:
        runner._route_graph = RouteGraph()
        runner._route_output = SimpleNamespace(token_id=torch.tensor(99))
        runner.graph_lifecycle.captured()
        result = runner.replay_mixed(input_ids=torch.tensor([1]), pixel_values=torch.empty(0), **kwargs)
    assert result.kind is TurnKind.TEXT
    if operator_chat:
        assert result.token_ids.tolist() == text_tokens == [42, 7, 43]
        assert callbacks == [(TurnKind.TEXT, 42)]
        assert appended == projected == [42, 7, 43, 43, 44]
        assert runner.session.state.task_done_token_id is None
        runner.session.require_active()
        assert runner.graph_lifecycle.valid
        return
    assert result.token_ids.tolist() == [99]
    assert callbacks == [(TurnKind.TEXT, 99)]
    assert appended == projected == []
    assert text_tokens == []
    with pytest.raises(RuntimeError, match="terminal.*reset"):
        runner.capture_mixed(**kwargs)
    with pytest.raises(RuntimeError, match="terminal.*reset"):
        runner.replay_mixed(input_ids=torch.tensor([1]), pixel_values=torch.empty(0), **kwargs)


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("target_new_tokens", [None, 5])
@pytest.mark.parametrize("operator_chat", [False, True])
@pytest.mark.parametrize("temperature,top_k", [(0.0, 0), (0.7, 1)])
def test_text_graph_generated_task_done_is_conditional_on_turn_policy(
    monkeypatch, capture, target_new_tokens, operator_chat, temperature, top_k
):
    runner, appended, projected = _cpu_text_graph_runner(
        monkeypatch,
        capture=capture,
        next_ids={42: 99, 7: 43, 43: 7, 44: 7},
        non_stop_token_id=7,
        operator_chat=operator_chat,
    )
    runner._text_temperature = temperature
    runner._text_top_k = top_k
    callbacks = []
    result = runner._decode_text_graph(
        first_token_id=torch.tensor(42),
        target_new_tokens=target_new_tokens,
        on_text_token=callbacks.append,
    )
    if not operator_chat:
        assert result.tolist() == callbacks == [42, 99]
        assert runner.session.state.task_done_token_id == 99
        assert appended == projected == ([42, 42] if capture else [42])
    else:
        expected = [42, 7, 43] if target_new_tokens is None else [42, 7, 7, 7, 43]
        assert result.tolist() == callbacks == expected
        assert appended == projected == ([42] if capture else []) + [*expected, 43, 44]
        assert runner.session.state.task_done_token_id is None
        runner.session.require_active()


def test_disposable_mixed_graph_uses_action_override_without_completing_live_session(monkeypatch):
    runner, _, _ = _cpu_text_graph_runner(monkeypatch, capture=False, next_ids={})
    runner.session.disable_single_token_graph()
    runner.session.finish_turn("preserve")
    runner._routing_cfg = TurnRoutingCfg(42, 43, ((1000,),), task_done_token_id=99)
    runner._input_ids = torch.tensor([1])
    runner._action_token_count = 1
    runner._action_trailing_token_ids = (43, 44)
    runner._route_graph = None
    runner._action_graph = None
    runner._lifecycle = GraphLifecycle()
    runner._set_epoch_positions = runner.session.require_active
    before = runner.session.state.physical_tokens

    class Graph:
        def replay(self):
            pass

    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)

    def route_forward():
        runner.session.prepare_graph_prefix(prefix_token_count=1, device=torch.device("cpu"))
        _append_stamped(runner.session, start=before, count=1)
        return SimpleNamespace(token_id=torch.tensor(99))

    runner._route_forward = route_forward

    def action_forward():
        assert int(runner._route_output.token_id) == 1000
        return SimpleNamespace(token_ids=runner._route_output.token_id.reshape(1).clone())

    runner._action_from_route_forward = action_forward
    result = runner.prepare_mixed_graph(route_token_override=1000)
    assert result.token_ids.tolist() == [1000]
    assert runner.session.state.physical_tokens == before
    assert runner.session.state.task_done_token_id is None
    runner.session.require_active()


@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("disposable", [False, True])
def test_mixed_capture_resets_real_prefix_cursor_and_replays_after_preserved_text(monkeypatch, padded, disposable):
    class GDNRunner(_StampedGDNRunner):
        def run_recurrent(self, hidden_states, state, *, valid_token_count=None):
            live = hidden_states if valid_token_count is None else hidden_states[: int(valid_token_count)]
            self._run(live, state)
            return hidden_states

    session = Qwen35EvictionRuntime(register_models=False).open_session_with_runners(
        gdn_runners={0: GDNRunner()}, attention_layer_ids=(1,), recurrent=True, transactional=False
    )
    cache = session.attention_cache

    def append(session, *, input_ids=None, inputs_embeds=None, mrope_span, **kwargs):
        hidden = input_ids.float().reshape(-1, 1) if inputs_embeds is None else inputs_embeds
        key = hidden.reshape(1, 1, -1, 1)
        session.append(
            Qwen35EvictionAppendRequest(
                execution_token_count=kwargs.get("execution_token_count", hidden.shape[0]),
                logical_token_count=kwargs.get("logical_token_count", hidden.shape[0]),
                valid_token_count=kwargs.get("valid_token_count"),
                mrope_span=mrope_span,
                gdn_hidden_states={0: hidden},
                attention_key_values={1: (key, key + 0.5)},
            )
        )
        return SimpleNamespace(hidden_states=hidden)

    head = torch.nn.Linear(1, 10)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
        head.bias[6] = 3
        head.bias[8] = 2
    model = SimpleNamespace(
        multimodal_token_ids=torch.empty(0, dtype=torch.long),
        text_embedding_layer=lambda ids: ids.float().reshape(-1, 1),
        eviction_append=append,
        lm_head=head,
    )
    model.eviction_route_from_hidden = MethodType(_Qwen35EvictionCausalLMAPI.eviction_route_from_hidden, model)
    model.eviction_restricted_scores_from_hidden = MethodType(
        _Qwen35EvictionCausalLMAPI.eviction_restricted_scores_from_hidden, model
    )
    model.eviction_decode_action_from_first = MethodType(
        _Qwen35EvictionCausalLMAPI.eviction_decode_action_from_first, model
    )
    append(session, input_ids=torch.tensor([10, 11]), mrope_span=5)
    session.finish_turn("evict")
    append(session, input_ids=torch.tensor([20, 21, 22]), mrope_span=7)
    session.enable_single_token_graph(capacity_tokens=32, device=torch.device("cpu"))
    session.prepare_single_token_graph_append()
    append(session, input_ids=torch.tensor([23]), mrope_span=1)
    session.disable_single_token_graph()
    session.finish_turn("preserve")
    assert (cache.preserved_tokens, session.state.physical_tokens, session.positions.preserved_end) == (4, 6, 8)
    preserved = tuple(t.clone() for t in cache.resident(1))
    kv_addresses = tuple(t.data_ptr() for t in cache.resident(1))
    gdn_state = session._gdn_cursors[0]._state
    gdn_addresses = (gdn_state.conv_state.data_ptr(), gdn_state.recurrent_state.data_ptr())
    gdn_values = (gdn_state.conv_state.clone(), gdn_state.recurrent_state.clone())
    monkeypatch.setattr(
        "ora.inference.trtllm.graph_runner.CudaTextGraph",
        lambda *_args, **_kwargs: SimpleNamespace(reset=lambda: None),
    )
    runner = Qwen35XdofGraphRunner(
        model,
        input_ids=torch.tensor([30, 31], dtype=torch.int32),
        pixel_values=torch.empty(0),
        image_grid_thw=torch.empty((0, 3), dtype=torch.long),
        position_ids=torch.arange(2).view(1, 1, -1).repeat(3, 1, 1),
        allowed_token_ids_per_slot=((5, 6), (7, 8)),
        routing_cfg=TurnRoutingCfg(2, 3, ((5, 6), (7, 8)), task_done_token_id=9),
        action_trailing_token_ids=(3, 4),
        input_capacity=9 if padded else None,
        max_text_tokens=8,
        text_graph_capacity=32,
        session=session,
    )

    def device_cursors():
        return (
            cache._graph_write_index,
            cache._graph_resident_length,
            cache._graph_prefix_end,
            cache._graph_append_key_length,
        )

    def bookkeeping():
        return (
            vars(session.state).copy(),
            (session.positions.preserved_end, session.positions.transient_span),
            session._gdn_cursors[0].n_tokens,
            (cache._layers[1].preserved_len, cache._layers[1].transient_len),
            cache.single_token_graph_enabled,
        )

    def restore_bookkeeping(saved):
        state, positions, gdn_tokens, lengths, mode = saved
        vars(session.state).update(state)
        session.positions.preserved_end, session.positions.transient_span = positions
        session._gdn_cursors[0]._n_tokens = gdn_tokens
        cache._layers[1].preserved_len, cache._layers[1].transient_len = lengths
        cache._single_token_graph_active = mode

    forwards = iter((runner._route_forward, runner._action_from_route_forward))
    action_replay_boundaries = []

    class CpuGraph:
        """Replay real tensor/cache work without advancing Python bookkeeping."""

        def __init__(self):
            self.forward = next(forwards)

        def __enter__(self):
            self.captured_bookkeeping = bookkeeping()
            self.entry_cursors = tuple(None if t is None else t.clone() for t in device_cursors())

        def __exit__(self, *_args):
            # A real capture records device work without executing it: undo the eager run's
            # device cursor mutations, leaving replays to advance the live cursors.
            for live, entry in zip(device_cursors(), self.entry_cursors, strict=True):
                if live is not None and entry is not None:
                    live.copy_(entry)

        def replay(self):
            if self.forward == runner._action_from_route_forward:
                boundary = cache.preserved_tokens + runner._logical_input_tokens
                assert cache._graph_prefix_end.item() == cache._graph_write_index.item() == boundary
                action_replay_boundaries.append(boundary)
            live = bookkeeping()
            restore_bookkeeping(self.captured_bookkeeping)
            try:
                self.forward()
            finally:
                restore_bookkeeping(live)

    monkeypatch.setattr(torch.cuda, "CUDAGraph", CpuGraph)
    monkeypatch.setattr(torch.cuda, "graph", lambda graph: graph)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    result = runner.prepare_mixed_graph(route_token_override=6) if disposable else runner.capture_mixed()
    assert result.token_ids.tolist() == [6, 8]
    assert action_replay_boundaries == [6]
    assert session.state.physical_tokens == (6 if disposable else 12)
    # Route and action graphs address K/V through the device cursor; only text decode enables its graph mode.
    assert cache.single_token_graph_enabled is False
    if disposable:
        assert (
            cache._graph_prefix_end.item() == cache._graph_write_index.item() == cache.graph_resident_length.item() == 4
        )
        torch.testing.assert_close(gdn_state.conv_state, gdn_values[0])
        torch.testing.assert_close(gdn_state.recurrent_state, gdn_values[1])
    metadata = (cache._graph_prefix_end, cache._graph_write_index, cache._graph_resident_length)
    metadata_addresses = tuple(t.data_ptr() for t in metadata)

    next_ids = torch.tensor([40, 41, 42] if padded else [40, 41], dtype=torch.int32)
    result = runner.replay_mixed(
        input_ids=next_ids,
        pixel_values=torch.empty(0),
        position_ids=torch.arange(next_ids.numel()).view(1, 1, -1).repeat(3, 1, 1),
    )
    assert result.kind is TurnKind.ACTION
    assert result.token_ids.tolist() == [6, 8]
    assert action_replay_boundaries == [6, 4 + next_ids.numel()]
    assert session.state.physical_tokens == (6 if disposable else 12) + next_ids.numel() + 4
    assert cache.transient_tokens == session.state.turn_tokens == session.positions.transient_span == 0
    assert session.positions.preserved_end == 8
    torch.testing.assert_close(
        cache._layers[1].key[0, 0, 4 : 4 + next_ids.numel() + 4, 0],
        torch.tensor([*next_ids.tolist(), 6, 8, 3, 4], dtype=torch.float32),
    )
    for actual, expected in zip(cache.resident(1), preserved, strict=True):
        torch.testing.assert_close(actual, expected)
    assert tuple(t.data_ptr() for t in cache.resident(1)) == kv_addresses
    assert (gdn_state.conv_state.data_ptr(), gdn_state.recurrent_state.data_ptr()) == gdn_addresses
    assert tuple(t.data_ptr() for t in metadata) == metadata_addresses

    if padded:
        # Grow preserved history until the logical turn fits but the cached graph's padded writes do not.
        logical_turn_tokens = next_ids.numel() + 4
        extra = cache.capacity - cache.preserved_tokens - logical_turn_tokens
        _append_stamped(session, start=session.state.physical_tokens, count=extra)
        session.finish_turn("preserve")
        assert session.available_kv_rows() == logical_turn_tokens
        assert runner.input_capacity > logical_turn_tokens
        monkeypatch.setattr(
            runner._route_graph, "replay", lambda: pytest.fail("oversized padded graph launched before validation")
        )
        with pytest.raises(RuntimeError, match="captured K/V storage"):
            runner.replay_mixed(
                input_ids=next_ids,
                pixel_values=torch.empty(0),
                position_ids=torch.arange(next_ids.numel()).view(1, 1, -1).repeat(3, 1, 1),
            )


def test_configured_task_done_requires_route_before_action_graph():
    runner = object.__new__(Qwen35XdofGraphRunner)
    runner._padded_prefix = False
    runner._routing_cfg = TurnRoutingCfg(42, 43, ((1000,),), task_done_token_id=99)
    runner._task_done_token_id = 99
    with pytest.raises(ValueError, match="requires prepare_mixed_graph"):
        runner.prepare_action_graph(route_token_override=1000)


def test_pair_dispositions_preserve_observation_text_and_evict_observation_action():
    session = Qwen35EvictionRuntime(register_models=False).open_session_with_runners(
        gdn_runners={0: _StampedGDNRunner()},
        attention_layer_ids=(1,),
        recurrent=True,
    )

    preserved_observation = _append_stamped(session, start=0, count=3)
    preserved_text = _append_stamped(session, start=3, count=2)
    session.finish_turn("preserve")

    resident_key, _resident_value = session.attention_cache.resident(1)
    torch.testing.assert_close(
        resident_key.reshape(-1),
        torch.cat((preserved_observation, preserved_text)),
    )
    assert session.positions.preserved_end == 5

    _append_stamped(session, start=5, count=4)
    _append_stamped(session, start=9, count=2)
    session.finish_turn("evict")

    resident_key, _resident_value = session.attention_cache.resident(1)
    torch.testing.assert_close(
        resident_key.reshape(-1),
        torch.cat((preserved_observation, preserved_text)),
    )
    assert session.attention_cache.transient_tokens == 0
    assert session.positions.preserved_end == 5
    assert session.positions.next_position == 5
    assert session.state.physical_tokens == 11
    assert session._gdn_cursors[0].n_tokens == 11


def test_graph_lifecycle_survives_preserved_ticks_and_rejects_stale_replay():
    lifecycle = GraphLifecycle()
    lifecycle.captured()

    # Cursor-addressed graphs need no recapture when preserved turns grow the prefix.
    for _ in range(8):
        lifecycle.require_valid()
    assert lifecycle.capture_count == 1
    assert lifecycle.generation == 1

    lifecycle.invalidate()
    with pytest.raises(RuntimeError, match="stale"):
        lifecycle.require_valid()
    lifecycle.captured()
    lifecycle.require_valid()
    assert lifecycle.capture_count == 2
