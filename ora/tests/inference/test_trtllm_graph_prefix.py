"""CPU checks for visual and text-only graph prefixes."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from ora.inference.trtllm.graph_runner import Qwen35XdofGraphRunner
from ora.inference.trtllm.turn_protocol import TurnKind, TurnRoutingCfg

pytestmark = pytest.mark.cpu


def _runner(
    monkeypatch,
    *,
    visual=False,
    pixels=None,
    grid=None,
    input_capacity=None,
    text_excluded_token_id=None,
    allowed_token_ids_per_slot=((100,),),
    **runner_options,
):
    input_ids = torch.tensor([1, 90 if visual else 2, 3], dtype=torch.int32)
    image_calls = []
    append_calls = []
    installs = []

    def encode(pixels, grid):
        image_calls.append((pixels, grid))
        return torch.tensor([[19.0, 23.0]])

    def append(session, **kwargs):
        append_calls.append((session, kwargs))
        return SimpleNamespace(hidden_states=kwargs.get("inputs_embeds", kwargs.get("input_ids")))

    model = SimpleNamespace(
        multimodal_token_ids=torch.tensor([90]),
        text_embedding_layer=lambda ids: torch.stack((ids.float(), -ids.float()), dim=-1),
        mm_encoder=SimpleNamespace(encode_batched=encode),
        eviction_append=append,
    )
    dispositions = []
    session = SimpleNamespace(
        positions=SimpleNamespace(preserved_end=11),
        require_active=lambda: None,
        finish_turn=dispositions.append,
        prepare_graph_prefix=lambda **kwargs: append_calls.append(("prefix_boundary", kwargs)),
    )
    monkeypatch.setattr(
        "ora.inference.trtllm.graph_runner.install_fixed_grid_vision_capture",
        lambda model, grid: installs.append(grid) or ("grid", len(installs)),
    )
    monkeypatch.setattr("ora.inference.trtllm.graph_runner.activate_fixed_grid_vision", lambda model, key: None)
    monkeypatch.setattr(
        "ora.inference.trtllm.graph_runner.CudaTextGraph",
        lambda *args, **kwargs: SimpleNamespace(project_scores=kwargs["project_scores"]),
    )
    runner = Qwen35XdofGraphRunner(
        model,
        input_ids=input_ids,
        pixel_values=(torch.ones(1, 3) if visual else torch.empty(0)) if pixels is None else pixels,
        image_grid_thw=(torch.tensor([[1, 2, 2]]) if visual else torch.empty((0, 3))) if grid is None else grid,
        position_ids=torch.arange(3).view(1, 1, -1).repeat(3, 1, 1),
        allowed_token_ids_per_slot=allowed_token_ids_per_slot,
        input_capacity=input_capacity,
        text_stop_token_id=1,
        text_excluded_token_id=text_excluded_token_id,
        session=session,
        **runner_options,
    )
    return runner, image_calls, append_calls, installs, dispositions


@pytest.mark.parametrize("forward", ["_forward", "_action_from_route_forward", "_speculative_action_forward"])
def test_action_repeat_buffer_is_stable_and_decode_never_advances_it(monkeypatch, forward):
    runner, *_ = _runner(
        monkeypatch,
        allowed_token_ids_per_slot=((100, 101), (102, 103), (104, 105)),
        routing_cfg=TurnRoutingCfg(
            think_token_id=42,
            text_stop_token_id=1,
            action_allowed_ids_per_slot=((100, 101), (102, 103), (104, 105)),
        ),
        prevent_repeated_action_turns=True,
    )
    constraint = runner._previous_action_token_ids
    address = constraint.data_ptr()
    calls = []

    def decode(_session, **kwargs):
        calls.append(kwargs["previous_action_token_ids"].clone())
        return SimpleNamespace(token_ids=torch.tensor([100, 102, 104]))

    runner.model.eviction_decode_from_hidden = decode
    runner.model.eviction_decode_action_from_first = decode
    runner.model.eviction_route_from_hidden = lambda **_kwargs: SimpleNamespace(
        token_id=torch.tensor(100), scores=torch.tensor([[0.0, 2.0, 1.0]])
    )
    runner._route_output = SimpleNamespace(token_id=torch.tensor(100))
    runner._set_epoch_positions()
    getattr(runner, forward)()
    torch.testing.assert_close(constraint, torch.tensor([-1, -1, -1]))
    runner.set_previous_action_tokens(torch.tensor([100, 102, 104]))
    getattr(runner, forward)()
    getattr(runner, forward)()
    torch.testing.assert_close(constraint, torch.tensor([100, 102, 104]))
    runner.set_previous_action_tokens(None)
    getattr(runner, forward)()
    assert constraint.data_ptr() == address
    assert [tokens.tolist() for tokens in calls] == [
        [-1, -1, -1],
        [100, 102, 104],
        [100, 102, 104],
        [-1, -1, -1],
    ]


@pytest.mark.parametrize("forward", ["_forward", "_action_from_route_forward", "_speculative_action_forward"])
@pytest.mark.parametrize("trailing", [(), (7, 8)])
def test_final_action_code_and_trailing_tokens_share_one_append(monkeypatch, forward, trailing):
    schedule = ((100, 101), (102, 103), (104, 105))
    runner, _, append_calls, _, _ = _runner(
        monkeypatch,
        allowed_token_ids_per_slot=schedule,
        routing_cfg=TurnRoutingCfg(think_token_id=42, text_stop_token_id=1, action_allowed_ids_per_slot=schedule),
        action_trailing_token_ids=trailing,
    )
    decode_kwargs = []

    def decode(_session, **kwargs):
        decode_kwargs.append(kwargs)
        return SimpleNamespace(token_ids=torch.tensor([101, 102, 105]))

    runner.model.eviction_decode_from_hidden = decode
    runner.model.eviction_decode_action_from_first = decode
    runner.model.eviction_route_from_hidden = lambda **_kwargs: SimpleNamespace(
        token_id=torch.tensor(101), scores=torch.tensor([[0.0, 2.0, 1.0]])
    )
    runner._route_output = SimpleNamespace(token_id=torch.tensor(101))
    runner._set_epoch_positions()
    getattr(runner, forward)()

    assert [kwargs["append_final_token"] for kwargs in decode_kwargs] == [False]
    tail = append_calls[-1][1]
    assert tail["input_ids"].tolist() == [105, *trailing]
    assert tail["mrope_span"] == 1 + len(trailing)
    final_position = int(runner._decode_positions[0, 0, -1])
    expected_positions = torch.arange(final_position, final_position + 1 + len(trailing)).view(1, 1, -1).repeat(3, 1, 1)
    torch.testing.assert_close(tail["position_ids"], expected_positions)


@pytest.mark.parametrize("schedule", [((100,),), ((100, 101), (102,)), ((100,), (102, 103))])
def test_action_repeat_constraint_rejects_schedules_without_an_alternative(monkeypatch, schedule):
    with pytest.raises(ValueError, match="at least two choices in every slot"):
        _runner(monkeypatch, allowed_token_ids_per_slot=schedule, prevent_repeated_action_turns=True)


@pytest.mark.parametrize("candidate", [42, 43, 100, 101])
@pytest.mark.parametrize("override", [False, True])
def test_first_action_repeat_guard_preserves_route_and_applies_to_overrides(monkeypatch, candidate, override):
    schedule = ((100, 101), (102, 103))
    runner, *_ = _runner(
        monkeypatch,
        allowed_token_ids_per_slot=schedule,
        routing_cfg=TurnRoutingCfg(
            think_token_id=42,
            text_stop_token_id=1,
            task_done_token_id=43,
            action_allowed_ids_per_slot=schedule,
        ),
        prevent_repeated_action_turns=True,
    )
    runner.set_previous_action_tokens(torch.tensor([100, 102]), repeat_slot=torch.tensor(0))
    route = SimpleNamespace(token_id=torch.tensor(candidate), scores=torch.tensor([[100.0, 10.0, 5.0, 100.0]]))
    runner.model.eviction_route_from_hidden = lambda **_kwargs: route
    runner._set_epoch_positions()
    if override:
        runner._route_output = route
        runner._set_route_token(candidate)
    else:
        runner._route_forward()
    assert route.token_id.item() == (101 if candidate == 100 else candidate)
    assert runner._action_repeat_triggered.item() == (candidate == 100)
    assert runner.next_action_repeat_slot().item() == (0 if candidate == 100 else 1)


def test_repeat_guard_escalates_saturates_and_gradually_backs_off_without_mutating_history(monkeypatch):
    from ora.inference.trtllm._runtime import _select_guarded_action_token

    schedule = tuple((100 + slot * 2, 101 + slot * 2) for slot in range(5))
    runner, *_ = _runner(monkeypatch, allowed_token_ids_per_slot=schedule, prevent_repeated_action_turns=True)
    previous = torch.tensor([slot[0] for slot in schedule])
    target = torch.tensor(4)
    address = runner._action_repeat_slot.data_ptr()
    # Continued interventions hold at slot zero. Natural choices then relax
    # the constraint gradually, with a relapse moving it earlier again.
    interventions = [True] * 6 + [False, False, True, False, False, False, False]
    expected = [3, 2, 1, 0, 0, 0, 1, 2, 1, 2, 3, 4, 4]
    for intervene, next_slot in zip(interventions, expected, strict=True):
        runner.set_previous_action_tokens(previous, repeat_slot=target)
        runner._action_repeat_triggered.zero_()
        selected = []
        for slot, choices in enumerate(schedule):
            candidate = previous[slot]
            if slot == target.item() and not intervene:
                candidate = torch.tensor(next(token for token in choices if token != candidate.item()))
            selected.append(
                _select_guarded_action_token(
                    torch.tensor([[2.0, 1.0]]),
                    torch.tensor(choices),
                    selected,
                    runner._previous_action_token_ids,
                    runner._action_repeat_slot,
                    runner._action_repeat_triggered,
                    0.0,
                    1,
                    candidate_token=candidate,
                ).reshape(())
            )
        emitted = torch.stack(selected)
        assert not torch.equal(emitted, previous)
        assert runner.action_repeat_triggered.item() is intervene
        target = runner.next_action_repeat_slot()
        assert target.item() == next_slot
        torch.testing.assert_close(runner._previous_action_token_ids, previous)
        previous = emitted
    assert runner._action_repeat_slot.data_ptr() == address
    runner.set_previous_action_tokens(None)
    assert runner._action_repeat_slot.item() == 4


def test_tensor_temperature_updates_fixed_graph_buffers_without_host_scalar_reads(monkeypatch):
    runner, *_ = _runner(monkeypatch, dynamic_temperatures=True)
    runner.graph_lifecycle.captured()
    generation = runner.graph_lifecycle.generation
    addresses = (runner._text_temperature.data_ptr(), runner._action_temperature.data_ptr())
    temperature = torch.tensor(0.4)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("temperature update read a tensor scalar on the host")

    with monkeypatch.context() as patch:
        for method in ("__float__", "__bool__", "item"):
            patch.setattr(torch.Tensor, method, forbidden)
        runner.set_temperatures(text_temperature=0.7, action_temperature=temperature)
    temperature.fill_(0.9)
    torch.testing.assert_close(runner._text_temperature, torch.tensor(0.7))
    torch.testing.assert_close(runner._action_temperature, torch.tensor(0.4))
    runner.set_temperatures(text_temperature=0.1, action_temperature=0.2)
    torch.testing.assert_close(runner._action_temperature, torch.tensor(0.2))
    assert (runner._text_temperature.data_ptr(), runner._action_temperature.data_ptr()) == addresses
    assert runner.graph_lifecycle.valid and runner.graph_lifecycle.generation == generation


@pytest.mark.parametrize(
    "temperature,error",
    [
        (torch.tensor([0.4]), ValueError),
        (torch.tensor(1), ValueError),
        (torch.tensor(0.4, dtype=torch.float64), ValueError),
        (torch.tensor(float("nan")), RuntimeError),
        (torch.tensor(float("inf")), RuntimeError),
        (torch.tensor(-0.1), RuntimeError),
    ],
)
def test_tensor_temperature_rejects_invalid_values_before_updating_buffers(monkeypatch, temperature, error):
    runner, *_ = _runner(monkeypatch, dynamic_temperatures=True, text_temperature=0.1, action_temperature=0.2)
    with pytest.raises(error, match="temperature"):
        runner.set_temperatures(text_temperature=0.7, action_temperature=temperature)
    torch.testing.assert_close(runner._text_temperature, torch.tensor(0.1))
    torch.testing.assert_close(runner._action_temperature, torch.tensor(0.2))


def test_repeat_signal_requires_enabled_token_guard(monkeypatch):
    runner, *_ = _runner(monkeypatch)
    with pytest.raises(RuntimeError, match="repetition prevention is disabled"):
        _ = runner.action_repeat_triggered


@pytest.mark.parametrize("visual", [False, True])
@pytest.mark.parametrize("prime", [False, True])
def test_graph_embeds_prefix_without_vision_for_text_only_turn(monkeypatch, visual, prime):
    runner, image_calls, append_calls, installs, dispositions = _runner(monkeypatch, visual=visual)
    if prime:
        monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
        runner.prime_preserved_prefix()
        assert dispositions == ["preserve"]
    else:
        runner._set_epoch_positions()
        runner._prefix_forward()
        assert dispositions == []

    expected = torch.tensor([[1.0, -1.0], [19.0, 23.0] if visual else [2.0, -2.0], [3.0, -3.0]])
    assert len(image_calls) == len(installs) == int(visual)
    assert len(append_calls) == 2
    assert append_calls[0] == ("prefix_boundary", {"prefix_token_count": 3, "device": torch.device("cpu")})
    assert append_calls[1][0] is runner.session
    appended = append_calls[1][1]
    torch.testing.assert_close(appended["inputs_embeds"], expected)
    torch.testing.assert_close(appended["position_ids"], torch.arange(11, 14).view(1, 1, -1).repeat(3, 1, 1))
    assert appended["logical_token_count"] == appended["execution_token_count"] == 3
    assert appended["mrope_span"] == 3


@pytest.mark.parametrize(
    "visual,pixels,grid,match",
    [
        (True, torch.empty(0), torch.tensor([[1, 2, 2]]), "placeholders require"),
        (True, torch.ones(1, 3), torch.empty((0, 3)), "placeholders require"),
        (False, torch.ones(1, 3), torch.empty((0, 3)), "tensors require"),
        (False, torch.empty(0), torch.tensor([[1, 2, 2]]), "tensors require"),
    ],
)
def test_graph_rejects_inconsistent_visual_payload(monkeypatch, visual, pixels, grid, match):
    with pytest.raises(ValueError, match=match):
        _runner(monkeypatch, visual=visual, pixels=pixels, grid=grid)


@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("replay", [False, True])
def test_current_input_loading_refreshes_consumed_tokens_pixels_and_positions(monkeypatch, padded, replay):
    runner, image_calls, append_calls, _, _ = _runner(monkeypatch, visual=True, input_capacity=6 if padded else None)
    for index in range(3):
        count = 5 - index if padded else 3
        ids = torch.tensor([10 + index, 90, *range(20 + index, 20 + index + count - 2)], dtype=torch.int32)
        relative = torch.arange(count).view(1, 1, -1).repeat(3, 1, 1)
        relative[..., -1] += index
        span = int(relative.max()) + 1
        pixels = torch.full((1, 3), float(index + 2))
        runner.session.positions.preserved_end = 11 + 10 * index
        if replay:
            runner._prepare_replay_inputs(ids, pixels, relative, span)
        else:
            runner.load_inputs(input_ids=ids, pixel_values=pixels, position_ids=relative, mrope_span=span)
            runner._set_epoch_positions()
        runner._prefix_forward()
        appended = append_calls[-1][1]
        expected = torch.stack((ids.float(), -ids.float()), dim=-1)
        expected[1] = torch.tensor([19.0, 23.0])
        torch.testing.assert_close(appended["inputs_embeds"][:count], expected)
        torch.testing.assert_close(image_calls[-1][0], pixels)
        torch.testing.assert_close(appended["position_ids"][..., :count], relative + 11 + 10 * index)
        assert appended["logical_token_count"] == count
        assert appended["execution_token_count"] == runner.input_capacity == (6 if padded else 3)
        assert appended["mrope_span"] == span
        assert int(runner._valid_input_tokens) == count
        assert int(runner._decode_positions[..., 0].min()) == 11 + 10 * index + span
        if padded:
            assert torch.count_nonzero(appended["inputs_embeds"][count:]) == 0


@pytest.mark.parametrize("operator_chat", [False, True])
def test_runner_text_graph_projects_the_configured_completion_exclusion(monkeypatch, operator_chat):
    runner, *_ = _runner(monkeypatch, text_excluded_token_id=2 if operator_chat else None)
    scores = torch.tensor([[0.0, 3.0, 100.0, 2.0]])
    candidates = runner._text_decoder_graph.project_scores(scores)
    assert candidates.tolist() == ([1, 3] if operator_chat else [2, 2])
    torch.testing.assert_close(scores, torch.tensor([[0.0, 3.0, 100.0, 2.0]]))


@pytest.mark.parametrize("operator_chat", [False, True])
def test_runner_text_boundary_preserves_rvq_language_ids_and_separate_action_routing(monkeypatch, operator_chat):
    schedule = ((4,), (0, 2))
    routing = TurnRoutingCfg(
        think_token_id=2,
        text_stop_token_id=1,
        action_allowed_ids_per_slot=schedule,
        task_done_token_id=None if operator_chat else 6,
    )
    runner, *_ = _runner(
        monkeypatch,
        allowed_token_ids_per_slot=schedule,
        routing_cfg=routing,
        text_vocabulary_size=3,
        text_excluded_token_id=6 if operator_chat else None,
        text_temperature=0.7,
        text_top_k=1,
        action_temperature=0.3,
        action_top_k=2,
        dynamic_temperatures=True,
    )
    scores = torch.tensor([[0.0, 2.0, 3.0, 50.0, 60.0, 70.0, 4.0, 80.0]], dtype=torch.bfloat16)
    original = scores.clone()
    candidates = runner._text_decoder_graph.project_scores(scores)
    assert candidates.tolist() == ([2, 2] if operator_chat else [6, 6])
    torch.testing.assert_close(scores, original)

    calls = []

    def route(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(token_id=torch.tensor(4))

    def action(session, **kwargs):
        assert session is runner.session
        calls.append(kwargs)
        return SimpleNamespace(token_ids=torch.tensor([4, 2]))

    runner.model.eviction_route_from_hidden = route
    runner.model.eviction_decode_action_from_first = action
    runner._route_output = runner._route_forward()
    assert calls[0]["allowed_first_token_ids"] == ((2, 4) if operator_chat else (2, 4, 6))
    assert routing.route(int(runner._route_output.token_id)) is TurnKind.ACTION
    assert routing.route(2) is TurnKind.TEXT
    output = runner._action_from_route_forward()
    assert output.token_ids.tolist() == [4, 2]
    assert calls[1]["allowed_token_ids_per_slot"] == schedule
    assert calls[1]["temperature"] is runner._action_temperature
    assert calls[1]["top_k"] == 2
    assert runner._action_temperature.item() == pytest.approx(0.3)


@pytest.mark.parametrize("execution", ["capture", "replay", "speculative"])
@pytest.mark.parametrize("kind", [TurnKind.ACTION, TurnKind.TEXT])
def test_mixed_action_readiness_orders_callbacks_before_commit_and_filters_text(monkeypatch, execution, kind):
    schedule = tuple((100 + slot,) for slot in range(5))
    runner, _, _, _, dispositions = _runner(
        monkeypatch,
        allowed_token_ids_per_slot=schedule,
        routing_cfg=TurnRoutingCfg(
            think_token_id=42,
            text_stop_token_id=1,
            action_allowed_ids_per_slot=schedule,
        ),
    )
    first_token = 100 if kind is TurnKind.ACTION else 42
    selected_ids = (first_token, 101, 102, 103, 104)
    route_output = SimpleNamespace(token_id=torch.tensor(first_token))
    action_output = SimpleNamespace(token_ids=torch.tensor(selected_ids))
    calls = []
    text_tokens = []

    class Graph:
        def __init__(self, name):
            self.name = name

        def replay(self):
            calls.append(f"replay_{self.name}")

    graph_names = iter(("route", "action"))
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: Graph(next(graph_names)))
    monkeypatch.setattr(torch.cuda, "graph", lambda _graph: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: calls.append("sync"))
    monkeypatch.setattr(runner, "_route_forward", lambda: route_output)
    monkeypatch.setattr(runner, "_action_from_route_forward", lambda: action_output)

    def publish(callback):
        calls.append("ready")
        assert not dispositions
        callback(selected_ids)

    def finish(disposition):
        calls.append(("finish", disposition))
        dispositions.append(disposition)

    def decode_text(*, first_token_id, target_new_tokens, on_text_token):
        assert int(first_token_id) == 42
        calls.append("decode_text")
        for token_id in (42, 7, 1):
            on_text_token(token_id)
        return torch.tensor([42, 7, 1])

    monkeypatch.setattr(runner, "_publish_ready_action", publish)
    monkeypatch.setattr(runner, "_decode_text_graph", decode_text)
    runner.session.state = SimpleNamespace(turn_tokens=0, physical_tokens=11)
    runner.session.attention_cache = SimpleNamespace(preserved_tokens=11, transient_tokens=0, capacity=0)
    runner.session.attention_storage_generation = 0
    runner.session.require_kv_capacity = lambda _capacity: None
    runner.session.validate_graph_replay = lambda **_kwargs: None
    runner.session.record_graph_replay = lambda **_kwargs: calls.append("commit")
    runner.session.reset_graph_write_index_to_prefix_end = lambda: None
    runner.session.restore_gdn_from_graph_backup = lambda _backup: calls.append("restore")
    runner.session.clear_padded_attention_masks = lambda: None
    runner.session.finish_turn = finish
    runner._text_decoder_graph.reset = lambda: None

    callbacks = {
        "on_route": lambda route, token_id: calls.append(("route", route, token_id)),
        "on_action_ready": lambda token_ids: calls.append(("action", token_ids)),
        "on_text_token": text_tokens.append,
    }
    if execution == "capture":
        result = runner.capture_mixed(**callbacks)
    else:
        runner.graph_lifecycle.captured()
        if execution == "speculative":
            runner._speculative_graph = Graph("speculative")
            runner._speculative_output = SimpleNamespace(
                route_token_id=route_output.token_id,
                action_token_ids=action_output.token_ids,
            )
            runner._backup_physical_tokens = runner.session.state.physical_tokens
        else:
            runner._route_graph = Graph("route")
            runner._route_output = route_output
            runner._action_graph = Graph("action")
            runner._action_output = action_output
        result = runner.replay_mixed(
            input_ids=runner._input_ids.clone(),
            pixel_values=runner._pixel_values.clone(),
            **callbacks,
        )

    assert result.kind is kind
    route = ("route", kind, first_token)
    expected = ["replay_speculative", "ready", route] if execution == "speculative" else ["replay_route", "sync", route]
    if kind is TurnKind.ACTION:
        if execution != "speculative":
            expected += ["replay_action", "ready"]
        expected += [("action", selected_ids), "sync"]
        if execution != "capture":
            expected.append("commit")
        expected.append(("finish", "evict"))
        assert result.token_ids.tolist() == list(selected_ids)
        assert text_tokens == []
        assert runner.graph_lifecycle.valid
    else:
        if execution == "speculative":
            expected += ["sync", "restore", "sync"]
        elif execution == "replay":
            expected.append("commit")
        expected += ["decode_text", ("finish", "preserve")]
        assert result.token_ids.tolist() == text_tokens == [42, 7, 1]
        # Route graphs survive preserved text; a speculative-only capture has nothing left to replay.
        assert runner.graph_lifecycle.valid is (execution != "speculative")
    assert calls == expected
