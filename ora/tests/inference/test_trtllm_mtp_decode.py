"""Target-authoritative MTP control flow, independent of head prediction quality."""

from collections import Counter
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from ora.inference.trtllm._runtime import _select_guarded_action_token, _select_token_index
from ora.inference.trtllm.graph_runner import GraphLifecycle, _text_candidates
from ora.inference.trtllm.mtp import Qwen35MTPContext
from ora.inference.trtllm.mtp_graph import CudaMTPExecutor, Qwen35MTPGraphRunner
from ora.inference.trtllm.turn_protocol import TurnKind

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize("cuda_inputs", [False, True])
def test_warm_initializes_route_projection_on_a_disposable_session(monkeypatch, cuda_inputs):
    live = object()
    closed, capacities, allocations, route_sessions = [], [], [], []
    disposable = SimpleNamespace(
        require_kv_capacity=capacities.append,
        allocate_attention_storage=lambda capacity, **kwargs: allocations.append(("target", capacity, kwargs)),
        mtp=SimpleNamespace(
            allocate_attention_storage=lambda capacity, **kwargs: allocations.append(("mtp", capacity, kwargs))
        ),
        close=lambda: closed.append(True),
    )
    runner = object.__new__(Qwen35MTPGraphRunner)
    runner._session = live
    runner.model = SimpleNamespace(open_eviction_session=lambda **kwargs: disposable)
    runner._input_ids = SimpleNamespace(numel=lambda: 4, is_cuda=cuda_inputs)
    runner._action_token_count = 5
    runner._action_trailing_token_ids = (10, 11)
    runner._text_graph_capacity = 128
    runner._set_epoch_positions = lambda: None
    runner._route_forward = lambda: route_sessions.append(runner.session)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    runner.warm()

    assert route_sessions == [disposable]
    assert capacities == [11]
    assert allocations == (
        [("target", 11, {"max_sequence_tokens": 128}), ("mtp", 11, {"max_sequence_tokens": 128})] if cuda_inputs else []
    )
    assert closed == [True]
    assert runner.session is live


class _Target:
    def __init__(self, tokens, proposals):
        self.tokens = tokens
        self.proposals = proposals
        self.committed = []
        self.verified = []
        self.target_forward_calls = 0
        self.target_token_evaluations = 0
        self.capture_count = 0
        self.appends = []
        self._observation_ended = False

    def project(self, hidden, allowed):
        index = int(hidden[-1, 0])
        # The scripted target cycles so lookahead can score rows after termination.
        token = self.proposals[-index - 1] if index < 0 else self.tokens[index % len(self.tokens)]
        ids = list(range(8)) if allowed is None else list(dict.fromkeys(allowed))
        scores = torch.tensor([float(i) / 100 for i in range(len(ids))]).unsqueeze(0)
        scores[0, ids.index(token)] = 10.0
        return None if allowed is None else torch.tensor(ids), scores

    def action_choice(self, hidden, allowed, *, prefix, previous_action_token_ids, action_repeat_slot):
        ids, scores = self.project(hidden, allowed)
        intervened = torch.tensor(False)
        if previous_action_token_ids is not None:
            selected = _select_guarded_action_token(
                scores, ids, prefix, previous_action_token_ids, action_repeat_slot, intervened, 0.0, 0
            )
        else:
            selected = ids[_select_token_index(scores, 0.0, 0)]
        return selected.reshape(()), intervened

    def draft(self, known):
        assert not self._observation_ended, "draft requires every preceding accepted target observation"
        return torch.tensor([[-len(self.committed) - 2]])

    def text_candidates(self, hidden, *, stop_token_id, **kwargs):
        return torch.stack(
            [
                _text_candidates(self.project(row.unsqueeze(0), None)[1], stop_token_id, 0.0, 0, **kwargs)
                for row in hidden
            ]
        )

    def verify(self, tokens):
        self.verified.append(tokens.tolist())
        self.target_forward_calls += 1
        self.target_token_evaluations += 2
        return torch.tensor([[len(self.committed) + 1], [len(self.committed) + 2]])

    def commit(self, tokens, hidden, count, *, observe_mtp=True):
        self._observation_ended |= not observe_mtp
        self.committed.extend(tokens[:count].tolist())

    def append(self, tokens, *, observe_mtp=True):
        self._observation_ended |= not observe_mtp
        self.target_forward_calls += 1
        self.target_token_evaluations += tokens.numel()
        self.appends.append(tokens.reshape(-1).tolist())
        self.committed.extend(tokens.reshape(-1).tolist())
        return torch.tensor([[len(self.committed)]])


def _runner(tokens, proposals):
    runner = object.__new__(Qwen35MTPGraphRunner)
    runner._mtp_executor = _Target(tokens, proposals)
    runner._mtp_counts = Counter()
    runner._schedule = ((0, 1, 2),) * 5
    runner._action_token_count = 5
    runner._action_trailing_token_ids = ()
    runner._action_tail = torch.tensor([0])
    runner._previous_action_token_ids = None
    runner._action_repeat_slot = torch.tensor(4)
    runner._action_repeat_triggered = torch.tensor(False)
    runner._max_text_tokens = 6
    runner._text_stop_token_id = 6
    runner._task_done_token_id = 7
    runner._text_vocabulary_size = 7
    runner._text_excluded_token_id = None
    runner._text_trailing_token_ids = ()
    runner._text_graph_capacity = 100
    runner._session = SimpleNamespace(
        state=SimpleNamespace(task_done_token_id=None),
        attention_cache=SimpleNamespace(preserved_tokens=0, transient_tokens=0),
    )
    runner._session.mark_task_done = lambda token: setattr(runner._session.state, "task_done_token_id", token)
    return runner


@pytest.mark.parametrize("wrong_slots", [(), (1,), (2,), (3,), (4,), (1, 2, 3, 4)])
@pytest.mark.parametrize("trailers", [(), (6, 7)])
@pytest.mark.parametrize("repeat_guard", [False, True])
def test_action_proposals_never_change_target_tokens(wrong_slots, trailers, repeat_guard):
    tokens = [0, 1, 2, 1, 0]
    proposals = tokens.copy()
    for slot in wrong_slots:
        proposals[slot] = (proposals[slot] + 1) % 3
    runner = _runner(tokens, proposals)
    runner._action_trailing_token_ids = trailers
    runner._action_tail = torch.tensor([0, *trailers])
    if repeat_guard:
        runner._previous_action_token_ids = torch.tensor(tokens)
        runner._action_repeat_slot.fill_(1)
    expected = [0, 2, 2, 1, 0] if repeat_guard else tokens
    published = []
    output = runner._decode_action_mtp(torch.tensor(tokens[0]), published.append)
    assert output.tolist() == expected
    assert runner._mtp_executor.committed == [*expected, *trailers]
    assert published == [tuple(expected)]
    assert runner._mtp_counts["committed_tokens"] == len(tokens)
    assert runner._mtp_counts["action.accepted"] <= runner._mtp_counts["action.attempts"]
    assert runner.mtp_metrics["target_token_evaluations"] == (
        len(tokens) + len(trailers) + runner._mtp_counts["action.attempts"] - runner._mtp_counts["action.accepted"]
    )
    if trailers:
        assert runner._mtp_counts["action.slot_4.attempts"] == 0
        assert runner._mtp_executor.appends[-1] == [expected[-1], *trailers]
    else:
        assert runner._mtp_counts["action.final_proposal_bypasses"] == 0


def test_accepted_draft_cannot_commit_its_repeat_intervention():
    tokens = [0, 2, 0, 1, 0]
    proposals = [0, 1, 0, 1, 0]
    runner = _runner(tokens, proposals)
    runner._previous_action_token_ids = torch.tensor([0, 1, 0, 1, 0])
    runner._action_repeat_slot.fill_(1)
    output = runner._decode_action_mtp(torch.tensor(0), None)
    assert output.tolist() == tokens
    assert runner._mtp_executor.verified[0] == [0, 2]
    assert not runner.action_repeat_triggered
    assert int(runner.next_action_repeat_slot()) == 2


def test_verified_action_is_published_before_final_cache_completion():
    tokens = [0, 1, 2, 1, 0]
    runner = _runner(tokens, tokens)
    runner._action_trailing_token_ids = (6,)
    runner._action_tail = torch.tensor([0, 6])
    published = []
    runner._decode_action_mtp(
        torch.tensor(0),
        lambda ids: published.append((ids, list(runner._mtp_executor.committed))),
    )
    assert published == [(tuple(tokens), tokens[:-1])]
    assert runner._mtp_executor.committed == [*tokens, 6]
    assert runner._mtp_executor.appends == [[tokens[-1], 6]]


@pytest.mark.parametrize("action_count", [1, 2, 4, 5])
def test_grouped_action_tail_consumes_final_code_once_after_publication(action_count):
    tokens = [0, 1, 2, 1, 0][:action_count]
    runner = _runner(tokens, tokens)
    runner._action_token_count = len(tokens)
    runner._schedule = runner._schedule[: len(tokens)]
    runner._action_trailing_token_ids = (6, 7)
    runner._action_tail = torch.tensor([0, 6, 7])
    ready = []

    output = runner._decode_action_mtp(
        torch.tensor(tokens[0]), lambda ids: ready.append((ids, list(runner._mtp_executor.committed)))
    )

    assert output.tolist() == tokens
    assert ready == [(tuple(tokens), tokens[:-1])]
    assert runner._mtp_executor.appends[-1] == [tokens[-1], 6, 7]
    assert runner._mtp_executor.committed == [*tokens, 6, 7]
    assert runner.mtp_metrics["target_token_evaluations"] == len(tokens) + 2
    assert runner._mtp_counts[f"action.slot_{action_count - 1}.attempts"] == 0


def test_only_target_repeat_intervention_controls_the_next_turn():
    tokens = [0, 1, 0, 1, 0]
    runner = _runner(tokens, [0, 2, 0, 1, 0])
    runner._previous_action_token_ids = torch.tensor(tokens)
    runner._action_repeat_slot.fill_(1)
    output = runner._decode_action_mtp(torch.tensor(0), None)
    assert output.tolist() == [0, 2, 0, 1, 0]
    assert runner.action_repeat_triggered
    assert int(runner.next_action_repeat_slot()) == 0


@pytest.mark.parametrize("repeat_guard", [False, True])
def test_duplicate_legal_ids_use_canonical_projector_mapping(repeat_guard):
    tokens = [0, 2, 0, 1, 0]
    runner = _runner(tokens, tokens)
    runner._schedule = ((0, 1, 1, 2),) * 5
    if repeat_guard:
        runner._previous_action_token_ids = torch.tensor([0, 1, 0, 1, 0])
        runner._action_repeat_slot.fill_(1)
    assert runner._decode_action_mtp(torch.tensor(0), None).tolist() == tokens
    assert runner._mtp_executor.committed == tokens


@pytest.mark.parametrize("repeat_guard", [False, True])
def test_action_choice_projects_only_canonical_allowed_rows(monkeypatch, repeat_guard):
    model = SimpleNamespace(lm_head=torch.nn.Linear(3, 3, bias=False))
    with torch.no_grad():
        model.lm_head.weight.copy_(torch.eye(3))
    executor = CudaMTPExecutor(model, SimpleNamespace(mtp=object()), capacity_tokens=10)
    monkeypatch.setattr(executor, "_run", lambda key, inputs, forward: forward(*inputs))

    token, intervened = executor.action_choice(
        torch.tensor([[100.0, 3.0, 2.0]]),
        (2, 1, 1),
        prefix=[],
        previous_action_token_ids=torch.tensor([1]) if repeat_guard else None,
        action_repeat_slot=torch.tensor(0),
    )

    assert token.item() == (2 if repeat_guard else 1)
    assert intervened.item() is repeat_guard


def _observation_executor(monkeypatch):
    """Replay cached executor closures with observable target and MTP calls."""
    context = Qwen35MTPContext(SimpleNamespace(layer_idx=7), torch.nn.Embedding(8, 3))
    observations, committed, replays, operations = [], [], [], {}
    context.observe = lambda hidden, embeddings, positions: observations.append(hidden.clone())
    context.prepare_decode_graph_append = lambda **kwargs: None
    context.record_observation_graph_replay = lambda count, **kwargs: replays.append(count)
    session = SimpleNamespace(
        mtp=context,
        positions=SimpleNamespace(next_position=0),
        prepare_decode_graph_append=lambda **kwargs: None,
        record_decode_graph_replay=lambda **kwargs: None,
        commit_verification_prefix=lambda count, **kwargs: committed.append(count),
    )

    def forward(session, *, input_ids, position_ids, mrope_span):
        hidden = context.embed_tokens(input_ids) * 2
        committed.extend(input_ids.tolist())
        if context.observation_enabled:
            context.observe(hidden, context.embed_tokens(input_ids), position_ids)
        return SimpleNamespace(hidden_states=hidden)

    executor = CudaMTPExecutor(
        SimpleNamespace(eviction_append=forward, text_embedding_layer=context.embed_tokens), session, capacity_tokens=64
    )
    monkeypatch.setattr(executor, "_prepare", lambda device: None)
    monkeypatch.setattr(executor, "_require_target_capacity", lambda count: None)

    def run(key, inputs, forward, *, prepare, stateful):
        assert stateful
        prepare()
        return operations.setdefault(key, forward)(*inputs)

    monkeypatch.setattr(executor, "_run", run)
    return executor, observations, committed, replays


@pytest.mark.parametrize("count", [1, 2, 3])
def test_boundary_and_observed_append_replays_do_not_share_observation_policy(monkeypatch, count):
    executor, observations, committed, replays = _observation_executor(monkeypatch)
    tokens = torch.arange(count)
    for observe in (False, True, False, True):
        before = len(observations)
        hidden = executor.append(tokens, observe_mtp=observe)
        torch.testing.assert_close(hidden, executor.model.text_embedding_layer(tokens) * 2)
        assert len(observations) == before + observe
    assert committed == tokens.tolist() * 4
    assert replays == [count, count]
    assert executor.target_forward_calls == 4
    assert executor.target_token_evaluations == 4 * count


@pytest.mark.parametrize("count", [1, 2])
def test_terminal_commit_keeps_target_frontier_without_an_mtp_observation(monkeypatch, count):
    executor, observations, committed, replays = _observation_executor(monkeypatch)
    tokens = torch.tensor([2, 3])
    hidden = torch.randn(2, 3)
    executor.commit(tokens, hidden, count, observe_mtp=False)
    assert committed == [count]
    assert observations == replays == []
    executor.commit(tokens, hidden, count)
    assert committed == [count, count]
    torch.testing.assert_close(observations[0], hidden[:count])
    assert replays == [count]


@pytest.mark.parametrize("already_suspended", [False, True])
def test_target_append_error_restores_prior_observation_mode(monkeypatch, already_suspended):
    executor, observations, committed, replays = _observation_executor(monkeypatch)
    context = executor.session.mtp

    def fail(*args, **kwargs):
        assert not context.observation_enabled
        raise RuntimeError("target append failed")

    monkeypatch.setattr(executor.model, "eviction_append", fail)
    with context.suspend_observation() if already_suspended else nullcontext():
        with pytest.raises(RuntimeError, match="target append failed"):
            executor.append(torch.tensor([2]), observe_mtp=False)
        assert context.observation_enabled is not already_suspended
    assert context.observation_enabled
    assert observations == committed == replays == []
    assert executor.target_forward_calls == executor.target_token_evaluations == 0


def test_action_capture_replays_dynamic_guard_inputs_without_committing_draft_interventions(monkeypatch):
    model = SimpleNamespace(lm_head=torch.nn.Linear(3, 3, bias=False))
    with torch.no_grad():
        model.lm_head.weight.copy_(torch.eye(3))
    executor = CudaMTPExecutor(model, SimpleNamespace(mtp=object()), capacity_tokens=10)
    runner = _runner([0, 1, 0, 1, 0], [0, 1, 0, 1, 0])
    runner._mtp_executor = executor
    operations = {}
    capture_passes = []

    def run(key, inputs, forward):
        flag_before = runner._action_repeat_triggered.clone()
        if key not in operations:
            buffers = tuple(value.detach().clone() for value in inputs)
            for stage in ("warmup", "capture"):
                output = forward(*buffers)
                capture_passes.append(stage)
                torch.testing.assert_close(runner._action_repeat_triggered, flag_before)
            operations[key] = (buffers, forward, output)
        buffers, captured_forward, output = operations[key]
        for buffer, value in zip(buffers, inputs, strict=True):
            buffer.copy_(value)
        replay_output = captured_forward(*buffers)
        for destination, value in zip(output, replay_output, strict=True):
            destination.copy_(value)
        torch.testing.assert_close(runner._action_repeat_triggered, flag_before)
        return output

    monkeypatch.setattr(executor, "_run", run)

    def select(prefix, previous, slot, *, authoritative=False, hidden=(0.0, 3.0, 2.0)):
        runner._previous_action_token_ids = torch.tensor(previous)
        runner._action_repeat_slot = torch.tensor(slot)
        return runner._action_select(
            torch.tensor([hidden]), [torch.tensor(token) for token in prefix], authoritative=authoritative
        )

    previous = [0, 1, 0, 1, 0]
    first = select([0], previous, 1)
    assert first.item() == 2
    assert not runner.action_repeat_triggered
    assert select([2], previous, 1).item() == 1
    assert first.item() == 2
    assert select([0], [2, 1, 0, 1, 0], 1).item() == 1
    assert select([0], previous, 3).item() == 1
    assert not runner.action_repeat_triggered

    assert select([0], previous, 1, authoritative=True).item() == 2
    assert runner.action_repeat_triggered
    assert select([0], previous, 1, authoritative=True, hidden=(0.0, 4.0, 3.0)).item() == 2
    assert select([0], previous, 1, authoritative=True, hidden=(0.0, 3.0, 4.0)).item() == 2
    assert runner.action_repeat_triggered
    assert len(operations) == 1
    assert capture_passes == ["warmup", "capture"]
    buffers, _, (_, intervened) = next(iter(operations.values()))
    assert len(buffers) == 4
    assert not intervened


@pytest.mark.parametrize("proposals", [[0, 2, 3, 6], [0, 1, 4, 6], [0, 7, 7, 7]])
def test_text_acceptance_rejection_and_terminal_proposals(proposals):
    tokens = [0, 2, 3, 6]
    runner = _runner(tokens, proposals)
    published = []
    output = runner._decode_text_mtp(torch.tensor(0), None, published.append)
    assert output.tolist() == tokens
    assert published == tokens
    assert runner._mtp_executor.committed == tokens
    assert all(7 not in pair for pair in runner._mtp_executor.verified)


@pytest.mark.parametrize("proposals", [[0, 2, 7], [0, 1, 3], [0, 7, 7]])
def test_task_done_is_emitted_but_never_committed(proposals):
    tokens = [0, 2, 7]
    runner = _runner(tokens, proposals)
    published = []
    output = runner._decode_text_mtp(torch.tensor(0), None, published.append)
    assert output.tolist() == tokens
    assert published == tokens
    assert runner._mtp_executor.committed == tokens[:-1]
    assert runner.session.state.task_done_token_id == 7
    assert all(7 not in pair for pair in runner._mtp_executor.verified)


def test_forced_stop_and_stop_suppression_apply_to_target_and_draft():
    runner = _runner([0, 6, 2, 3, 4, 5], [0, 6, 2, 3, 4, 5])
    # Task completion takes precedence over benchmark forcing, so exclude it
    # here to exercise the ordinary stop-excluding candidate.
    runner._task_done_token_id = None
    runner._text_vocabulary_size = 7
    output = runner._decode_text_mtp(torch.tensor(0), 4, None)
    assert len(output) == 4
    assert output[-1] == 6
    assert 6 not in output[:-1]
    assert runner._mtp_executor.committed == output.tolist()
    assert runner._mtp_counts["text.forced_choices"] == 2


def test_forced_stop_does_not_turn_incorrect_proposals_into_measured_acceptance():
    runner = _runner([0, 2, 3, 4], [0, 1, 1, 1])
    assert runner._decode_text_mtp(torch.tensor(0), 4, None).tolist() == [0, 2, 3, 6]
    assert runner._mtp_counts["text.attempts"] == 2
    assert runner._mtp_counts["text.accepted"] == 0
    assert runner._mtp_counts["text.verifications"] == 3
    assert runner.mtp_metrics["text.acceptance"] == 0
    assert runner.mtp_metrics["target_token_evaluations"] == 6


def _captured_runner():
    calls = []
    runner = object.__new__(Qwen35MTPGraphRunner)
    runner._lifecycle = GraphLifecycle()
    runner._route_graph = SimpleNamespace(replay=lambda: calls.append("prefix"))
    runner._action_graph = None
    runner._text_decoder_graph = SimpleNamespace(reset=lambda: calls.append("reset_text"))
    runner._mtp_executor = SimpleNamespace(
        reset=lambda: calls.append("reset_mtp"), disable=lambda: calls.append("disable_decode")
    )
    runner._session = SimpleNamespace(
        attention_storage_generation=2,
        mtp=SimpleNamespace(
            storage_generation=3,
            record_observation_graph_replay=lambda *args, **kwargs: calls.append("record_mtp"),
        ),
        state=SimpleNamespace(turn_tokens=0),
        require_active=lambda: None,
        validate_graph_replay=lambda **kwargs: calls.append(("validate", kwargs)),
        record_graph_replay=lambda **kwargs: calls.append("record_target"),
        finish_turn=lambda disposition: calls.append(disposition),
        close=lambda: calls.append("close"),
    )
    runner._prepare_capture()
    runner._lifecycle.captured()
    runner._set_epoch_positions = lambda: None
    runner._override_route_token = lambda token: None
    runner._route_output = SimpleNamespace(token_id=torch.tensor(1))
    runner._task_done_token_id = None
    runner._logical_input_tokens = 3
    runner._prefix_mrope_span = 2
    runner._padded_prefix = True
    runner._input_capacity = 8
    runner._decode_action_mtp = lambda *args: torch.tensor([1, 2])
    runner._decode_text_mtp = lambda *args: torch.tensor([1, 6])
    return runner, calls


@pytest.mark.parametrize("changed_cache", ["target", "mtp"])
def test_reusable_prefix_invalidates_both_prefix_and_executor_when_either_cache_moves(changed_cache):
    runner, calls = _captured_runner()
    assert runner.has_reusable_mixed_graphs()
    assert runner._action_graph is None
    if changed_cache == "target":
        runner.session.attention_storage_generation += 1
    else:
        runner.session.mtp.storage_generation += 1

    assert not runner.refresh_graph_validity()
    assert runner._route_graph is None
    assert calls == ["reset_mtp", "reset_text"]
    assert not runner.has_reusable_mixed_graphs()


@pytest.mark.parametrize("kind", [TurnKind.TEXT, TurnKind.ACTION])
def test_initialized_prefix_and_executor_remain_reusable_after_completed_turn(kind):
    runner, calls = _captured_runner()
    runner._routing_cfg = SimpleNamespace(route=lambda token: kind)
    prefix = runner._route_graph

    result = runner._run_mixed()

    assert result.kind is kind
    assert calls[0] == ("validate", {"token_count": 3, "mrope_span": 2, "physical_token_count": 8})
    assert calls[1:4] == ["prefix", "record_target", "record_mtp"]
    assert calls[-2:] == ["disable_decode", "preserve" if kind is TurnKind.TEXT else "evict"]
    assert runner.has_reusable_mixed_graphs()
    assert runner._route_graph is prefix
    assert "reset_mtp" not in calls


def test_first_capture_discards_recurrent_zero_initialization_before_reuse():
    runner, calls = _captured_runner()
    runner._routing_cfg = SimpleNamespace(route=lambda token: TurnKind.ACTION)
    runner.session.state.turn_tokens = 3

    runner._run_mixed(prefix_committed=True)

    assert calls == ["disable_decode", "evict", "reset_mtp", "reset_text"]
    assert not runner.has_reusable_mixed_graphs()


def test_padded_prefix_capacity_fails_before_replay_or_decode():
    runner, calls = _captured_runner()

    def validate(**kwargs):
        assert kwargs["token_count"] == 3
        assert kwargs["physical_token_count"] == 8
        raise ValueError("only six physical K/V rows remain")

    runner.session.validate_graph_replay = validate
    with pytest.raises(ValueError, match="six physical K/V"):
        runner._run_mixed()
    assert calls == ["close"]
