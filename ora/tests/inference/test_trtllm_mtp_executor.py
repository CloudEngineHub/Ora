"""CUDA executor lifecycle parity with a small stateful tensor target."""

from collections import Counter
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from ora.inference.trtllm._runtime import (
    GDNLayerRuntimeState,
    GDNRecurrentCursor,
    GDNVerificationBuffers,
    PreservedTransientKVCache,
    Qwen35EvictionRuntimeSession,
    _grouped_query_attention,
)
from ora.inference.trtllm.graph_runner import GraphLifecycle, _text_candidates
from ora.inference.trtllm.mtp import Qwen35MTPContext
from ora.inference.trtllm.mtp_graph import CudaMTPExecutor, Qwen35MTPGraphRunner
from ora.inference.trtllm.turn_protocol import TurnKind

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("rows", [1, 2])
@torch.no_grad()
def test_text_candidate_graph_projects_every_row_and_replays_without_rng(rows):
    model = _TensorTarget("cuda")
    executor = CudaMTPExecutor(model, model.open_session(), capacity_tokens=64)
    hidden = torch.arange(rows * 4, device="cuda", dtype=torch.float32).view(rows, 4) / 8
    options = dict(text_vocabulary_size=8, task_done_token_id=15, excluded_token_id=3)
    rng_state = torch.cuda.get_rng_state()
    try:
        for trial in range(3):
            hidden.mul_(-1).add_(trial / 8)
            candidates = executor.text_candidates(hidden, stop_token_id=6, **options)
            scores = model.lm_head(hidden).cpu()
            expected = torch.stack([_text_candidates(row.unsqueeze(0), 6, 0.0, 0, **options) for row in scores])
            torch.testing.assert_close(candidates.cpu(), expected, rtol=0, atol=0)
            assert candidates.shape == (rows, 2)
        assert executor.capture_count == 1
        torch.testing.assert_close(torch.cuda.get_rng_state(), rng_state, rtol=0, atol=0)
    finally:
        executor.reset()
        executor.session.close()


@pytest.mark.parametrize("guarded", [False, True])
@torch.no_grad()
def test_action_choice_graph_replays_live_guards_and_clears_local_intervention(guarded):
    model = _TensorTarget("cuda")
    model.lm_head.weight.zero_()
    model.lm_head.weight[2, 0], model.lm_head.weight[4, 0], model.lm_head.weight[6, 0] = 1, 2, 3
    executor = CudaMTPExecutor(model, model.open_session(), capacity_tokens=64)
    hidden = torch.tensor([[1.0, 0, 0, 0]], device="cuda")
    prefix = torch.tensor(1, device="cuda")
    previous = torch.tensor([1, 6, 3], device="cuda")
    repeat_slot = torch.tensor(1, device="cuda")
    cases = [
        (1, 1, 1, 6, 4, True),
        (1, 0, 1, 6, 6, False),
        (1, 1, 0, 6, 6, False),
        (-1, 1, 1, 6, 2, False),
        (-1, 1, 1, 2, 4, True),
    ]
    rng_state = torch.cuda.get_rng_state()
    try:
        for value, prefix_id, slot, previous_id, guarded_id, intervention in cases:
            hidden[0, 0] = value
            prefix.fill_(prefix_id)
            repeat_slot.fill_(slot)
            previous[1] = previous_id
            selected, flag = executor.action_choice(
                hidden,
                (6, 2, 6, 4),
                prefix=[prefix],
                previous_action_token_ids=previous if guarded else None,
                action_repeat_slot=repeat_slot,
            )
            assert int(selected) == (guarded_id if guarded else (6 if value > 0 else 2))
            assert bool(flag) == (guarded and intervention)
        assert executor.capture_count == 1
        torch.testing.assert_close(torch.cuda.get_rng_state(), rng_state, rtol=0, atol=0)
    finally:
        executor.reset()
        executor.session.close()


class _CumulativeRecurrent:
    """Keep exact recurrent sums so rejected-frontier errors remain observable."""

    token_dim = 0

    def empty_state(self):
        return GDNLayerRuntimeState()

    def clone_state(self, state):
        return GDNLayerRuntimeState(
            conv_state=None if state.conv_state is None else state.conv_state.clone(),
            recurrent_state=None if state.recurrent_state is None else state.recurrent_state.clone(),
        )

    def run_recurrent(self, hidden, state):
        if not state.initialized:
            state.conv_state = torch.zeros_like(hidden[:1])
            state.recurrent_state = torch.zeros_like(hidden[:1])
        output = hidden.cumsum(dim=0) + state.recurrent_state
        state.conv_state.copy_(hidden[-1:])
        state.recurrent_state.copy_(output[-1:])
        return output

    def make_verification_buffers(self, state, *, token_count):
        return GDNVerificationBuffers(
            conv_states=state.conv_state.new_empty(1, token_count, state.conv_state.shape[-1]),
            recurrent_states=state.recurrent_state.new_empty(1, token_count, state.recurrent_state.shape[-1]),
            token_count=token_count,
        )

    def run_verification(self, hidden, state, buffers):
        output = []
        for index, row in enumerate(hidden.split(1)):
            output.append(self.run_recurrent(row, state))
            buffers.conv_states[:, index].copy_(state.conv_state)
            buffers.recurrent_states[:, index].copy_(state.recurrent_state)
        return torch.cat(output)


def _attend(cache, query, key, value):
    if cache.paged_tables is not None:
        key = key.transpose(1, 2).reshape(-1, key.shape[1], key.shape[-1])
        value = value.transpose(1, 2).reshape(-1, value.shape[1], value.shape[-1])
    live = cache.graph_append_key_length
    rows = torch.arange(query.shape[0], device=query.device)[:, None]
    columns = torch.arange(key.shape[0], device=query.device)[None, :]
    mask = columns <= live - query.shape[0] + rows
    return _grouped_query_attention(query, key, value, mask, scale=0.5)


class _PairHead:
    layer_idx = 2
    self_attn = SimpleNamespace(num_key_value_heads=1, head_dim=4)

    def _project(self, hidden, embeddings, positions, context):
        pairs = (hidden + 2 * embeddings + positions[0, 0, :, None] / 8).unsqueeze(1)
        key, value = context.append_attention_layer(self.layer_idx, pairs, pairs / 16)
        return torch.zeros_like(pairs), key, value

    def eviction_observe(self, hidden, embeddings, positions, context):
        self._project(hidden, embeddings, positions, context)

    def eviction_forward(self, hidden, embeddings, positions, context):
        query, key, value = self._project(hidden, embeddings, positions, context)
        return _attend(context.attention_cache, query, key, value)


class _TensorTarget:
    def __init__(self, device):
        self.text_embedding_layer = nn.Embedding(16, 4, device=device)
        self.lm_head = nn.Linear(4, 16, bias=False, device=device)
        self.text_embedding_layer.weight.copy_(torch.arange(64, device=device).reshape(16, 4).remainder(7) / 8)
        self.lm_head.weight.copy_(torch.arange(64, device=device).reshape(16, 4).remainder(9) / 16)

    def open_session(self):
        session = Qwen35EvictionRuntimeSession(
            {0: GDNRecurrentCursor(_CumulativeRecurrent())},
            PreservedTransientKVCache((1,), token_dim=0),
            transactional=False,
        )
        session.configure_attention_rows(
            (1, 4), dtype=self.text_embedding_layer.weight.dtype, device=self.text_embedding_layer.weight.device
        )
        session.mtp = Qwen35MTPContext(_PairHead(), self.text_embedding_layer)
        return session

    def eviction_full_scores_from_hidden(self, hidden):
        return self.lm_head(hidden)

    def eviction_append(self, session, *, input_ids, position_ids, mrope_span):
        embeddings = self.text_embedding_layer(input_ids)

        def forward():
            hidden = session.run_gdn_layer(0, embeddings)
            query = torch.zeros_like(hidden).unsqueeze(1)
            key, value = session.append_attention_layer(1, hidden.unsqueeze(1), hidden.unsqueeze(1) / 16)
            hidden = hidden + _attend(session.attention_cache, query, key, value)
            if session.mtp.observation_enabled:
                session.mtp.observe(hidden, embeddings, position_ids)
            return hidden

        hidden, _ = session.execute_model_append(
            execution_token_count=input_ids.numel(),
            logical_token_count=input_ids.numel(),
            mrope_span=mrope_span,
            callback=forward,
        )
        return SimpleNamespace(hidden_states=hidden)


def _append(model, session, ids):
    positions = (torch.arange(ids.numel(), device=ids.device) + session.positions.next_position).view(1, 1, -1)
    return model.eviction_append(
        session,
        input_ids=ids,
        position_ids=positions.expand(3, 1, -1),
        mrope_span=ids.numel(),
    ).hidden_states


def _append_sequential(model, session, ids):
    return torch.cat([_append(model, session, row) for row in ids.split(1)])


def _prefix_runner(model, session, ids, capacity):
    buffers = ids.clone()
    positions = (torch.arange(ids.numel(), device=ids.device) + session.positions.next_position).view(1, 1, -1)

    def forward():
        hidden = model.eviction_append(
            session,
            input_ids=buffers,
            position_ids=positions.expand(3, 1, -1),
            mrope_span=ids.numel(),
        ).hidden_states
        return SimpleNamespace(
            hidden_states=hidden,
            token_id=model.eviction_full_scores_from_hidden(hidden[-1:]).argmax().reshape(()),
        )

    runner = object.__new__(Qwen35MTPGraphRunner)
    runner.model = model
    runner._session = session
    runner._route_graph = None
    runner._action_graph = None
    runner._input_ids = buffers
    runner._padded_prefix = False
    runner._input_capacity = ids.numel()
    runner._logical_input_tokens = runner._prefix_mrope_span = ids.numel()
    runner._max_text_tokens = runner._action_token_count = 2
    runner._schedule = (tuple(range(16)),) * 2
    runner._previous_action_token_ids = None
    runner._action_repeat_slot = ids.new_zeros(())
    runner._action_repeat_triggered = torch.zeros((), dtype=torch.bool, device=ids.device)
    runner._task_done_token_id = None
    runner._routing_cfg = SimpleNamespace(route=lambda token: TurnKind.ACTION)
    runner._text_trailing_token_ids = runner._action_trailing_token_ids = ()
    runner._action_tail = ids.new_zeros(1)
    runner._text_graph_capacity = capacity
    runner._mtp_executor = CudaMTPExecutor(model, session, capacity_tokens=capacity)
    runner._mtp_counts = Counter()
    runner._text_decoder_graph = SimpleNamespace(reset=lambda: None)
    runner._lifecycle = GraphLifecycle()
    runner._mtp_prefix_storage_generation = None
    runner._route_forward = forward
    runner._set_epoch_positions = lambda: positions.copy_(
        torch.arange(ids.numel(), device=ids.device) + session.positions.next_position
    )
    return runner


def _capture_prefix(model, session, ids, capacity):
    runner = _prefix_runner(model, session, ids, capacity)
    runner._prepare_prefix()

    def replay(next_ids):
        runner._input_ids.copy_(next_ids)
        runner._set_epoch_positions()
        runner._route_graph.replay()
        session.record_graph_replay(token_count=ids.numel(), mrope_span=ids.numel())
        session.mtp.record_observation_graph_replay(ids.numel(), had_pending=False)
        return runner._route_output.hidden_states

    return runner, replay


def _assert_same_session(actual, expected):
    assert actual.state == expected.state
    assert actual.positions == expected.positions
    actual_cursor = actual._gdn_cursors[0]
    expected_cursor = expected._gdn_cursors[0]
    assert actual_cursor.n_tokens == expected_cursor.n_tokens
    torch.testing.assert_close(actual_cursor._state.conv_state, expected_cursor._state.conv_state, rtol=0, atol=0)
    torch.testing.assert_close(
        actual_cursor._state.recurrent_state, expected_cursor._state.recurrent_state, rtol=0, atol=0
    )
    for actual_cache, expected_cache, layer_id in (
        (actual.attention_cache, expected.attention_cache, 1),
        (actual.mtp.attention_cache, expected.mtp.attention_cache, 2),
    ):
        assert actual_cache.preserved_tokens == expected_cache.preserved_tokens
        assert actual_cache.transient_tokens == expected_cache.transient_tokens
        torch.testing.assert_close(
            actual_cache.resident(layer_id), expected_cache.resident(layer_id), rtol=1e-5, atol=2e-5
        )
    assert actual.mtp.has_pending == expected.mtp.has_pending
    if actual.mtp.has_pending:
        torch.testing.assert_close(actual.mtp.pending_hidden, expected.mtp.pending_hidden, rtol=1e-5, atol=2e-5)
        torch.testing.assert_close(actual.mtp.pending_position, expected.mtp.pending_position, rtol=0, atol=0)


def _storage_identity(session):
    target = session.attention_cache.snapshot()
    mtp = session.mtp.attention_cache.snapshot()
    return (
        session.attention_cache.storage_generation,
        session.mtp.storage_generation,
        *(value.data_ptr() for value in (*target.keys, *target.values, *mtp.keys, *mtp.values)),
        session._gdn_cursors[0]._state.conv_state.data_ptr(),
        session._gdn_cursors[0]._state.recurrent_state.data_ptr(),
        session.mtp.pending_hidden.data_ptr(),
        session.mtp.pending_position.data_ptr(),
    )


@torch.inference_mode()
@pytest.mark.parametrize("restore_before_capture", [False, True])
def test_executor_capture_commit_and_eviction_preserve_storage(restore_before_capture):
    device = torch.device("cuda")
    model = _TensorTarget(device)
    actual, reference = model.open_session(), model.open_session()
    initial_ids = torch.arange(60, device=device).remainder(16)
    for session in (actual, reference):
        _append(model, session, initial_ids)
        session.finish_turn("preserve")
    assert actual.attention_cache.capacity == 64
    capacity = 16384 if restore_before_capture else 64
    if restore_before_capture:
        portable = actual.export_portable_state(device="cpu")
        actual = model.open_session()
        actual.import_portable_state(portable, device=device)
        assert actual.attention_cache.capacity == 60
        assert actual.mtp.attention_cache.capacity == 59
        _assert_same_session(actual, reference)
    caches = ((actual.attention_cache, 1), (actual.mtp.attention_cache, 2))
    preserved = [tuple(value.clone() for value in cache.resident(layer_id)) for cache, layer_id in caches]
    runner, prefix = _capture_prefix(model, actual, torch.tensor([4, 8], device=device), capacity)
    prefix_graph = runner._route_graph
    storage = _storage_identity(actual)
    assert actual.attention_cache.capacity == capacity
    assert actual.mtp.attention_cache.capacity == capacity
    executor = runner._mtp_executor
    preserved_turns = (1, 4) if restore_before_capture else (4,)
    retained_operations = None

    for turn, accepted_count in enumerate((2, 1, 2, 1, 2)):
        prefix_ids = torch.tensor([4 + turn, 8 + turn], device=device)
        prefix_hidden = prefix(prefix_ids)
        expected_prefix_hidden = _append_sequential(model, reference, prefix_ids)
        torch.testing.assert_close(prefix_hidden, expected_prefix_hidden, rtol=1e-5, atol=2e-5)
        torch.testing.assert_close(
            runner._route_output.token_id,
            model.eviction_full_scores_from_hidden(expected_prefix_hidden[-1:]).argmax(),
            rtol=0,
            atol=0,
        )
        _assert_same_session(actual, reference)
        tokens = torch.tensor([2 + turn, 14 - turn], device=device)
        draft = executor.draft(tokens[:1])
        torch.testing.assert_close(draft, reference.mtp.draft(tokens[:1]), rtol=1e-5, atol=2e-5)
        canonical_ids, scores = executor.project(draft, None)
        assert canonical_ids is None
        torch.testing.assert_close(scores, model.eviction_full_scores_from_hidden(draft))
        _assert_same_session(actual, reference)

        before = reference.snapshot_for_graph_capture(max_turn_tokens=2, allow_open_turn=True)
        expected_hidden = _append_sequential(model, reference, tokens)
        reference.restore_after_graph_capture(before)
        physical_tokens = actual.state.physical_tokens
        hidden = executor.verify(tokens)
        assert actual.state.physical_tokens == physical_tokens
        torch.testing.assert_close(hidden, expected_hidden, rtol=1e-5, atol=2e-5)
        torch.testing.assert_close(
            model.eviction_full_scores_from_hidden(hidden).argmax(dim=-1),
            model.eviction_full_scores_from_hidden(expected_hidden).argmax(dim=-1),
            rtol=0,
            atol=0,
        )
        executor.commit(tokens, hidden, accepted_count)
        _append_sequential(model, reference, tokens[:accepted_count])
        _assert_same_session(actual, reference)

        if accepted_count == 1:
            if capacity == 64:
                captures = executor.capture_count
                calls = executor.target_forward_calls
                live_lengths = (
                    actual.attention_cache.graph_resident_length.clone(),
                    actual.mtp.attention_cache.graph_resident_length.clone(),
                )
                with pytest.raises(ValueError, match="capacity"):
                    executor.verify(tokens)
                assert (executor.capture_count, executor.target_forward_calls) == (captures, calls)
                torch.testing.assert_close(
                    (actual.attention_cache.graph_resident_length, actual.mtp.attention_cache.graph_resident_length),
                    live_lengths,
                    rtol=0,
                    atol=0,
                )
                _assert_same_session(actual, reference)
            replacement = torch.tensor([15 - turn], device=device)
            torch.testing.assert_close(
                executor.append(replacement), _append(model, reference, replacement), rtol=1e-5, atol=2e-5
            )

        _assert_same_session(actual, reference)
        assert actual.attention_cache.transient_tokens == 4
        assert actual.mtp.attention_cache.transient_tokens == 3
        assert _storage_identity(actual) == storage
        assert actual.attention_cache.capacity == capacity
        for (cache, layer_id), original_rows in zip(caches, preserved, strict=True):
            for current, original in zip(cache.resident(layer_id), original_rows, strict=True):
                torch.testing.assert_close(current[: original.shape[0]], original, rtol=0, atol=0)
        assert runner.has_reusable_mixed_graphs()
        assert runner._route_graph is prefix_graph
        if retained_operations is not None:
            assert executor.capture_count == len(retained_operations)
            assert {key: operation.graph for key, operation in executor._operations.items()} == retained_operations
        executor.disable()
        disposition = "preserve" if turn in preserved_turns else "evict"
        for session in (actual, reference):
            session.finish_turn(disposition)
        if disposition == "preserve":
            runner._after_preserve()
            preserved = [tuple(value.clone() for value in cache.resident(layer_id)) for cache, layer_id in caches]
            retained_operations = {key: operation.graph for key, operation in executor._operations.items()}
        _assert_same_session(actual, reference)
        assert _storage_identity(actual) == storage
        assert runner.has_reusable_mixed_graphs()
        assert runner._route_graph is prefix_graph

    # Draft, projection, verification, two observation lengths, and boundary append.
    assert executor.capture_count == 6
    assert executor.target_forward_calls == 7
    assert executor.target_token_evaluations == 12
    assert actual.state.physical_tokens == 80
    assert actual.attention_cache.preserved_tokens == 60 + 4 * len(preserved_turns)
    assert actual.mtp.attention_cache.preserved_tokens == 59 + 3 * len(preserved_turns)

    restored = model.open_session()
    restored.import_portable_state(actual.export_portable_state(device="cpu"), device=device)
    _assert_same_session(restored, reference)
    assert restored.attention_cache.resident(1)[0].data_ptr() != actual.attention_cache.resident(1)[0].data_ptr()
    continuation = torch.tensor([3, 7], device=device)
    expected = _append_sequential(model, reference, continuation)
    for session in (actual, restored):
        torch.testing.assert_close(_append_sequential(model, session, continuation), expected, rtol=1e-5, atol=2e-5)
        _assert_same_session(session, reference)


@torch.inference_mode()
@pytest.mark.parametrize("preserve_single_token", [False, True])
def test_restored_empty_mtp_cache_initializes_without_resetting_recurrent_history(preserve_single_token):
    device = torch.device("cuda")
    model = _TensorTarget(device)
    source, reference = model.open_session(), model.open_session()
    for session in (source, reference):
        _append(model, session, torch.tensor([3], device=device))
        session.finish_turn("preserve" if preserve_single_token else "evict")
    restored = model.open_session()
    restored.import_portable_state(source.export_portable_state(device="cpu"), device=device)
    assert not restored.mtp.attention_cache.has_storage
    assert restored.attention_cache.has_storage == preserve_single_token
    runner = _prefix_runner(model, restored, torch.tensor([4, 8], device=device), 128)
    runner.prepare_mixed_graph(route_token_override=0)
    assert runner._lifecycle.valid
    _assert_same_session(restored, reference)
    storage = _storage_identity(restored)

    for turn in range(3):
        ids = torch.tensor([4 + turn, 8 + turn], device=device)
        runner._input_ids.copy_(ids)
        hidden = _append_sequential(model, reference, ids)
        expected = []
        for _ in range(2):
            token = model.eviction_full_scores_from_hidden(hidden[-1:]).argmax().reshape(1)
            expected.append(int(token))
            hidden = _append(model, reference, token)
        reference.finish_turn("evict")
        result = runner.capture_mixed() if runner._route_graph is None else runner._run_mixed()
        assert result.kind is TurnKind.ACTION
        assert result.token_ids.tolist() == expected
        _assert_same_session(restored, reference)
        assert runner._lifecycle.valid
        assert _storage_identity(restored) == storage


@torch.inference_mode()
@pytest.mark.parametrize("token_count", [2, 3])
def test_grouped_boundary_append_matches_sequential_cache_and_replays(token_count):
    device = torch.device("cuda")
    model = _TensorTarget(device)
    actual, reference = model.open_session(), model.open_session()
    for session in (actual, reference):
        _append(model, session, torch.tensor([3, 7], device=device))
        session.finish_turn("preserve")
        session.allocate_attention_storage(64)
        session.mtp.allocate_attention_storage(64)
    executor = CudaMTPExecutor(model, actual, capacity_tokens=64)
    storage = _storage_identity(actual)
    for turn in range(2):
        prefix = torch.tensor([4 + turn, 8 + turn], device=device)
        for session in (actual, reference):
            _append_sequential(model, session, prefix)
        tokens = torch.arange(token_count, device=device) + 10 + turn
        torch.testing.assert_close(
            executor.append(tokens), _append_sequential(model, reference, tokens), rtol=1e-5, atol=2e-5
        )
        _assert_same_session(actual, reference)
        assert _storage_identity(actual) == storage
        executor.disable()
        for session in (actual, reference):
            session.finish_turn("evict")
    assert executor.capture_count == 1
    assert executor.target_forward_calls == 2
    assert executor.target_token_evaluations == 2 * token_count


@torch.inference_mode()
@pytest.mark.parametrize("action_count", [4, 5])
def test_action_eviction_resumes_observed_text_with_the_same_target_and_mtp_state(action_count):
    device = torch.device("cuda")
    model = _TensorTarget(device)
    actual, reference = model.open_session(), model.open_session()
    for session in (actual, reference):
        _append(model, session, torch.tensor([3, 7], device=device))
        session.finish_turn("preserve")
        session.allocate_attention_storage(128)
        session.mtp.allocate_attention_storage(128)
    runner = _prefix_runner(model, actual, torch.tensor([4, 8], device=device), 128)
    runner._action_token_count = action_count
    runner._schedule = (tuple(range(16)),) * action_count
    runner._action_trailing_token_ids = (6, 7)
    runner._action_tail = torch.tensor([0, 6, 7], device=device)
    runner._max_text_tokens = 6
    runner._text_stop_token_id = 6
    runner._text_vocabulary_size = 16
    runner._text_excluded_token_id = None
    runner._text_trailing_token_ids = (7,)
    executor = runner._mtp_executor
    storage = _storage_identity(actual)
    try:
        for turn in range(2):
            prefix = torch.tensor([4 + turn, 8 + turn], device=device)
            for session in (actual, reference):
                prefix_hidden = _append(model, session, prefix)
            first = model.eviction_full_scores_from_hidden(prefix_hidden[-1:]).argmax().reshape(())
            expected = [first]
            for _ in range(action_count - 1):
                hidden = _append(model, reference, expected[-1].reshape(1))
                expected.append(model.eviction_full_scores_from_hidden(hidden).argmax().reshape(()))
            expected = torch.stack(expected)
            _append_sequential(model, reference, torch.cat((expected[-1:], runner._action_tail[1:])))
            before = actual.state.physical_tokens
            published = []
            output = runner._decode_action_mtp(first, lambda ids: published.append((ids, actual.state.physical_tokens)))
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
            assert published == [(tuple(expected.tolist()), before + action_count - 1)]
            assert runner._mtp_counts[f"action.slot_{action_count - 1}.attempts"] == 0
            assert actual.mtp.attention_cache.transient_tokens < reference.mtp.attention_cache.transient_tokens
            executor.disable()
            for session in (actual, reference):
                session.finish_turn("evict")
            _assert_same_session(actual, reference)

            for session in (actual, reference):
                _append(model, session, torch.tensor([2, 5], device=device))
            text_span = torch.tensor([10, 11, 12], device=device)
            torch.testing.assert_close(
                executor.append(text_span), _append_sequential(model, reference, text_span), rtol=1e-5, atol=2e-5
            )
            _assert_same_session(actual, reference)
            torch.testing.assert_close(executor.draft(first), reference.mtp.draft(first), rtol=1e-5, atol=2e-5)
            text = runner._decode_text_mtp(torch.tensor(0, device=device), 4, None)
            _append_sequential(model, reference, torch.cat((text, text.new_tensor([7]))))
            _assert_same_session(actual, reference)
            executor.disable()
            for session in (actual, reference):
                session.finish_turn("preserve")
            _assert_same_session(actual, reference)
            assert actual.mtp.observation_enabled
            assert _storage_identity(actual) == storage
    finally:
        executor.reset()
        actual.close()
        reference.close()
