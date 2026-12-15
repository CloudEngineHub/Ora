"""MTP paired-context lifecycle and retained TRT head parity."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from ora.inference.trtllm._runtime import (
    PreservedTransientKVCache,
    Qwen35EvictionRuntimeSession,
    _grouped_query_attention,
    _Qwen35EvictionModelAPI,
)
from ora.inference.trtllm.mtp import Qwen35MTPContext


class _PairAttention:
    """Independent small attention oracle exposing the actual aligned operands."""

    layer_idx = 7
    self_attn = SimpleNamespace(num_key_value_heads=1, head_dim=3)

    def _project(self, hidden, embeddings, positions, context):
        self.last_operands = (hidden.clone(), embeddings.clone(), positions.clone())
        query = (hidden + 2 * embeddings + positions[:, 0].T / 10).unsqueeze(1)
        key, value = context.append_attention_layer(self.layer_idx, query, query * 0.5)
        return query, key, value

    def eviction_observe(self, hidden, embeddings, positions, context):
        self._project(hidden, embeddings, positions, context)

    def eviction_forward(self, hidden, embeddings, positions, context):
        query, key, value = self._project(hidden, embeddings, positions, context)
        valid = context.active_valid_token_count
        prior = context.attention_cache.graph_append_key_length - query.shape[0]
        rows = torch.arange(query.shape[0], device=query.device)[:, None]
        columns = torch.arange(key.shape[0], device=key.device)[None, :]
        mask = columns <= prior + rows
        if valid is not None:
            mask = mask & (rows < valid) & (columns < prior + valid)
        return _grouped_query_attention(query, key, value, mask, scale=0.1)


def _context():
    torch.manual_seed(18)
    return Qwen35MTPContext(_PairAttention(), nn.Embedding(16, 3))


def _span(count=6):
    generator = torch.Generator().manual_seed(71)
    hidden = torch.randn(count, 3, generator=generator)
    embeddings = torch.randn(count, 3, generator=generator)
    # Composed image inputs deliberately differ from token-table embeddings.
    embeddings[1] = torch.tensor([3.1, -1.2, 4.7])
    positions = torch.stack(
        [torch.arange(count) + 17, torch.arange(count) * 2 + 20, torch.arange(count) * 3 + 40]
    ).unsqueeze(1)
    return hidden, embeddings, positions


def _resident(context):
    return context.attention_cache.resident(context.head.layer_idx)


def _full_observation_context(head, embedding):
    return Qwen35MTPContext(
        SimpleNamespace(
            layer_idx=head.layer_idx,
            self_attn=head.self_attn,
            eviction_forward=head.eviction_forward,
            eviction_observe=head.eviction_forward,
        ),
        embedding,
    )


def _assert_same_context(actual, expected):
    assert actual.attention_cache.transient_tokens == expected.attention_cache.transient_tokens
    assert actual.attention_cache.preserved_tokens == expected.attention_cache.preserved_tokens
    assert actual.has_pending == expected.has_pending
    torch.testing.assert_close(
        (_resident(actual), actual.pending_hidden, actual.pending_position),
        (_resident(expected), expected.pending_hidden, expected.pending_position),
    )


@pytest.mark.cpu
def test_composed_context_split_append_matches_whole_and_uses_anchor_positions():
    whole, split = _context(), _context()
    reference = _full_observation_context(whole.head, whole.embed_tokens)
    hidden, embeddings, positions = _span()
    whole.observe(hidden, embeddings, positions)
    reference.observe(hidden, embeddings, positions)
    split.observe(hidden[:2], embeddings[:2], positions[..., :2])
    split.observe(hidden[2:], embeddings[2:], positions[..., 2:])
    _assert_same_context(whole, reference)
    _assert_same_context(split, reference)
    anchors, conditioning, anchor_positions = whole.head.last_operands
    torch.testing.assert_close(anchors, hidden[:-1])
    torch.testing.assert_close(conditioning, embeddings[1:])
    torch.testing.assert_close(anchor_positions, positions[..., :-1])
    torch.testing.assert_close(split.pending_hidden, hidden[-1:])
    torch.testing.assert_close(split.pending_position, positions[..., -1:])
    token = torch.tensor([4])
    torch.testing.assert_close(split.draft(token), reference.draft(token))
    torch.testing.assert_close(whole.draft(token), reference.draft(token))


@pytest.mark.cpu
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("accepted_count", [1, 2, 3])
def test_draft_is_provisional_and_accepted_observation_overwrites_it(dynamic, accepted_count):
    context = _context()
    reference = _full_observation_context(context.head, context.embed_tokens)
    span = _span()
    context.observe(*span)
    reference.observe(*span)
    if dynamic:
        context.enable_decode_graph(capacity_tokens=64, device="cpu")
        context.prepare_decode_graph_append()
    before = context.snapshot()
    committed_cursor = context.attention_cache._graph_write_index.clone()
    preserved = tuple(value.clone() for value in _resident(context))
    context.draft(torch.tensor([13]))
    context.draft(torch.tensor([2]))
    assert context.attention_cache.transient_tokens == 5
    torch.testing.assert_close(context.attention_cache._graph_write_index, committed_cursor)
    torch.testing.assert_close(context.pending_hidden, before.pending_hidden)
    torch.testing.assert_close(context.pending_position, before.pending_position)
    for actual, expected in zip(_resident(context), preserved, strict=True):
        torch.testing.assert_close(actual, expected)
    accepted_hidden = torch.tensor([[0.2, -0.1, 0.8], [0.4, 0.6, -0.5], [0.7, -0.2, 0.9]])[:accepted_count]
    accepted_embed = context.embed_tokens(torch.tensor([9, 12, 6])[:accepted_count])
    accepted_position = span[2][..., -1:] + torch.arange(1, accepted_count + 1)
    if dynamic:
        context.prepare_decode_graph_append(accepted_count)
    context.observe(accepted_hidden, accepted_embed, accepted_position)
    reference.observe(accepted_hidden, accepted_embed, accepted_position)
    _assert_same_context(context, reference)
    torch.testing.assert_close(context.attention_cache._graph_write_index, committed_cursor + accepted_count)
    if dynamic:
        context.prepare_decode_graph_append()
    token = torch.tensor([3])
    torch.testing.assert_close(context.draft(token), reference.draft(token))


@pytest.mark.cpu
@pytest.mark.parametrize("live", [1, 3, 6])
@pytest.mark.parametrize("had_pending", [False, True])
def test_padded_prefill_commits_only_live_pairs_and_gathers_pending_anchor(live, had_pending):
    padded = _context()
    reference = _full_observation_context(padded.head, padded.embed_tokens)
    hidden, embeddings, positions = _span()
    if had_pending:
        padded.observe(hidden[:2], embeddings[:2], positions[..., :2])
        reference.observe(hidden[:2], embeddings[:2], positions[..., :2])
    padded.observe(
        hidden,
        embeddings,
        positions,
        valid_token_count=torch.tensor(live),
        logical_token_count=live,
    )
    reference.observe(hidden[:live], embeddings[:live], positions[..., :live])
    expected_pairs = live + 1 if had_pending else live - 1
    assert padded.attention_cache.transient_tokens == expected_pairs
    assert padded.attention_cache._graph_write_index.item() == expected_pairs
    _assert_same_context(padded, reference)
    token = torch.tensor([7])
    torch.testing.assert_close(padded.draft(token), reference.draft(token))


@pytest.mark.cpu
def test_fixed_allocation_preserves_cache_and_pending_addresses_across_turns(monkeypatch):
    context = _context()
    context.allocate_attention_storage(128, max_sequence_tokens=256)
    cache = context.attention_cache
    layer = cache._layers[context.head.layer_idx]
    tensors = (
        layer.key,
        layer.value,
        cache._graph_write_index,
        cache.graph_resident_length,
        cache.graph_append_key_length,
        context.pending_hidden,
        context.pending_position,
    )
    addresses = tuple(tensor.data_ptr() for tensor in tensors)
    generation = cache.storage_generation
    assert cache.capacity == 128
    assert not context.has_pending
    assert cache.resident(context.head.layer_idx) is None
    monkeypatch.setattr(
        context, "allocate_attention_storage", lambda *_args, **_kwargs: pytest.fail("allocated during execution")
    )
    for disposition in ("preserve", "evict"):
        context.observe(*_span())
        before = context.snapshot(reserve_tokens=0)
        context.draft(torch.tensor([3]))
        context.restore_in_place(before)
        context.finish_turn(disposition)
        current = (
            layer.key,
            layer.value,
            cache._graph_write_index,
            cache.graph_resident_length,
            cache.graph_append_key_length,
            context.pending_hidden,
            context.pending_position,
        )
        assert tuple(tensor.data_ptr() for tensor in current) == addresses
        assert cache.storage_generation == generation
        assert cache._graph_write_index.item() == cache.preserved_tokens


@pytest.mark.cpu
def test_preserve_evict_preserve_never_pairs_across_turn_boundaries():
    context = _context()
    reference = _full_observation_context(context.head, context.embed_tokens)
    hidden, embeddings, positions = _span()
    context.observe(hidden[:2], embeddings[:2], positions[..., :2])
    context.finish_turn("preserve")
    initial = tuple(value.clone() for value in _resident(context))
    context.observe(hidden[2:4], embeddings[2:4], positions[..., 2:4])
    assert context.attention_cache.transient_tokens == 1
    context.finish_turn("evict")
    for actual, expected in zip(_resident(context), initial, strict=True):
        torch.testing.assert_close(actual, expected)
    context.observe(hidden[4:], embeddings[4:], positions[..., 4:])
    anchors, conditioning, anchor_positions = context.head.last_operands
    torch.testing.assert_close(anchors, hidden[4:5])
    torch.testing.assert_close(conditioning, embeddings[5:])
    torch.testing.assert_close(anchor_positions, positions[..., 4:5])
    for start, disposition in ((0, "preserve"), (2, "evict")):
        reference.observe(hidden[start : start + 2], embeddings[start : start + 2], positions[..., start : start + 2])
        reference.finish_turn(disposition)
    reference.observe(hidden[4:], embeddings[4:], positions[..., 4:])
    _assert_same_context(context, reference)
    token = torch.tensor([5])
    torch.testing.assert_close(context.draft(token), reference.draft(token))
    context.finish_turn("preserve")
    assert context.attention_cache.preserved_tokens == 2
    assert not context.has_pending


@pytest.mark.cpu
def test_snapshot_restores_pending_values_and_stable_storage_then_resets():
    context = _context()
    span = _span()
    context.observe(*span)
    snapshot = context.snapshot(reserve_tokens=8)
    addresses = tuple(t.data_ptr() for t in _resident(context))
    context.observe(span[0][:2], span[1][:2], span[2][..., :2])
    context.restore_in_place(snapshot)
    assert tuple(t.data_ptr() for t in _resident(context)) == addresses
    assert context.attention_cache.transient_tokens == 5
    torch.testing.assert_close(context.pending_hidden, snapshot.pending_hidden)
    torch.testing.assert_close(context.pending_position, snapshot.pending_position)
    context.reset()
    assert _resident(context) is None
    assert context.pending_hidden is None
    assert not context.has_pending


@pytest.mark.cpu
def test_portable_context_round_trip_and_mode_mismatch_rejects_legacy():
    context = _context()
    context.observe(*_span())
    context.finish_turn("preserve")
    state = context.export_portable_state(device="cpu")
    restored = _context()
    restored.import_portable_state(state, device="cpu")
    for actual, expected in zip(_resident(restored), _resident(context), strict=True):
        torch.testing.assert_close(actual, expected)
        assert actual.data_ptr() != expected.data_ptr()
    assert restored.embed_tokens is not context.embed_tokens
    context.observe(*_span())
    restored.observe(*_span())
    _assert_same_context(restored, context)
    torch.testing.assert_close(restored.draft(torch.tensor([3])), context.draft(torch.tensor([3])))
    context.finish_turn("evict")
    session = Qwen35EvictionRuntimeSession({}, PreservedTransientKVCache((1,), token_dim=0))
    session.mtp = context
    with pytest.raises(ValueError, match="explicit context snapshot"):
        session.import_portable_state({"schema": "one-model.qwen3_5.eviction-session.v1"}, device="cpu")
    session.mtp = None
    with pytest.raises(ValueError, match="MTP mode"):
        session.import_portable_state({"schema": "one-model.qwen3_5.eviction-session.v1", "mtp": state}, device="cpu")


@pytest.mark.cpu
def test_observation_replay_metadata_counts_pairs_without_advancing_device_twice():
    context = _context()
    context.observe(*_span())
    context.finish_turn("preserve")
    snapshot = context.snapshot(reserve_tokens=16)
    context.observe(*_span())
    context.restore_in_place(snapshot)
    context.record_observation_graph_replay(6, had_pending=False)
    assert context.has_pending
    assert context.attention_cache.transient_tokens == 5
    context.enable_decode_graph(capacity_tokens=64, device="cpu")
    context.prepare_decode_graph_append(2)
    device_length = context.attention_cache.graph_resident_length.clone()
    context.record_observation_graph_replay(2)
    assert context.attention_cache.transient_tokens == 7
    torch.testing.assert_close(context.attention_cache.graph_resident_length, device_length)


@pytest.mark.cpu
def test_model_observes_composed_prefix_before_selecting_its_last_live_hidden():
    context = _context()
    _, embeddings, positions = _span()
    session = SimpleNamespace(
        mtp=context,
        execute_model_append=lambda **kwargs: (kwargs["callback"](), (0, kwargs["mrope_span"])),
    )
    model = SimpleNamespace(layers=[], num_hidden_layers=0)
    result, _ = _Qwen35EvictionModelAPI.eviction_forward(
        model,
        session=session,
        position_ids=positions,
        mrope_span=3,
        inputs_embeds=embeddings,
        logical_token_count=3,
        valid_token_count=torch.tensor(3),
    )
    assert result.shape == (1, 3)
    torch.testing.assert_close(result, embeddings[2:3])
    assert context.attention_cache.transient_tokens == 2
    torch.testing.assert_close(context.pending_position, positions[..., 2:3])
    before = context.snapshot()
    with context.suspend_observation():
        _Qwen35EvictionModelAPI.eviction_forward(
            model, session=session, position_ids=positions[..., :2], mrope_span=2, inputs_embeds=embeddings[:2]
        )
    assert context.attention_cache.transient_tokens == 2
    torch.testing.assert_close(context.pending_hidden, before.pending_hidden)


@pytest.mark.cpu
def test_failed_target_transaction_restores_mtp_context():
    context = _context()
    session = Qwen35EvictionRuntimeSession({}, PreservedTransientKVCache((1,), token_dim=0))
    session.mtp = context
    with pytest.raises(RuntimeError, match="every full-attention layer"):
        session.execute_model_append(
            execution_token_count=6,
            logical_token_count=6,
            mrope_span=6,
            callback=lambda: context.observe(*_span()),
        )
    assert not context.has_pending
    assert context.attention_cache.transient_tokens == 0
    assert session.state.physical_tokens == 0
