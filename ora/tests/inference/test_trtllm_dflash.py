"""DFlash drafter caches and lossless speculative acceptance."""

import asyncio
import json
import weakref
from collections import OrderedDict
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from ora.inference.trtllm.dflash import (
    DFlashDrafter,
    DFlashDrafterWeights,
    DFlashVerifyGraph,
    speculative_accept,
    text_distribution,
)

pytestmark = pytest.mark.cpu

HIDDEN, HEADS, KV_HEADS, HEAD_DIM, LAYERS, FEATURES, VOCAB, BLOCK, WINDOW = 64, 4, 2, 16, 3, 2, 96, 4, 6


def _checkpoint(path, generator):
    config = {
        "hidden_size": HIDDEN,
        "intermediate_size": 96,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "sliding_window": WINDOW,
        "use_sliding_window": True,
        "layer_types": ["sliding_attention", "sliding_attention", "full_attention"],
        "dflash_config": {"block_size": BLOCK, "target_layer_ids": list(range(FEATURES))},
    }
    (path / "config.json").write_text(json.dumps(config))

    def rand(*shape):
        return torch.randn(*shape, generator=generator) * 0.2

    tensors = {
        "fc.weight": rand(HIDDEN, FEATURES * HIDDEN),
        "hidden_norm.weight": 1 + rand(HIDDEN),
        "norm.weight": 1 + rand(HIDDEN),
        "mask_embedding": rand(HIDDEN),
    }
    for layer in range(LAYERS):
        prefix = f"layers.{layer}."
        tensors |= {
            prefix + "input_layernorm.weight": 1 + rand(HIDDEN),
            prefix + "post_attention_layernorm.weight": 1 + rand(HIDDEN),
            prefix + "self_attn.q_proj.weight": rand(HEADS * HEAD_DIM, HIDDEN),
            prefix + "self_attn.k_proj.weight": rand(KV_HEADS * HEAD_DIM, HIDDEN),
            prefix + "self_attn.v_proj.weight": rand(KV_HEADS * HEAD_DIM, HIDDEN),
            prefix + "self_attn.o_proj.weight": rand(HIDDEN, HEADS * HEAD_DIM),
            prefix + "self_attn.q_norm.weight": 1 + rand(HEAD_DIM),
            prefix + "self_attn.k_norm.weight": 1 + rand(HEAD_DIM),
            prefix + "mlp.gate_proj.weight": rand(96, HIDDEN),
            prefix + "mlp.up_proj.weight": rand(96, HIDDEN),
            prefix + "mlp.down_proj.weight": rand(HIDDEN, 96),
        }
    save_file(tensors, str(path / "model.safetensors"))
    return tensors


def _reference_logits(tensors, embed, head, features, anchor_token, anchor):
    """z-lab DFlashDraftModel semantics with explicit concatenation: context rows [0, anchor), then the block."""

    def norm(x, w):
        return F.rms_norm(x, (x.shape[-1],), w, 1e-6)

    def rope(x, positions):
        inv = 1.0 / (10000.0 ** (torch.arange(0, HEAD_DIM, 2).float() / HEAD_DIM))
        freqs = positions.float()[:, None] * inv[None, :]
        emb = torch.cat((freqs, freqs), -1)
        first, second = x.chunk(2, dim=-1)
        return x * emb.cos()[:, None] + torch.cat((-second, first), -1) * emb.sin()[:, None]

    context = norm(features[:anchor].reshape(anchor, -1) @ tensors["fc.weight"].T, tensors["hidden_norm.weight"])
    hidden = torch.cat((embed[anchor_token][None], tensors["mask_embedding"][None].expand(BLOCK - 1, -1)))
    ctx_rows = torch.arange(anchor)
    rows = anchor + torch.arange(BLOCK)
    for layer in range(LAYERS):
        p = f"layers.{layer}."
        normed = norm(hidden, tensors[p + "input_layernorm.weight"])
        q = rope(
            norm(
                (normed @ tensors[p + "self_attn.q_proj.weight"].T).view(BLOCK, HEADS, HEAD_DIM),
                tensors[p + "self_attn.q_norm.weight"],
            ),
            rows,
        )

        def kv(x, positions):
            k = (x @ tensors[p + "self_attn.k_proj.weight"].T).view(len(x), KV_HEADS, HEAD_DIM)
            v = (x @ tensors[p + "self_attn.v_proj.weight"].T).view(len(x), KV_HEADS, HEAD_DIM)
            return rope(norm(k, tensors[p + "self_attn.k_norm.weight"]), positions), v

        k_ctx, v_ctx = kv(context, ctx_rows)
        k_blk, v_blk = kv(normed, rows)
        keys = torch.cat((k_ctx, k_blk)).repeat_interleave(HEADS // KV_HEADS, 1)
        values = torch.cat((v_ctx, v_blk)).repeat_interleave(HEADS // KV_HEADS, 1)
        key_rows = torch.cat((ctx_rows, rows))
        if layer < 2:  # sliding: causal within the block, window over everything
            visible = (key_rows[None] <= rows[:, None]) & (rows[:, None] - key_rows[None] < WINDOW)
        else:
            visible = torch.ones(BLOCK, len(key_rows), dtype=torch.bool)
        scores = torch.einsum("qhd,khd->hqk", q, keys) / HEAD_DIM**0.5
        attended = torch.einsum("hqk,khd->qhd", scores.masked_fill(~visible, float("-inf")).softmax(-1), values)
        hidden = hidden + attended.reshape(BLOCK, -1) @ tensors[p + "self_attn.o_proj.weight"].T
        normed = norm(hidden, tensors[p + "post_attention_layernorm.weight"])
        gate, up = normed @ tensors[p + "mlp.gate_proj.weight"].T, normed @ tensors[p + "mlp.up_proj.weight"].T
        hidden = hidden + (F.silu(gate) * up) @ tensors[p + "mlp.down_proj.weight"].T
    return norm(hidden, tensors["norm.weight"])[1:] @ head.T


def test_drafter_caches_match_reference_through_verify_rewrites(tmp_path):
    generator = torch.Generator().manual_seed(0)
    tensors = _checkpoint(tmp_path, generator)
    embed, head = torch.randn(VOCAB, HIDDEN, generator=generator), torch.randn(VOCAB, HIDDEN, generator=generator)
    weights = DFlashDrafterWeights.load(tmp_path, lm_head=head, device="cpu", dtype=torch.float32)
    drafter = DFlashDrafter(weights, embed_tokens=embed, lm_head=head, capacity_rows=64)
    features = torch.randn(40, FEATURES, HIDDEN, generator=generator)
    drafter.ingest(0, features[:9])
    row, token = 9, 5
    # Verify-shaped updates: each block writes its rows, and the next block starts after the kept ones.
    for kept in (1, 3, 4, 2, 4, 1):
        drafter.anchor_token.fill_(token)
        drafter.anchor_row.fill_(row)
        scores = drafter.draft_scores()
        reference = _reference_logits(tensors, embed, head, features, token, row)
        torch.testing.assert_close(scores, reference, rtol=1e-4, atol=1e-4)
        drafter.write_context(row + torch.arange(BLOCK), features[row : row + BLOCK])
        row, token = row + kept, (token * 7 + 3) % VOCAB
    drafter.anchor_token.fill_(token)
    drafter.anchor_row.fill_(row)
    torch.testing.assert_close(
        drafter.draft_scores(context_slots=32),
        _reference_logits(tensors, embed, head, features, token, row),
        rtol=1e-4,
        atol=1e-4,
    )


@pytest.mark.parametrize("precision", ["bf16", "fp8-row", "fp8", "mixed"])
def test_loader_retains_only_dispatched_projection_weights(tmp_path, precision):
    generator = torch.Generator().manual_seed(42)
    tensors = _checkpoint(tmp_path, generator)
    head = torch.randn(VOCAB, HIDDEN, generator=generator)
    vocab = torch.arange(0, VOCAB, 2)
    save_file({"ids": vocab}, str(tmp_path / "draft_vocab.safetensors"))
    p = "layers.0."
    gate, up = (p + "mlp." + x + "_proj.weight" for x in ("gate", "up"))
    fused = p + "mlp.gate_up_proj.weight"
    kv = p + "self_attn.kv_proj.weight"
    tensors[gate] = torch.randn(2048, HIDDEN, generator=generator)
    tensors[up] = torch.randn(2048, HIDDEN, generator=generator)
    save_file(tensors, str(tmp_path / "model.safetensors"))
    packed = {}
    if precision == "mixed":
        module = torch.nn.Module()
        module.quant_method = SimpleNamespace(apply=lambda module, x, bias: x)
        packed[fused] = module
    weights = DFlashDrafterWeights.load(
        tmp_path, lm_head=head, device="cpu", dtype=torch.float32, precision=precision, packed_linears=packed
    )
    for name in (gate, up, p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"):
        assert name not in weights.tensors and name not in weights.fp8
    assert (fused in weights.tensors) == (precision in ("bf16", "fp8-row"))
    assert (fused in weights.fp8) == (precision in ("fp8", "fp8-row"))
    assert (kv in weights.tensors) == (precision != "fp8")
    assert (kv in weights.fp8) == (precision == "fp8")
    assert ("draft_lm_head" in weights.tensors) == (precision in ("bf16", "fp8-row"))
    for _ in range(2):
        drafter = DFlashDrafter(weights, embed_tokens=head, lm_head=head, capacity_rows=8)
        x = torch.randn(1, HIDDEN, generator=generator)
        if precision == "mixed":
            assert drafter._draft_linear(x, fused) is x
        if precision == "fp8-row":
            expected = F.linear(x, torch.cat((tensors[gate], tensors[up])))
            torch.testing.assert_close(drafter._draft_linear(x, fused), expected)


def test_text_distribution_masks_like_the_text_sampler():
    scores = torch.tensor([[5.0, 4.0, 3.0, 9.0, 8.0, 1.0]])
    probabilities = text_distribution(
        scores, temperature=torch.tensor(1.0), top_k=3, vocabulary_limit=3, keep_token_id=4, excluded_token_id=0
    )
    expected = torch.zeros(6)
    expected[[1, 2, 4]] = torch.softmax(torch.tensor([4.0, 3.0, 8.0]), 0)
    torch.testing.assert_close(probabilities[0], expected)
    greedy = text_distribution(
        scores,
        temperature=torch.tensor(0.0),
        top_k=3,
        vocabulary_limit=None,
        keep_token_id=None,
        excluded_token_id=None,
    )
    assert greedy[0].tolist() == [0, 0, 0, 1, 0, 0]


@pytest.mark.parametrize("sampled_drafts", [False, True])
def test_speculative_acceptance_reproduces_the_target_distribution(sampled_drafts):
    """The first two emitted tokens are distributed exactly as the target's, for greedy or sampled drafts."""
    torch.manual_seed(0)
    vocab = 5
    target = torch.softmax(torch.randn(BLOCK, vocab), -1)
    draft_logits = torch.randn(BLOCK - 1, vocab)
    if sampled_drafts:
        draft = torch.softmax(draft_logits, -1)
    else:
        draft = F.one_hot(draft_logits.argmax(-1), vocab).float()
    generator = torch.Generator().manual_seed(1)
    first, second = torch.zeros(vocab), torch.zeros(vocab)
    trials = 30000
    for _ in range(trials):
        drafts = torch.multinomial(draft, 1, generator=generator)[:, 0]
        accepted, next_token = speculative_accept(drafts, target, draft, generator)
        emitted = drafts[:accepted].tolist() + [int(next_token)]
        first[emitted[0]] += 1
        if accepted >= 1:
            second[emitted[1]] += 1
    torch.testing.assert_close(first / trials, target[0], atol=0.012, rtol=0)
    # Whenever the first draft is kept, the second token follows the target's next row.
    torch.testing.assert_close(second / second.sum(), target[1], atol=0.03, rtol=0)


def test_close_releases_caches_and_graphs(tmp_path):
    generator = torch.Generator().manual_seed(0)
    _checkpoint(tmp_path, generator)
    embed, head = torch.randn(VOCAB, HIDDEN, generator=generator), torch.randn(VOCAB, HIDDEN, generator=generator)
    weights = DFlashDrafterWeights.load(tmp_path, lm_head=head, device="cpu", dtype=torch.float32)
    drafter = DFlashDrafter(weights, embed_tokens=embed, lm_head=head, capacity_rows=64)
    drafter.ingest(0, torch.randn(9, FEATURES, HIDDEN, generator=generator))
    drafter.close()
    assert not drafter.graphs and not drafter._keys and not drafter._values


@pytest.mark.parametrize("method", ["rewind", "reset"])
def test_new_episode_clears_drafter_history_on_fixed_storage(tmp_path, method):
    generator = torch.Generator().manual_seed(0)
    _checkpoint(tmp_path, generator)
    embed, head = torch.randn(VOCAB, HIDDEN, generator=generator), torch.randn(VOCAB, HIDDEN, generator=generator)
    weights = DFlashDrafterWeights.load(tmp_path, lm_head=head, device="cpu", dtype=torch.float32)
    drafter = DFlashDrafter(weights, embed_tokens=embed, lm_head=head, capacity_rows=64)
    drafter.ingest(0, torch.randn(30, FEATURES, HIDDEN, generator=generator))
    graph = drafter.verify_graph(
        None,
        None,
        lm_head=head,
        top_k=10,
        vocabulary_limit=None,
        keep_token_id=None,
        excluded_token_id=None,
        stop_token_id=0,
        task_done_token_id=None,
    )
    captures = graph._graphs
    captures[32], captures[64] = object(), object()
    captured = dict(captures)
    buffers = (*drafter._keys, *drafter._values, drafter._ring_rows)
    pointers = [buffer.data_ptr() for buffer in buffers]

    getattr(drafter, method)()

    assert drafter.rows == 0
    assert all(not cache.any() for cache in (*drafter._keys, *drafter._values))
    assert (drafter._ring_rows == -1).all()
    assert [buffer.data_ptr() for buffer in (*drafter._keys, *drafter._values, drafter._ring_rows)] == pointers
    assert list(drafter.graphs.values()) == [graph]
    assert graph._graphs is captures
    assert captures == (captured if method == "rewind" else {})

    fresh = DFlashDrafter(weights, embed_tokens=embed, lm_head=head, capacity_rows=64)
    next_features = torch.randn(5, FEATURES, HIDDEN, generator=generator)
    for current in (drafter, fresh):
        current.ingest(0, next_features)
        current.anchor_token.fill_(7)
        current.anchor_row.fill_(len(next_features))
    torch.testing.assert_close(drafter.draft_scores(), fresh.draft_scores(), rtol=0, atol=0)


@pytest.mark.parametrize("budget", ["count", "rows"])
def test_runner_budgets_bound_shared_verification_families_across_reused_episodes(tmp_path, monkeypatch, budget):
    from ora.inference.streaming.backend import EpisodeContext
    from ora.inference.streaming.trt_backend import Qwen35TrtBackendCfg, Qwen35TrtStreamingSession
    from ora.inference.trtllm.graph_runner import Qwen35XdofGraphRunner

    generator = torch.Generator().manual_seed(0)
    _checkpoint(tmp_path, generator)
    embed, head = torch.randn(VOCAB, HIDDEN, generator=generator), torch.randn(VOCAB, HIDDEN, generator=generator)
    weights = DFlashDrafterWeights.load(tmp_path, lm_head=head, device="cpu", dtype=torch.float32)
    drafter = DFlashDrafter(weights, embed_tokens=embed, lm_head=head, capacity_rows=64)
    runtime = SimpleNamespace(
        text_drafter=drafter,
        positions=SimpleNamespace(next_position=0),
        attention_cache=SimpleNamespace(preserved_tokens=0),
        attention_storage_generation=1,
        feature_tap=SimpleNamespace(prefix=SimpleNamespace(ingest=lambda *args, **kwargs: None)),
        record_verify=lambda **kwargs: None,
        rewind=lambda: None,
        reset=lambda: None,
    )
    model = SimpleNamespace(
        multimodal_token_ids=torch.tensor([], dtype=torch.long),
        llm=SimpleNamespace(lm_head=SimpleNamespace(weight=head)),
    )

    class Capture:
        def __init__(self, graph):
            self.result, self.anchor, self.top_k = graph.result, drafter.anchor_token, graph._sampling["top_k"]

        def replay(self):
            self.result[:4] = torch.tensor([1, 2, 0, DFlashVerifyGraph.FINISH_STOP_COMPLETE])
            self.result[4] = self.anchor + self.top_k

    def capture(graph, slots):
        # Retain production family lookup, launch, collect, and runner ownership; replace only CUDA capture.
        graph._graphs[slots] = Capture(graph)
        graph._storage_generation = runtime.attention_storage_generation

    monkeypatch.setattr(DFlashVerifyGraph, "_capture", capture)
    session = object.__new__(Qwen35TrtStreamingSession)
    session._config = Qwen35TrtBackendCfg(
        max_cached_runners=2 if budget == "count" else 8,
        max_cached_runner_tokens=512 if budget == "count" else 128,
        reuse_sessions=True,
    )
    session._runners = OrderedDict()
    session._session = runtime
    session._device = torch.device("cpu")
    session._inference_task = session._close_task = None
    session._closed = False
    session._retire = lambda _session: None
    session._text_turn_observer_factory = None
    context = EpisodeContext("0", "move", "robot", "xdof_14dof_rel_eef_aa")
    retired_runners = []

    def add_runner(key, top_k):
        session._make_room(64)
        runner = Qwen35XdofGraphRunner(
            model,
            input_ids=torch.tensor([1]),
            position_ids=torch.zeros(3, 1, 1, dtype=torch.long),
            pixel_values=torch.empty(0),
            image_grid_thw=torch.empty(0, 3, dtype=torch.long),
            allowed_token_ids_per_slot=((1,),),
            input_capacity=64,
            text_stop_token_id=0,
            text_top_k=top_k,
            session=runtime,
        )
        session._cache_runner(key, runner)
        # Keep evicted runners alive too: invalidation must release ownership even before Python collects them.
        retired_runners.append(runner)
        return runner

    def decode(runner, first, top_k):
        output = runner._decode_text_speculative(drafter, first_token_id=torch.tensor(first), on_text_token=None)
        runner._after_preserve()
        assert output.tolist() == [first, first + top_k]

    def family_ref(top_k):
        return weakref.ref(next(graph for graph in drafter.graphs.values() if graph._sampling["top_k"] == top_k))

    async def scenario():
        first = add_runner(0, 1)
        decode(first, 5, 1)
        shared = family_ref(1)
        shared_capture = weakref.ref(shared()._graphs[64])
        survivor = add_runner(1, 1)
        decode(survivor, 6, 1)
        assert len(drafter.graphs) == 1
        session._evict_runner(0)
        assert shared() is not None and shared()._graphs[64] is shared_capture()

        retired_families, retired_captures = [], []
        for top_k in range(2, 12):
            session._cached_runner(1)
            current = add_runner(top_k, top_k)
            decode(current, top_k, top_k)
            retired_families.append(family_ref(top_k))
            retired_captures.append(weakref.ref(retired_families[-1]()._graphs[64]))
            assert len(session._runners) == len(drafter.graphs) == 2
            assert all(ref() is None for ref in retired_families[:-1])
            assert all(ref() is None for ref in retired_captures[:-1])

            await session.close()
            session.restart(replace(context, session_id=str(top_k)))
            assert drafter.rows == 0
            decode(survivor, top_k + 10, 1)
            assert shared()._graphs[64] is shared_capture()

        # A changed storage generation still invalidates the surviving family's captures.
        runtime.attention_storage_generation += 1
        decode(survivor, 7, 1)
        assert shared_capture() is None
        assert shared()._graphs
        await session.reset()
        assert not session._runners and not drafter.graphs
        assert shared() is None and all(ref() is None for ref in retired_families)
        assert all(ref() is None for ref in retired_captures)

    try:
        asyncio.run(scenario())
    finally:
        session._clear_runners()
        drafter.close()


@pytest.mark.parametrize("support", [5, 3])
def test_greedy_draft_acceptance_over_top_k_support_reproduces_the_target(support):
    """Sparse (top-k support) acceptance of greedy drafts: the emitted tokens follow the target's distribution."""
    from ora.inference.trtllm.dflash import greedy_draft_accept

    torch.manual_seed(0)
    vocab, rows = 6, BLOCK
    target_ids = torch.stack([torch.randperm(vocab)[:support] for _ in range(rows)])
    target = torch.softmax(torch.randn(rows, support), -1)
    dense = torch.zeros(rows, vocab).scatter_(-1, target_ids, target)
    drafts = torch.randint(0, vocab, (rows - 1,))
    drafts[0] = target_ids[0, 0]  # one draft certainly in its row's support, one possibly outside
    generator = torch.Generator().manual_seed(1)
    first, second = torch.zeros(vocab), torch.zeros(vocab)
    trials = 30000
    for _ in range(trials):
        uniform = torch.rand(rows - 1, generator=generator)
        mask, next_token = greedy_draft_accept(drafts, target, target_ids, uniform, generator)
        accepted = int(mask.sum())
        emitted = drafts[:accepted].tolist() + [int(next_token)]
        first[emitted[0]] += 1
        if accepted >= 1:
            second[emitted[1]] += 1
    torch.testing.assert_close(first / trials, dense[0], atol=0.012, rtol=0)
    torch.testing.assert_close(second / second.sum(), dense[1], atol=0.03, rtol=0)


def _cuda_checkpoint(path, hidden=4096, heads=32, kv_heads=8, head_dim=128, inner=2048):
    """A one-layer drafter checkpoint at the CUDA kernels' real head dimensions."""
    config = {
        "hidden_size": hidden, "intermediate_size": inner, "num_hidden_layers": 1, "num_attention_heads": heads,
        "num_key_value_heads": kv_heads, "head_dim": head_dim, "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 10000000.0, "rope_type": "default"}, "sliding_window": None,
        "use_sliding_window": False, "layer_types": ["full_attention"],
        "dflash_config": {"block_size": 16, "target_layer_ids": [1, 5]},
    }  # fmt: skip
    (path / "config.json").write_text(json.dumps(config))
    generator = torch.Generator().manual_seed(0)

    def rand(*shape, scale=0.02):
        return (torch.randn(*shape, generator=generator) * scale).bfloat16()

    prefix = "layers.0."
    tensors = {
        "fc.weight": rand(hidden, 2 * hidden), "hidden_norm.weight": 1 + rand(hidden), "norm.weight": 1 + rand(hidden),
        "mask_embedding": rand(hidden, scale=1.0), prefix + "input_layernorm.weight": 1 + rand(hidden),
        prefix + "post_attention_layernorm.weight": 1 + rand(hidden),
        prefix + "self_attn.q_proj.weight": rand(heads * head_dim, hidden),
        prefix + "self_attn.k_proj.weight": rand(kv_heads * head_dim, hidden),
        prefix + "self_attn.v_proj.weight": rand(kv_heads * head_dim, hidden),
        prefix + "self_attn.o_proj.weight": rand(hidden, heads * head_dim),
        prefix + "self_attn.q_norm.weight": 1 + rand(head_dim), prefix + "self_attn.k_norm.weight": 1 + rand(head_dim),
        prefix + "mlp.gate_proj.weight": rand(inner, hidden), prefix + "mlp.up_proj.weight": rand(inner, hidden),
        prefix + "mlp.down_proj.weight": rand(hidden, inner),
    }  # fmt: skip
    save_file(tensors, str(path / "model.safetensors"))


@pytest.mark.gpu
def test_draft_vocabulary_restricts_proposals_under_the_sampler_masks(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    _cuda_checkpoint(tmp_path)
    generator = torch.Generator().manual_seed(1)
    vocabulary = 20000
    embed = torch.randn(vocabulary, 4096, generator=generator).bfloat16().cuda()
    head = (torch.randn(vocabulary, 4096, generator=generator) * 0.05).bfloat16().cuda()
    full = DFlashDrafter(DFlashDrafterWeights.load(tmp_path, lm_head=head, device="cuda"), embed_tokens=embed,
                         lm_head=head, capacity_rows=256)  # fmt: skip
    vocab = torch.arange(0, vocabulary, 3)  # every third id, including ids past the sampler's vocabulary limit
    save_file({"ids": vocab}, str(tmp_path / "draft_vocab.safetensors"))
    restricted = DFlashDrafter(DFlashDrafterWeights.load(tmp_path, lm_head=head, device="cuda"), embed_tokens=embed,
                               lm_head=head, capacity_rows=256)  # fmt: skip
    features = torch.randn(100, 2, 4096, generator=generator).bfloat16().cuda()
    for drafter in (full, restricted):
        drafter.ingest(0, features[:90])
        drafter.anchor_token.fill_(5)
        drafter.anchor_row.fill_(90)
    full_scores, scores = full.draft_scores(), restricted.draft_scores()
    assert scores.shape == (15, vocab.numel()) and full_scores.abs().max() > 0
    assert torch.equal(full.draft_hidden, restricted.draft_hidden)
    # The same rows of the same head (FP8 GEMMs of different widths may round differently).
    torch.testing.assert_close(scores.float(), full_scores[:, vocab.cuda()].float(), rtol=0.05, atol=0.05)
    masks = {"vocabulary_limit": 19000, "keep_token_id": 19500, "excluded_token_id": 6}
    values, ids = restricted.draft_topk(scores, 16, **masks)
    placed = torch.full_like(full_scores, float("-inf"))
    placed[:, vocab.cuda()] = scores  # the restricted logits at their ids
    reference_values, reference_ids = full.draft_topk(placed, 16, **masks)
    assert torch.equal(ids, reference_ids) and torch.equal(values, reference_values)
    assert torch.isin(ids, vocab.cuda()).all() and not (ids == 6).any() and ((ids < 19000) | (ids == 19500)).all()
