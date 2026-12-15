"""Split-KV draft attention equals the drafter's dense masked attention (full layer and sliding ring)."""

import pytest
import torch

pytestmark = pytest.mark.gpu

KV_HEADS, GROUPS, BLOCK, HEAD_DIM, WINDOW = 8, 4, 16, 128, 512


def _dense(query, keys, values, bias):
    groups = query.shape[1] // keys.shape[0]
    expanded_k = keys.repeat_interleave(groups, 0).float()
    expanded_v = values.repeat_interleave(groups, 0).float()
    scores = torch.einsum("bhd,hsd->hbs", query.float(), expanded_k) * HEAD_DIM**-0.5 + bias[None]
    return torch.einsum("hbs,hsd->bhd", scores.softmax(-1), expanded_v).reshape(query.shape[0], -1)


@pytest.fixture
def caches():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    generator = torch.Generator(device="cuda").manual_seed(0)

    def rand(*shape):
        return torch.randn(*shape, generator=generator, device="cuda").to(torch.bfloat16)

    return rand


@pytest.mark.parametrize("anchor", [0, 37, 4000, 9000])
def test_full_layer_sees_rows_before_the_block_end(caches, anchor):
    from ora.inference.trtllm.draft_attention import draft_attention

    slots = 16384
    query = caches(BLOCK, KV_HEADS * GROUPS, HEAD_DIM)
    keys, values = caches(KV_HEADS, slots + 64, HEAD_DIM), caches(KV_HEADS, slots + 64, HEAD_DIM)
    anchor_t = torch.tensor(anchor, device="cuda")
    out = draft_attention(query, keys, values, anchor_t, slots=slots)
    visible = (torch.arange(slots, device="cuda") < anchor + BLOCK).expand(BLOCK, -1)
    bias = torch.zeros(BLOCK, slots, device="cuda").masked_fill(~visible, float("-inf"))
    reference = _dense(query, keys[:, :slots], values[:, :slots], bias)
    torch.testing.assert_close(out.float(), reference, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("anchor", [5, 300, 2000])
def test_sliding_ring_masks_by_slot_row(caches, anchor):
    from ora.inference.trtllm.draft_attention import draft_attention

    ring = WINDOW + BLOCK
    query = caches(BLOCK, KV_HEADS * GROUPS, HEAD_DIM)
    keys, values = caches(KV_HEADS, ring, HEAD_DIM), caches(KV_HEADS, ring, HEAD_DIM)
    # The ring after writing rows [0, anchor + BLOCK): slot = row % ring, empty slots tagged -1.
    slot_rows = torch.full((ring,), -1, dtype=torch.long, device="cuda")
    rows = torch.arange(anchor + BLOCK, device="cuda")
    slot_rows[rows % ring] = rows
    out = draft_attention(
        query, keys, values, torch.tensor(anchor, device="cuda"), slots=ring, slot_rows=slot_rows, window=WINDOW
    )
    query_rows = (anchor + torch.arange(BLOCK, device="cuda"))[:, None]
    tags = slot_rows[None, :]
    visible = ((tags >= 0) & (tags < anchor) & (query_rows - tags < WINDOW)) | ((tags >= anchor) & (tags <= query_rows))
    bias = torch.zeros(BLOCK, ring, device="cuda").masked_fill(~visible, float("-inf"))
    torch.testing.assert_close(out.float(), _dense(query, keys, values, bias), atol=2e-2, rtol=2e-2)


def test_graph_replay_follows_the_device_anchor(caches):
    from ora.inference.trtllm.draft_attention import draft_attention

    slots = 8192
    query = caches(BLOCK, KV_HEADS * GROUPS, HEAD_DIM)
    keys, values = caches(KV_HEADS, slots, HEAD_DIM), caches(KV_HEADS, slots, HEAD_DIM)
    anchor = torch.tensor(100, device="cuda")
    scratch = {}
    draft_attention(query, keys, values, anchor, slots=slots, scratch=scratch)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = draft_attention(query, keys, values, anchor, slots=slots, scratch=scratch)
    anchor.fill_(6000)
    graph.replay()
    expected = draft_attention(query, keys, values, anchor, slots=slots)
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


def _tiny_drafter_checkpoint(path, hidden=128, heads=8, kv_heads=2, head_dim=32, layers=3, features=2, block=4):
    import json

    from safetensors.torch import save_file

    config = {
        "hidden_size": hidden,
        "intermediate_size": 192,
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "sliding_window": 6,
        "use_sliding_window": True,
        "layer_types": ["sliding_attention"] * (layers - 1) + ["full_attention"],
        "dflash_config": {"block_size": block, "target_layer_ids": list(range(features))},
    }
    (path / "config.json").write_text(json.dumps(config))
    generator = torch.Generator().manual_seed(0)

    def rand(*shape):
        return torch.randn(*shape, generator=generator) * 0.2

    tensors = {
        "fc.weight": rand(hidden, features * hidden),
        "hidden_norm.weight": 1 + rand(hidden),
        "norm.weight": 1 + rand(hidden),
        "mask_embedding": rand(hidden),
    }
    for layer in range(layers):
        p = f"layers.{layer}."
        tensors |= {
            p + "input_layernorm.weight": 1 + rand(hidden),
            p + "post_attention_layernorm.weight": 1 + rand(hidden),
            p + "self_attn.q_proj.weight": rand(heads * head_dim, hidden),
            p + "self_attn.k_proj.weight": rand(kv_heads * head_dim, hidden),
            p + "self_attn.v_proj.weight": rand(kv_heads * head_dim, hidden),
            p + "self_attn.o_proj.weight": rand(hidden, heads * head_dim),
            p + "self_attn.q_norm.weight": 1 + rand(head_dim),
            p + "self_attn.k_norm.weight": 1 + rand(head_dim),
            p + "mlp.gate_proj.weight": rand(192, hidden),
            p + "mlp.up_proj.weight": rand(192, hidden),
            p + "mlp.down_proj.weight": rand(hidden, 192),
        }
    save_file(tensors, str(path / "model.safetensors"))
    return config


def test_fused_cuda_draft_matches_the_cpu_reference(tmp_path):
    """The CUDA draft (split-KV attention and fused norm/rope/residual kernels) against the CPU torch path."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from ora.inference.trtllm.dflash import DFlashDrafter, DFlashDrafterWeights

    config = _tiny_drafter_checkpoint(tmp_path)
    hidden, block = config["hidden_size"], config["dflash_config"]["block_size"]
    generator = torch.Generator().manual_seed(1)
    embed, head = torch.randn(96, hidden, generator=generator), torch.randn(96, hidden, generator=generator)
    features = torch.randn(40, 2, hidden, generator=generator)
    scores = {}
    for device, dtype in (("cpu", torch.float32), ("cuda", torch.bfloat16)):
        weights = DFlashDrafterWeights.load(tmp_path, lm_head=head.to(device, dtype), device=device, dtype=dtype)
        drafter = DFlashDrafter(
            weights, embed_tokens=embed.to(device, dtype), lm_head=head.to(device, dtype), capacity_rows=64
        )
        drafter.ingest(0, features[:9].to(device, dtype))
        row, token, out = 9, 5, []
        for kept in (1, 3, 4, 2):
            drafter.anchor_token.fill_(token)
            drafter.anchor_row.fill_(row)
            out.append(drafter.draft_scores().float().cpu())
            drafter.write_context(
                torch.arange(row, row + block, device=device), features[row : row + block].to(device, dtype)
            )
            row, token = row + kept, (token * 7 + 3) % 96
        scores[device] = torch.stack(out)
    scale = scores["cpu"].abs().max()
    assert (scores["cuda"] - scores["cpu"]).abs().max() / scale < 0.03


@pytest.mark.parametrize("temperature", [0.0, 0.1, 0.7, 1.0, 2.0])
@pytest.mark.parametrize("top_k", [1, 10, 50, 64])
@pytest.mark.parametrize("masks", [{}, {"vocabulary_limit": 1900, "keep_token_id": 1990, "excluded_token_id": 7}])
def test_text_topk_is_the_text_distribution(temperature, top_k, masks):
    """The sparse target distribution equals the dense sampler's for every temperature, top-k and mask."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from ora.inference.trtllm.dflash import text_distribution, text_topk

    torch.manual_seed(top_k)
    # Distinct logits, so the top-k support (and the argmax) is unique; tie order is checked separately.
    scores = torch.randperm(16 * 2000, device="cuda").float().view(16, 2000) / 1000
    sampling = {"vocabulary_limit": None, "keep_token_id": None, "excluded_token_id": None, **masks}
    temperature = torch.tensor(temperature, device="cuda")
    dense = text_distribution(scores, temperature=temperature, top_k=top_k, **sampling)
    probabilities, ids = text_topk(scores, temperature=temperature, top_k=top_k, **sampling)
    rebuilt = torch.zeros_like(dense).scatter_(-1, ids, probabilities)
    torch.testing.assert_close(rebuilt, dense, atol=1e-6, rtol=1e-5)


def test_masked_topk_matches_torch_and_breaks_ties_by_id():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from ora.inference.trtllm.masked_topk import masked_topk

    torch.manual_seed(0)
    scores = (torch.randn(8, 50000, device="cuda") * 3).bfloat16()  # many equal BF16 values
    masked = scores.float()
    masked[:, 40000:] = float("-inf")
    masked[:, 45000] = scores[:, 45000].float()
    values, ids = masked_topk(scores, 10, vocabulary_limit=40000, keep_token_id=45000)
    torch.testing.assert_close(values, torch.topk(masked, 10).values, atol=0, rtol=0)
    assert torch.equal(masked.gather(-1, ids), values)
    order = (values[:, :-1] > values[:, 1:]) | ((values[:, :-1] == values[:, 1:]) & (ids[:, :-1] < ids[:, 1:]))
    assert order.all(), "descending, lower id first among equal values"
    assert torch.equal(masked_topk(scores, 1, vocabulary_limit=40000, keep_token_id=45000)[1][:, 0], masked.argmax(-1))


def test_masked_topk_skips_nan_and_keeps_ids_in_range():
    """A NaN draft logit (row) must not produce out-of-range ids: they index the draft vocabulary."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from ora.inference.trtllm.masked_topk import masked_topk

    torch.manual_seed(0)
    scores = torch.randn(15, 32000, device="cuda").bfloat16()
    clean_values, clean_ids = masked_topk(scores, 16)
    scores[2] = float("nan")  # a whole row
    scores[5, 7] = float("nan")  # one entry
    values, ids = masked_topk(scores, 16)
    assert bool(((ids >= 0) & (ids < 32000)).all())
    keep = [r for r in range(15) if r not in (2, 5)]
    assert torch.equal(ids[keep], clean_ids[keep]) and torch.equal(values[keep], clean_values[keep])
    masked = scores[5].float().nan_to_num(nan=float("-inf"))
    assert torch.equal(values[5], torch.topk(masked, 16).values) and 7 not in ids[5].tolist()
