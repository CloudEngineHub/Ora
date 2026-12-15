"""Fused vision kernels must reproduce TensorRT-LLM's eager vision ops for any image size."""

from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.gpu


def _rotary_embedding():
    # TensorRT-LLM imports stay inside tests so collection keeps the runtime import lazy.
    import tensorrt_llm  # noqa: F401  (initializes the package before importing its modules)
    from tensorrt_llm._torch.models.modeling_qwen2vl import RotaryEmbedding

    return RotaryEmbedding


@pytest.mark.parametrize(("tokens", "heads"), [(1, 16), (320, 16), (1704, 16), (517, 4)])
def test_fused_rope_is_bit_exact_with_eager_rotary_embedding(tokens, heads):
    pytest.importorskip("tensorrt_llm")
    from ora.inference.trtllm.vision_fusion import neox_rope_

    RotaryEmbedding = _rotary_embedding()
    torch.manual_seed(tokens)
    head_dim = 72
    qkv = torch.randn(tokens, 3 * heads * head_dim, device="cuda", dtype=torch.bfloat16) * 4
    q, k = qkv[:, : heads * head_dim], qkv[:, heads * head_dim : 2 * heads * head_dim]
    angles = torch.randn(tokens, head_dim // 2, device="cuda") * 5
    cos, sin = angles.cos().bfloat16(), angles.sin().bfloat16()

    def eager(x):
        rotated = RotaryEmbedding.apply_rotary_pos_emb(x.view(tokens, heads, head_dim).unsqueeze(0), cos, sin, 1)
        return rotated.squeeze(0).reshape(tokens, -1)

    expected_q, expected_k, untouched_v = eager(q), eager(k), qkv[:, 2 * heads * head_dim :].clone()
    neox_rope_(q, k, cos, sin, head_dim=head_dim)
    assert torch.equal(q, expected_q) and torch.equal(k, expected_k)
    assert torch.equal(qkv[:, 2 * heads * head_dim :], untouched_v)


def test_fused_rope_replays_in_a_graph():
    pytest.importorskip("tensorrt_llm")
    from ora.inference.trtllm.vision_fusion import neox_rope_

    RotaryEmbedding = _rotary_embedding()
    tokens, heads, head_dim = 256, 16, 72
    qkv = torch.randn(tokens, 3 * heads * head_dim, device="cuda", dtype=torch.bfloat16)
    q, k = qkv[:, : heads * head_dim], qkv[:, heads * head_dim : 2 * heads * head_dim]
    cos, sin = (
        torch.ones(tokens, head_dim // 2, device="cuda", dtype=torch.bfloat16),
        torch.zeros(tokens, head_dim // 2, device="cuda", dtype=torch.bfloat16),
    )
    neox_rope_(q, k, cos, sin, head_dim=head_dim)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        neox_rope_(q, k, cos, sin, head_dim=head_dim)
    angles = torch.randn(tokens, head_dim // 2, device="cuda")
    cos.copy_(angles.cos()), sin.copy_(angles.sin())
    before = q.clone()
    graph.replay()
    expected = RotaryEmbedding.apply_rotary_pos_emb(before.view(tokens, heads, head_dim).unsqueeze(0), cos, sin, 1)
    assert torch.equal(q, expected.squeeze(0).reshape(tokens, -1))


def test_rope_rejects_partial_rotation():
    from ora.inference.trtllm.vision_fusion import neox_rope_

    q = torch.zeros(4, 72, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="rotates the whole head"):
        neox_rope_(q, q.clone(), torch.zeros(4, 16, device="cuda"), torch.zeros(4, 16, device="cuda"), head_dim=72)


def test_installed_vision_fusions_match_conv_patch_embedding_and_bind_every_block():
    from ora.inference.trtllm.vision_fusion import install_vision_fusions

    torch.manual_seed(0)
    conv = torch.nn.Conv3d(3, 1152, kernel_size=(2, 16, 16), stride=(2, 16, 16), bias=True).cuda().bfloat16()
    patch_embed = SimpleNamespace(proj=conv, forward=None)
    blocks = [SimpleNamespace(attn=SimpleNamespace(head_dim=72)) for _ in range(3)]
    visual = SimpleNamespace(patch_embed=patch_embed, blocks=blocks)
    pixels = torch.randn(1704, 1536, device="cuda", dtype=torch.bfloat16)
    expected = conv(pixels.view(-1, 3, 2, 16, 16)).view(-1, 1152)
    install_vision_fusions(visual)
    actual = visual.patch_embed.forward(pixels)
    torch.testing.assert_close(actual.float(), expected.float(), atol=0.02 * expected.abs().max().item(), rtol=0)
    assert all(block.attn.apply_rope.__func__.__name__ == "_fused_apply_rope" for block in blocks)
