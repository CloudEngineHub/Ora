"""DFlash 2 draft kernels equal the drafter's reference paths: the block convolution and the selector's path."""

import pytest
import torch

pytestmark = pytest.mark.gpu

D, GROUP, KERNEL, SLOTS, TOP_K, RANK, VOCAB = 4096, 16, 2, 15, 16, 256, 5000


@pytest.fixture
def rand():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    generator = torch.Generator(device="cuda").manual_seed(0)
    return lambda *shape, scale=1.0: torch.randn(*shape, generator=generator, device="cuda") * scale


def _conv_reference(x, base, taps):
    dynamic = taps.repeat_interleave(GROUP, dim=-1).float()
    out = torch.zeros_like(x, dtype=torch.float32)
    for j in range(base.shape[0]):
        out += (base[j].float() + dynamic[:, j]) * torch.nn.functional.pad(x[: x.shape[0] - j].float(), (0, 0, j, 0))
    return out


def test_block_conv_matches_the_reference_and_reads_only_earlier_rows(rand):
    from ora.inference.trtllm.draft_fusions import block_conv

    x = rand(16, D).to(torch.bfloat16)
    base = (1 + rand(KERNEL, D, scale=0.3)).to(torch.bfloat16)
    taps = rand(16, 2, KERNEL, D // GROUP, scale=0.1).to(torch.bfloat16)[:, 1]  # strided like the runtime's view
    out = block_conv(x, base, taps, GROUP)
    torch.testing.assert_close(out.float(), _conv_reference(x, base, taps), rtol=1e-2, atol=1e-2)
    later = x.clone()
    later[9:] += 1.0
    assert torch.equal(block_conv(later, base, taps, GROUP)[:9], out[:9])


def test_select_path_follows_the_best_scoring_successor(rand):
    from ora.inference.trtllm.draft_fusions import select_path

    unary = rand(SLOTS, TOP_K, scale=2.0)
    candidates = torch.randint(0, VOCAB, (SLOTS, TOP_K), device="cuda")
    projected = rand(SLOTS, RANK, scale=0.5)
    predecessor, successor = rand(VOCAB, RANK).to(torch.bfloat16), rand(VOCAB, RANK).to(torch.bfloat16)
    anchor = torch.tensor(7, device="cuda")

    def scores(slot, previous):
        return unary[slot] + successor[candidates[slot]].float() @ (predecessor[previous].float() * projected[slot])

    path, proposals = select_path(unary, candidates, projected, predecessor, successor, anchor)
    previous, expected = 7, []
    for slot in range(SLOTS):
        previous = int(candidates[slot, scores(slot, previous).argmax()])
        expected.append(previous)
    assert path.tolist() == expected and proposals is None
    # A zero gate leaves each slot's best unary candidate (the per-slot argmax drafts).
    flat, _ = select_path(unary, candidates, torch.zeros_like(projected), predecessor, successor, anchor)
    assert torch.equal(flat, candidates.gather(1, unary.argmax(1, keepdim=True))[:, 0])


def test_sampled_path_draws_from_the_selector_softmax(rand):
    from ora.inference.trtllm.draft_fusions import select_path

    unary = rand(SLOTS, TOP_K, scale=2.0)
    candidates = torch.randint(0, VOCAB, (SLOTS, TOP_K), device="cuda")
    projected = rand(SLOTS, RANK, scale=0.5)
    predecessor, successor = rand(VOCAB, RANK).to(torch.bfloat16), rand(VOCAB, RANK).to(torch.bfloat16)
    uniform = torch.rand(SLOTS, device="cuda")
    path, proposals = select_path(unary, candidates, projected, predecessor, successor, torch.tensor(7, device="cuda"),
                                  temperature=0.7, uniform=uniform)  # fmt: skip
    previous = 7
    for slot in range(SLOTS):
        logits = unary[slot] + successor[candidates[slot]].float() @ (predecessor[previous].float() * projected[slot])
        expected = torch.softmax(logits / 0.7, dim=-1)
        torch.testing.assert_close(proposals[slot], expected, rtol=1e-4, atol=1e-6)
        pick = min(int((expected.cumsum(0) <= uniform[slot]).sum()), TOP_K - 1)  # inverse CDF at the uniform draw
        previous = int(candidates[slot, pick])
        assert int(path[slot]) == previous


def test_fused_output_convolution_equals_convolving_then_adding(rand):
    from ora.inference.trtllm.draft_fusions import add_rms_norm, block_conv, conv_add_rms_norm

    hidden, delta = rand(16, D).to(torch.bfloat16), rand(16, D).to(torch.bfloat16)
    base = (1 + rand(KERNEL, D, scale=0.3)).to(torch.bfloat16)
    taps = rand(16, 2, KERNEL, D // GROUP, scale=0.1).to(torch.bfloat16)[:, 1]
    weight = (1 + rand(D, scale=0.1)).to(torch.bfloat16)
    total, normed = conv_add_rms_norm(hidden, delta, base, taps, GROUP, weight, 1e-6)
    ref_total, ref_normed = add_rms_norm(hidden, block_conv(delta, base, taps, GROUP), weight, 1e-6)
    assert torch.equal(total, ref_total) and torch.equal(normed, ref_normed)
