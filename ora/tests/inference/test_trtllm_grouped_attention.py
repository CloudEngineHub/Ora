"""Masked GQA layout parity, including mutable CUDA graph masks."""

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from ora.inference.trtllm._runtime import _grouped_query_attention


def reference(q, k, v, mask):
    with sdpa_kernel(SDPBackend.MATH):
        return (
            torch.nn.functional.scaled_dot_product_attention(
                q.transpose(0, 1)[None],
                k.transpose(0, 1)[None],
                v.transpose(0, 1)[None],
                attn_mask=mask,
                scale=0.07,
                enable_gqa=True,
            )
            .squeeze(0)
            .transpose(0, 1)
            .flatten(1)
        )


@pytest.mark.cpu
@pytest.mark.parametrize("heads", [4, 16])
@pytest.mark.parametrize("mode", ["causal", "padded", "decode", "compact_decode"])
def test_grouped_attention_matches_math(heads, mode):
    torch.manual_seed(42)
    n = 1 if mode in ("decode", "compact_decode") else 17
    q = torch.randn(n, heads, 32)
    k, v = torch.randn(2, 41, 4, 32)
    mask = torch.arange(41)[None] <= torch.arange(n)[:, None] + 41 - n
    if mode == "padded":
        mask[11:] = False
        mask[:, 35:] = False
    if mode == "decode":
        mask = (torch.arange(41) < 25).view(1, 1, 1, -1)
    if mode == "compact_decode":
        mask = None
    actual = _grouped_query_attention(q, k, v, mask, scale=0.07)
    torch.testing.assert_close(actual, reference(q, k, v, mask), atol=1e-6, rtol=1e-5)


@pytest.mark.gpu
@pytest.mark.parametrize("context", [8192, 16384])
@pytest.mark.parametrize("mode", ["causal", "padded", "decode", "compact_decode"])
def test_fused_grouped_attention_cuda_graph(context, mode):
    torch.manual_seed(42)
    n = 1 if mode in ("decode", "compact_decode") else 433
    q = torch.randn(n, 16, 256, device="cuda", dtype=torch.bfloat16)
    k, v = torch.randn(2, context, 4, 256, device="cuda", dtype=torch.bfloat16)
    length = torch.tensor(n, device="cuda")
    rows = torch.arange(n, device="cuda")[:, None]
    columns = torch.arange(context, device="cuda")[None]

    def mask():
        if mode == "compact_decode":
            return None
        if mode == "decode":
            return (columns < length).view(1, 1, 1, -1)
        result = columns <= rows + context - n
        if mode == "padded":
            result = result & (rows < length) & (columns < context - n + length)
        return result

    def run():
        return _grouped_query_attention(q, k, v, mask(), scale=0.07)

    # Require the fused backend: this test must fail rather than benchmark math.
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION if mode == "compact_decode" else SDPBackend.EFFICIENT_ATTENTION):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                run()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = run()
        for live in [23, context - 7] if mode == "decode" else [n, n - 17]:
            length.fill_(live)
            q.mul_(0.9)
            graph.replay()
            torch.cuda.synchronize()
            expected = reference(q, k, v, mask())
            torch.testing.assert_close(output, expected, atol=0.004, rtol=0.02)
            if mode == "padded":
                assert torch.count_nonzero(output[live:]) == 0


@pytest.mark.cpu
def test_single_query_attends_only_the_device_resident_prefix(monkeypatch):
    from types import SimpleNamespace

    from ora.inference.trtllm import _runtime as runtime

    torch.manual_seed(7)
    q = torch.randn(1, 4, 8)
    k, v = torch.randn(2, 19, 2, 8)
    session = SimpleNamespace(
        active_valid_token_count=None,
        # Fixed storage holds 19 rows; only the first 11 are resident.
        attention_cache=SimpleNamespace(graph_resident_length=torch.tensor(11), paged_tables=None),
        append_attention_layer=lambda *args: (k, v),
    )
    attention = SimpleNamespace(
        qkv_proj=lambda x: x,
        preprocess_qkv=lambda *args: (q.flatten(1), k[-1:].flatten(1), v[-1:].flatten(1), None),
        split_qkv=lambda *args: args,
        head_dim=8,
        q_scaling=1.0,
        attn_output_gate=False,
        disable_attn_allreduce=True,
        o_proj=lambda output, **kwargs: output,
    )
    monkeypatch.setattr(runtime, "_load_all_reduce_params_cls", lambda: SimpleNamespace)
    seen = []
    grouped = runtime._grouped_query_attention

    def checked(q, k, v, mask, *, scale):
        seen.append(mask)
        return grouped(q, k, v, mask, scale=scale)

    monkeypatch.setattr(runtime, "_grouped_query_attention", checked)
    result = runtime._batch1_compact_attention(
        SimpleNamespace(self_attn=attention, layer_idx=0, disable_attn_allreduce=True), q.flatten(1), None, session
    )
    expected_mask = (torch.arange(19) < 11).view(1, 1, 1, -1)
    expected = (
        torch.nn.functional.scaled_dot_product_attention(
            q.transpose(0, 1)[None],
            k.transpose(0, 1)[None],
            v.transpose(0, 1)[None],
            attn_mask=expected_mask,
            enable_gqa=True,
        )
        .squeeze(0)
        .transpose(0, 1)
        .flatten(1)
    )
    torch.testing.assert_close(seen[0], expected_mask)
    torch.testing.assert_close(result, expected)


@pytest.mark.gpu
@pytest.mark.parametrize("rows", [1, 2, 3, 4, 5, 16, 17, 33, 64, 129, 256])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_split_kv_decode_attention_is_bottom_right_causal_across_graph_replays(rows, dtype):
    from ora.inference.trtllm.decode_attention import split_kv_decode_attention

    torch.manual_seed(7)
    context = 70000
    q = torch.randn(rows, 16, 256, device="cuda", dtype=dtype)
    k, v = torch.randn(2, context, 4, 256, device="cuda", dtype=dtype)
    key_length = torch.tensor(rows + 5, device="cuda", dtype=torch.long)

    def run():
        return split_kv_decode_attention(q, k, v, key_length, scale=0.07)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = run()
    # One graph serves every live length, including lengths shorter than the split count.
    for live in [rows, rows + 5, 63, 64, 65, 4097, 65536, context]:
        if live < rows:
            continue
        key_length.fill_(live)
        q.mul_(0.9)
        graph.replay()
        torch.cuda.synchronize()
        prior = live - rows
        mask = torch.arange(live, device="cuda")[None, :] <= torch.arange(rows, device="cuda")[:, None] + prior
        expected = reference(q, k[:live], v[:live], mask)
        torch.testing.assert_close(actual, expected, atol=0.004, rtol=0.02)
        if rows == 2:
            first_row = actual[0].clone()
            k[live - 1].normal_(mean=10)
            v[live - 1].normal_(mean=10)
            graph.replay()
            torch.testing.assert_close(actual[0], first_row, atol=0, rtol=0)


@pytest.mark.gpu
def test_split_kv_decode_attention_rejects_more_rows_than_it_packs():
    from ora.inference.trtllm.decode_attention import MAX_ROWS, split_kv_decode_attention

    q = torch.zeros(MAX_ROWS + 1, 16, 256, device="cuda", dtype=torch.bfloat16)
    k = torch.zeros(64, 4, 256, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="supports up to"):
        split_kv_decode_attention(q, k, k, torch.tensor(64, device="cuda"), scale=0.07)


@pytest.mark.cpu
@pytest.mark.parametrize("live", [2, 7, 31])
def test_cached_verification_is_offset_causal(live):
    from ora.inference.trtllm._runtime import _appended_prefix_attention

    torch.manual_seed(82)
    q = torch.randn(2, 4, 8)
    k, v = torch.randn(2, 32, 2, 8)
    length = torch.tensor(live)
    k[live:] = 1e6
    v[live:] = 1e6
    mask = torch.arange(live)[None] <= torch.arange(2)[:, None] + live - 2
    actual = _appended_prefix_attention(q, k, v, length, scale=0.07)
    expected = reference(q, k[:live], v[:live], mask)
    torch.testing.assert_close(actual, expected)
    k[live - 1] = 1e4
    v[live - 1] = 1e4
    changed = _appended_prefix_attention(q, k, v, length, scale=0.07)
    torch.testing.assert_close(changed[0], actual[0], atol=0, rtol=0)
