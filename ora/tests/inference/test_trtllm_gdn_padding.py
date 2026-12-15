"""Real TRT kernels must preserve live rows through changing padded prefixes."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from ora.inference.trtllm import _runtime

pytestmark = pytest.mark.gpu


def _make_runner(monkeypatch, *, parallel_prefill=False, value_heads=4, fused_projection=False):
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(21)
    monkeypatch.setenv("TLLM_USE_FLASHINFER_GDN_PREFILL", str(int(parallel_prefill)))
    bindings = _runtime._load_trt_gdn_bindings.__wrapped__()
    if parallel_prefill and bindings.parallel_prefill is None:
        pytest.skip("FlashInfer GDN prefill requires SM90/SM100/SM103")

    class Layer:
        num_k_heads_per_tp = value_heads // 2
        num_v_heads_per_tp = value_heads
        head_k_dim = 128
        head_v_dim = 128
        conv_dim_per_tp = value_heads * 256
        conv_kernel_size = 4
        activation = "silu"

        def __init__(self):
            self.conv1d = SimpleNamespace(
                weight=torch.randn(self.conv_dim_per_tp, 4, device=device, dtype=torch.bfloat16, generator=generator)
                * 0.1,
                bias=torch.randn(self.conv_dim_per_tp, device=device, dtype=torch.bfloat16, generator=generator) * 0.1,
            )
            self.A_log = torch.zeros(value_heads, device=device)
            self.dt_bias = torch.zeros(value_heads, device=device)

        def _compute_tokenwise_inputs(self, hidden):
            # Like the real layer, convolution inputs are a fresh projection that kernels may update in place.
            value_width = value_heads * self.head_v_dim
            z = hidden[:, :value_width]
            a = hidden[:, :value_heads].contiguous() * 0.1
            b = hidden[:, value_heads : 2 * value_heads].contiguous() * 0.1
            if fused_projection:
                packed = torch.cat((hidden, z, a, b), dim=-1)
                qkv_end = self.conv_dim_per_tp
                z_end = qkv_end + value_width
                return (
                    packed[:, :qkv_end],
                    packed[:, qkv_end:z_end].view(-1, value_heads, self.head_v_dim),
                    packed[:, z_end : z_end + value_heads],
                    packed[:, z_end + value_heads :],
                )
            return (
                hidden.clone(),
                z,
                a,
                b,
            )

        def _postprocess_gdn_output(self, output, z, all_reduce_params):
            return output.reshape(-1, value_heads * self.head_v_dim)

    monkeypatch.setattr(_runtime, "_load_trt_gdn_bindings", lambda: replace(bindings, qwen3next_gdn_cls=Layer))
    return _runtime.TRTQwen3NextGDNChunkRunner(Layer()), generator


@pytest.mark.parametrize(
    ("capacity", "initial_live_length", "poison_padding"),
    [(536, 527, False), (551, 545, True)],
    ids=["finite-padding", "nan-padding"],
)
@pytest.mark.parametrize("parallel_prefill", [False, True], ids=["recurrent", "parallel"])
@torch.inference_mode()
def test_padded_gdn_matches_dense_with_one_graph_and_changing_live_lengths(
    monkeypatch, capacity, initial_live_length, poison_padding, parallel_prefill
):
    assert torch.cuda.is_available()
    device = torch.device("cuda")
    runner, generator = _make_runner(monkeypatch, parallel_prefill=parallel_prefill)
    reference = _runtime.TRTQwen3NextGDNChunkRunner(runner._layer)
    reference._bindings = replace(reference._bindings, parallel_prefill=None)
    hidden = torch.randn(capacity, 1024, device=device, dtype=torch.bfloat16, generator=generator)
    valid = torch.tensor(initial_live_length, device=device, dtype=torch.int32)
    if poison_padding:
        post_conv = runner._bindings.fused_gdn_post_conv
        rows = torch.arange(capacity, device=device)

        def poisoned_post_conv(*args, **kwargs):
            operands = post_conv(*args, **kwargs)
            if operands[0].shape[1] == capacity:
                # Re-poison every replay, after convolution has produced its outputs.
                padding = rows >= valid
                for operand in operands:
                    operand.masked_fill_(
                        padding.view(1, capacity, *([1] * (operand.ndim - 2))),
                        float("nan"),
                    )
            return operands

        runner._bindings = replace(runner._bindings, fused_gdn_post_conv=poisoned_post_conv)
    baseline = _runtime.GDNLayerRuntimeState(
        conv_state=torch.randn(1, 1024, 3, device=device, dtype=torch.bfloat16, generator=generator) * 0.1,
        recurrent_state=torch.randn(1, 4, 128, 128, device=device, generator=generator) * 0.01,
    )
    state = runner.clone_state(baseline)

    def restore():
        state.conv_state.copy_(baseline.conv_state)
        state.recurrent_state.copy_(baseline.recurrent_state)

    _runtime.prepare_padded_gdn_metadata(valid, capacity)
    runner.run_recurrent(hidden, state, valid_token_count=valid)
    torch.cuda.synchronize()
    restore()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = runner.run_recurrent(hidden, state, valid_token_count=valid)

    addresses = (state.conv_state.data_ptr(), state.recurrent_state.data_ptr())
    for live_length in (initial_live_length, 520, 526, 528, 529, capacity, 1, 3, 63, 64, 65, 127, 128, 129):
        valid.fill_(live_length)
        _runtime.prepare_padded_gdn_metadata(valid, capacity)
        expected_state = runner.clone_state(baseline)
        expected = reference.run_recurrent(hidden[:live_length], expected_state)
        restore()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(output[:live_length], expected, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(state.conv_state, expected_state.conv_state, rtol=0, atol=0)
        torch.testing.assert_close(state.recurrent_state, expected_state.recurrent_state, rtol=1e-3, atol=1e-3)
        assert (state.conv_state.data_ptr(), state.recurrent_state.data_ptr()) == addresses
        assert state.recurrent_state.dtype is torch.float32

    valid.fill_(initial_live_length)
    _runtime.prepare_padded_gdn_metadata(valid, capacity)
    hidden[initial_live_length:].fill_(100)
    expected_state = runner.clone_state(baseline)
    expected = reference.run_recurrent(hidden[:initial_live_length], expected_state)
    restore()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(output[:initial_live_length], expected, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(state.conv_state, expected_state.conv_state, rtol=0, atol=0)
    torch.testing.assert_close(state.recurrent_state, expected_state.recurrent_state, rtol=1e-3, atol=1e-3)

    # The next decoded token must consume the final live prefill state.
    next_token = torch.randn(1, 1024, device=device, dtype=torch.bfloat16, generator=generator)
    actual_next = runner.run_recurrent(next_token, state)
    expected_next = reference.run_recurrent(next_token, expected_state)
    torch.testing.assert_close(actual_next, expected_next, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(state.conv_state, expected_state.conv_state, rtol=0, atol=0)
    torch.testing.assert_close(state.recurrent_state, expected_state.recurrent_state, rtol=1e-3, atol=1e-3)
    assert (state.conv_state.data_ptr(), state.recurrent_state.data_ptr()) == addresses


@torch.inference_mode()
def test_fused_single_token_decode_matches_recurrent_append_eagerly_and_in_a_graph(monkeypatch):
    assert torch.cuda.is_available()
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(5)
    bindings = _runtime._load_trt_gdn_bindings.__wrapped__()

    class Layer:
        num_k_heads_per_tp = 2
        num_v_heads_per_tp = 4
        head_k_dim = 128
        head_v_dim = 128
        conv_dim_per_tp = 1024
        conv_kernel_size = 4
        activation = "silu"

        def __init__(self):
            self.conv1d = SimpleNamespace(
                weight=torch.randn(1024, 4, device=device, dtype=torch.bfloat16, generator=generator) * 0.1,
                bias=torch.randn(1024, device=device, dtype=torch.bfloat16, generator=generator) * 0.1,
            )
            self.A_log = torch.randn(4, device=device, generator=generator) * 0.1
            self.dt_bias = torch.randn(4, device=device, generator=generator) * 0.1

        def _compute_tokenwise_inputs(self, hidden):
            return (
                hidden.clone(),
                hidden[:, :512],
                hidden[:, :4].contiguous() * 0.1,
                hidden[:, 4:8].contiguous() * 0.1,
            )

        def _postprocess_gdn_output(self, output, z, all_reduce_params):
            return output.reshape(-1, 512)

    monkeypatch.setattr(_runtime, "_load_trt_gdn_bindings", lambda: replace(bindings, qwen3next_gdn_cls=Layer))
    runner = _runtime.TRTQwen3NextGDNChunkRunner(Layer())
    one = torch.ones((), device=device, dtype=torch.int32)
    _runtime.prepare_padded_gdn_metadata(one, 1)
    baseline = _runtime.GDNLayerRuntimeState(
        conv_state=torch.randn(1, 1024, 3, device=device, dtype=torch.bfloat16, generator=generator) * 0.1,
        recurrent_state=torch.randn(1, 4, 128, 128, device=device, generator=generator) * 0.01,
    )
    tokens = torch.randn(6, 1, 1024, device=device, dtype=torch.bfloat16, generator=generator)

    def generic(state, token):
        # A device live length routes one row through the generic recurrent append.
        return runner.run_recurrent(token, state, valid_token_count=one)

    expected_state = runner.clone_state(baseline)
    expected = [generic(expected_state, token) for token in tokens]

    fused_state = runner.clone_state(baseline)
    fused = [runner.run_recurrent(token, fused_state) for token in tokens]
    for actual, reference in zip(fused, expected, strict=True):
        torch.testing.assert_close(actual, reference, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(fused_state.conv_state, expected_state.conv_state, rtol=0, atol=0)
    torch.testing.assert_close(fused_state.recurrent_state, expected_state.recurrent_state, rtol=1e-3, atol=1e-3)

    graph_state = runner.clone_state(baseline)
    token_input = tokens[0].clone()
    runner.run_recurrent(token_input, runner.clone_state(baseline))
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_output = runner.run_recurrent(token_input, graph_state)
    graph_state.conv_state.copy_(baseline.conv_state)
    graph_state.recurrent_state.copy_(baseline.recurrent_state)
    for token, reference in zip(tokens, expected, strict=True):
        token_input.copy_(token)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(graph_output, reference, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(graph_state.conv_state, expected_state.conv_state, rtol=0, atol=0)
    torch.testing.assert_close(graph_state.recurrent_state, expected_state.recurrent_state, rtol=1e-3, atol=1e-3)
    assert graph_state.recurrent_state.dtype is torch.float32


@pytest.mark.parametrize("input_seed", [21, 29])
@pytest.mark.parametrize(
    ("value_heads", "fused_projection", "force_trt"),
    [(4, False, True), (32, True, False)],
    ids=["trt-t1x2", "automatic"],
)
@torch.inference_mode()
def test_gdn_verification_preserves_causal_frontiers_and_cursor_under_capture(
    monkeypatch, input_seed, value_heads, fused_projection, force_trt
):
    runner, generator = _make_runner(monkeypatch, value_heads=value_heads, fused_projection=fused_projection)
    if force_trt:
        monkeypatch.setattr(runner, "_supports_flashinfer_verification", lambda *args: False)
    generator.manual_seed(input_seed)
    device = torch.device("cuda")
    conv_dim = runner._layer.conv_dim_per_tp
    hidden = torch.randn(2, conv_dim, device=device, dtype=torch.bfloat16, generator=generator)
    initial = _runtime.GDNLayerRuntimeState(
        conv_state=torch.randn(1, conv_dim, 3, device=device, dtype=torch.bfloat16, generator=generator) * 0.1,
        recurrent_state=torch.randn(1, value_heads, 128, 128, device=device, generator=generator) * 0.01,
    )
    cursor = _runtime.GDNRecurrentCursor(runner)
    cursor.restore(_runtime.GDNRecurrentCursorSnapshot(state=runner.clone_state(initial), n_tokens=7))
    baseline = cursor.snapshot()
    live = cursor._state
    buffers = runner.make_verification_buffers(live)
    pointers = (
        live.conv_state.data_ptr(),
        live.recurrent_state.data_ptr(),
        buffers.conv_states.data_ptr(),
        buffers.recurrent_states.data_ptr(),
    )

    def restore():
        cursor.restore_in_place(baseline)

    cursor.append(hidden, transactional=False, verification=buffers)
    torch.cuda.synchronize()
    restore()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = cursor.append(hidden, transactional=False, verification=buffers)
    restore()

    first_output = None
    first_frontier = None
    for trial in range(3):
        if trial:
            hidden[1].normal_(generator=generator)
        eager_state = runner.clone_state(initial)
        eager_buffers = runner.make_verification_buffers(eager_state)
        eager_output = runner.run_verification(hidden, eager_state, eager_buffers)
        generic_state = runner.clone_state(initial)
        generic_output = runner.run_recurrent(hidden, generic_state)
        reference_state = runner.clone_state(initial)
        expected = []
        expected_states = []
        for row in hidden.split(1):
            expected.append(runner.run_recurrent(row, reference_state))
            expected_states.append(runner.clone_state(reference_state))
        restore()
        graph.replay()
        torch.cuda.synchronize()
        assert cursor.n_tokens == baseline.n_tokens
        cursor.record_graph_replay(2)
        assert cursor.n_tokens == baseline.n_tokens + 2

        torch.testing.assert_close(output, eager_output, rtol=0, atol=0)
        torch.testing.assert_close(buffers.conv_states, eager_buffers.conv_states, rtol=0, atol=0)
        torch.testing.assert_close(buffers.recurrent_states, eager_buffers.recurrent_states, rtol=0, atol=0)
        torch.testing.assert_close(live.conv_state, eager_state.conv_state, rtol=0, atol=0)
        torch.testing.assert_close(live.recurrent_state, eager_state.recurrent_state, rtol=0, atol=0)
        torch.testing.assert_close(live.conv_state, buffers.conv_states[:, 1], rtol=0, atol=0)
        torch.testing.assert_close(live.recurrent_state, buffers.recurrent_states[:, 1], rtol=0, atol=0)
        if trial:
            torch.testing.assert_close(output[0], first_output, rtol=0, atol=0)
            torch.testing.assert_close(buffers.conv_states[:, 0], first_frontier.conv_state, rtol=0, atol=0)
            torch.testing.assert_close(buffers.recurrent_states[:, 0], first_frontier.recurrent_state, rtol=0, atol=0)
        first_output = output[0].clone()
        first_frontier = _runtime.GDNLayerRuntimeState(
            conv_state=buffers.conv_states[:, 0].clone(),
            recurrent_state=buffers.recurrent_states[:, 0].clone(),
        )

        # Verification kernels normalize Q/K in FP32; numerical checks use
        # the established output and state tolerances.
        torch.testing.assert_close(output, generic_output, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(live.conv_state, generic_state.conv_state, rtol=0, atol=0)
        torch.testing.assert_close(live.recurrent_state, generic_state.recurrent_state, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(output, torch.cat(expected), rtol=1e-2, atol=1e-2)
        for index, expected_state in enumerate(expected_states):
            torch.testing.assert_close(buffers.conv_states[:, index], expected_state.conv_state, rtol=0, atol=0)
            torch.testing.assert_close(
                buffers.recurrent_states[:, index], expected_state.recurrent_state, rtol=1e-3, atol=1e-3
            )
        torch.testing.assert_close(live.conv_state, reference_state.conv_state, rtol=0, atol=0)
        torch.testing.assert_close(live.recurrent_state, reference_state.recurrent_state, rtol=1e-3, atol=1e-3)

        # The replacement consumes the exact first verification frontier, with
        # the rejected second row removed from both state and cursor accounting.
        cursor.restore_in_place(
            _runtime.GDNRecurrentCursorSnapshot(state=first_frontier, n_tokens=baseline.n_tokens + 1)
        )
        replacement_state = runner.clone_state(first_frontier)
        replacement = torch.randn(1, conv_dim, device=device, dtype=torch.bfloat16, generator=generator)
        actual_next = cursor.append(replacement, transactional=False)
        expected_next = runner.run_recurrent(replacement, replacement_state)
        torch.testing.assert_close(actual_next, expected_next, rtol=0, atol=0)
        torch.testing.assert_close(live.conv_state, replacement_state.conv_state, rtol=0, atol=0)
        torch.testing.assert_close(live.recurrent_state, replacement_state.recurrent_state, rtol=0, atol=0)
        assert cursor.n_tokens == baseline.n_tokens + 2
        assert cursor._state is live
        assert (
            live.conv_state.data_ptr(),
            live.recurrent_state.data_ptr(),
            buffers.conv_states.data_ptr(),
            buffers.recurrent_states.data_ptr(),
        ) == pointers


@pytest.mark.parametrize("value_heads", [32, 256], ids=["flashinfer-inline", "trt-large-head-count"])
@torch.inference_mode()
def test_gdn_verification_keeps_large_finite_gates_finite_under_replay(monkeypatch, value_heads):
    if value_heads == 32 and torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("FlashInfer FP32 verification is enabled on SM90")
    from flashinfer import gdn_decode as flashinfer_gdn

    runner, generator = _make_runner(monkeypatch, value_heads=value_heads, fused_projection=True)
    device = torch.device("cuda")
    conv_dim = runner._layer.conv_dim_per_tp
    hidden = torch.randn(2, conv_dim, device=device, dtype=torch.bfloat16, generator=generator)
    gates = torch.zeros(2, value_heads, device=device, dtype=torch.bfloat16)
    projection = runner._layer._compute_tokenwise_inputs
    flashinfer_update = flashinfer_gdn.gated_delta_rule_mtp
    trt_update = runner._fused_decode_update
    calls = {"flashinfer": 0, "trt": 0}

    def projected_inputs(hidden):
        mixed_qkv, z, a, b = projection(hidden)
        a.copy_(gates)
        b.zero_()
        return mixed_qkv, z, a, b

    def checked_flashinfer(*args, **kwargs):
        assert value_heads == 32, "large head counts must not reach the FlashInfer warp-specialized kernel"
        calls["flashinfer"] += 1
        return flashinfer_update(*args, **kwargs)

    def checked_trt(*args, **kwargs):
        assert value_heads == 256, "the supported verification shape must use FlashInfer"
        calls["trt"] += 1
        return trt_update(*args, **kwargs)

    monkeypatch.setattr(runner._layer, "_compute_tokenwise_inputs", projected_inputs)
    monkeypatch.setattr(flashinfer_gdn, "gated_delta_rule_mtp", checked_flashinfer)
    monkeypatch.setattr(runner, "_fused_decode_update", checked_trt)
    initial = _runtime.GDNLayerRuntimeState(
        conv_state=torch.randn(1, conv_dim, 3, device=device, dtype=torch.bfloat16, generator=generator) * 0.1,
        recurrent_state=torch.randn(1, value_heads, 128, 128, device=device, generator=generator) * 0.01,
    )
    state = runner.clone_state(initial)
    buffers = runner.make_verification_buffers(state)
    pointers = (
        state.conv_state.data_ptr(),
        state.recurrent_state.data_ptr(),
        buffers.conv_states.data_ptr(),
        buffers.recurrent_states.data_ptr(),
    )

    def restore():
        state.conv_state.copy_(initial.conv_state)
        state.recurrent_state.copy_(initial.recurrent_state)

    runner.run_verification(hidden, state, buffers)
    torch.cuda.synchronize()
    restore()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = runner.run_verification(hidden, state, buffers)
    restore()
    first_output = None
    first_state = None
    for first_gate, second_gate in ((0, 0), (89, 89), (100, 100), (0, 100)):
        gates[0].fill_(first_gate)
        gates[1].fill_(second_gate)
        hidden[1].normal_(generator=generator)
        expected_state = runner.clone_state(initial)
        expected_buffers = runner.make_verification_buffers(expected_state)
        expected = runner.run_verification(hidden, expected_state, expected_buffers)
        restore()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.isfinite(output).all()
        assert torch.isfinite(buffers.recurrent_states).all()
        assert torch.isfinite(state.recurrent_state).all()
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        torch.testing.assert_close(buffers.conv_states, expected_buffers.conv_states, rtol=0, atol=0)
        torch.testing.assert_close(buffers.recurrent_states, expected_buffers.recurrent_states, rtol=0, atol=0)
        torch.testing.assert_close(state.recurrent_state, expected_state.recurrent_state, rtol=0, atol=0)
        torch.testing.assert_close(state.conv_state, buffers.conv_states[:, 1], rtol=0, atol=0)
        torch.testing.assert_close(state.recurrent_state, buffers.recurrent_states[:, 1], rtol=0, atol=0)
        if (first_gate, second_gate) == (0, 0):
            first_output = output[0].clone()
            first_state = buffers.recurrent_states[:, 0].clone()
        elif first_gate == 0:
            torch.testing.assert_close(output[0], first_output, rtol=0, atol=0)
            torch.testing.assert_close(buffers.recurrent_states[:, 0], first_state, rtol=0, atol=0)

        # Both saved frontiers remain independent when the live state rolls back.
        state.recurrent_state.copy_(buffers.recurrent_states[:, 0])
        torch.testing.assert_close(buffers.recurrent_states[:, 1], expected_state.recurrent_state, rtol=0, atol=0)
        assert (
            state.conv_state.data_ptr(),
            state.recurrent_state.data_ptr(),
            buffers.conv_states.data_ptr(),
            buffers.recurrent_states.data_ptr(),
        ) == pointers
    if value_heads == 32:
        assert calls["flashinfer"] > 0
        assert calls["trt"] == 0
    else:
        assert calls["flashinfer"] == 0
        assert calls["trt"] > 0
