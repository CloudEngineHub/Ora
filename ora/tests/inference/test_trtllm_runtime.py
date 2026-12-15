"""CPU tests for the executable TensorRT-LLM eviction runtime layer."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from ora.inference.trtllm._runtime import (
    DenseSharedLMHeadProjector,
    GappedPositionState,
    GDN64GridCursor,
    GDNLayerRuntimeState,
    GDNRecurrentCursor,
    GDNVerificationBuffers,
    PreservedTransientKVCache,
    Qwen35EvictionAppendRequest,
    Qwen35EvictionRuntime,
    Qwen35EvictionRuntimeSession,
    TRTQwen3NextGDNChunkRunner,
    _normalize_dense_mlp_quant_config,
    _Qwen35EvictionCausalLMAPI,
    _select_guarded_action_token,
    install_qwen35_eviction_registrations,
    install_shared_lm_head_projector,
)

pytestmark = pytest.mark.cpu


class _ScriptedProjector:
    def full_scores_rows(self, lm_head, hidden_states):
        return torch.cat([self.full_scores(lm_head, row.unsqueeze(0)) for row in hidden_states])


class _CumulativeRunner:
    token_dim = 0

    def __init__(self, scale: float = 1.0, *, fail_on_call: int | None = None) -> None:
        self.scale = scale
        self.fail_on_call = fail_on_call
        self.calls: list[int] = []
        self.valid_token_counts: list[torch.Tensor] = []

    def empty_state(self) -> GDNLayerRuntimeState:
        return GDNLayerRuntimeState()

    def clone_state(self, state: GDNLayerRuntimeState) -> GDNLayerRuntimeState:
        return GDNLayerRuntimeState(
            conv_state=None if state.conv_state is None else state.conv_state.clone(),
            recurrent_state=None if state.recurrent_state is None else state.recurrent_state.clone(),
        )

    def run_chunk(self, hidden_states: torch.Tensor, state: GDNLayerRuntimeState) -> torch.Tensor:
        self.calls.append(hidden_states.shape[0])
        if self.fail_on_call == len(self.calls):
            raise RuntimeError("injected GDN failure")
        if not state.initialized:
            state.conv_state = torch.zeros(1, dtype=hidden_states.dtype)
            state.recurrent_state = torch.zeros(1, hidden_states.shape[1], dtype=hidden_states.dtype)
        values = hidden_states * self.scale
        output = values.cumsum(dim=0) + state.recurrent_state
        state.conv_state = hidden_states[-1, :1].clone()
        state.recurrent_state = output[-1:].clone()
        return output

    def run_recurrent(
        self,
        hidden_states: torch.Tensor,
        state: GDNLayerRuntimeState,
        *,
        valid_token_count: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if valid_token_count is not None:
            self.valid_token_counts.append(valid_token_count)
        return self.run_chunk(hidden_states, state)


class _InPlaceCumulativeRunner(_CumulativeRunner):
    def run_recurrent(self, hidden_states, state, **kwargs):
        conv, recurrent = state.conv_state, state.recurrent_state
        output = super().run_recurrent(hidden_states, state, **kwargs)
        if conv is not None:
            conv.copy_(state.conv_state)
            recurrent.copy_(state.recurrent_state)
            state.conv_state, state.recurrent_state = conv, recurrent
        return output

    def make_verification_buffers(self, state, *, token_count):
        return GDNVerificationBuffers(
            conv_states=state.conv_state.new_empty(state.conv_state.shape[0], token_count, *state.conv_state.shape[1:]),
            recurrent_states=state.recurrent_state.new_empty(
                state.recurrent_state.shape[0], token_count, *state.recurrent_state.shape[1:]
            ),
            token_count=token_count,
        )

    def run_verification(self, hidden_states, state, buffers):
        outputs = []
        for index, row in enumerate(hidden_states.split(1)):
            outputs.append(self.run_recurrent(row, state))
            buffers.conv_states[:, index].copy_(state.conv_state)
            buffers.recurrent_states[:, index].copy_(state.recurrent_state)
        return torch.cat(outputs)


def _inputs(n: int, width: int = 3) -> torch.Tensor:
    return torch.arange(1, n * width + 1, dtype=torch.float32).view(n, width) / 100


def _kv(n: int, base: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    values = torch.arange(n, dtype=torch.float32).view(1, 1, n, 1) + base
    return values, values + 0.5


@pytest.mark.parametrize("accepted", [1, 2])
@pytest.mark.parametrize("disposition", ["preserve", "evict"])
def test_verification_commits_complete_accepted_frontier(accepted, disposition):
    runtime = Qwen35EvictionRuntime(register_models=False)
    sessions = [
        runtime.open_session_with_runners(
            gdn_runners={0: _InPlaceCumulativeRunner()}, attention_layer_ids=(1,), recurrent=True
        )
        for _ in range(2)
    ]
    actual, expected = sessions

    def append(session, values, base):
        return session.append(
            Qwen35EvictionAppendRequest(
                token_count=len(values),
                mrope_span=len(values),
                gdn_hidden_states={0: values},
                attention_key_values={1: _kv(len(values), base=base)},
            )
        )

    for session in sessions:
        append(session, _inputs(3), 0)
        session.finish_turn("preserve")
        session.enable_single_token_graph(capacity_tokens=32, device="cpu")
        session.prepare_decode_graph_append(token_count=2)
    actual.prepare_verification()
    state = actual._gdn_cursors[0]._state
    addresses = state.conv_state.data_ptr(), state.recurrent_state.data_ptr()
    buffers = actual._verification_buffers[0]
    frontier_addresses = buffers.conv_states.data_ptr(), buffers.recurrent_states.data_ptr()
    for attempt in range(2):
        actual.prepare_verification()
        buffers = actual._verification_buffers[0]
        assert (buffers.conv_states.data_ptr(), buffers.recurrent_states.data_ptr()) == frontier_addresses
        inputs = _inputs(2) + attempt
        with actual.verification():
            append(actual, inputs, 10 * (attempt + 1))
        actual.commit_verification_prefix(accepted)
        for index in range(accepted):
            append(expected, inputs[index : index + 1], 10 * (attempt + 1) + index)

    assert (state.conv_state.data_ptr(), state.recurrent_state.data_ptr()) == addresses
    with pytest.raises(RuntimeError, match="no target verification"):
        actual.commit_verification_prefix(1)
    for session in sessions:
        session.finish_turn(disposition)
        session.prepare_decode_graph_append(token_count=1)
        append(session, _inputs(1) + 2, 30)
    assert actual.state == expected.state
    assert actual.positions == expected.positions
    assert actual._gdn_cursors[0].n_tokens == expected._gdn_cursors[0].n_tokens
    torch.testing.assert_close(state.conv_state, expected._gdn_cursors[0]._state.conv_state)
    torch.testing.assert_close(state.recurrent_state, expected._gdn_cursors[0]._state.recurrent_state)
    for actual_kv, expected_kv in zip(actual.attention_cache.resident(1), expected.attention_cache.resident(1)):
        torch.testing.assert_close(actual_kv, expected_kv)


@pytest.mark.parametrize("transactional", [False, True])
def test_session_owns_recurrent_transaction_snapshots(monkeypatch, transactional):
    runner = _InPlaceCumulativeRunner()
    calls = []
    clone = runner.clone_state

    def counted_clone(state):
        calls.append(state.initialized)
        return clone(state)

    monkeypatch.setattr(runner, "clone_state", counted_clone)
    session = Qwen35EvictionRuntime(register_models=False).open_session_with_runners(
        gdn_runners={0: runner}, attention_layer_ids=(1,), recurrent=True, transactional=transactional
    )
    session.append(
        Qwen35EvictionAppendRequest(
            token_count=2,
            mrope_span=2,
            gdn_hidden_states={0: _inputs(2)},
            attention_key_values={1: _kv(2)},
        )
    )
    assert len(calls) == int(transactional)


def test_runtime_module_import_is_trtllm_lazy():
    # Other tests in this interpreter may already have imported TensorRT-LLM.
    code = """
import sys
from ora.inference.trtllm._runtime import EVICTION_RUNTIME_API_VERSION, Qwen35EvictionRuntime
assert EVICTION_RUNTIME_API_VERSION == 1
assert "tensorrt_llm" not in sys.modules
assert Qwen35EvictionRuntime(register_models=False).registrations is None
assert "tensorrt_llm" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_gdn_cursor_uses_only_exact_64_token_calls_and_preserves_global_grid():
    runner = _CumulativeRunner()
    cursor = GDN64GridCursor(runner)
    lengths = [13, 50, 1, 67, 2, 61, 70]
    inputs = _inputs(sum(lengths))
    outputs = []
    offset = 0

    for length in lengths:
        outputs.append(cursor.append(inputs[offset : offset + length]))
        offset += length
        assert cursor.n_flushed == (offset // 64) * 64
        assert cursor.n_buffered == offset % 64
        assert cursor.n_tokens == offset

    torch.testing.assert_close(torch.cat(outputs), inputs.cumsum(dim=0))
    assert runner.calls
    assert set(runner.calls) == {64}


def test_gdn_cursor_rolls_back_state_and_tail_after_runner_failure():
    runner = _CumulativeRunner(fail_on_call=3)
    cursor = GDN64GridCursor(runner)
    first = _inputs(17)
    cursor.append(first)
    before = cursor.snapshot()

    with pytest.raises(RuntimeError, match="injected GDN failure"):
        cursor.append(_inputs(60))

    assert cursor.n_tokens == 17
    assert cursor.n_flushed == 0
    torch.testing.assert_close(cursor._tail, before.tail)
    assert not cursor.state.initialized


def test_recurrent_session_advances_without_64_token_padding():
    runtime = Qwen35EvictionRuntime(register_models=False)
    runner = _CumulativeRunner()
    session = runtime.open_session_with_runners(
        gdn_runners={0: runner},
        attention_layer_ids=(1,),
        recurrent=True,
    )
    inputs = _inputs(7)
    session.append(
        Qwen35EvictionAppendRequest(
            token_count=7,
            mrope_span=7,
            gdn_hidden_states={0: inputs},
            attention_key_values={1: _kv(7)},
        )
    )

    assert runner.calls == [7]
    assert session._gdn_cursors[0].n_tokens == 7


def test_padded_recurrent_session_propagates_device_valid_length_and_logical_count():
    runtime = Qwen35EvictionRuntime(register_models=False)
    runner = _CumulativeRunner()
    session = runtime.open_session_with_runners(
        gdn_runners={0: runner},
        attention_layer_ids=(1,),
        recurrent=True,
    )
    valid_token_count = torch.tensor(3, dtype=torch.int32)
    result = session.append(
        Qwen35EvictionAppendRequest(
            mrope_span=3,
            gdn_hidden_states={0: _inputs(6)},
            attention_key_values={1: _kv(6)},
            execution_token_count=6,
            logical_token_count=3,
            valid_token_count=valid_token_count,
        )
    )

    assert result.gdn_outputs[0].shape[0] == 6
    assert runner.valid_token_counts == [valid_token_count]
    assert runner.valid_token_counts[0] is valid_token_count
    assert session.state.physical_tokens == 3
    assert session.state.turn_tokens == 3
    assert session._gdn_cursors[0].n_tokens == 3


@pytest.mark.parametrize("capable", [True, False])
@pytest.mark.parametrize("vendor_env", ["1", "0", None])
def test_load_trt_gdn_bindings_selects_parallel_prefill(monkeypatch, capable, vendor_env):
    import ora.inference.trtllm._runtime as runtime_module

    prefix = "tensorrt_llm._torch.modules."
    flashinfer_name = prefix + "fla.flashinfer_chunk"
    parallel_prefill = object()
    modules = {
        prefix + "mamba.gdn_mixer": SimpleNamespace(
            Qwen3NextGatedDeltaNet=type("FakeLayer", (), {}),
            causal_conv1d_fn=object(),
            causal_conv1d_update=object(),
            chunk_gated_delta_rule=object(),
            fused_recurrent_gated_delta_rule_update=object(),
            fused_sigmoid_gating_delta_rule_update=object(),
            is_flashinfer_gdn_supported_arch=lambda: capable,
        ),
        prefix + "mamba.fuse_elementwise_ops": SimpleNamespace(
            extract_transpose_prefill_slice=object(), fused_gdn_post_conv=object()
        ),
        prefix + "mamba.causal_conv1d_triton": SimpleNamespace(causal_conv1d_fn=object()),
        flashinfer_name: SimpleNamespace(chunk_gated_delta_rule=parallel_prefill),
    }
    imported = []

    def import_module(name):
        imported.append(name)
        return modules[name]

    monkeypatch.setattr(runtime_module, "importlib", SimpleNamespace(import_module=import_module))
    if vendor_env is None:
        monkeypatch.delenv("TLLM_USE_FLASHINFER_GDN_PREFILL", raising=False)
    else:
        monkeypatch.setenv("TLLM_USE_FLASHINFER_GDN_PREFILL", vendor_env)
    load = runtime_module._load_trt_gdn_bindings
    load.cache_clear()
    try:
        bindings = load()
        selected = capable and vendor_env in (None, "1")
        assert bindings.parallel_prefill is (parallel_prefill if selected else None)
        assert imported.count(flashinfer_name) == int(selected)
    finally:
        load.cache_clear()


def test_trt_gdn_runner_keeps_recurrent_state_fp32(monkeypatch):
    import ora.inference.trtllm._runtime as runtime_module

    class FakeLayer:
        conv_dim_per_tp = 8
        conv_kernel_size = 4
        num_v_heads_per_tp = 2
        head_v_dim = 3
        head_k_dim = 5

    monkeypatch.setattr(
        runtime_module,
        "_load_trt_gdn_bindings",
        lambda: SimpleNamespace(qwen3next_gdn_cls=FakeLayer),
    )
    runner = TRTQwen3NextGDNChunkRunner(FakeLayer())
    state = runner.empty_state()
    runner._initialize_state(torch.zeros(2, 4, dtype=torch.bfloat16), state)

    assert state.conv_state.dtype is torch.bfloat16
    assert state.recurrent_state.dtype is torch.float32


@pytest.fixture
def fake_trt_gdn_runner(monkeypatch):
    import ora.inference.trtllm._runtime as runtime_module

    records = SimpleNamespace(conv=[], recurrent=[], prefill=[], inputs=[], final_state_dtype=torch.float32)

    class FakeLayer:
        conv_dim_per_tp = 1
        conv_kernel_size = 2
        num_v_heads_per_tp = 1
        num_k_heads_per_tp = 1
        head_v_dim = 1
        head_k_dim = 1
        activation = "silu"
        A_log = torch.zeros(1)
        dt_bias = torch.zeros(1)
        conv1d = SimpleNamespace(weight=torch.ones(1, 2), bias=None)

        def _compute_tokenwise_inputs(self, hidden_states):
            return hidden_states.clone(), hidden_states.clone(), hidden_states.clone(), hidden_states.clone()

        def _postprocess_gdn_output(self, output, z, all_reduce_params):
            del z, all_reduce_params
            return output.reshape(-1, 1)

    def extract_transpose_prefill_slice(mixed_qkv, token_count, start, width):
        assert token_count == mixed_qkv.shape[0]
        assert start == 0
        assert width == mixed_qkv.shape[1]
        return mixed_qkv.transpose(0, 1).contiguous()

    def causal_conv1d_fn(
        mixed_qkv_t,
        weight,
        bias,
        *,
        activation,
        conv_states,
        has_initial_state,
        cache_indices,
        query_start_loc,
    ):
        del weight, bias, activation
        records.conv.append(
            (
                query_start_loc.clone(),
                cache_indices.clone(),
                has_initial_state.clone(),
            )
        )
        for sequence, state_index in enumerate(cache_indices.tolist()):
            if state_index < 0:
                continue
            start = query_start_loc[sequence].item()
            end = query_start_loc[sequence + 1].item()
            conv_states[state_index].fill_(mixed_qkv_t[:, start:end].sum())
        return mixed_qkv_t

    def fused_gdn_post_conv(
        mixed_qkv_t,
        _unused,
        a,
        b,
        A_log,
        dt_bias,
        num_k_heads,
        head_k_dim,
        num_v_heads,
        head_v_dim,
    ):
        del a, b, A_log, dt_bias, num_k_heads, head_k_dim, num_v_heads, head_v_dim
        packed = mixed_qkv_t.transpose(0, 1).reshape(1, -1, 1, 1)
        inputs = (packed, packed + 1, packed + 2, packed.reshape(1, -1, 1) + 3, packed.reshape(1, -1, 1) + 4)
        records.inputs.append(inputs)
        return inputs

    def accumulate(q, k, v, g, beta, initial_state, cu_seqlens):
        assert all(actual is expected for actual, expected in zip((q, k, v, g, beta), records.inputs[-1], strict=True))
        assert initial_state.dtype is torch.float32
        assert cu_seqlens.dtype is torch.long
        assert cu_seqlens.device == q.device
        assert cu_seqlens[0].item() == 0
        live = cu_seqlens[1].item()
        output = v.float().cumsum(dim=1) + initial_state
        final_state = initial_state + v[:, :live].float().sum(dim=1, keepdim=True)
        return output, final_state

    def fused_recurrent_gated_delta_rule_update(
        *,
        q,
        k,
        v,
        g,
        beta,
        initial_state_source,
        initial_state_indices,
        cu_seqlens,
        use_qk_l2norm_in_kernel,
    ):
        assert use_qk_l2norm_in_kernel is False
        records.recurrent.append((cu_seqlens.clone(), initial_state_indices.clone()))
        assert initial_state_indices.tolist() == [0]
        output, final_state = accumulate(q, k, v, g, beta, initial_state_source, cu_seqlens)
        initial_state_source.copy_(final_state)
        return output

    def parallel_prefill(
        *,
        q,
        k,
        v,
        g,
        beta,
        initial_state,
        output_final_state,
        cu_seqlens,
        head_first,
        use_qk_l2norm_in_kernel,
    ):
        assert output_final_state is True
        assert head_first is False
        assert use_qk_l2norm_in_kernel is False
        output, final_state = accumulate(q, k, v, g, beta, initial_state, cu_seqlens)
        records.prefill.append(
            SimpleNamespace(
                initial_state=initial_state,
                incoming=initial_state.clone(),
                cu_seqlens=cu_seqlens,
                lengths=cu_seqlens.clone(),
            )
        )
        return output, final_state.to(records.final_state_dtype)

    def causal_conv1d_varlen_fn(*args, seq_lens_cpu, **kwargs):
        records.conv.append(("capacity", seq_lens_cpu))
        return causal_conv1d_fn(*args, **kwargs)

    bindings = SimpleNamespace(
        qwen3next_gdn_cls=FakeLayer,
        causal_conv1d_fn=causal_conv1d_fn,
        causal_conv1d_varlen_fn=causal_conv1d_varlen_fn,
        causal_conv1d_update=lambda *args, **kwargs: None,
        extract_transpose_prefill_slice=extract_transpose_prefill_slice,
        fused_gdn_post_conv=fused_gdn_post_conv,
        chunk_gated_delta_rule=lambda *args, **kwargs: None,
        fused_recurrent_gated_delta_rule_update=fused_recurrent_gated_delta_rule_update,
        fused_sigmoid_gating_delta_rule_update=lambda *args, **kwargs: None,
        parallel_prefill=parallel_prefill,
    )
    monkeypatch.setattr(runtime_module, "_load_trt_gdn_bindings", lambda: bindings)
    monkeypatch.setattr(runtime_module, "_PADDED_GDN_METADATA", {})
    return TRTQwen3NextGDNChunkRunner(FakeLayer()), records


@pytest.mark.parametrize("value_heads", [128, 129], ids=["inline-limit", "warp-specialized"])
def test_trt_gdn_verification_routes_inline_head_boundary_without_aliasing_state(
    monkeypatch, fake_trt_gdn_runner, value_heads
):
    from torch._subclasses import fake_tensor

    import ora.inference.trtllm._runtime as runtime_module

    runner, _ = fake_trt_gdn_runner
    layer = runner._layer
    layer.num_k_heads_per_tp = layer.num_v_heads_per_tp = value_heads
    layer.head_k_dim = layer.head_v_dim = 128
    layer.conv_dim_per_tp = 3 * value_heads * 128
    layer.conv_kernel_size = 4
    calls = SimpleNamespace(flashinfer=[], trt=[])

    # Fake CUDA metadata must not initialize a real accelerator on GPU hosts.
    monkeypatch.setattr(fake_tensor, "init_gpu_context", lambda device: None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))

    def projected_inputs(hidden):
        return (
            hidden.clone(),
            hidden[:, : value_heads * 128],
            hidden.new_empty(2, value_heads),
            hidden.new_empty(2, value_heads),
        )

    def convolution_update(inputs, conv_state, *args, **kwargs):
        conv_state.copy_(torch.cat((conv_state, inputs), dim=-1)[..., -3:])
        return inputs

    def flashinfer_update(**kwargs):
        calls.flashinfer.append(kwargs)
        assert kwargs["initial_state"] is state.recurrent_state
        assert kwargs["intermediate_states_buffer"] is buffers.recurrent_states
        assert kwargs["disable_state_update"] is False
        assert kwargs["use_qk_l2norm"] is True
        assert kwargs["q"].shape == kwargs["k"].shape == kwargs["v"].shape == (1, 2, value_heads, 128)
        buffers.recurrent_states.copy_(state.recurrent_state.unsqueeze(1).expand_as(buffers.recurrent_states))
        state.recurrent_state.copy_(buffers.recurrent_states[:, 1])
        kwargs["output"].zero_()
        return kwargs["output"], state.recurrent_state

    def trt_update(bindings, **kwargs):
        calls.trt.append(kwargs)
        assert bindings is runner._bindings
        assert kwargs["initial_state_source"] is state.recurrent_state
        assert kwargs["q"].shape == kwargs["k"].shape == kwargs["v"].shape == (1, 1, value_heads, 128)
        kwargs["initial_state_source"].add_(1)
        kwargs["output"].zero_()
        return kwargs["output"]

    modules = {
        "torch": torch,
        "flashinfer.gdn_decode": SimpleNamespace(gated_delta_rule_mtp=flashinfer_update),
    }
    monkeypatch.setattr(runtime_module, "importlib", SimpleNamespace(import_module=modules.__getitem__))
    monkeypatch.setattr(
        runtime_module,
        "_load_gdn_decode",
        lambda: SimpleNamespace(fused_sigmoid_gating_delta_rule_update=trt_update),
    )
    monkeypatch.setattr(layer, "_compute_tokenwise_inputs", projected_inputs)
    monkeypatch.setattr(
        layer,
        "_postprocess_gdn_output",
        lambda output, z, all_reduce_params: output.reshape(2, value_heads * 128),
    )
    monkeypatch.setattr(runner._bindings, "causal_conv1d_update", convolution_update)

    with fake_tensor.FakeTensorMode():
        hidden = torch.empty(2, layer.conv_dim_per_tp, device="cuda:0", dtype=torch.bfloat16)
        layer.A_log = torch.empty(value_heads, device=hidden.device)
        layer.dt_bias = torch.empty_like(layer.A_log)
        state = runner.empty_state()
        runner._initialize_state(hidden, state)
        buffers = runner.make_verification_buffers(state)
        live_conv, live_recurrent = state.conv_state, state.recurrent_state

        output = runner.run_verification(hidden, state, buffers)

        assert len(calls.flashinfer) == (1 if value_heads == 128 else 0)
        assert len(calls.trt) == (0 if value_heads == 128 else 2)
        assert state.conv_state is live_conv
        assert state.recurrent_state is live_recurrent
        assert not torch._C._is_alias_of(buffers.conv_states, live_conv)
        assert not torch._C._is_alias_of(buffers.recurrent_states, live_recurrent)
        assert output.shape == (2, value_heads * 128)
        if calls.flashinfer:
            assert torch._C._is_alias_of(output, calls.flashinfer[0]["output"])
        else:
            assert all(torch._C._is_alias_of(output, call["output"]) for call in calls.trt)
            assert [call["output"].storage_offset() for call in calls.trt] == [0, value_heads * 128]


def test_trt_gdn_runner_isolates_padded_dummy_rows_with_dynamic_varlen_metadata(fake_trt_gdn_runner):
    runner, records = fake_trt_gdn_runner
    valid_token_count = torch.tensor(3, dtype=torch.int32)
    live = torch.tensor([[1.0], [2.0], [3.0]])
    first_state = runner.empty_state()
    first_output = runner.run_recurrent(
        torch.cat((live, torch.tensor([[100.0], [200.0], [300.0]]))),
        first_state,
        valid_token_count=valid_token_count,
    )
    second_state = runner.empty_state()
    second_output = runner.run_recurrent(
        torch.cat((live, torch.tensor([[-10.0], [-20.0], [-30.0]]))),
        second_state,
        valid_token_count=valid_token_count,
    )

    assert records.conv[0] == ("capacity", [6])
    assert records.conv[1][0].tolist() == [0, 3]
    assert records.conv[1][1].tolist() == [0]
    assert records.conv[1][2].tolist() == [True]
    assert records.recurrent[0][0].tolist() == [0, 3]
    assert records.recurrent[0][1].tolist() == [0]
    torch.testing.assert_close(first_state.conv_state, second_state.conv_state)
    torch.testing.assert_close(first_state.recurrent_state, second_state.recurrent_state)
    torch.testing.assert_close(first_output[:3], second_output[:3])


@pytest.mark.parametrize(
    ("token_count", "supported", "uses_prefill"),
    [(63, True, False), (64, True, True), (129, False, False)],
)
def test_trt_gdn_runner_parallel_prefill_dispatch(fake_trt_gdn_runner, token_count, supported, uses_prefill):
    runner, records = fake_trt_gdn_runner
    if not supported:
        runner._bindings.parallel_prefill = None
    hidden = _inputs(token_count, width=1)
    state = runner.empty_state()

    output = runner.run_recurrent(hidden, state)

    assert len(records.prefill) == int(uses_prefill)
    assert len(records.recurrent) == int(not uses_prefill)
    torch.testing.assert_close(output, (hidden + 2).cumsum(dim=0))
    torch.testing.assert_close(state.recurrent_state, (hidden + 2).sum().reshape(1, 1, 1, 1))
    if uses_prefill:
        assert records.prefill[0].lengths.tolist() == [0, token_count]


def test_trt_gdn_runner_parallel_prefill_reuses_fp32_state_across_calls(fake_trt_gdn_runner):
    runner, records = fake_trt_gdn_runner
    hidden = torch.ones(64, 1, dtype=torch.bfloat16)
    state = runner.empty_state()
    runner._initialize_state(hidden, state)
    recurrent = state.recurrent_state
    recurrent.fill_(2.5)
    addresses = (state.conv_state.data_ptr(), recurrent.data_ptr())
    expected_state = 2.5

    for value in (1, 2):
        hidden.fill_(value)
        output = runner.run_recurrent(hidden, state)

        call = records.prefill[-1]
        assert call.initial_state is recurrent
        torch.testing.assert_close(call.incoming, torch.full_like(recurrent, expected_state))
        torch.testing.assert_close(output, (hidden.float() + 2).cumsum(dim=0) + expected_state)
        expected_state += 64 * (value + 2)
        assert state.recurrent_state is recurrent
        assert state.recurrent_state.dtype is torch.float32
        assert (state.conv_state.data_ptr(), state.recurrent_state.data_ptr()) == addresses
        torch.testing.assert_close(state.recurrent_state, torch.full_like(recurrent, expected_state))

    assert len(records.prefill) == 2
    assert not records.recurrent


def test_trt_gdn_runner_parallel_prefill_uses_live_metadata_at_fixed_capacity(fake_trt_gdn_runner):
    import ora.inference.trtllm._runtime as runtime_module

    runner, records = fake_trt_gdn_runner
    capacity = 128
    hidden = torch.empty(capacity, 1)
    valid_token_count = torch.tensor(1, dtype=torch.int32)
    runtime_module.prepare_padded_gdn_metadata(valid_token_count, capacity)
    metadata = runtime_module._PADDED_GDN_METADATA[(hidden.device, capacity, valid_token_count.data_ptr())]
    cu_seqlens = metadata[1]
    state = runner.empty_state()
    expected_state = 0

    for live in (1, 63, 64, 65):
        valid_token_count.fill_(live)
        runtime_module.prepare_padded_gdn_metadata(valid_token_count, capacity)
        hidden.fill_(1000 + live)
        hidden[:live].fill_(1)
        output = runner.run_recurrent(hidden, state, valid_token_count=valid_token_count)

        call = records.prefill[-1]
        assert call.cu_seqlens is cu_seqlens
        assert call.lengths.tolist() == [0, live]
        assert records.conv[-2] == ("capacity", [capacity])
        assert records.conv[-1][0].tolist() == [0, live]
        assert records.inputs[-1][0].shape[1] == capacity
        assert output.shape == hidden.shape
        torch.testing.assert_close(output[:live], torch.arange(1, live + 1).float().view(-1, 1) * 3 + expected_state)
        expected_state += 3 * live
        torch.testing.assert_close(state.recurrent_state, torch.full_like(state.recurrent_state, expected_state))
        torch.testing.assert_close(state.conv_state, torch.full_like(state.conv_state, live))

    assert len(records.prefill) == 4
    assert not records.recurrent


@pytest.mark.parametrize("live", [1, 63, 64, 65, 545, 551])
@pytest.mark.parametrize("live_nan", [False, True])
def test_trt_gdn_prefill_neutralizes_nan_padding_without_changing_live_operands(
    fake_trt_gdn_runner, monkeypatch, live, live_nan
):
    runner, records = fake_trt_gdn_runner
    capacity = 551
    hidden = torch.linspace(-2.5, 3.5, capacity).view(-1, 1)
    post_conv = runner._bindings.fused_gdn_post_conv
    prefill = runner._bindings.parallel_prefill
    original_operands = []
    checked_calls = []

    def poisoned_post_conv(*args, **kwargs):
        operands = post_conv(*args, **kwargs)
        for operand in operands:
            if live_nan:
                operand[:, 0].fill_(float("nan"))
            original_operands.append(operand.clone())
            operand[:, live:].fill_(float("nan"))
        return operands

    def checked_prefill(**kwargs):
        for name, original in zip(("q", "k", "v", "g", "beta"), original_operands, strict=True):
            actual = kwargs[name]
            torch.testing.assert_close(actual[:, :live], original[:, :live], rtol=0, atol=0, equal_nan=True, msg=name)
            torch.testing.assert_close(actual[:, live:], torch.zeros_like(actual[:, live:]), rtol=0, atol=0, msg=name)
        # Zero log-gates become identity decay at the FlashInfer adapter boundary.
        torch.testing.assert_close(kwargs["g"][:, live:].exp(), torch.ones_like(kwargs["g"][:, live:]))
        checked_calls.append(kwargs["cu_seqlens"].tolist())
        return prefill(**kwargs)

    monkeypatch.setattr(runner._bindings, "fused_gdn_post_conv", poisoned_post_conv)
    monkeypatch.setattr(runner._bindings, "parallel_prefill", checked_prefill)
    state = runner.empty_state()
    runner.run_recurrent(hidden, state, valid_token_count=torch.tensor(live, dtype=torch.int32))

    assert checked_calls == [[0, live]]
    assert len(records.prefill) == 1
    assert not records.recurrent
    assert state.recurrent_state.dtype is torch.float32


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
def test_trt_gdn_runner_parallel_prefill_rejects_non_fp32_state(fake_trt_gdn_runner, dtype):
    runner, records = fake_trt_gdn_runner
    records.final_state_dtype = dtype
    hidden = torch.ones(64, 1)
    state = runner.empty_state()
    runner._initialize_state(hidden, state)
    recurrent = state.recurrent_state
    recurrent.fill_(2.5)

    with pytest.raises(TypeError, match="FP32"):
        runner.run_recurrent(hidden, state)

    assert state.recurrent_state is recurrent
    assert recurrent.dtype is torch.float32
    torch.testing.assert_close(recurrent, torch.full_like(recurrent, 2.5))


def test_recurrent_session_records_cuda_graph_replay_metadata():
    runtime = Qwen35EvictionRuntime(register_models=False)
    session = runtime.open_session_with_runners(
        gdn_runners={0: _CumulativeRunner()},
        attention_layer_ids=(1,),
        recurrent=True,
    )
    session.append(
        Qwen35EvictionAppendRequest(
            token_count=3,
            mrope_span=5,
            gdn_hidden_states={0: _inputs(3)},
            attention_key_values={1: _kv(3)},
        )
    )
    session.finish_turn("evict")

    session.record_graph_replay(token_count=3, mrope_span=5)

    assert session.state.physical_tokens == 6
    assert session.state.turn_tokens == 3
    assert session._gdn_cursors[0].n_tokens == 6
    assert session.attention_cache.transient_tokens == 3
    assert session.positions.transient_span == 5
    session.finish_turn("evict")
    assert session.positions.next_position == 0


def test_graph_warmup_restores_open_turn_without_changing_live_storage():
    runtime = Qwen35EvictionRuntime(register_models=False)
    session = runtime.open_session_with_runners(
        gdn_runners={0: _InPlaceCumulativeRunner()},
        attention_layer_ids=(1,),
        recurrent=True,
    )

    def append(n, span, base):
        return session.append(
            Qwen35EvictionAppendRequest(
                token_count=n,
                mrope_span=span,
                gdn_hidden_states={0: _inputs(n) + base},
                attention_key_values={1: _kv(n, base=base)},
            )
        )

    append(3, 5, 0.0)
    session.finish_turn("preserve")
    append(2, 4, 10.0)
    with pytest.raises(RuntimeError, match="closed turn"):
        session.snapshot_for_graph_capture(max_turn_tokens=1)

    snapshot = session.snapshot_for_graph_capture(max_turn_tokens=1, allow_open_turn=True)
    before_kv = tuple(tensor.clone() for tensor in session.attention_cache.resident(1))
    cursor = session._gdn_cursors[0]
    state_addresses = (cursor._state.conv_state.data_ptr(), cursor._state.recurrent_state.data_ptr())
    kv_addresses = tuple(tensor.data_ptr() for tensor in session.attention_cache.resident(1))
    append(1, 1, 20.0)
    session.restore_after_graph_capture(snapshot)

    assert session.state.physical_tokens == 5
    assert session.state.turn_tokens == 2
    assert session.state.completed_turns == 1
    assert session.positions.preserved_end == 5
    assert session.positions.transient_span == 4
    assert session.attention_cache.preserved_tokens == 3
    assert session.attention_cache.transient_tokens == 2
    assert cursor.n_tokens == 5
    assert (cursor._state.conv_state.data_ptr(), cursor._state.recurrent_state.data_ptr()) == state_addresses
    assert tuple(tensor.data_ptr() for tensor in session.attention_cache.resident(1)) == kv_addresses
    torch.testing.assert_close(cursor._state.conv_state, snapshot.gdn[0].state.conv_state)
    torch.testing.assert_close(cursor._state.recurrent_state, snapshot.gdn[0].state.recurrent_state)
    for restored, original in zip(session.attention_cache.resident(1), before_kv, strict=True):
        torch.testing.assert_close(restored, original)


def test_recurrent_session_portable_state_round_trip():
    runtime = Qwen35EvictionRuntime(register_models=False)
    source = runtime.open_session_with_runners(
        gdn_runners={0: _CumulativeRunner(), 2: _CumulativeRunner(scale=2.0)},
        attention_layer_ids=(1, 3),
        recurrent=True,
    )
    source.append(
        Qwen35EvictionAppendRequest(
            token_count=7,
            mrope_span=11,
            gdn_hidden_states={0: _inputs(7), 2: _inputs(7)},
            attention_key_values={1: _kv(7), 3: _kv(7, base=10.0)},
        )
    )
    source.finish_turn("preserve")
    source.append(
        Qwen35EvictionAppendRequest(
            token_count=3,
            mrope_span=5,
            gdn_hidden_states={0: _inputs(3), 2: _inputs(3)},
            attention_key_values={1: _kv(3, base=20.0), 3: _kv(3, base=30.0)},
        )
    )
    source.finish_turn("evict")

    portable = source.export_portable_state()
    target = runtime.open_session_with_runners(
        gdn_runners={0: _CumulativeRunner(), 2: _CumulativeRunner(scale=2.0)},
        attention_layer_ids=(1, 3),
        recurrent=True,
    )
    target.import_portable_state(portable, device=torch.device("cpu"))

    assert target.state.physical_tokens == 10
    assert target.state.turn_tokens == 0
    assert target.state.completed_turns == 2
    assert target.positions.preserved_end == 11
    assert target.positions.transient_span == 0
    assert target.attention_cache.preserved_tokens == 7
    for layer_id in source.gdn_layer_ids:
        source_cursor = source._gdn_cursors[layer_id]
        target_cursor = target._gdn_cursors[layer_id]
        assert target_cursor.n_tokens == source_cursor.n_tokens
        torch.testing.assert_close(
            target_cursor._state.conv_state,
            source_cursor._state.conv_state,
        )
        torch.testing.assert_close(
            target_cursor._state.recurrent_state,
            source_cursor._state.recurrent_state,
        )
        assert target_cursor._state.conv_state.data_ptr() != portable["gdn"][layer_id]["conv_state"].data_ptr()
    for layer_id in source.attention_layer_ids:
        source_key, source_value = source.attention_cache.resident(layer_id)
        target_key, target_value = target.attention_cache.resident(layer_id)
        torch.testing.assert_close(target_key, source_key)
        torch.testing.assert_close(target_value, source_value)
        assert target_key.data_ptr() != portable["attention"][layer_id]["key"].data_ptr()

    continuation = Qwen35EvictionAppendRequest(
        token_count=2,
        mrope_span=3,
        gdn_hidden_states={0: _inputs(2), 2: _inputs(2)},
        attention_key_values={1: _kv(2, base=40.0), 3: _kv(2, base=50.0)},
    )
    source_result = source.append(continuation)
    target_result = target.append(continuation)
    assert target_result.position_range == source_result.position_range
    for layer_id in source.gdn_layer_ids:
        torch.testing.assert_close(
            target_result.gdn_outputs[layer_id],
            source_result.gdn_outputs[layer_id],
        )
    for layer_id in source.attention_layer_ids:
        source_key, source_value = source_result.resident_attention_key_values[layer_id]
        target_key, target_value = target_result.resident_attention_key_values[layer_id]
        torch.testing.assert_close(target_key, source_key)
        torch.testing.assert_close(target_value, source_value)


def test_portable_import_and_graph_backup_keep_fp32_recurrent_state():
    class Float32StateRunner(_CumulativeRunner):
        recurrent_state_dtype = "float32"

    runtime = Qwen35EvictionRuntime(register_models=False)
    source = runtime.open_session_with_runners(
        gdn_runners={0: _CumulativeRunner()},
        attention_layer_ids=(1,),
        recurrent=True,
    )
    source.append(
        Qwen35EvictionAppendRequest(
            token_count=3,
            mrope_span=3,
            gdn_hidden_states={0: _inputs(3)},
            attention_key_values={1: _kv(3)},
        )
    )
    source.finish_turn("preserve")
    portable = source.export_portable_state()
    portable["gdn"][0]["recurrent_state"] = portable["gdn"][0]["recurrent_state"].to(torch.bfloat16)

    target = runtime.open_session_with_runners(
        gdn_runners={0: Float32StateRunner()},
        attention_layer_ids=(1,),
        recurrent=True,
    )
    target.import_portable_state(portable, device=torch.device("cpu"))

    assert target._gdn_cursors[0]._state.recurrent_state.dtype is torch.float32
    backup = target.make_gdn_graph_backup()
    assert backup.states[0][1].dtype is torch.float32


def _append_all(cache: PreservedTransientKVCache, count: int, *, base: float = 0.0) -> None:
    """Append one model step to every layer, then advance the shared device cursor once."""
    for layer_id in cache.layer_ids:
        cache.append_at_cursor(layer_id, *_kv(count, base=base))
    cache.advance_graph_cursor(count)


def test_preserved_transient_kv_and_gapped_positions_share_turn_lifecycle():
    cache = PreservedTransientKVCache((3, 7))
    positions = GappedPositionState()

    _append_all(cache, 4)
    assert positions.append(6) == (0, 6)
    cache.finish_turn("preserve")
    positions.finish_turn("preserve")
    assert cache.preserved_tokens == 4
    assert positions.preserved_end == 6

    _append_all(cache, 3, base=100.0)
    assert positions.append(5) == (6, 11)
    cache.finish_turn("evict")
    positions.finish_turn("evict")
    assert cache.preserved_tokens == 4
    assert cache.transient_tokens == 0
    assert positions.next_position == 6
    assert cache._graph_write_index.item() == 4

    _append_all(cache, 2, base=200.0)
    for layer_id in cache.layer_ids:
        resident_key, _resident_value = cache.resident(layer_id)
        assert torch.equal(resident_key[0, 0, :4, 0], torch.arange(4, dtype=torch.float32))
        assert torch.equal(resident_key[0, 0, 4:, 0], torch.arange(2, dtype=torch.float32) + 200)


def test_kv_rewind_drops_rows_but_keeps_storage_and_its_generation():
    cache = PreservedTransientKVCache((3, 7))
    _append_all(cache, 4)
    cache.finish_turn("preserve")
    _append_all(cache, 2, base=50.0)
    keys = {layer_id: cache.resident(layer_id)[0].data_ptr() for layer_id in cache.layer_ids}
    generation = cache.storage_generation
    cache.rewind()
    assert (cache.preserved_tokens, cache.transient_tokens) == (0, 0)
    assert all(not cache._layers[layer_id].key.any() for layer_id in cache.layer_ids)
    assert cache.storage_generation == generation
    assert cache._graph_write_index.item() == 0
    _append_all(cache, 3, base=100.0)
    for layer_id in cache.layer_ids:
        resident_key, _ = cache.resident(layer_id)
        assert resident_key.data_ptr() == keys[layer_id]
        assert torch.equal(resident_key[0, 0, :3, 0], torch.arange(3, dtype=torch.float32) + 100)


def test_recurrent_cursor_rewind_zeroes_state_in_place():
    cursor = GDNRecurrentCursor(_CumulativeRunner())
    cursor.append(torch.ones(3, 2))
    state = cursor._state
    pointers = (state.conv_state.data_ptr(), state.recurrent_state.data_ptr())
    cursor.rewind()
    assert cursor.n_tokens == 0 and cursor._state is state
    assert (state.conv_state.data_ptr(), state.recurrent_state.data_ptr()) == pointers
    assert not state.conv_state.any() and not state.recurrent_state.any()


def test_zero_kv_reservation_preserves_storage_and_open_turn():
    cache = PreservedTransientKVCache((3,))
    _append_all(cache, 3)
    cache.finish_turn("preserve")
    _append_all(cache, 2, base=100.0)
    storage = cache._layers[3].key, cache._layers[3].value
    resident = tuple(tensor.clone() for tensor in cache.resident(3))
    generation = cache.storage_generation

    cache.reserve(0)

    assert cache._layers[3].key is storage[0]
    assert cache._layers[3].value is storage[1]
    assert cache.storage_generation == generation
    assert (cache.preserved_tokens, cache.transient_tokens) == (3, 2)
    for actual, expected in zip(cache.resident(3), resident, strict=True):
        torch.testing.assert_close(actual, expected)
    with pytest.raises(ValueError, match="non-negative"):
        cache.reserve(-1)


def test_single_token_graph_kv_uses_dynamic_index_and_fixed_storage():
    cache = PreservedTransientKVCache((3,))
    _append_all(cache, 2)
    cache.finish_turn("preserve")
    cache.enable_single_token_graph(capacity_tokens=8, device=torch.device("cpu"))

    storage_key = cache._layers[3].key
    cache.prepare_single_token_graph_append()
    cache.append_at_cursor(3, *_kv(1, base=100.0))
    cache.advance_graph_cursor(1)

    assert cache._layers[3].key is storage_key
    assert cache.graph_resident_length.item() == 3
    assert cache.transient_tokens == 1
    assert cache._layers[3].key[0, 0, 2, 0].item() == 100.0

    cache.prepare_single_token_graph_append()
    cache._layers[3].key.index_copy_(
        2,
        cache._graph_write_index,
        _kv(1, base=200.0)[0],
    )
    cache.record_single_token_graph_replay()
    assert cache.transient_tokens == 2
    assert cache._layers[3].key[0, 0, 3, 0].item() == 200.0


def test_padded_cursor_append_starts_action_writes_at_live_end():
    cache = PreservedTransientKVCache((3,))
    key, value = _kv(6)
    key[:, :, 3:, :].fill_(10_000.0)
    value[:, :, 3:, :].fill_(-10_000.0)
    valid_token_count = torch.tensor(3, dtype=torch.int32)

    resident_key, resident_value = cache.append_at_cursor(3, key, value, valid_token_count)
    cache.advance_graph_cursor(valid_token_count)
    cache.set_transient_tokens(3)

    torch.testing.assert_close(resident_key[:, :, :3, :], key[:, :, :3, :])
    torch.testing.assert_close(resident_value[:, :, :3, :], value[:, :, :3, :])
    assert cache.graph_append_key_length.item() == 6
    assert cache._graph_write_index.item() == 3
    assert cache.graph_resident_length.item() == 3
    assert cache.transient_tokens == 3

    # The first action row lands at the live end and replaces the padded row there.
    action_key, action_value = _kv(1, base=100.0)
    cache.append_at_cursor(3, action_key, action_value)
    cache.advance_graph_cursor(1)

    assert cache._layers[3].key[0, 0, 3, 0].item() == 100.0
    assert cache._layers[3].value[0, 0, 3, 0].item() == 100.5
    assert cache._graph_write_index.item() == 4
    assert cache.graph_resident_length.item() == 4


@pytest.mark.parametrize("padded", [False, True])
def test_graph_prefix_reset_and_restore_use_resident_rows_after_preserved_text(padded):
    session = Qwen35EvictionRuntime(register_models=False).open_session_with_runners(
        gdn_runners={0: _InPlaceCumulativeRunner()},
        attention_layer_ids=(1, 3),
        recurrent=True,
        transactional=False,
    )
    cache = session.attention_cache

    def append(count, *, base, valid_token_count=None, logical_token_count=None, span=None):
        return session.append(
            Qwen35EvictionAppendRequest(
                execution_token_count=count,
                logical_token_count=count if logical_token_count is None else logical_token_count,
                valid_token_count=valid_token_count,
                mrope_span=count if span is None else span,
                gdn_hidden_states={0: _inputs(count)},
                attention_key_values={layer_id: _kv(count, base=base + layer_id) for layer_id in cache.layer_ids},
            )
        )

    append(2, base=0, span=5)
    session.finish_turn("evict")
    append(3, base=10, span=7)
    session.enable_single_token_graph(capacity_tokens=32, device=torch.device("cpu"))
    session.prepare_single_token_graph_append()
    append(1, base=20)
    session.disable_single_token_graph()
    session.finish_turn("preserve")
    assert session.state.physical_tokens == 6
    assert cache.preserved_tokens == 4
    assert session.positions.preserved_end == 8
    # The device cursor mirrors the resident length from the first append onward.
    assert cache._graph_prefix_end.item() == cache._graph_write_index.item() == 4

    snapshot = session.snapshot_for_graph_capture(max_turn_tokens=8)
    gdn_state = session._gdn_cursors[0]._state
    gdn_addresses = (gdn_state.conv_state.data_ptr(), gdn_state.recurrent_state.data_ptr())
    preserved_kv = {layer_id: tuple(t.clone() for t in cache.resident(layer_id)) for layer_id in cache.layer_ids}
    kv_addresses = {
        layer_id: (layer.key.data_ptr(), layer.value.data_ptr()) for layer_id, layer in cache._layers.items()
    }
    valid = torch.tensor(2, dtype=torch.int32)
    session.prepare_graph_prefix(prefix_token_count=valid if padded else 2, device=torch.device("cpu"))
    metadata = (cache._graph_prefix_end, cache._graph_write_index, cache._graph_resident_length)
    addresses = tuple(t.data_ptr() for t in metadata)
    assert not cache.single_token_graph_enabled

    append(5 if padded else 2, base=30, valid_token_count=valid if padded else None, logical_token_count=2)
    assert cache.transient_tokens == 2
    assert [t.item() for t in metadata] == [6, 6, 6]
    assert not cache.single_token_graph_enabled
    for slot in range(2):
        append(1, base=40 + slot)
    # Every append writes through the device cursor, padded or not.
    assert cache._graph_write_index.item() == 8

    session.reset_graph_write_index_to_prefix_end()
    assert [t.item() for t in metadata] == [6, 6, 6]
    session.finish_turn("evict")
    session.restore_after_graph_capture(snapshot)
    assert [t.item() for t in metadata] == [4, 4, 4]
    assert not cache.single_token_graph_enabled
    assert session.state.physical_tokens == 6
    assert session.positions.preserved_end == 8
    assert cache.transient_tokens == 0
    assert tuple(t.data_ptr() for t in metadata) == addresses
    assert (gdn_state.conv_state.data_ptr(), gdn_state.recurrent_state.data_ptr()) == gdn_addresses
    for layer_id, layer in cache._layers.items():
        assert (layer.key.data_ptr(), layer.value.data_ptr()) == kv_addresses[layer_id]
        for restored, original in zip(cache.resident(layer_id), preserved_kv[layer_id], strict=True):
            torch.testing.assert_close(restored, original)

    valid.fill_(3)
    session.prepare_graph_prefix(prefix_token_count=valid if padded else 3, device=torch.device("cpu"))
    append(5 if padded else 3, base=50, valid_token_count=valid if padded else None, logical_token_count=3)
    assert [t.item() for t in metadata] == [7, 7, 7]
    append(1, base=60)
    for layer_id in cache.layer_ids:
        assert cache._layers[layer_id].key[0, 0, 7, 0].item() == 60 + layer_id
    assert tuple(t.data_ptr() for t in metadata) == addresses


@pytest.mark.parametrize("padded", [False, True])
def test_graph_capture_restore_of_open_prefix_positions_next_dynamic_write_at_resident_end(padded):
    session = Qwen35EvictionRuntime(register_models=False).open_session_with_runners(
        gdn_runners={0: _InPlaceCumulativeRunner()},
        attention_layer_ids=(1,),
        recurrent=True,
        transactional=False,
    )
    cache = session.attention_cache
    session.append(
        Qwen35EvictionAppendRequest(
            token_count=2, mrope_span=5, gdn_hidden_states={0: _inputs(2)}, attention_key_values={1: _kv(2)}
        )
    )
    session.finish_turn("preserve")
    session.prepare_graph_prefix(prefix_token_count=3, device=torch.device("cpu"))
    session.append(
        Qwen35EvictionAppendRequest(
            execution_token_count=5 if padded else 3,
            logical_token_count=3,
            valid_token_count=torch.tensor(3) if padded else None,
            mrope_span=7,
            gdn_hidden_states={0: _inputs(5 if padded else 3)},
            attention_key_values={1: _kv(5 if padded else 3, base=10)},
        )
    )
    session.enable_single_token_graph(capacity_tokens=32, device=torch.device("cpu"))
    snapshot = session.snapshot_for_graph_capture(max_turn_tokens=4, allow_open_turn=True)
    addresses = (cache._graph_write_index.data_ptr(), cache._graph_resident_length.data_ptr())
    for _ in range(2):
        session.append(
            Qwen35EvictionAppendRequest(
                token_count=1,
                mrope_span=1,
                gdn_hidden_states={0: _inputs(1)},
                attention_key_values={1: _kv(1, base=20)},
            )
        )
    session.restore_after_graph_capture(snapshot)
    assert cache.single_token_graph_enabled
    assert cache._graph_prefix_end.item() == cache._graph_write_index.item() == cache.graph_resident_length.item() == 5
    assert cache.preserved_tokens == 2
    assert cache.transient_tokens == 3
    assert session.positions.next_position == 12
    assert (cache._graph_write_index.data_ptr(), cache._graph_resident_length.data_ptr()) == addresses
    session.append(
        Qwen35EvictionAppendRequest(
            token_count=1, mrope_span=1, gdn_hidden_states={0: _inputs(1)}, attention_key_values={1: _kv(1, base=30)}
        )
    )
    assert cache._layers[1].key[0, 0, 5, 0].item() == 30
    assert cache._graph_write_index.item() == cache.graph_resident_length.item() == 6


def test_lower_level_session_executes_gdn_and_kv_lifecycles_transactionally():
    runtime = Qwen35EvictionRuntime(register_models=False)
    session = runtime.open_session_with_runners(
        gdn_runners={0: _CumulativeRunner(), 2: _CumulativeRunner(scale=2.0)},
        attention_layer_ids=(1, 3),
    )
    first = _inputs(20)
    result = session.append(
        Qwen35EvictionAppendRequest(
            token_count=20,
            mrope_span=24,
            gdn_hidden_states={0: first, 2: first},
            attention_key_values={1: _kv(20), 3: _kv(20, base=10.0)},
        )
    )

    torch.testing.assert_close(result.gdn_outputs[0], first.cumsum(dim=0))
    torch.testing.assert_close(result.gdn_outputs[2], (first * 2).cumsum(dim=0))
    assert result.position_range == (0, 24)
    assert result.physical_tokens == 20
    session.finish_turn("preserve")
    assert session.attention_cache.preserved_tokens == 20

    second = _inputs(50)
    session.append(
        Qwen35EvictionAppendRequest(
            token_count=50,
            mrope_span=50,
            gdn_hidden_states={0: second, 2: second},
            attention_key_values={1: _kv(50, base=100.0), 3: _kv(50, base=110.0)},
        )
    )
    assert session.state.physical_tokens == 70
    assert all(cursor.n_flushed == 64 for cursor in session._gdn_cursors.values())
    session.finish_turn("evict")
    assert session.attention_cache.preserved_tokens == 20
    assert session.positions.next_position == 24


def test_session_rejects_partial_layer_append_without_advancing_any_state():
    runtime = Qwen35EvictionRuntime(register_models=False)
    session = runtime.open_session_with_runners(
        gdn_runners={0: _CumulativeRunner(), 2: _CumulativeRunner()},
        attention_layer_ids=(1,),
    )

    with pytest.raises(ValueError, match="GDN append layers must be exactly"):
        session.append(
            Qwen35EvictionAppendRequest(
                token_count=2,
                mrope_span=2,
                gdn_hidden_states={0: _inputs(2)},
                attention_key_values={1: _kv(2)},
            )
        )

    assert session.state.physical_tokens == 0
    assert session.attention_cache.transient_tokens == 0
    assert all(cursor.n_tokens == 0 for cursor in session._gdn_cursors.values())


def _fake_registration_importer():
    stock = ModuleType("stock_qwen35")
    qwen3next = ModuleType("modeling_qwen3_next")
    speculative = ModuleType("modeling_speculative")

    class StockCausal:
        pass

    class StockConditional:
        pass

    stock.Qwen3_5ForCausalLM = StockCausal
    stock.Qwen3_5VLModel = StockConditional
    stock.Qwen3VLInputProcessorBase = type("Qwen3VLInputProcessorBase", (), {})
    stock.Qwen3VisionModelBase = type("Qwen3VisionModelBase", (), {})
    stock.Qwen3VisionModel = type("Qwen3VisionModel", (), {})
    stock._QWEN3_5_VL_PLACEHOLDER_METADATA = object()
    qwen3next.Qwen3NextLinearDecoderLayer = type("Qwen3NextLinearDecoderLayer", (), {})
    qwen3next.Qwen3NextFullAttentionDecoderLayer = type("Qwen3NextFullAttentionDecoderLayer", (), {})
    qwen3next.Qwen3NextModel = type("Qwen3NextModel", (), {})
    speculative.SpecDecOneEngineForCausalLM = type("SpecDecOneEngineForCausalLM", (), {})
    registry = {}
    processor_registry = {}
    modeling_utils = ModuleType("modeling_utils")
    input_registry = ModuleType("input_registry")

    def register_auto_model(name):
        def decorator(cls):
            registry[name] = cls
            return cls

        return decorator

    modeling_utils.register_auto_model = register_auto_model
    modeling_utils.register_vision_encoder = lambda *_args, **_kwargs: lambda cls: cls

    def register_input_processor(processor_cls, model_type, placeholder_metadata):
        def decorator(cls):
            processor_registry[cls] = (processor_cls, model_type, placeholder_metadata)
            return cls

        return decorator

    input_registry.register_input_processor = register_input_processor

    def import_module(name: str):
        if name.endswith("modeling_qwen3_5"):
            return stock
        if name.endswith("modeling_qwen3_next"):
            return qwen3next
        if name.endswith("modeling_speculative"):
            return speculative
        if name.endswith("modeling_utils"):
            return modeling_utils
        if name == "tensorrt_llm.inputs.registry":
            return input_registry
        raise ModuleNotFoundError(name)

    return import_module, registry, processor_registry, StockCausal, StockConditional


def test_out_of_tree_registration_subclasses_both_stock_qwen35_classes():
    import_module, registry, processor_registry, stock_causal, stock_conditional = _fake_registration_importer()
    registrations = install_qwen35_eviction_registrations(import_module=import_module)

    assert issubclass(registrations.causal_lm_class, stock_causal)
    assert issubclass(registrations.conditional_generation_class, stock_conditional)
    assert registry["Qwen3_5ForCausalLM"] is registrations.causal_lm_class
    assert registry["Qwen3_5ForConditionalGeneration"] is registrations.conditional_generation_class
    assert registrations.conditional_generation_class in processor_registry
    assert registrations.causal_lm_class.eviction_runtime_api_version == 1


def test_registered_model_preserves_fp32_gdn_norm_weights_during_loading():
    import_module, *_ = _fake_registration_importer()
    qwen3next = import_module("tensorrt_llm._torch.models.modeling_qwen3_next")

    def init_model(self, _model_config):
        linear = qwen3next.Qwen3NextLinearDecoderLayer()
        linear.linear_attn = SimpleNamespace(norm=torch.nn.RMSNorm(2, dtype=torch.bfloat16))
        linear.input_layernorm = torch.nn.RMSNorm(2, dtype=torch.bfloat16)
        linear.fusion_config = SimpleNamespace(PRE_MOE_FUSION=True, POST_MOE_FUSION=True)
        full = qwen3next.Qwen3NextFullAttentionDecoderLayer()
        full.input_layernorm = torch.nn.RMSNorm(2, dtype=torch.bfloat16)
        full.fusion_config = SimpleNamespace(PRE_MOE_FUSION=True, POST_MOE_FUSION=True)
        self.layers = [linear, full]
        self.num_hidden_layers = 2

    qwen3next.Qwen3NextModel.__init__ = init_model
    registrations = install_qwen35_eviction_registrations(import_module=import_module)
    model = registrations.model_class(SimpleNamespace(pretrained_config=SimpleNamespace()))
    weight = model.layers[0].linear_attn.norm.weight
    original = torch.tensor([1.003, 0.123456], dtype=torch.float32)
    with torch.no_grad():
        weight.copy_(original)

    assert weight.dtype == torch.float32
    torch.testing.assert_close(weight, original, rtol=0, atol=0)
    assert all(layer.input_layernorm.weight.dtype == torch.bfloat16 for layer in model.layers)


def test_registered_causal_model_maps_fp8_mlp_metadata_before_construction():
    import_module, *_ = _fake_registration_importer()
    stock = import_module("tensorrt_llm._torch.models.modeling_qwen3_5")
    qwen3next = import_module("tensorrt_llm._torch.models.modeling_qwen3_next")
    speculative = import_module("tensorrt_llm._torch.models.modeling_speculative")
    fp8 = SimpleNamespace(quant_algo="FP8", kv_cache_quant_algo=None)
    config = SimpleNamespace(
        spec_config=None,
        quant_config=SimpleNamespace(quant_algo=None, kv_cache_quant_algo=None),
        quant_config_dict={},
        pretrained_config=SimpleNamespace(dtype=torch.bfloat16),
    )
    stock._lm_head_nvfp4_enabled = lambda _config: False
    stock._normalize_qwen35_exclude_modules = lambda *_args, **_kwargs: None

    def stock_normalization(model_config, **_kwargs):
        model_config.quant_config_dict.update(
            {
                "model.layers.0.mlp.gate_proj": fp8,
                "model.layers.0.mlp.up_proj": fp8,
                "model.layers.0.mlp.down_proj": fp8,
                "model.layers.0.linear_attn.in_proj_qkvz": fp8,
            }
        )

    stock._normalize_qwen35_quant_config_dict = stock_normalization

    def init_model(self, model_config):
        # The wrapped MLP selects kernels using these keys during construction.
        self.gate_config = model_config.quant_config_dict["model.layers.0.mlp.mlp.gate_proj"]
        self.up_config = model_config.quant_config_dict["model.layers.0.mlp.mlp.up_proj"]
        self.down_config = model_config.quant_config_dict["model.layers.0.mlp.mlp.down_proj"]
        self.layers = []
        self.num_hidden_layers = 0
        self.preload_weight_modules = []

    def init_causal(self, model, _config):
        self.model = model

    qwen3next.Qwen3NextModel.__init__ = init_model
    speculative.SpecDecOneEngineForCausalLM.__init__ = init_causal
    registrations = install_qwen35_eviction_registrations(import_module=import_module)
    causal = registrations.causal_lm_class(config)
    assert causal.model.gate_config is fp8
    assert causal.model.up_config is fp8
    assert causal.model.down_config is fp8
    assert config.quant_config_dict["model.layers.0.linear_attn.in_proj_qkvz"] is fp8
    assert causal._mtp_target_quantized is True
    assert causal._mtp_target_dtype == torch.bfloat16


@pytest.mark.parametrize(
    ("retained", "quantized", "dtype", "mtp", "runtime_fp8", "error"),
    [
        (True, False, torch.bfloat16, True, False, None),
        (True, True, torch.bfloat16, True, False, "unquantized BF16 target"),
        (True, False, torch.float16, True, False, "unquantized BF16 target"),
        (False, False, torch.bfloat16, True, False, "retained MTP head"),
        (True, True, torch.bfloat16, False, False, None),
        (False, False, torch.bfloat16, False, False, None),
        (True, False, torch.bfloat16, True, True, "unquantized BF16 target"),
        (True, False, torch.bfloat16, False, True, None),
    ],
)
def test_mtp_target_capability_is_checked_before_opening_session(
    monkeypatch, retained, quantized, dtype, mtp, runtime_fp8, error
):
    class FakeCausalLM(_Qwen35EvictionCausalLMAPI, torch.nn.Module):
        pass

    model = FakeCausalLM()
    if runtime_fp8:
        model._one_model_fp8_weight = torch.empty(1)
    head = SimpleNamespace(layer_idx=2)
    model.model = SimpleNamespace(
        layers=[
            SimpleNamespace(linear_attn=object()),
            SimpleNamespace(self_attn=SimpleNamespace(num_key_value_heads=1, head_dim=3)),
            *([head] if retained else []),
        ],
        num_hidden_layers=2,
        embed_tokens=torch.nn.Embedding(4, 3),
    )
    model._mtp_target_dtype = dtype
    model._mtp_target_quantized = quantized
    opened = []

    def open_session(_runtime, **kwargs):
        opened.append(kwargs)
        return Qwen35EvictionRuntimeSession(
            {}, PreservedTransientKVCache(tuple(kwargs["attention_layer_ids"]), token_dim=0)
        )

    monkeypatch.setattr(Qwen35EvictionRuntime, "open_session", open_session)
    if error is not None:
        with pytest.raises(ValueError, match=error):
            model.open_eviction_session(recurrent=True, mtp=mtp)
        assert opened == []
    else:
        session = model.open_eviction_session(recurrent=True, mtp=mtp)
        assert len(opened) == 1
        assert (session.mtp is not None) == mtp
        if mtp:
            assert session.mtp.head is head
            assert session.mtp.embed_tokens is model.model.embed_tokens


def test_dense_mlp_quant_metadata_accepts_bf16_and_already_normalized_configs():
    _normalize_dense_mlp_quant_config(SimpleNamespace(quant_config_dict=None))
    quant = object()
    entries = {
        "model.layers.0.mlp.mlp.down_proj": quant,
        "model.layers.1.mlp.experts": quant,
    }
    config = SimpleNamespace(quant_config_dict=entries.copy())
    _normalize_dense_mlp_quant_config(config)
    assert config.quant_config_dict == entries


def test_dense_mlp_quant_metadata_rejects_conflicting_paths():
    config = SimpleNamespace(
        quant_config_dict={
            "model.layers.0.mlp.down_proj": object(),
            "model.layers.0.mlp.mlp.down_proj": object(),
        }
    )
    with pytest.raises(ValueError, match="duplicate dense MLP quantization metadata"):
        _normalize_dense_mlp_quant_config(config)


def test_fake_registered_model_routes_forward_through_session_state():
    import_module, _registry, _processor_registry, _stock_causal, _stock_conditional = _fake_registration_importer()
    registrations = install_qwen35_eviction_registrations(import_module=import_module)
    runtime = Qwen35EvictionRuntime(register_models=False)
    session = runtime.open_session_with_runners(
        gdn_runners={0: _CumulativeRunner()},
        attention_layer_ids=(1,),
    )

    class FakeGDNLayer:
        next_layer_layernorm = object()

        def eviction_forward(self, *, hidden_states, residual, position_ids, session):
            del position_ids
            return session.run_gdn_layer(0, hidden_states), residual

    class FakeAttentionLayer:
        next_layer_layernorm = object()

        def eviction_forward(self, *, hidden_states, residual, position_ids, session):
            del position_ids
            key, value = _kv(hidden_states.shape[0])
            session.append_attention_layer(1, key, value)
            return hidden_states + 1, residual

    model = registrations.model_class.__new__(registrations.model_class)
    model.layers = [FakeGDNLayer(), FakeAttentionLayer()]
    model.num_hidden_layers = 2
    model.norm = lambda hidden_states, residual: (hidden_states, residual)
    model.embed_tokens = lambda token_ids: torch.nn.functional.one_hot(token_ids, num_classes=3).float()
    causal = registrations.causal_lm_class.__new__(registrations.causal_lm_class)
    causal.model = model
    causal.lm_head = SimpleNamespace(
        weight=torch.eye(3, dtype=torch.float32),
        tp_size=1,
    )
    inputs = _inputs(5)

    result = causal.eviction_append(
        session,
        inputs_embeds=inputs,
        position_ids=torch.arange(5),
        mrope_span=5,
        allowed_token_ids=(0, 2),
    )

    torch.testing.assert_close(result.hidden_states, inputs.cumsum(dim=0) + 1)
    assert result.allowed_token_ids.tolist() == [0, 2]
    assert result.action_scores.shape == (1, 2)
    assert session.state.physical_tokens == 5
    assert session._gdn_cursors[0].n_tokens == 5
    assert session.attention_cache.transient_tokens == 5

    session.reset()
    decode = causal.eviction_decode(
        session,
        inputs_embeds=inputs,
        position_ids=torch.arange(5),
        mrope_span=5,
        allowed_token_ids_per_slot=((0, 2), (1, 2)),
        decode_position_ids=torch.tensor([5, 6]),
    )

    assert decode.token_ids.tolist() == [2, 2]
    assert len(decode.slot_scores) == 2
    assert decode.physical_tokens == 7
    assert session._gdn_cursors[0].n_tokens == 7
    assert session.attention_cache.transient_tokens == 7


def test_fake_registered_model_selects_last_live_hidden_from_padded_capacity():
    import_module, _registry, _processor_registry, _stock_causal, _stock_conditional = _fake_registration_importer()
    registrations = install_qwen35_eviction_registrations(import_module=import_module)
    runtime = Qwen35EvictionRuntime(register_models=False)
    runner = _CumulativeRunner()
    session = runtime.open_session_with_runners(
        gdn_runners={0: runner},
        attention_layer_ids=(1,),
        recurrent=True,
    )

    class FakeGDNLayer:
        next_layer_layernorm = object()

        def eviction_forward(self, *, hidden_states, residual, position_ids, session):
            del position_ids
            return session.run_gdn_layer(0, hidden_states), residual

    class FakeAttentionLayer:
        next_layer_layernorm = object()

        def eviction_forward(self, *, hidden_states, residual, position_ids, session):
            del position_ids
            key, value = _kv(hidden_states.shape[0])
            session.append_attention_layer(1, key, value)
            return hidden_states + 1, residual

    model = registrations.model_class.__new__(registrations.model_class)
    model.layers = [FakeGDNLayer(), FakeAttentionLayer()]
    model.num_hidden_layers = 2
    model.norm = lambda hidden_states, residual: (hidden_states, residual)
    causal = registrations.causal_lm_class.__new__(registrations.causal_lm_class)
    causal.model = model
    causal.lm_head = SimpleNamespace(weight=torch.eye(3), tp_size=1)
    inputs = _inputs(6)
    valid_token_count = torch.tensor(3, dtype=torch.int32)

    result = causal.eviction_append(
        session,
        inputs_embeds=inputs,
        position_ids=torch.arange(6),
        mrope_span=3,
        execution_token_count=6,
        logical_token_count=3,
        valid_token_count=valid_token_count,
    )

    torch.testing.assert_close(result.hidden_states, inputs.cumsum(dim=0)[2:3] + 1)
    assert runner.valid_token_counts == [valid_token_count]
    assert result.physical_tokens == 3
    assert session._gdn_cursors[0].n_tokens == 3


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_shared_lm_head_projector_matches_full_and_restricted_rows(dtype):
    torch.manual_seed(17)
    head = torch.nn.Linear(5, 13, bias=True, dtype=dtype)
    hidden = torch.randn(4, 5, dtype=dtype)
    projector = DenseSharedLMHeadProjector()

    full = projector.full_scores(head, hidden)
    full_rows = projector.full_scores_rows(head, hidden)
    token_ids, restricted = projector.restricted_scores(head, hidden, (11, 2, 7))
    expected = torch.nn.functional.linear(
        hidden[-1:].float(),
        head.weight.index_select(0, token_ids).float(),
        head.bias.index_select(0, token_ids).float(),
    )

    assert token_ids.tolist() == [11, 2, 7]
    torch.testing.assert_close(full_rows, head(hidden).float())
    torch.testing.assert_close(full, full_rows[-1:])
    torch.testing.assert_close(restricted, expected)
    if dtype is torch.float32:
        torch.testing.assert_close(restricted, full.index_select(1, token_ids))


def test_fake_registered_model_routes_and_preserves_variable_text():
    import_module, _registry, _processor_registry, _stock_causal, _stock_conditional = _fake_registration_importer()
    registrations = install_qwen35_eviction_registrations(import_module=import_module)
    runtime = Qwen35EvictionRuntime(register_models=False)
    session = runtime.open_session_with_runners(
        gdn_runners={0: _CumulativeRunner()},
        attention_layer_ids=(1,),
        recurrent=True,
    )

    class FakeGDNLayer:
        next_layer_layernorm = object()

        def eviction_forward(self, *, hidden_states, residual, position_ids, session):
            del position_ids
            return session.run_gdn_layer(0, hidden_states), residual

    class FakeAttentionLayer:
        next_layer_layernorm = object()

        def eviction_forward(self, *, hidden_states, residual, position_ids, session):
            del position_ids
            key, value = _kv(hidden_states.shape[0])
            session.append_attention_layer(1, key, value)
            return hidden_states, residual

    class ScriptedProjector(_ScriptedProjector):
        def __init__(self):
            self.next_ids = iter((3, 2))

        def full_scores(self, lm_head, hidden_states):
            del lm_head, hidden_states
            scores = torch.full((1, 8), float("-inf"))
            scores[0, next(self.next_ids)] = 1.0
            return scores

        def restricted_scores(self, lm_head, hidden_states, allowed_token_ids):
            del lm_head, hidden_states
            ids = torch.tensor(tuple(allowed_token_ids))
            scores = torch.zeros(1, ids.numel())
            scores[0, (ids == 1).nonzero().item()] = 1.0
            return ids, scores

    model = registrations.model_class.__new__(registrations.model_class)
    model.layers = [FakeGDNLayer(), FakeAttentionLayer()]
    model.num_hidden_layers = 2
    model.norm = lambda hidden_states, residual: (hidden_states, residual)
    model.embed_tokens = lambda token_ids: torch.nn.functional.one_hot(token_ids, num_classes=8).float()
    causal = registrations.causal_lm_class.__new__(registrations.causal_lm_class)
    causal.model = model
    causal.lm_head = SimpleNamespace()
    install_shared_lm_head_projector(causal.lm_head, ScriptedProjector())

    route = causal.eviction_route_from_hidden(
        initial_hidden_states=torch.zeros(1, 8),
        allowed_first_token_ids=(1, 4, 5),
    )
    assert route.token_id.item() == 1
    text = causal.eviction_decode_text_from_first(
        session,
        first_token_id=route.token_id,
        stop_token_id=2,
        max_new_tokens=8,
        trailing_token_ids=(6,),
    )

    assert text.token_ids.tolist() == [1, 3, 2]
    assert text.physical_tokens == 4
    assert session.attention_cache.transient_tokens == 4
    session.finish_turn("preserve")
    assert session.attention_cache.preserved_tokens == 4


def test_target_length_text_decode_still_runs_full_shared_head_projection():
    import_module, _registry, _processor_registry, _stock_causal, _stock_conditional = _fake_registration_importer()
    registrations = install_qwen35_eviction_registrations(import_module=import_module)
    runtime = Qwen35EvictionRuntime(register_models=False)
    session = runtime.open_session_with_runners(
        gdn_runners={0: _CumulativeRunner()},
        attention_layer_ids=(1,),
        recurrent=True,
    )

    class FakeGDNLayer:
        next_layer_layernorm = object()

        def eviction_forward(self, *, hidden_states, residual, position_ids, session):
            del position_ids
            return session.run_gdn_layer(0, hidden_states), residual

    class FakeAttentionLayer:
        next_layer_layernorm = object()

        def eviction_forward(self, *, hidden_states, residual, position_ids, session):
            del position_ids
            key, value = _kv(hidden_states.shape[0])
            session.append_attention_layer(1, key, value)
            return hidden_states, residual

    class StopBiasedProjector(_ScriptedProjector):
        def __init__(self):
            self.full_calls = 0

        def full_scores(self, lm_head, hidden_states):
            del lm_head, hidden_states
            self.full_calls += 1
            scores = torch.zeros(1, 8)
            scores[0, 2] = 10
            scores[0, 5] = 9
            return scores

        def restricted_scores(self, lm_head, hidden_states, allowed_token_ids):
            raise AssertionError("restricted scores are not used in text continuation")

    model = registrations.model_class.__new__(registrations.model_class)
    model.layers = [FakeGDNLayer(), FakeAttentionLayer()]
    model.num_hidden_layers = 2
    model.norm = lambda hidden_states, residual: (hidden_states, residual)
    model.embed_tokens = lambda token_ids: torch.nn.functional.one_hot(token_ids, num_classes=8).float()
    causal = registrations.causal_lm_class.__new__(registrations.causal_lm_class)
    causal.model = model
    causal.lm_head = SimpleNamespace()
    projector = StopBiasedProjector()
    install_shared_lm_head_projector(causal.lm_head, projector)

    text = causal.eviction_decode_text_from_first(
        session,
        first_token_id=torch.tensor(1),
        stop_token_id=2,
        max_new_tokens=8,
        target_new_tokens=5,
    )

    assert text.token_ids.tolist() == [1, 5, 5, 5, 2]
    assert projector.full_calls == 4
    assert session.state.physical_tokens == 5


def _sampling_decode_fixture():
    import_module, *_ = _fake_registration_importer()
    registrations = install_qwen35_eviction_registrations(import_module=import_module)
    causal = registrations.causal_lm_class.__new__(registrations.causal_lm_class)
    causal.lm_head = SimpleNamespace(weight=torch.eye(8), tp_size=1)
    hidden = torch.tensor([[9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0]])
    session = Qwen35EvictionRuntime(register_models=False).open_session_with_runners(
        gdn_runners={0: _CumulativeRunner()},
        attention_layer_ids=(1,),
        recurrent=True,
    )
    appended = []

    def append(session, *, input_ids=None, inputs_embeds=None, **kwargs):
        del kwargs
        count = input_ids.numel() if input_ids is not None else inputs_embeds.shape[0]
        if input_ids is not None:
            appended.extend(input_ids.reshape(-1).tolist())
        session.state.physical_tokens += count
        session.positions.append(count)
        session.state.turn_tokens += count
        return SimpleNamespace(hidden_states=hidden)

    causal.eviction_append = append
    return causal, session, hidden, appended


@pytest.mark.parametrize("routed", [False, True])
@pytest.mark.parametrize("slots", [1, 5])
@pytest.mark.parametrize("temperature", [0.0, 0.7])
def test_action_ready_callback_precedes_last_append_without_changing_decode(routed, slots, temperature):
    schedule = ((0, 1), (2, 3), (4, 5), (6, 7), (0, 1))[:slots]
    runs = []
    for early in (False, True):
        causal, session, hidden, appended = _sampling_decode_fixture()
        observed = []

        def ready(token_ids):
            assert len(appended) == slots - 1
            assert session.state.physical_tokens == slots - 1
            observed.append(token_ids.clone())

        torch.manual_seed(42)
        options = dict(
            allowed_token_ids_per_slot=schedule,
            decode_position_ids=torch.arange(slots),
            temperature=temperature,
            top_k=2,
            on_tokens_selected=ready if early else None,
        )
        result = (
            causal.eviction_decode_action_from_first(session, first_token_id=torch.tensor(0), **options)
            if routed
            else causal.eviction_decode_from_hidden(session, initial_hidden_states=hidden, **options)
        )
        assert result.physical_tokens == session.state.physical_tokens == slots
        assert appended == result.token_ids.tolist()
        if early:
            assert len(observed) == 1
            torch.testing.assert_close(observed[0], result.token_ids)
        runs.append((result.token_ids, torch.get_rng_state()))
    torch.testing.assert_close(runs[0][0], runs[1][0], rtol=0, atol=0)
    torch.testing.assert_close(runs[0][1], runs[1][1], rtol=0, atol=0)


@pytest.mark.parametrize("decode_method", ["eviction_decode", "eviction_decode_from_hidden"])
def test_action_temperature_keeps_first_slot_greedy_and_samples_continuation(monkeypatch, decode_method):
    import ora.inference.trtllm._runtime as runtime_module

    causal, session, hidden, appended = _sampling_decode_fixture()
    decode_options = []

    def choose(scores, temperature, top_k):
        decode_options.append((temperature, top_k))
        if temperature == 0:
            return scores.argmax(dim=-1)
        return torch.full(scores.shape[:-1], scores.shape[-1] - 1, dtype=torch.long)

    monkeypatch.setattr(runtime_module, "_select_token_index", choose)
    kwargs = (
        dict(inputs_embeds=hidden, position_ids=torch.tensor([0]), mrope_span=1)
        if decode_method == "eviction_decode"
        else dict(initial_hidden_states=hidden)
    )
    result = getattr(causal, decode_method)(
        session,
        allowed_token_ids_per_slot=((0, 2), (1, 3), (4, 5)),
        decode_position_ids=torch.tensor([1, 2, 3]),
        temperature=0.3,
        top_k=2,
        **kwargs,
    )

    assert result.token_ids.tolist() == [0, 3, 5]
    assert appended == [0, 3, 5]
    assert [value for value in decode_options if value[0] != 0] == [(0.3, 2), (0.3, 2)]


def test_routed_action_temperature_preserves_first_token(monkeypatch):
    import ora.inference.trtllm._runtime as runtime_module

    causal, session, hidden, appended = _sampling_decode_fixture()
    temperatures = []

    def choose(scores, temperature, top_k):
        temperatures.append((temperature, top_k))
        return torch.full(scores.shape[:-1], scores.shape[-1] - 1, dtype=torch.long)

    monkeypatch.setattr(runtime_module, "_select_token_index", choose)
    route = causal.eviction_route_from_hidden(initial_hidden_states=hidden, allowed_first_token_ids=(0, 2))
    assert route.token_id.item() == 0
    assert temperatures == []

    result = causal.eviction_decode_action_from_first(
        session,
        first_token_id=torch.tensor(2),
        allowed_token_ids_per_slot=((0, 2), (1, 3), (4, 5)),
        decode_position_ids=torch.tensor([0, 1, 2]),
        temperature=0.3,
        top_k=2,
    )

    assert result.token_ids.tolist() == [2, 3, 5]
    assert appended == [2, 3, 5]
    assert temperatures == [(0.3, 2), (0.3, 2)]


@pytest.mark.parametrize("routed", [False, True])
@pytest.mark.parametrize("dynamic_temperature", [False, True])
@pytest.mark.parametrize("temperature,top_k", [(0.0, 0), (0.0, 1), (0.01, 1), (0.7, 2)])
@pytest.mark.parametrize(
    "previous,expected",
    [
        (None, [0, 1, 4]),
        ([-1, -1, -1], [0, 1, 4]),
        ([0, 1, 4], [0, 1, 5]),
        ([2, 1, 4], [0, 1, 4]),
        ([0, 3, 4], [0, 1, 4]),
        ([0, 1, 5], [0, 1, 4]),
    ],
)
def test_action_repeat_constraint_changes_only_matching_final_slot(
    routed, dynamic_temperature, temperature, top_k, previous, expected
):
    causal, session, hidden, appended = _sampling_decode_fixture()
    # Each unconstrained slot has one overwhelmingly preferred code.
    hidden.copy_(torch.tensor([[100.0, 100.0, -100.0, -100.0, 100.0, -100.0, 0.0, 0.0]]))
    options = dict(
        allowed_token_ids_per_slot=((0, 2), (1, 3), (4, 5)),
        decode_position_ids=torch.tensor([0, 1, 2]),
        temperature=torch.tensor(temperature) if dynamic_temperature else temperature,
        top_k=top_k,
        previous_action_token_ids=None if previous is None else torch.tensor(previous),
    )
    result = (
        causal.eviction_decode_action_from_first(session, first_token_id=torch.tensor(0), **options)
        if routed
        else causal.eviction_decode_from_hidden(session, initial_hidden_states=hidden, **options)
    )
    assert result.token_ids.tolist() == expected
    assert appended == expected
    assert session.state.physical_tokens == 3


_PROGRESSIVE_SCHEDULE = ((0, 1), (2, 3), (4, 5), (6, 7), (0, 1))
_ACTION_DECODE_METHODS = ("eviction_decode", "eviction_decode_from_hidden", "eviction_decode_action_from_first")


def _decode_progressive_action(causal, session, hidden, decode_method, **options):
    options = (
        dict(
            allowed_token_ids_per_slot=_PROGRESSIVE_SCHEDULE,
            decode_position_ids=torch.arange(5),
        )
        | options
    )
    if decode_method == "eviction_decode":
        return causal.eviction_decode(
            session, inputs_embeds=hidden, position_ids=torch.tensor([0]), mrope_span=1, **options
        )
    if decode_method == "eviction_decode_from_hidden":
        return causal.eviction_decode_from_hidden(session, initial_hidden_states=hidden, **options)
    route = causal.eviction_route_from_hidden(
        initial_hidden_states=hidden, allowed_first_token_ids=_PROGRESSIVE_SCHEDULE[0]
    )
    first = _select_guarded_action_token(
        route.scores,
        route.allowed_token_ids,
        [],
        options["previous_action_token_ids"],
        options["action_repeat_slot"],
        options["action_repeat_triggered"],
        0.0,
        0,
        candidate_token=route.token_id,
    )
    return causal.eviction_decode_action_from_first(session, first_token_id=first, **options)


@pytest.mark.parametrize("decode_method", _ACTION_DECODE_METHODS)
@pytest.mark.parametrize("target_slot", range(5))
@pytest.mark.parametrize("dynamic_temperature", [False, True])
@pytest.mark.parametrize("temperature,top_k", [(0.0, 0), (0.7, 1), (0.7, 2)])
@pytest.mark.parametrize("history", ["matching", "different_at_target", "uninitialized"])
def test_progressive_action_repeat_guard_targets_each_slot(
    decode_method, target_slot, dynamic_temperature, temperature, top_k, history
):
    causal, session, hidden, appended = _sampling_decode_fixture()
    hidden.copy_(torch.tensor([[100.0, -100.0] * 4]))
    previous = torch.tensor([0, 2, 4, 6, 0])
    if history == "different_at_target":
        previous[target_slot] += 1
    elif history == "uninitialized":
        previous.fill_(-1)
    original = previous.clone()
    repeat_slot = torch.tensor(target_slot)
    triggered = torch.tensor(False)
    result = _decode_progressive_action(
        causal,
        session,
        hidden,
        decode_method,
        temperature=torch.tensor(temperature) if dynamic_temperature else temperature,
        top_k=top_k,
        previous_action_token_ids=previous,
        action_repeat_slot=repeat_slot,
        action_repeat_triggered=triggered,
    )

    expected = [0, 2, 4, 6, 0]
    if history == "matching":
        expected[target_slot] += 1
    assert result.token_ids.tolist() == appended == expected
    assert triggered.item() == (history == "matching")
    assert all(token in choices for token, choices in zip(expected, _PROGRESSIVE_SCHEDULE, strict=True))
    assert not torch.equal(result.token_ids, previous)
    torch.testing.assert_close(previous, original)
    assert repeat_slot.item() == target_slot
    assert result.physical_tokens == 5 + (decode_method == "eviction_decode")


@pytest.mark.parametrize("decode_method", _ACTION_DECODE_METHODS)
@pytest.mark.parametrize("target_slot", range(1, 5))
def test_progressive_action_repeat_guard_preserves_naturally_different_prefix(decode_method, target_slot):
    causal, session, hidden, appended = _sampling_decode_fixture()
    previous = torch.tensor([0, 2, 4, 6, 0])
    previous[target_slot - 1] += 1
    original = previous.clone()
    triggered = torch.tensor(False)
    result = _decode_progressive_action(
        causal,
        session,
        hidden,
        decode_method,
        previous_action_token_ids=previous,
        action_repeat_slot=torch.tensor(target_slot),
        action_repeat_triggered=triggered,
    )

    assert result.token_ids.tolist() == appended == [0, 2, 4, 6, 0]
    assert not triggered.item()
    torch.testing.assert_close(previous, original)


@pytest.mark.parametrize("candidate_token", [11, 22, 99, 100])
@pytest.mark.parametrize("initially_triggered", [False, True])
def test_progressive_route_guard_preserves_supplied_candidate_and_accumulates_trigger(
    monkeypatch, candidate_token, initially_triggered
):
    import ora.inference.trtllm._runtime as runtime_module

    selector = runtime_module._select_token_index
    calls = []

    def select(scores, temperature, top_k):
        calls.append(scores.clone())
        return selector(scores, temperature, top_k)

    monkeypatch.setattr(runtime_module, "_select_token_index", select)
    scores = torch.tensor([[9.0, 8.0, 7.0]])
    original = scores.clone()
    previous = torch.tensor([11, 33, 44, 55, 66])
    triggered = torch.tensor(initially_triggered)
    result = _select_guarded_action_token(
        scores,
        torch.tensor([11, 22, 88]),
        [],
        previous,
        torch.tensor(0),
        triggered,
        0.0,
        0,
        candidate_token=torch.tensor(candidate_token),
    )

    assert result.item() == (22 if candidate_token == 11 else candidate_token)
    assert triggered.item() == (initially_triggered or candidate_token == 11)
    assert len(calls) == 1
    assert torch.isneginf(calls[0][0, 0]).item() == (candidate_token == 11)
    torch.testing.assert_close(scores, original)
    assert previous.tolist() == [11, 33, 44, 55, 66]


@pytest.mark.parametrize("baseline_index", [0, 1])
def test_progressive_guard_uses_baseline_sample_to_detect_real_intervention(monkeypatch, baseline_index):
    probabilities_seen = []
    draws = iter((baseline_index, 2))

    def sample(probabilities, num_samples):
        probabilities_seen.append(probabilities.clone())
        return torch.tensor([[next(draws)]])

    monkeypatch.setattr(torch, "multinomial", sample)
    scores = torch.tensor([[3.0, 2.0, 1.0]])
    triggered = torch.tensor(False)
    retained = []
    result = _select_guarded_action_token(
        scores,
        torch.tensor([11, 22, 33]),
        [torch.tensor(7)],
        torch.tensor([7, 11]),
        torch.tensor(1),
        triggered,
        0.7,
        0,
        retained_indices=retained,
    )

    torch.testing.assert_close(probabilities_seen[0], torch.softmax(scores / 0.7, dim=-1))
    assert len(probabilities_seen) == 2
    assert result.item() == (33 if baseline_index == 0 else 22)
    assert triggered.item() == (baseline_index == 0)
    assert set(retained[0].reshape(-1).tolist()) == ({1, 2} if baseline_index == 0 else {0, 1, 2})
    if baseline_index == 0:
        assert probabilities_seen[1][0, 0].item() == 0
    else:
        torch.testing.assert_close(probabilities_seen[1], probabilities_seen[0])


@pytest.mark.parametrize("routed", [False, True])
@pytest.mark.parametrize("target_slot", [3, 4])
@pytest.mark.parametrize("top_k", [0, 1, 2])
@pytest.mark.parametrize("temperature", [0.0, 0.7])
@pytest.mark.parametrize("dynamic_temperature", [False, True])
def test_progressive_guard_retains_exact_gripper_sampler_mask(
    routed, target_slot, top_k, temperature, dynamic_temperature
):
    causal, session, hidden, _ = _sampling_decode_fixture()
    hidden.copy_(torch.tensor([[100.0, -100.0] * 4]))
    triggered = torch.tensor(False)
    result = _decode_progressive_action(
        causal,
        session,
        hidden,
        "eviction_decode_action_from_first" if routed else "eviction_decode_from_hidden",
        previous_action_token_ids=torch.tensor([0, 2, 4, 6, 0]),
        action_repeat_slot=torch.tensor(target_slot),
        action_repeat_triggered=triggered,
        record_gripper_diagnostics=True,
        temperature=torch.tensor(temperature) if dynamic_temperature else temperature,
        top_k=top_k,
    )

    assert triggered.item()
    assert len(result.gripper_retained_indices) == 2
    for slot, scores, indices in zip((3, 4), result.slot_scores[-2:], result.gripper_retained_indices, strict=True):
        support = set(indices.reshape(-1).tolist())
        expected = {1} if slot == target_slot else ({0} if temperature == 0 or top_k == 1 else {0, 1})
        assert support == expected
        mask = torch.zeros(scores.numel(), dtype=torch.bool)
        mask[indices.reshape(-1)] = True
        probabilities = torch.softmax(scores.reshape(-1).masked_fill(~mask, float("-inf")), dim=-1)
        if slot == target_slot:
            assert probabilities.tolist() == [0.0, 1.0]


@pytest.mark.parametrize("decode_method", _ACTION_DECODE_METHODS)
@pytest.mark.parametrize("bad_slot", range(5))
def test_progressive_decode_requires_distinct_alternatives_in_every_slot(decode_method, bad_slot):
    causal, session, hidden, appended = _sampling_decode_fixture()
    schedule = list(_PROGRESSIVE_SCHEDULE)
    schedule[bad_slot] = (schedule[bad_slot][0],) * 2
    options = dict(
        allowed_token_ids_per_slot=schedule,
        decode_position_ids=torch.arange(5),
        previous_action_token_ids=torch.tensor([0, 2, 4, 6, 0]),
        action_repeat_slot=torch.tensor(4),
        action_repeat_triggered=torch.tensor(False),
    )
    if decode_method == "eviction_decode":
        options.update(inputs_embeds=hidden, position_ids=torch.tensor([0]), mrope_span=1)
    elif decode_method == "eviction_decode_from_hidden":
        options.update(initial_hidden_states=hidden)
    else:
        options.update(first_token_id=torch.tensor(0))
    with pytest.raises(ValueError, match="at least two choices in every slot"):
        getattr(causal, decode_method)(session, **options)
    assert appended == []
    assert session.state.physical_tokens == 0


@pytest.mark.parametrize("decode_method", _ACTION_DECODE_METHODS)
@pytest.mark.parametrize(
    "invalid,match",
    [
        ({"previous_action_token_ids": torch.zeros(1, 5, dtype=torch.long)}, "must match"),
        ({"previous_action_token_ids": torch.zeros(4, dtype=torch.long)}, "must match"),
        ({"previous_action_token_ids": None}, "requires previous_action_token_ids"),
        ({"action_repeat_slot": None}, "requires action_repeat_slot"),
        ({"action_repeat_slot": torch.tensor([4])}, "scalar int64"),
        ({"action_repeat_slot": torch.tensor(4, dtype=torch.int32)}, "scalar int64"),
        ({"action_repeat_triggered": torch.tensor([False])}, "scalar bool"),
        ({"action_repeat_triggered": torch.tensor(0)}, "scalar bool"),
    ],
)
def test_progressive_decode_validates_schedule_and_buffers_before_append(decode_method, invalid, match):
    causal, session, hidden, appended = _sampling_decode_fixture()
    options = (
        dict(
            allowed_token_ids_per_slot=_PROGRESSIVE_SCHEDULE,
            decode_position_ids=torch.arange(5),
            previous_action_token_ids=torch.tensor([0, 2, 4, 6, 0]),
            action_repeat_slot=torch.tensor(4),
            action_repeat_triggered=torch.tensor(False),
        )
        | invalid
    )
    if decode_method == "eviction_decode":
        options.update(inputs_embeds=hidden, position_ids=torch.tensor([0]), mrope_span=1)
    elif decode_method == "eviction_decode_from_hidden":
        options.update(initial_hidden_states=hidden)
    else:
        options.update(first_token_id=torch.tensor(0))
    with pytest.raises(ValueError, match=match):
        getattr(causal, decode_method)(session, **options)
    assert appended == []
    assert session.state.physical_tokens == 0


@pytest.mark.parametrize("slot", [-1, 5])
def test_progressive_decode_rejects_target_outside_schedule(slot):
    causal, session, hidden, appended = _sampling_decode_fixture()
    with pytest.raises(RuntimeError, match="outside the action decode schedule"):
        _decode_progressive_action(
            causal,
            session,
            hidden,
            "eviction_decode_from_hidden",
            previous_action_token_ids=torch.tensor([0, 2, 4, 6, 0]),
            action_repeat_slot=torch.tensor(slot),
            action_repeat_triggered=torch.tensor(False),
        )
    assert appended == []


@pytest.mark.parametrize("candidate_supplied", [False, True])
@pytest.mark.parametrize("score_rank", [1, 2])
def test_progressive_guard_replays_dynamic_controls_without_scalar_reads(candidate_supplied, score_rank):
    from torch.fx.experimental.proxy_tensor import make_fx

    def select(scores, previous, repeat_slot, triggered, temperature, candidate):
        return _select_guarded_action_token(
            scores,
            torch.tensor([11, 22, 33]),
            [torch.tensor(7)],
            previous,
            repeat_slot,
            triggered,
            temperature,
            0,
            candidate_token=candidate if candidate_supplied else None,
        )

    scores = torch.tensor([100.0, -100.0, -200.0])
    if score_rank == 2:
        scores = scores.unsqueeze(0)
    previous = torch.tensor([7, 11])
    repeat_slot = torch.tensor(1)
    triggered = torch.tensor(False)
    temperature = torch.tensor(0.0)
    candidate = torch.tensor(11)
    graph = make_fx(select)(scores, previous, repeat_slot, triggered, temperature, candidate)
    assert all("_local_scalar_dense" not in str(node.target) for node in graph.graph.nodes)
    for slot, prefix, temp, supplied, initial_flag, expected, intervention in [
        (1, 7, 0.0, 11, False, 22, True),
        (0, 7, 0.7, 11, False, 11, False),
        (1, 8, 0.0, 11, False, 11, False),
        (1, 7, 0.7, 11, True, 22, True),
        (0, 7, 0.0, 99, True, 99 if candidate_supplied else 11, False),
    ]:
        repeat_slot.fill_(slot)
        previous[0] = prefix
        temperature.fill_(temp)
        candidate.fill_(supplied)
        triggered.fill_(initial_flag)
        result = graph(scores, previous, repeat_slot, triggered, temperature, candidate)
        assert result.item() == expected
        assert triggered.item() == (initial_flag or intervention)
        assert previous.tolist() == [prefix, 11]


def test_text_temperature_preserves_first_token_and_forced_stop(monkeypatch):
    import ora.inference.trtllm._runtime as runtime_module

    causal, session, _, appended = _sampling_decode_fixture()
    temperatures = []

    def choose(scores, temperature, top_k):
        temperatures.append((temperature, top_k))
        assert torch.isneginf(scores[..., 2]).all()
        return torch.full(scores.shape[:-1], 5, dtype=torch.long)

    monkeypatch.setattr(runtime_module, "_select_token_index", choose)
    result = causal.eviction_decode_text_from_first(
        session,
        first_token_id=torch.tensor(1),
        stop_token_id=2,
        max_new_tokens=8,
        target_new_tokens=5,
        trailing_token_ids=(6, 7),
        temperature=0.3,
        top_k=4,
    )

    assert result.token_ids.tolist() == [1, 5, 5, 5, 2]
    assert appended == [1, 5, 5, 5, 2, 6, 7]
    assert temperatures == [(0.3, 4), (0.3, 4), (0.3, 4)]


@pytest.mark.parametrize("target_new_tokens", [None, 2, 5])
@pytest.mark.parametrize("first_terminal", [False, True])
def test_text_task_done_stops_before_append_projection_or_suffix_and_requires_reset(target_new_tokens, first_terminal):
    causal, session, _, appended = _sampling_decode_fixture()

    class TerminalProjector(_ScriptedProjector):
        full_calls = 0

        def full_scores(self, _lm_head, _hidden_states):
            self.full_calls += 1
            if self.full_calls > 1:
                raise AssertionError("projection continued after task completion")
            scores = torch.full((1, 8), float("-inf"))
            scores[..., 7] = 1
            return scores

        def restricted_scores(self, *_args):
            raise AssertionError("terminal text decode requested action scores")

    projector = TerminalProjector()
    install_shared_lm_head_projector(causal.lm_head, projector)
    kwargs = dict(
        first_token_id=torch.tensor(7 if first_terminal else 1),
        stop_token_id=2,
        task_done_token_id=7,
        max_new_tokens=8,
        target_new_tokens=target_new_tokens,
        trailing_token_ids=(2, 6),
    )
    result = causal.eviction_decode_text_from_first(session, **kwargs)

    assert result.token_ids.tolist() == ([7] if first_terminal else [1, 7])
    assert appended == ([] if first_terminal else [1])
    assert projector.full_calls == (0 if first_terminal else 1)
    assert session.state.task_done_token_id == 7
    assert result.physical_tokens == len(appended)
    with pytest.raises(RuntimeError, match="terminal.*reset"):
        causal.eviction_decode_text_from_first(session, **kwargs)
    with pytest.raises(RuntimeError, match="terminal.*reset"):
        causal.eviction_decode_from_hidden(
            session,
            initial_hidden_states=torch.zeros(1, 8),
            allowed_token_ids_per_slot=((0, 1),),
            decode_position_ids=torch.tensor([0]),
        )
    with pytest.raises(RuntimeError, match="terminal.*reset"):
        session.execute_model_append(
            execution_token_count=1,
            logical_token_count=1,
            mrope_span=1,
            callback=lambda: pytest.fail("terminal append executed"),
        )
    with pytest.raises(RuntimeError, match="terminal.*reset"):
        session.validate_graph_replay(token_count=1, mrope_span=1)
    assert appended == ([] if first_terminal else [1])
    session.reset()
    assert session.state.task_done_token_id is None
    resumed = causal.eviction_decode_text_from_first(
        session, first_token_id=torch.tensor(2), stop_token_id=2, task_done_token_id=7, max_new_tokens=8
    )
    assert resumed.token_ids.tolist() == [2]
    assert appended[-1] == 2


def test_graph_capture_restores_completion_state_and_terminal_sessions_cannot_transfer():
    runtime = Qwen35EvictionRuntime(register_models=False)
    session = runtime.open_session_with_runners(
        gdn_runners={0: _CumulativeRunner()},
        attention_layer_ids=(1,),
        recurrent=True,
    )
    session.append(
        Qwen35EvictionAppendRequest(
            token_count=2,
            mrope_span=2,
            gdn_hidden_states={0: _inputs(2)},
            attention_key_values={1: _kv(2)},
        )
    )
    session.finish_turn("preserve")
    snapshot = session.snapshot_for_graph_capture(max_turn_tokens=4)
    session.mark_task_done(99)
    session.restore_after_graph_capture(snapshot)
    session.require_active()
    assert session.state.task_done_token_id is None
    assert session.state.physical_tokens == snapshot.physical_tokens == 2
    assert session.state.completed_turns == snapshot.completed_turns

    portable = session.export_portable_state()
    session.mark_task_done(99)
    with pytest.raises(RuntimeError, match="terminal.*reset"):
        session.export_portable_state()
    with pytest.raises(RuntimeError, match="terminal.*reset"):
        session.import_portable_state(portable, device=torch.device("cpu"))


def test_text_without_configured_task_done_keeps_control_id_as_content():
    causal, session, _, appended = _sampling_decode_fixture()

    class Projector(_ScriptedProjector):
        next_ids = iter((7, 2))

        def full_scores(self, _lm_head, _hidden_states):
            scores = torch.full((1, 8), float("-inf"))
            scores[..., next(self.next_ids)] = 1
            return scores

        def restricted_scores(self, *_args):
            raise AssertionError("text decode requested action scores")

    install_shared_lm_head_projector(causal.lm_head, Projector())
    result = causal.eviction_decode_text_from_first(
        session, first_token_id=torch.tensor(1), stop_token_id=2, max_new_tokens=8, trailing_token_ids=(6,)
    )
    assert result.token_ids.tolist() == [1, 7, 2]
    assert appended == [1, 7, 2, 6]
    assert session.state.task_done_token_id is None


@pytest.mark.parametrize("task_done_token_id", [-1, True, 2])
def test_text_rejects_invalid_task_done_id(task_done_token_id):
    causal, session, _, appended = _sampling_decode_fixture()
    with pytest.raises(ValueError, match="task_done_token_id"):
        causal.eviction_decode_text_from_first(
            session,
            first_token_id=torch.tensor(1),
            stop_token_id=2,
            max_new_tokens=8,
            task_done_token_id=task_done_token_id,
        )
    assert appended == []


def test_text_task_done_on_final_budget_slot_stops_without_extra_projection():
    causal, session, _, appended = _sampling_decode_fixture()

    class Projector(_ScriptedProjector):
        next_ids = iter((3, 7))
        full_calls = 0

        def full_scores(self, _lm_head, _hidden_states):
            self.full_calls += 1
            scores = torch.full((1, 8), float("-inf"))
            scores[..., next(self.next_ids)] = 1
            return scores

        def restricted_scores(self, *_args):
            raise AssertionError("text decode requested action scores")

    projector = Projector()
    install_shared_lm_head_projector(causal.lm_head, projector)
    result = causal.eviction_decode_text_from_first(
        session, first_token_id=torch.tensor(1), stop_token_id=2, task_done_token_id=7, max_new_tokens=3
    )
    assert result.token_ids.tolist() == [1, 3, 7]
    assert appended == [1, 3]
    assert projector.full_calls == 2
    assert session.state.task_done_token_id == 7


@pytest.mark.parametrize("task_done_token_id", [None, 7])
def test_text_budget_exhaustion_does_not_select_or_generate_an_extra_token(task_done_token_id):
    causal, session, _, appended = _sampling_decode_fixture()

    class Projector(_ScriptedProjector):
        def full_scores(self, *_args):
            raise AssertionError("generation continued beyond the text budget")

        def restricted_scores(self, *_args):
            raise AssertionError("text decode requested action scores")

    install_shared_lm_head_projector(causal.lm_head, Projector())
    with pytest.raises(RuntimeError, match="max_new_tokens=1"):
        causal.eviction_decode_text_from_first(
            session,
            first_token_id=torch.tensor(1),
            stop_token_id=2,
            task_done_token_id=task_done_token_id,
            max_new_tokens=1,
        )
    assert appended == [1]
    assert session.state.task_done_token_id is None


def test_real_trt_environment_imports_and_installs_external_registrations():
    repo_root = Path(__file__).resolve().parents[3]
    python = repo_root / "envs" / "trtllm" / ".venv" / "bin" / "python"
    if not python.is_file():
        pytest.skip("isolated TensorRT-LLM environment is not synced")

    script = """
import json
from ora.inference.trtllm import probe_trtllm_capabilities
from ora.inference.trtllm._runtime import (
    Qwen35EvictionModel,
    Qwen35EvictionRuntime,
)
from tensorrt_llm._torch.models.modeling_qwen3_next import (
    Qwen3NextLinearDecoderLayer,
    Qwen3NextModel,
)
from tensorrt_llm._torch.models.modeling_utils import get_registered_model_class
capabilities = probe_trtllm_capabilities()
runtime = Qwen35EvictionRuntime()
causal = get_registered_model_class("Qwen3_5ForCausalLM")
conditional = get_registered_model_class("Qwen3_5ForConditionalGeneration")
print("RUNTIME_RESULT=" + json.dumps({
    "capability": capabilities.one_model_eviction.available,
    "causal": causal is runtime.registrations.causal_lm_class,
    "conditional": conditional is runtime.registrations.conditional_generation_class,
    "model_subclass": issubclass(runtime.registrations.model_class, Qwen3NextModel),
    "model_symbol": Qwen35EvictionModel is runtime.registrations.model_class,
    "linear_subclass": issubclass(
        runtime.registrations.linear_decoder_layer_class,
        Qwen3NextLinearDecoderLayer,
    ),
    "causal_module": causal.__module__,
    "conditional_module": conditional.__module__,
}))
"""
    completed = subprocess.run(
        [str(python), "-c", script],
        cwd=repo_root,
        env={**os.environ, "PYTHONPATH": str(repo_root)},
        check=True,
        capture_output=True,
        text=True,
        timeout=180,
    )
    marker = next(line for line in completed.stdout.splitlines() if line.startswith("RUNTIME_RESULT="))
    result = json.loads(marker.removeprefix("RUNTIME_RESULT="))

    assert result == {
        "capability": True,
        "causal": True,
        "conditional": True,
        "model_subclass": True,
        "model_symbol": True,
        "linear_subclass": True,
        "causal_module": "ora.inference.trtllm._runtime",
        "conditional_module": "ora.inference.trtllm._runtime",
    }


def test_compact_attention_masks_are_graph_owned_not_retained_by_model(monkeypatch):
    import gc
    import weakref

    import ora.inference.trtllm._runtime as runtime

    observed = []
    references = []

    def attention(query, key, value, *, attn_mask, **kwargs):
        del key, value, kwargs
        observed.append(attn_mask.clone())
        references.append(weakref.ref(attn_mask))
        return torch.zeros_like(query)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", attention)
    monkeypatch.setattr(runtime, "_load_all_reduce_params_cls", lambda: lambda **kwargs: None)
    fake_attention = SimpleNamespace(
        head_dim=2,
        q_scaling=1.0,
        attn_output_gate=False,
        qkv_proj=lambda hidden: hidden,
        preprocess_qkv=lambda qkv, positions: (qkv, qkv, qkv, None),
        split_qkv=lambda query, key, value: (query, key, value),
        o_proj=lambda value, **kwargs: value,
    )
    layer = SimpleNamespace(self_attn=fake_attention, layer_idx=0, disable_attn_allreduce=True)
    for current, resident in [(2, 5), (3, 9), (2, 5)]:
        session = SimpleNamespace(
            active_valid_token_count=None,
            attention_cache=SimpleNamespace(graph_append_key_length=torch.tensor(resident), paged_tables=None),
            append_attention_layer=lambda _index, key, value: (
                torch.zeros(resident, 2, 2),
                torch.zeros(resident, 2, 2),
            ),
        )
        output = runtime._batch1_compact_attention(layer, torch.zeros(current, 4), None, session)
        assert output.shape == (current, 4)
        expected = torch.arange(resident)[None, :] <= torch.arange(current)[:, None] + resident - current
        torch.testing.assert_close(observed[-1], expected)
    gc.collect()
    assert all(reference() is None for reference in references)
    assert not hasattr(layer, "_one_model_causal_mask_cache")


def test_top_k_sampling_filters_before_softmax_and_restores_original_indices(monkeypatch):
    from ora.inference.trtllm._runtime import _select_token_index

    scores = torch.tensor([[1.0, 4.0, float("-inf"), 3.0, 2.0]])
    original = scores.clone()
    observed = []

    def sample(probabilities, num_samples):
        observed.append(probabilities)
        return torch.ones((1, num_samples), dtype=torch.long)

    monkeypatch.setattr(torch, "multinomial", sample)
    assert _select_token_index(scores, 0.3, top_k=2).item() == 3
    torch.testing.assert_close(observed[0], torch.softmax(torch.tensor([[4.0, 3.0]]) / 0.3, dim=-1))
    torch.testing.assert_close(scores, original)


def test_top_k_ten_draws_only_from_ten_best_legal_tokens():
    from ora.inference.trtllm._runtime import _select_token_index

    scores = torch.arange(32, dtype=torch.float32).repeat(256, 1) / 100
    scores[:, 30:] = float("-inf")
    selected = _select_token_index(scores, 0.3, top_k=10)
    assert ((selected >= 20) & (selected < 30)).all()
    assert _select_token_index(torch.tensor([1.0, 2.0]), 0.3, top_k=10).item() in (0, 1)


def test_top_k_greedy_does_not_consume_rng():
    from ora.inference.trtllm._runtime import _select_token_index

    rng = torch.get_rng_state().clone()
    assert _select_token_index(torch.tensor([1.0, 2.0]), 0.0, top_k=10).item() == 1
    torch.testing.assert_close(torch.get_rng_state(), rng)
    with pytest.raises(ValueError, match="top_k"):
        _select_token_index(torch.ones(2), 0.3, top_k=-1)


def test_short_appends_run_layer_by_layer_through_a_real_session(monkeypatch):
    import ora.inference.trtllm._runtime as runtime

    monkeypatch.setattr(runtime, "_load_all_reduce_params_cls", lambda: lambda **kwargs: None)
    fake_attention = SimpleNamespace(
        head_dim=2,
        q_scaling=1.0,
        attn_output_gate=False,
        qkv_proj=lambda hidden: hidden,
        preprocess_qkv=lambda qkv, positions: (qkv, qkv, qkv, None),
        split_qkv=lambda query, key, value: (query, key, value),
        o_proj=lambda value, **kwargs: value,
    )
    layers = [
        SimpleNamespace(self_attn=fake_attention, layer_idx=layer_id, disable_attn_allreduce=True)
        for layer_id in (3, 7)
    ]
    session = Qwen35EvictionRuntimeSession(
        {0: GDNRecurrentCursor(_CumulativeRunner())},
        PreservedTransientKVCache((3, 7), token_dim=0),
        transactional=False,
    )

    def append(rows):
        hidden = torch.randn(rows, 4)

        def layers_forward():
            output = session.run_gdn_layer(0, hidden)
            for layer in layers:
                output = runtime._batch1_compact_attention(layer, output, None, session)
            return output

        return session.execute_model_append(
            execution_token_count=rows, logical_token_count=rows, mrope_span=rows, callback=layers_forward
        )

    append(1)
    output, _ = append(3)
    assert output.shape == (3, 4)
    assert session.attention_cache.transient_tokens == 4


def test_model_session_kv_storage_uses_the_activation_dtype_when_projections_are_quantized(monkeypatch):
    runtime = Qwen35EvictionRuntime(register_models=False)
    configured = []
    session = SimpleNamespace(
        configure_attention_rows=lambda shape, *, dtype, device: configured.append((shape, dtype))
    )
    monkeypatch.setattr(runtime, "open_session", lambda **kwargs: session)
    attention = SimpleNamespace(
        num_key_value_heads=4,
        head_dim=256,
        qkv_proj=SimpleNamespace(weight=torch.zeros(2, 2, dtype=torch.float8_e4m3fn)),
    )
    decoder = SimpleNamespace(
        layers=[SimpleNamespace(linear_attn=object()), SimpleNamespace(self_attn=attention)],
        num_hidden_layers=2,
        embed_tokens=SimpleNamespace(weight=torch.zeros(2, 2, dtype=torch.bfloat16)),
    )
    assert runtime.open_model_session(SimpleNamespace(llm=SimpleNamespace(model=decoder))) is session
    assert configured == [((4, 256), torch.bfloat16)]


def _fixed_grid_vision_model():
    prepared = []

    class Metadata:
        def __init__(self, *, max_num_requests, max_num_tokens, kv_cache_manager):
            assert (max_num_requests, max_num_tokens, kv_cache_manager) == (8, 4096, None)

    def prepare(seq_lens, metadata):
        prepared.append((tuple(seq_lens), metadata))
        return metadata

    class Visual(SimpleNamespace):
        def forward(self, *_args, **_kwargs):
            raise AssertionError("test must activate a fixed grid before encoding")

    visual = Visual(
        attn_metadata=SimpleNamespace(max_num_requests=8, max_num_tokens=4096),
        metadata_cls=Metadata,
        prepare_attn_metadata=prepare,
        rot_pos_emb=lambda rows: (torch.zeros(1), torch.zeros(1)),
        fast_pos_embed_interpolate=lambda rows: torch.zeros(1),
    )
    model = SimpleNamespace(mm_encoder=SimpleNamespace(visual=visual))
    return model, prepared


def test_fixed_grid_vision_keeps_one_never_reprepared_state_per_grid():
    from ora.inference.trtllm._runtime import activate_fixed_grid_vision, install_fixed_grid_vision_capture

    model, prepared = _fixed_grid_vision_model()
    visual = model.mm_encoder.visual
    base = torch.tensor([[1, 32, 20], [1, 16, 16]])
    wrist = torch.tensor([[1, 8, 12]])
    base_key = install_fixed_grid_vision_capture(model, base)
    base_forward = visual.forward
    wrist_key = install_fixed_grid_vision_capture(model, wrist)
    assert visual.forward is not base_forward and wrist_key != base_key
    assert install_fixed_grid_vision_capture(model, base) == base_key and visual.forward is base_forward
    # Each grid prepared its own metadata exactly once; the shared metadata was never touched.
    assert [lens for lens, _ in prepared] == [(640, 256), (96,)]
    assert prepared[0][1] is not prepared[1][1] and visual.attn_metadata not in [m for _, m in prepared]
    activate_fixed_grid_vision(model, wrist_key)
    assert visual.forward is not base_forward
    activate_fixed_grid_vision(model, base_key)
    assert visual.forward is base_forward


@pytest.mark.parametrize("frozen", [False, True])
@pytest.mark.parametrize("failure", [None, "install", "encode"])
def test_eager_media_geometry_is_temporary_across_uploads(monkeypatch, frozen, failure):
    from ora.inference.trtllm._runtime import (
        activate_fixed_grid_vision,
        install_fixed_grid_vision_capture,
        temporary_fixed_grid_vision,
    )

    model, prepared = _fixed_grid_vision_model()
    visual = model.mm_encoder.visual
    robot_grids = [torch.tensor([[1, 8, 8]]), torch.tensor([[1, 4, 4], [1, 2, 2]])]
    robot_keys = [install_fixed_grid_vision_capture(model, grid) for grid in robot_grids] if frozen else []
    original_states = visual.__dict__.get("_one_model_fixed_grid_forwards")
    original_forward = visual.__dict__.get("forward")
    robot_forwards = dict(original_states or {})
    original_metadata = visual.attn_metadata
    if failure == "install":
        monkeypatch.setattr(visual, "rot_pos_emb", lambda _rows: (_ for _ in ()).throw(RuntimeError("geometry failed")))

    for grid in [*robot_grids, *(torch.tensor([[i, 2 * i, 4]]) for i in range(1, 17))]:
        context = temporary_fixed_grid_vision(model, grid)
        key = tuple(tuple(row) for row in grid.tolist())

        def encode():
            with context:
                assert visual._one_model_fixed_grid_forwards[key] is visual.forward
                for robot_key in robot_keys:
                    assert visual._one_model_fixed_grid_forwards[robot_key] is robot_forwards[robot_key]
                if failure == "encode":
                    raise RuntimeError("encoding failed")

        if failure == "encode" or (failure == "install" and key not in robot_forwards):
            with pytest.raises(RuntimeError, match="failed"):
                encode()
        else:
            encode()
        assert visual.__dict__.get("forward") is original_forward
        assert visual.__dict__.get("_one_model_fixed_grid_forwards") is original_states
        assert visual.attn_metadata is original_metadata
        if frozen:
            assert original_states == robot_forwards

    for key in robot_keys:
        activate_fixed_grid_vision(model, key)
        assert visual.forward is robot_forwards[key]
    # Temporary metadata never re-prepares a graph owner's object.
    assert len({id(metadata) for _, metadata in prepared}) == len(prepared)


@pytest.mark.parametrize("disposition", ["preserve", "evict"])
def test_chunked_media_appends_share_one_mrope_span_and_lifetime(disposition):
    runtime = Qwen35EvictionRuntime(register_models=False)
    sessions = [
        runtime.open_session_with_runners(
            gdn_runners={0: _CumulativeRunner()}, attention_layer_ids=(1,), recurrent=True
        )
        for _ in range(2)
    ]
    chunked, whole = sessions

    def append(session, values, span, base):
        return session.append(
            Qwen35EvictionAppendRequest(
                token_count=len(values),
                mrope_span=span,
                gdn_hidden_states={0: values},
                attention_key_values={1: _kv(len(values), base=base)},
            )
        )

    for session in sessions:
        append(session, _inputs(2), 5, 0)
        session.finish_turn("preserve")
    patches = _inputs(6)
    for start in (0, 2, 4):
        result = append(chunked, patches[start : start + 2], 3 if start == 4 else 0, 2 + start)
        assert result.position_range == (5, 8 if start == 4 else 5)
    append(whole, patches, 3, 2)
    for session in sessions:
        session.finish_turn(disposition)
        append(session, _inputs(1), 1, 8)
    assert chunked.positions == whole.positions
    assert chunked.state == whole.state
    torch.testing.assert_close(
        chunked._gdn_cursors[0]._state.recurrent_state, whole._gdn_cursors[0]._state.recurrent_state
    )
    for actual, expected in zip(chunked.attention_cache.resident(1), whole.attention_cache.resident(1), strict=True):
        torch.testing.assert_close(actual, expected)
    with pytest.raises(ValueError, match="nonnegative"):
        append(chunked, _inputs(1), -1, 9)
    with pytest.raises(ValueError, match="nonnegative"):
        chunked.positions.append(-1)


def test_recurrent_gdn_cursor_records_no_rollback_copy_inside_graph_capture(monkeypatch):
    runner = _CumulativeRunner()
    cursor = GDNRecurrentCursor(runner)
    snapshots = []
    original = cursor.snapshot
    cursor.snapshot = lambda: snapshots.append(1) or original()
    cursor.append(torch.ones(2, 3))
    assert snapshots == [1]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    cursor.append(torch.ones(1, 3))
    assert snapshots == [1] and cursor.n_tokens == 3


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_wide_gdn_decode_launch_is_bit_identical_to_tensorrt_llm():
    pytest.importorskip("tensorrt_llm")
    import tensorrt_llm  # noqa: F401  (initializes the package before importing its modules)
    from tensorrt_llm._torch.modules.fla.fused_sigmoid_gating_recurrent import fused_sigmoid_gating_delta_rule_update

    from ora.inference.trtllm.gdn_decode import fused_sigmoid_gating_delta_rule_update as wide

    heads, value_heads, dim = 16, 32, 128
    indices = torch.zeros(1, dtype=torch.int32, device="cuda")
    cu_seqlens = torch.tensor([0, 1], dtype=torch.long, device="cuda")
    bindings = SimpleNamespace(fused_sigmoid_gating_delta_rule_update=fused_sigmoid_gating_delta_rule_update)
    for seed in range(8):
        generator = torch.Generator(device="cuda").manual_seed(seed)
        mixed = torch.randn(1, 2 * heads * dim + value_heads * dim, device="cuda", generator=generator).bfloat16()
        gates = torch.randn(1, 2 * value_heads, device="cuda", generator=generator).bfloat16()
        kwargs = dict(
            A_log=torch.randn(value_heads, device="cuda", generator=generator) - 1,
            dt_bias=torch.randn(value_heads, device="cuda", generator=generator),
            q=mixed[:, : heads * dim].view(1, 1, heads, dim),
            k=mixed[:, heads * dim : 2 * heads * dim].view(1, 1, heads, dim),
            v=mixed[:, 2 * heads * dim :].view(1, 1, value_heads, dim),
            a=gates[:, value_heads:],
            b=gates[:, :value_heads],
            initial_state_indices=indices,
            cu_seqlens=cu_seqlens,
            use_qk_l2norm_in_kernel=True,
            softplus_beta=1.0,
            softplus_threshold=20.0,
        )
        state = torch.randn(1, value_heads, dim, dim, device="cuda", generator=generator) * 0.3
        stock_state, wide_state = state.clone(), state.clone()
        expected = fused_sigmoid_gating_delta_rule_update(initial_state_source=stock_state, **kwargs)
        actual = wide(bindings, initial_state_source=wide_state, **kwargs)
        assert torch.equal(actual, expected) and torch.equal(wide_state, stock_state)


def test_graph_replay_validation_counts_padded_rows_against_kv_storage():
    # A cached padded runner writes its whole bucket, so a replay must fit physically, not just logically.
    cache = PreservedTransientKVCache((3,))
    _append_all(cache, 4)
    cache.finish_turn("preserve")
    free = cache.capacity - cache.preserved_tokens
    session = SimpleNamespace(
        require_active=lambda: None,
        _active_append=None,
        state=SimpleNamespace(turn_tokens=0),
        _positions=SimpleNamespace(transient_span=0),
        _attention_cache=cache,
        _gdn_cursors={},
    )
    validate = Qwen35EvictionRuntimeSession.validate_graph_replay
    validate(session, token_count=free, mrope_span=1)
    validate(session, token_count=free - 1, mrope_span=1, physical_token_count=free)
    with pytest.raises(RuntimeError, match="cannot expose"):
        validate(session, token_count=free - 1, mrope_span=1, physical_token_count=free + 1)
    remaining = Qwen35EvictionRuntimeSession.available_kv_rows(SimpleNamespace(_attention_cache=cache))
    assert remaining == free
