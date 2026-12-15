"""Native argument selection and persistent output-route CPU contracts."""

from __future__ import annotations

import argparse
import asyncio
import pickle
from types import SimpleNamespace
from uuid import uuid4

import pytest
import torch
import zmq
from sglang.srt import runtime_context
from sglang.srt.managers import io_struct
from sglang.srt.managers import one_model_output_ipc as ipc
from sglang.srt.managers.scheduler_components.output_sender import SenderWrapper
from sglang.srt.model_executor.one_model_vision_tail import UnsupportedCapture, validate_vision_options
from sglang.srt.server_args import ServerArgs


def selected_args(**overrides):
    return ServerArgs(
        model_path="cpu-contract-no-model",
        **(
            {
                "one_model_output_ipc_format": "pickle5-visual",
                "one_model_output_ipc_hwm": 3,
                "one_model_output_ipc_send_timeout_ms": 1000,
                "one_model_output_ipc_wait_timeout_s": 1.0,
                "one_model_vision_tail_graph": True,
            }
            | overrides
        ),
    )


def test_native_arguments_cli_and_pickle_preserve_explicit_selection(monkeypatch):
    from sglang.srt.environ import envs

    monkeypatch.setattr(envs.SGLANG_VIT_ENABLE_CUDA_GRAPH, "get", lambda: False)
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    parsed = parser.parse_args(
        [
            "--model-path",
            "cpu-contract-no-model",
            "--one-model-output-ipc-format",
            "pickle5-visual",
            "--one-model-output-ipc-hwm",
            "3",
            "--one-model-vision-tail-graph",
            "--one-model-vision-tail-max-graphs",
            "7",
            "--custom-http-router-path",
            "policy_router.create_router",
        ]
    )
    args = ServerArgs.from_cli_args(parsed)
    restored = pickle.loads(pickle.dumps(args))
    assert restored.one_model_output_ipc_format == "pickle5-visual"
    assert restored.one_model_output_ipc_hwm == 3
    assert restored.one_model_vision_tail_graph is True
    assert restored.one_model_vision_tail_max_graphs == 7
    assert restored.custom_http_router_path == "policy_router.create_router"
    ipc.validate_output_options(restored)
    validate_vision_options(restored)
    defaults = ServerArgs(model_path="cpu-contract-no-model")
    assert defaults.one_model_output_ipc_format == "pickle"
    assert defaults.one_model_vision_tail_graph is False
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize(
    "changes",
    [
        {"one_model_output_ipc_hwm": 0},
        {"one_model_output_ipc_send_timeout_ms": -1},
        {"one_model_output_ipc_wait_timeout_s": float("inf")},
        {"tokenizer_worker_num": 2},
        {"detokenizer_worker_num": 2},
        {"one_model_output_ipc_format": "unknown"},
    ],
)
def test_selected_output_options_reject_unbounded_or_unsupported_routes(changes):
    with pytest.raises(ValueError):
        ipc.validate_output_options(selected_args(**changes))


def test_real_server_validation_invokes_both_native_option_checks():
    with pytest.raises(ValueError, match="queue/wait bounds"):
        selected_args(one_model_output_ipc_hwm=0).check_server_args()
    with pytest.raises(ValueError, match="positive integers"):
        selected_args(one_model_vision_tail_max_graphs=0).check_server_args()


@pytest.mark.parametrize(
    "changes",
    [
        {"one_model_vision_tail_max_graphs": 0},
        {"one_model_vision_tail_max_tensor_bytes": 0},
        {"one_model_vision_tail_max_input_tokens": -1},
        {"one_model_vision_tail_warmups": 0},
        {"tp_size": 2},
        {"pp_size": 2},
        {"mm_enable_dp_encoder": True},
    ],
)
def test_selected_vision_options_reject_invalid_execution(changes):
    with pytest.raises((ValueError, UnsupportedCapture)):
        validate_vision_options(selected_args(**changes))


def test_disabled_output_delegates_native_pickle_or_msgpack_and_does_not_close(monkeypatch):
    from sglang.srt.utils import network

    args = ServerArgs(model_path="cpu-contract-no-model")
    monkeypatch.setattr(runtime_context, "get_serving", lambda: args)
    calls = []
    socket, obj = object(), object()
    monkeypatch.setattr(network, "get_zmq_socket", lambda *args: calls.append(("socket", args)) or socket)
    monkeypatch.setattr(io_struct, "sock_send", lambda *args: calls.append(("send", args)))
    monkeypatch.setattr(io_struct, "sock_recv", lambda value: calls.append(("recv", value)) or obj)

    async def recv(value):
        calls.append(("async", value))
        return obj

    monkeypatch.setattr(io_struct, "async_sock_recv", recv)
    for mode in (True, False):
        monkeypatch.setattr(io_struct, "_USE_PICKLE_IPC", mode)
        assert ipc.get_output_socket("context", zmq.PUSH, "endpoint", False) is socket
        SenderWrapper(socket).send_output(obj)
        assert ipc.recv_output(socket) is obj
        assert asyncio.run(ipc.recv_output_async(socket)) is obj
        ipc.close_output_socket(socket)
    assert [kind for kind, _ in calls] == ["socket", "send", "recv", "async"] * 2
    assert socket not in ipc._routes


def test_native_output_factory_retains_sender_and_finite_bounds_before_connect(monkeypatch):
    args = selected_args()
    monkeypatch.setattr(runtime_context, "get_serving", lambda: args)
    context = zmq.Context()
    address = f"inproc://native-output-{uuid4()}"
    rx = ipc.get_output_socket(context, zmq.PULL, address)
    tx = ipc.get_output_socket(context, zmq.PUSH, address, False)
    wrapper = SenderWrapper(tx)
    assert ipc._routes[tx].sender is None
    try:
        wrapper.send_output(SimpleNamespace(sequence=-1))
        assert ipc.recv_output(rx).sequence == -1
        sender = ipc._routes[tx].sender
        for sequence in range(3):
            wrapper.send_output(SimpleNamespace(sequence=sequence))
            assert ipc.recv_output(rx).sequence == sequence
            assert ipc._routes[tx].sender is sender
        assert tx.getsockopt(zmq.SNDHWM) == rx.getsockopt(zmq.RCVHWM) == 3
        records = ipc.snapshot()["construction"][-2:]
        assert all(record["sndhwm_before_connect"] == record["rcvhwm_before_connect"] == 3 for record in records)
        assert all(record["send_timeout_ms"] == 1000 and record["linger_ms"] == 0 for record in records)
        assert sender.pending_bytes <= sender.max_pending_bytes
    finally:
        ipc.close_output_socket(tx, acknowledged=True)
        ipc.close_output_socket(rx)
        context.term()
    assert tx not in ipc._routes and rx not in ipc._routes


@pytest.mark.parametrize("selected", [False, True])
def test_actual_manager_factories_select_all_output_routes_only(selected, tmp_path, monkeypatch):
    from sglang.srt.managers import detokenizer_manager, tokenizer_manager
    from sglang.srt.managers.scheduler_components.ipc_channels import SchedulerIpcChannels

    args = selected_args() if selected else ServerArgs(model_path="cpu-contract-no-model")
    monkeypatch.setattr(runtime_context, "get_serving", lambda: args)
    monkeypatch.setattr(tokenizer_manager, "get_serving", lambda: args)
    monkeypatch.setattr(detokenizer_manager, "get_serving", lambda: args)
    monkeypatch.setattr(tokenizer_manager, "create_load_snapshot_reader", lambda *args, **kwargs: None)
    ports = SimpleNamespace(
        **{
            name: f"ipc://{tmp_path / name}"
            for name in ("scheduler_input_ipc_name", "rpc_ipc_name", "tokenizer_ipc_name", "detokenizer_ipc_name")
        }
    )
    tokenizer = tokenizer_manager.TokenizerManager.__new__(tokenizer_manager.TokenizerManager)
    tokenizer.init_ipc_channels(ports)
    detokenizer = detokenizer_manager.DetokenizerManager.__new__(detokenizer_manager.DetokenizerManager)
    detokenizer.init_ipc_channels(ports, args)
    scheduler = SchedulerIpcChannels.create(
        port_args=ports,
        is_rank_zero=True,
        skip_tokenizer_init=False,
        metrics_enabled=False,
        enable_scripted_runtime=False,
    )
    outputs = [
        tokenizer.recv_from_detokenizer,
        detokenizer.recv_from_scheduler,
        detokenizer.send_to_tokenizer,
        scheduler.send_to_tokenizer.socket,
        scheduler.send_to_detokenizer.socket,
    ]
    requests = [tokenizer.send_to_scheduler, scheduler.recv_from_tokenizer, scheduler.recv_from_rpc]
    contexts = {socket.context for socket in [*outputs, *requests]}
    try:
        assert all((socket in ipc._routes) is selected for socket in outputs)
        assert all(socket not in ipc._routes for socket in requests)
        assert all(
            socket.getsockopt(zmq.RCVHWM if socket.getsockopt(zmq.TYPE) == zmq.PULL else zmq.SNDHWM)
            == (3 if selected else 0)
            for socket in outputs
        )
        assert tokenizer.send_to_scheduler.getsockopt(zmq.SNDHWM) == 0
    finally:
        for socket in outputs:
            ipc.close_output_socket(socket)
        for socket in [*outputs, *requests]:
            socket.close(linger=0)
        for context in contexts:
            context.term()
