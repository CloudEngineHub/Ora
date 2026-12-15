"""CPU checks for native buffers, bounded sends and the pinned output paths."""

import ast
import asyncio
import gc
import pickle
import threading
from array import array
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
import zmq
import zmq.asyncio
from sglang.srt.managers.one_model_output_ipc_codec import (
    BUFFER_FORMAT,
    VISUAL_ABI,
    VISUAL_KEY,
    BoundedSender,
    OutputRoute,
    VisualCodec,
)


@contextmanager
def sockets():
    context = zmq.Context()
    tx, rx = context.socket(zmq.PUSH), context.socket(zmq.PULL)
    address = f"inproc://output-{uuid4()}"
    rx.bind(address)
    tx.connect(address)
    try:
        yield tx, rx
    finally:
        tx.close(linger=0)
        rx.close(linger=0)
        context.term()


def raw_values(obj):
    return [payload["data"] for row in obj.customized_info[VISUAL_KEY] for payload in row]


def assert_semantics(received, expected):
    for name in (
        "rids",
        "http_worker_ipcs",
        "output_ids",
        "finished_reasons",
        "prompt_tokens",
        "completion_tokens",
        "cached_tokens",
        "output_token_logprobs_val",
        "output_token_logprobs_idx",
        "input_token_logprobs_val",
        "input_token_logprobs_idx",
        "customized_info",
    ):
        assert getattr(received, name) == getattr(expected, name), name
    assert all(type(raw) is bytes for raw in raw_values(received))


def test_plain_bytes_are_not_automatically_out_of_band():
    obj = make_output()
    buffers = []
    serialized = pickle.dumps(obj, protocol=5, buffer_callback=buffers.append)
    assert buffers == []
    assert len(serialized) > len(raw_values(obj)[0])


def test_native_pickle_buffers_preserve_exact_bits_and_original_ownership():
    obj = make_output(visual_count=2)
    original_info = obj.customized_info
    original_raw = raw_values(obj)
    codec = VisualCodec()
    parts = codec.serialize(obj)
    assert len(parts) == 3
    assert len(parts[0]) < 20_000
    assert obj.customized_info is original_info
    for part, raw in zip(parts[1:], original_raw, strict=True):
        assert part.obj is raw
        assert part.readonly
    restored = codec.deserialize(parts)
    assert_semantics(restored, obj)
    assert all(a is not b for a, b in zip(raw_values(restored), original_raw, strict=True))
    del parts
    gc.collect()
    assert_semantics(restored, obj)


def test_shared_raw_allocation_has_one_buffer():
    obj = make_output(visual_count=2)
    rows = obj.customized_info[VISUAL_KEY]
    rows[1][0]["data"] = rows[0][0]["data"]
    codec = VisualCodec()
    parts = codec.serialize(obj)
    assert len(parts) == 2
    restored = codec.deserialize(parts)
    assert raw_values(restored)[0] is raw_values(restored)[1]
    assert_semantics(restored, obj)


def test_every_bf16_bit_pattern_survives_real_socket_and_closed_context():
    raw = array("H", range(65536)).tobytes()
    original = make_output(raw_size=len(raw))
    original.customized_info[VISUAL_KEY][0][0]["data"] = raw
    with sockets() as (tx, rx):
        sender = OutputRoute(tx, response_format=BUFFER_FORMAT)
        sender.send(original)
        restored = OutputRoute(rx, response_format=BUFFER_FORMAT).recv()
        sender.drain()
    assert raw_values(restored) == [raw]
    assert raw_values(restored)[0] is not raw
    assert type(raw_values(restored)[0]) is bytes


def test_v1_and_unrelated_bytes_stay_in_band():
    obj = make_output(raw_size=8)
    payload = obj.customized_info[VISUAL_KEY][0][0]
    payload.update(capture_abi="qwen35-actor-postcast-image-v1", data="unchanged-base64")
    obj.customized_info["unrelated_bytes"] = b"preserve me"
    codec = VisualCodec()
    parts = codec.serialize(obj)
    assert len(parts) == 1
    assert codec.deserialize(parts).customized_info == obj.customized_info


def test_existing_array_reducer_stays_in_band():
    np = pytest.importorskip("numpy")
    obj = make_output(raw_size=16)
    obj.customized_info["likelihood_array"] = np.array([-0.0, -0.125, -3.0], dtype=np.float32)
    codec = VisualCodec()
    parts = codec.serialize(obj)
    assert len(parts) == 2
    actual = codec.deserialize(parts).customized_info["likelihood_array"]
    assert actual.dtype == obj.customized_info["likelihood_array"].dtype
    assert actual.tobytes() == obj.customized_info["likelihood_array"].tobytes()


@pytest.mark.parametrize("data", [bytearray(b"\x00\x80"), memoryview(b"\x00\x80")])
def test_mutable_or_borrowed_visual_is_rejected(data):
    obj = make_output(raw_size=2)
    obj.customized_info[VISUAL_KEY][0][0]["data"] = data
    with pytest.raises(TypeError, match="immutable bytes"):
        VisualCodec().serialize(obj)


def test_missing_extra_and_corrupt_frames():
    codec = VisualCodec()
    parts = codec.serialize(make_output(raw_size=16))
    with pytest.raises(pickle.UnpicklingError, match="out-of-band"):
        codec.deserialize(parts[:1])
    with pytest.raises(ValueError, match="unused"):
        codec.deserialize([*parts, b"extra"])
    with pytest.raises(pickle.UnpicklingError):
        codec.deserialize([b"broken", parts[1]])
    with pytest.raises((pickle.UnpicklingError, EOFError)):
        codec.deserialize([parts[0][:-10], parts[1]])


def test_native_pickle_does_not_validate_bf16_geometry():
    codec = VisualCodec()
    parts = codec.serialize(make_output(raw_size=16))
    # This transport preserves bytes. The existing visual decoder owns geometry
    # validation, and must reject this short payload before tensor admission.
    restored = codec.deserialize([parts[0], b"short"])
    assert raw_values(restored) == [b"short"]


def test_message_limits():
    obj = make_output(visual_count=2, raw_size=4096)
    with pytest.raises(ValueError, match="byte limit"):
        VisualCodec(max_message_bytes=1024).serialize(obj)
    with pytest.raises(ValueError, match="frame count"):
        VisualCodec(max_frames=2).serialize(obj)
    with pytest.raises(ValueError, match="frame count"):
        VisualCodec().deserialize([])


@pytest.mark.parametrize("via_detokenizer", [False, True])
@pytest.mark.parametrize("mode", ["pickle", BUFFER_FORMAT])
def test_real_zmq_roundtrip_and_pinned_detokenizer_forwarding(via_detokenizer, mode):
    original = make_output(visual_count=2)
    with sockets() as (tx, rx):
        sender = OutputRoute(tx, response_format=mode)
        receiver = OutputRoute(rx, response_format=mode)
        for sequence in range(3):
            original.output_ids[0][-1] = sequence
            sender.send(original)
            received = receiver.recv()
            assert_semantics(received, original)
        sender.drain()
    if via_detokenizer:
        forwarded = forward_through_pinned_detokenizer(received)
        assert forwarded.customized_info is received.customized_info
        with sockets() as (tx, rx):
            sender = OutputRoute(tx, response_format=mode)
            sender.send(forwarded)
            received = OutputRoute(rx, response_format=mode).recv()
            sender.drain()
        assert_semantics(received, original)
        assert received.output_strs == ["fixed decoded text"] * 2
    gc.collect()
    assert_semantics(received, original)


def test_legacy_default_uses_existing_single_frame_receiver():
    original = make_output()
    with sockets() as (tx, rx):
        OutputRoute(tx).send(original)
        restored = rx.recv_pyobj()
        assert not rx.getsockopt(zmq.RCVMORE)
        assert_semantics(restored, original)


def test_opted_in_receiver_accepts_legacy_control_and_token_messages():
    with sockets() as (tx, rx):
        tx.send_pyobj({"control": "kept"}, protocol=pickle.HIGHEST_PROTOCOL)
        assert OutputRoute(rx, response_format=BUFFER_FORMAT).recv() == {"control": "kept"}


def test_old_receiver_cannot_consume_visual_multipart():
    with sockets() as (tx, rx):
        sender = OutputRoute(tx, response_format=BUFFER_FORMAT)
        sender.send(make_output())
        with pytest.raises(pickle.UnpicklingError, match="out-of-band"):
            rx.recv_pyobj()
        assert rx.getsockopt(zmq.RCVMORE)
        rx.recv()
        sender.drain()


def test_aggregate_tracks_large_first_frame_when_small_last_frame_is_copied():
    obj = make_output(visual_count=2)
    obj.customized_info[VISUAL_KEY][1][0]["data"] = b"\x00\x80"
    with sockets() as (tx, rx):
        sender = BoundedSender(tx, VisualCodec())
        sender.send(obj)
        assert len(sender.pending) == 1
        assert not sender.pending[0].tracker.done
        frames = rx.recv_multipart(copy=False)
        assert len(frames) == 3
        del frames
        sender.drain()
        assert sender.pending_bytes == 0


def test_pending_bytes_bound_blocks_before_second_message():
    codec = VisualCodec(max_message_bytes=1 << 20)
    with sockets() as (tx, rx):
        sender = BoundedSender(tx, codec, max_pending_bytes=1 << 20, wait_timeout_s=0.02)
        first = make_output(raw_size=600_000)
        sender.send(first)
        with pytest.raises(zmq.NotDone):
            sender.send(first)
        assert sender.peak_pending_bytes <= 1 << 20
        restored = codec.deserialize(rx.recv_multipart(copy=False))
        assert_semantics(restored, first)
        sender.drain()
        assert not rx.poll(timeout=0)


def test_abort_shutdown_releases_unconsumed_zero_copy_messages():
    with sockets() as (tx, _):
        sender = BoundedSender(tx, VisualCodec())
        sender.send(make_output())
        assert sender.pending_bytes > 0
    sender.drain()
    assert sender.pending_bytes == 0


def test_drain_timeout_closes_socket_and_reports_failure():
    with sockets() as (tx, _):
        sender = BoundedSender(tx, VisualCodec(), wait_timeout_s=0.02)
        sender.send(make_output())
        with pytest.raises(zmq.NotDone):
            sender.drain()
        assert tx.closed
        assert sender.failed


def test_send_failure_poisoned_sender_and_no_silent_fallback():
    context = zmq.Context()
    tx = context.socket(zmq.PUSH)
    tx.setsockopt(zmq.IMMEDIATE, 1)
    tx.setsockopt(zmq.SNDTIMEO, 0)
    try:
        sender = BoundedSender(tx, VisualCodec(), send_timeout_ms=20)
        assert tx.getsockopt(zmq.SNDTIMEO) == 20
        with pytest.raises(zmq.Again):
            sender.send(make_output(raw_size=16))
        assert sender.failed
        assert tx.closed
        with pytest.raises(RuntimeError, match="replacement"):
            sender.send(make_output(raw_size=16))
    finally:
        tx.close(linger=0)
        context.term()


def test_cross_thread_send_is_rejected_before_socket_use():
    errors = []
    with sockets() as (tx, _):
        sender = BoundedSender(tx, VisualCodec())

        def send():
            try:
                sender.send(None)
            except RuntimeError as error:
                errors.append(str(error))

        worker = threading.Thread(target=send)
        worker.start()
        worker.join()
        assert errors == ["An IPC socket must stay on its owning thread."]


def test_async_receiver_cancellation_and_followup_message():
    async def run():
        context = zmq.asyncio.Context()
        tx, rx = context.socket(zmq.PUSH), context.socket(zmq.PULL)
        endpoint = f"inproc://async-output-{uuid4()}"
        rx.bind(endpoint)
        tx.connect(endpoint)
        try:
            receiver = OutputRoute(rx, response_format=BUFFER_FORMAT)
            task = asyncio.create_task(receiver.recv_async())
            await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            original = make_output()
            parts = VisualCodec().serialize(original)
            await tx.send_multipart(parts, copy=True)
            restored = await asyncio.wait_for(receiver.recv_async(), timeout=3)
            assert_semantics(restored, original)
        finally:
            tx.close(linger=0)
            rx.close(linger=0)
            context.term()

    asyncio.run(run())


@pytest.mark.parametrize("kwargs", [{"tokenizer_worker_num": 2}, {"detokenizer_worker_num": 2}])
def test_unsupported_routes_fail_only_when_explicitly_enabled(kwargs):
    with sockets() as (tx, _):
        OutputRoute(tx, **kwargs)
        with pytest.raises(ValueError, match="one tokenizer"):
            OutputRoute(tx, response_format=BUFFER_FORMAT, **kwargs)


@pytest.mark.parametrize("mode", ["pickle", BUFFER_FORMAT])
def test_msgpack_requires_untouched_stock_hooks(mode):
    with sockets() as (tx, _):
        with pytest.raises(ValueError, match="stock msgpack"):
            OutputRoute(tx, response_format=mode, use_pickle_ipc=False)


@pytest.mark.parametrize("option", [zmq.SNDHWM, zmq.RCVHWM])
def test_unbounded_native_queues_rejected_for_candidate(option):
    context = zmq.Context()
    socket = context.socket(zmq.PUSH)
    socket.setsockopt(option, 0)
    try:
        OutputRoute(socket)
        with pytest.raises(ValueError, match="finite output"):
            OutputRoute(socket, response_format=BUFFER_FORMAT)
    finally:
        socket.close(linger=0)
        context.term()


def output_types():
    from sglang.srt.managers.io_struct import BatchStrOutput, BatchTokenIDOutput

    return BatchTokenIDOutput, BatchStrOutput


def detokenizer_source():
    import sglang

    return Path(sglang.__file__).parent / "srt/managers/detokenizer_manager.py"


def make_output(*, visual_count: int = 1, raw_size: int = 426 * 4096 * 2, sequence: int = 0):
    token_type, _ = output_types()
    # Keep a deterministic arbitrary byte pattern without any float conversion.
    raw = (bytes(range(256)) * ((raw_size + 255) // 256))[:raw_size]
    captures = [
        [
            {
                "capture_abi": VISUAL_ABI,
                "dtype": "bfloat16",
                "shape": [426, 4096] if raw_size == 426 * 4096 * 2 else [1, raw_size // 2],
                "token_indices": list(range(426)),
                "data": bytes(memoryview(raw)),
            }
        ]
        for _ in range(visual_count)
    ]
    if not captures:
        captures = [[]]
    count = len(captures)
    tree = ast.parse(detokenizer_source().read_text())
    method = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "handle_batch_token_id_out"
    )
    required = {
        node.attr: None
        for node in ast.walk(method)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "recv_obj"
    }
    if hasattr(token_type, "__struct_fields__"):
        required.update(dict.fromkeys(token_type.__struct_fields__))
    required.update(
        rids=[f"request-{i}" for i in range(count)],
        http_worker_ipcs=[None] * count,
        output_ids=[array("q", [17, 29, 83, sequence])] * count,
        decode_ids=[array("q", [17, 29, 83, sequence])] * count,
        decoded_texts=["history-prefix"] * count,
        read_offsets=[0] * count,
        skip_special_tokens=[False] * count,
        spaces_between_special_tokens=[False] * count,
        no_stop_trim=[False] * count,
        finished_reasons=[{"type": "stop", "matched": 83}] * count,
        prompt_tokens=[426] * count,
        reasoning_tokens=[0] * count,
        completion_tokens=[4] * count,
        cached_tokens=[128] * count,
        output_token_logprobs_val=[[-0.0, -0.125, -3.0, -0.25]] * count,
        output_token_logprobs_idx=[[17, 29, 83, sequence]] * count,
        input_token_logprobs_val=[[None, -0.25]] * count,
        input_token_logprobs_idx=[[7, 9]] * count,
        customized_info={VISUAL_KEY: captures, "other": [["keep", sequence]] * count},
    )
    return token_type(**required)


@lru_cache(maxsize=1)
def _pinned_detokenizer_forwarder():
    _, string_type = output_types()
    tree = ast.parse(detokenizer_source().read_text())
    method = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "handle_batch_token_id_out"
    )
    method.decorator_list = []
    method.returns = None
    for arg in method.args.args:
        arg.annotation = None
    namespace = {"BatchStrOutput": string_type, "is_beam_search_batch": lambda _: False}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(detokenizer_source()), "exec"), namespace)
    owner = SimpleNamespace(
        output_store_enabled=False,
        _decode_batch_token_id_output=lambda value: ["fixed decoded text"] * len(value.rids),
        _b64_encode_per_request=lambda value: value,
    )
    return namespace["handle_batch_token_id_out"], owner


def forward_through_pinned_detokenizer(obj):
    """Execute the pinned forwarding method without loading a real tokenizer."""
    method, owner = _pinned_detokenizer_forwarder()
    return method(owner, obj)
