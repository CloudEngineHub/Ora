"""A backend's text top-k limit in the hello message.

A backend that samples text from a bounded top-k says so in the hello (``text_top_k_max``), as a bounded action
temperature is said (``action_temperature_max``); the playground clamps what it sends to both
(``static/protocol.js``: ``decodeValues``). A backend that does not define the limit has none.
"""

import asyncio

import msgpack
import pytest
import websockets

from ora.inference.streaming import StreamingInferenceServer, StreamingServerCfg
from ora.robot.protocol import MessageType, ProtocolError, make_message

pytestmark = pytest.mark.cpu


class _Backend:
    supports_chat_attachments = False
    action_temperature_max = None

    def __init__(self, limit="absent"):
        if limit != "absent":
            self.text_top_k_max = limit


@pytest.mark.parametrize("limit, sent", [("absent", None), (None, None), (64, 64)])
def test_hello_carries_a_backends_text_top_k_limit(limit, sent):
    config = StreamingServerCfg(
        checkpoint_sha256="0" * 64, config_sha256="1" * 64, camera_keys=("camera",), camera_shapes=((2, 2, 3),),
        state_dim=1, action_space_id="space", action_horizon=1, action_dim=1, replan_stride=1,
        action_start_offset_steps=0, max_context_tokens=64, host="127.0.0.1", port=0,
    )  # fmt: skip

    async def hello():
        streaming = StreamingInferenceServer(_Backend(limit), config)
        async with websockets.serve(streaming._handle_client, "127.0.0.1", 0) as listening:
            port = listening.sockets[0].getsockname()[1]
            async with websockets.connect(f"ws://127.0.0.1:{port}/") as client:
                return msgpack.unpackb(await client.recv(), raw=False)

    message = asyncio.run(hello())
    assert message["type"] == "server_hello"
    assert message["text_top_k_max"] == sent


@pytest.mark.parametrize("value", [0, -1, 2.5, True, "64"])
def test_hello_refuses_a_limit_that_is_not_a_positive_integer(value):
    fields = dict(checkpoint_sha256="0", config_sha256="1", camera_keys=["camera"], camera_shapes=[[2, 2, 3]],
                  state_dim=1, action_space_id="space", action_horizon=1, action_dim=1, replan_stride=1,
                  action_start_offset_steps=0, max_context_tokens=64)  # fmt: skip
    assert make_message(MessageType.SERVER_HELLO, "server", **fields, text_top_k_max=64)["text_top_k_max"] == 64
    with pytest.raises(ProtocolError, match="text_top_k_max"):
        make_message(MessageType.SERVER_HELLO, "server", **fields, text_top_k_max=value)


def test_a_backend_without_the_limit_is_still_a_streaming_backend():
    """The limit is optional, like the other capabilities the server reads with ``getattr``: the backends that do
    not define it keep satisfying the protocol."""
    from ora.inference.streaming.backend import StreamingBackend

    class Plain:
        supports_chat_attachments = False
        action_temperature_max = None

        async def open_session(self, context): ...

    assert isinstance(Plain(), StreamingBackend)
