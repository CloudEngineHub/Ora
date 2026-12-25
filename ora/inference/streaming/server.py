"""Async WebSocket transport for the streaming session actor."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from http import HTTPStatus
from typing import Any
from urllib.parse import parse_qsl

import numpy as np

from ora.inference.chat_video_sampling import VideoEstimateQuery
from ora.inference.streaming.backend import (
    ActionChunkEvent,
    AutoAdvanceStateEvent,
    ChatStartedEvent,
    DebugEvent,
    EpisodeContext,
    ObservationStatusEvent,
    PrefillAppliedEvent,
    RouteEvent,
    SessionErrorEvent,
    SessionEvent,
    StreamingAssistantPrefill,
    StreamingBackend,
    StreamingChat,
    StreamingObservation,
    TaskDoneEvent,
    TextDeltaEvent,
    TextDoneEvent,
)
from ora.inference.streaming.latency import trace_latency
from ora.inference.streaming.session import EpisodeSessionActor
from ora.robot.protocol import (
    ChatAttachment,
    ChatMessageAssembler,
    MessageType,
    ProtocolError,
    decode_jpeg_rgb,
    make_message,
    pack_message,
    unpack_message,
)

logger = logging.getLogger(__name__)
_STOP_SENDER = object()


@dataclass(frozen=True)
class StreamingServerCfg:
    """Server bind settings and immutable model/wire metadata.

    ``camera_shapes`` is the camera contract. With ``max_image_tokens`` it is the recommended default instead: a
    client may then declare other HWC shapes in ``start_episode`` (fixed for that episode) whose image tokens,
    summed over the cameras, are at most ``max_image_tokens``.
    """

    checkpoint_sha256: str
    config_sha256: str
    camera_keys: tuple[str, ...]
    camera_shapes: tuple[tuple[int, int, int], ...]
    state_dim: int
    action_space_id: str
    action_horizon: int
    action_dim: int
    replan_stride: int
    max_context_tokens: int
    action_start_offset_steps: int = 0
    host: str = "127.0.0.1"
    port: int = 8000
    server_id: str = "ora"
    max_message_size: int = 50 * 1024 * 1024
    max_outgoing_messages: int = 1024
    max_image_tokens: int | None = None

    def __post_init__(self) -> None:
        if not self.checkpoint_sha256 or not self.config_sha256:
            raise ValueError("checkpoint and config identities must be non-empty")
        if not self.camera_keys or len(self.camera_keys) != len(self.camera_shapes):
            raise ValueError("camera_keys and camera_shapes must have the same non-zero length")
        if any(len(shape) != 3 or any(dim <= 0 for dim in shape) for shape in self.camera_shapes):
            raise ValueError("camera_shapes must contain positive HWC shapes")
        if self.state_dim <= 0:
            raise ValueError("state_dim must be positive")
        if not self.action_space_id:
            raise ValueError("action_space_id must be non-empty")
        if self.action_horizon <= 0 or self.action_dim <= 0 or self.replan_stride <= 0 or self.max_context_tokens <= 0:
            raise ValueError("action_horizon, action_dim, replan_stride, and max_context_tokens must be positive")
        if (
            type(self.action_start_offset_steps) is not int
            or self.action_start_offset_steps < 0
            or self.action_start_offset_steps > self.action_horizon
        ):
            raise ValueError("action_start_offset_steps must be in [0, action_horizon]")
        if not self.server_id:
            raise ValueError("server_id must be non-empty")
        if self.max_message_size <= 0:
            raise ValueError("max_message_size must be positive")
        if self.max_outgoing_messages <= 0:
            raise ValueError("max_outgoing_messages must be positive")
        if self.max_image_tokens is not None and (type(self.max_image_tokens) is not int or self.max_image_tokens <= 0):
            raise ValueError("max_image_tokens must be a positive integer")


class StreamingInferenceServer:
    """Map shared protocol messages to isolated episode session actors."""

    def __init__(
        self,
        backend: StreamingBackend,
        config: StreamingServerCfg,
        *,
        image_tokens: Callable[[tuple[int, int, int]], int] | None = None,
        warm_cameras: Callable[[tuple[tuple[int, int, int], ...]], Awaitable[None]] | None = None,
    ) -> None:
        """``image_tokens`` counts one image's model tokens (required with ``max_image_tokens``); ``warm_cameras``
        warms the backend at declared shapes before their first episode starts."""
        if config.max_image_tokens is not None:
            if image_tokens is None:
                raise ValueError("max_image_tokens needs an image_tokens counter")
            default_tokens = sum(image_tokens(shape) for shape in config.camera_shapes)
            if default_tokens > config.max_image_tokens:
                raise ValueError(
                    f"the default cameras use {default_tokens} image tokens; max_image_tokens={config.max_image_tokens}"
                )
        self._backend = backend
        self.config = config
        self._image_tokens = image_tokens
        self._warm_cameras = warm_cameras
        self._warm_camera_shapes = {config.camera_shapes}
        self._session_slot = asyncio.BoundedSemaphore(1)

    def serve(self):
        """Return a WebSocket server context manager."""
        import websockets

        return websockets.serve(
            self._handle_client,
            self.config.host,
            self.config.port,
            process_request=self._process_request,
            max_size=self.config.max_message_size,
            compression=None,
            ping_interval=30,
            ping_timeout=600,
        )

    async def _process_request(self, connection, request):
        if request.path == "/health":
            return connection.respond(HTTPStatus.OK, "ok\n")
        path, _, query = request.path.partition("?")
        if path == "/video-estimate":
            estimate = getattr(self._backend, "estimate_chat_video", None)
            if estimate is None:
                return connection.respond(HTTPStatus.NOT_FOUND, "Video estimates are unavailable.\n")
            try:
                params = VideoEstimateQuery.model_validate(
                    dict(parse_qsl(query, strict_parsing=True, max_num_fields=8))
                )
                result = await asyncio.to_thread(estimate, params)
            except ValueError:
                return connection.respond(HTTPStatus.BAD_REQUEST, "Cannot estimate this video with these settings.\n")
            response = connection.respond(HTTPStatus.OK, json.dumps(result))
            del response.headers["Content-Type"]
            response.headers["Content-Type"] = "application/json"
            return response
        return None

    async def run(self) -> None:
        """Serve until cancelled."""
        logger.info("Starting streaming inference server on ws://%s:%d", self.config.host, self.config.port)
        async with self.serve():
            await asyncio.Future()

    async def _handle_client(self, websocket) -> None:
        async with self._session_slot:
            await self._handle_admitted_client(websocket)

    async def _handle_admitted_client(self, websocket) -> None:
        from websockets.exceptions import ConnectionClosed

        outgoing: asyncio.Queue[dict[str, Any] | object] = asyncio.Queue(maxsize=self.config.max_outgoing_messages)
        sender = asyncio.create_task(self._send_messages(websocket, outgoing), name="streaming-websocket-sender")
        actor: EpisodeSessionActor | None = None
        context: EpisodeContext | None = None
        camera_shapes = self.config.camera_shapes
        close_tasks: set[asyncio.Task[None]] = set()
        normal_close = False
        chat_upload = ChatMessageAssembler()

        async def enqueue(message: dict[str, Any]) -> None:
            await outgoing.put(message)

        async def on_event(event: SessionEvent) -> None:
            if context is None:
                raise RuntimeError("session event emitted before episode start")
            if isinstance(event, DebugEvent) and not context.debug_fields:
                return
            if isinstance(event, ActionChunkEvent):
                trace_latency("action_enqueue_started", context.session_id, event.observation_seq)
            await enqueue(self._event_message(context, event))
            if isinstance(event, (SessionErrorEvent, TaskDoneEvent)):
                task = asyncio.create_task(
                    self._close_after_flush(
                        websocket,
                        outgoing,
                        sender,
                        task_done=isinstance(event, TaskDoneEvent),
                    ),
                    name="streaming-websocket-terminal-close",
                )
                close_tasks.add(task)
                task.add_done_callback(close_tasks.discard)

        await enqueue(
            make_message(
                MessageType.SERVER_HELLO,
                self.config.server_id,
                checkpoint_sha256=self.config.checkpoint_sha256,
                config_sha256=self.config.config_sha256,
                camera_keys=list(self.config.camera_keys),
                camera_shapes=[list(shape) for shape in self.config.camera_shapes],
                **({} if self.config.max_image_tokens is None else {"max_image_tokens": self.config.max_image_tokens}),
                state_dim=self.config.state_dim,
                action_space_id=self.config.action_space_id,
                action_horizon=self.config.action_horizon,
                action_dim=self.config.action_dim,
                replan_stride=self.config.replan_stride,
                action_start_offset_steps=self.config.action_start_offset_steps,
                max_context_tokens=self.config.max_context_tokens,
                action_turn_override=bool(getattr(self._backend, "supports_action_turn_override", False)),
                proprioception_options=bool(getattr(self._backend, "supports_proprioception_options", False)),
                decode_options_override=bool(getattr(self._backend, "supports_decode_options_override", False)),
                chat_reasoning_override=bool(getattr(self._backend, "supports_chat_reasoning_override", False)),
                chat_attachments=self._backend.supports_chat_attachments,
                chat_attachment_chunks=self._backend.supports_chat_attachments,
                chat_video_sampling=(
                    self._backend.supports_chat_attachments
                    and bool(getattr(self._backend, "supports_chat_video_sampling", False))
                ),
                assistant_prefill=bool(getattr(self._backend, "supports_assistant_prefill", False)),
                chat_attachments_with_observation=(
                    self._backend.supports_chat_attachments
                    and bool(getattr(self._backend, "supports_chat_attachments_with_observation", False))
                ),
                action_temperature_max=self._backend.action_temperature_max,
                # Optional, like the capabilities above: the largest text top-k a backend samples with at a
                # temperature (it serves 1 to this value and refuses 0, no top-k). Not defined: no bound.
                text_top_k_max=getattr(self._backend, "text_top_k_max", None),
                debug_fields=True,
                jpeg_observations=True,
            )
        )

        try:
            async for payload in websocket:
                received_ns = time.monotonic_ns()
                if not isinstance(payload, bytes):
                    raise ProtocolError("streaming protocol requires binary MsgPack messages")
                message = unpack_message(payload, max_size=self.config.max_message_size)
                unpacked_ns = time.monotonic_ns()
                message_type = MessageType(message["type"])
                if context is None:
                    if message_type is not MessageType.START_EPISODE:
                        raise ProtocolError("start_episode must be the first client message")
                    if message["action_space_id"] != self.config.action_space_id:
                        raise ProtocolError(
                            f"client action_space_id={message['action_space_id']!r} does not match "
                            f"server action_space_id={self.config.action_space_id!r}"
                        )
                    context = EpisodeContext(
                        session_id=message["session_id"],
                        prompt=message["prompt"],
                        robot_id=message["robot_id"],
                        action_space_id=message["action_space_id"],
                        seed=message.get("seed"),
                        debug_fields=message.get("debug_fields", False),
                    )
                    camera_shapes = await self._episode_camera_shapes(message.get("camera_shapes"))
                    backend_session = await self._backend.open_session(context)
                    actor = EpisodeSessionActor(backend_session, on_event)
                    await enqueue(make_message(MessageType.EPISODE_STARTED, context.session_id))
                    continue

                if message["session_id"] != context.session_id:
                    raise ProtocolError(
                        f"message session_id={message['session_id']!r} does not match active "
                        f"session_id={context.session_id!r}"
                    )
                if actor is None:
                    raise RuntimeError("active episode has no session actor")

                if message_type is MessageType.USER_CHAT_PART and not self._backend.supports_chat_attachments:
                    raise ProtocolError("This backend does not support chat attachments")
                wire_bytes = message["total_bytes"] if message_type is MessageType.USER_CHAT_PART else len(payload)
                message = chat_upload.receive(message)
                if message is None:
                    continue
                if message_type is MessageType.USER_CHAT_PART:
                    unpacked_ns = time.monotonic_ns()
                message_type = MessageType(message["type"])
                if message_type in (MessageType.OBSERVATION, MessageType.USER_CHAT, MessageType.ASSISTANT_PREFILL):
                    observation_message = (
                        message if message_type is MessageType.OBSERVATION else message.get("observation")
                    )
                    observation_seq = (
                        observation_message["observation_seq"] if observation_message is not None else None
                    )
                    trace_latency(
                        "observation_received",
                        message["session_id"],
                        observation_seq,
                        timestamp_ns=received_ns,
                        wire_bytes=wire_bytes,
                        capture_time_ns=observation_message["capture_time_ns"]
                        if observation_message is not None
                        else None,
                    )
                    trace_latency(
                        "unpack_completed",
                        message["session_id"],
                        observation_seq,
                        timestamp_ns=unpacked_ns,
                    )

                if message_type is MessageType.OBSERVATION:
                    observation = self._observation_from_message(message, camera_shapes)
                    await actor.submit(observation, manual=message.get("manual", False))
                elif message_type is MessageType.USER_CHAT:
                    await actor.submit_chat(self._chat_from_message(message, camera_shapes))
                elif message_type is MessageType.ASSISTANT_PREFILL:
                    if not getattr(self._backend, "supports_assistant_prefill", False):
                        raise ProtocolError("This backend does not support assistant prefill")
                    await actor.submit_assistant_prefill(
                        StreamingAssistantPrefill(
                            request_id=message["request_id"],
                            reasoning=message["reasoning"],
                            author=message["author"],
                            observation=self._observation_from_message(message["observation"], camera_shapes),
                        )
                    )
                elif message_type is MessageType.SET_AUTO_ADVANCE:
                    await actor.set_auto_advance(message["enabled"])
                elif message_type is MessageType.RESET_EPISODE:
                    await actor.reset()
                    await enqueue(make_message(MessageType.EPISODE_STARTED, context.session_id, reset=True))
                elif message_type is MessageType.CLOSE_EPISODE:
                    await actor.close()
                    await enqueue(make_message(MessageType.EPISODE_CLOSED, context.session_id))
                    await self._wait_until_sent(outgoing, sender)
                    normal_close = True
                    break
                else:
                    raise ProtocolError(f"unexpected client message type {message_type.value!r}")
        except ConnectionClosed:
            logger.info("Streaming client disconnected")
        except (ProtocolError, TypeError, ValueError, RuntimeError) as exc:
            session_id = context.session_id if context is not None else self.config.server_id
            logger.warning("Streaming protocol error in session %s: %s", session_id, exc, exc_info=True)
            await enqueue(
                make_message(
                    MessageType.ERROR,
                    session_id,
                    code="protocol_error",
                    message=str(exc),
                )
            )
            await self._wait_until_sent(outgoing, sender)
            await websocket.close(code=1002, reason="streaming protocol error")
        finally:
            if actor is not None:
                await actor.close()
            if close_tasks:
                await asyncio.gather(*close_tasks, return_exceptions=True)
            if normal_close and not sender.done():
                await outgoing.put(_STOP_SENDER)
                await sender
            elif not sender.done():
                sender.cancel()
                await asyncio.gather(sender, return_exceptions=True)
            else:
                await asyncio.gather(sender, return_exceptions=True)

    async def _send_messages(self, websocket, outgoing: asyncio.Queue[dict[str, Any] | object]) -> None:
        while True:
            message = await outgoing.get()
            try:
                if message is _STOP_SENDER:
                    return
                payload = pack_message(message)
                is_action = message["type"] == MessageType.ACTION_CHUNK.value
                if is_action:
                    trace_latency("action_send_started", message["session_id"], message["observation_seq"])
                await websocket.send(payload)
                if is_action:
                    trace_latency("action_send_completed", message["session_id"], message["observation_seq"])
            finally:
                outgoing.task_done()

    async def _episode_camera_shapes(self, declared: Any) -> tuple[tuple[int, int, int], ...]:
        """The episode's camera shapes: the contract, or shapes the client declared within the image-token limit."""
        if declared is None:
            return self.config.camera_shapes
        if self.config.max_image_tokens is None:
            raise ProtocolError("this server has a fixed camera contract; start_episode must not declare camera_shapes")
        try:
            shapes = tuple(tuple(int(dim) for dim in shape) for shape in declared)
        except (TypeError, ValueError) as exc:
            raise ProtocolError(f"camera_shapes must be a list of [height, width, 3], got {declared!r}") from exc
        if len(shapes) != len(self.config.camera_keys) or any(
            len(shape) != 3 or shape[0] <= 0 or shape[1] <= 0 or shape[2] != 3 for shape in shapes
        ):
            raise ProtocolError(
                f"camera_shapes must give [height, width, 3] for each of {self.config.camera_keys}, got {declared!r}"
            )
        tokens = sum(self._image_tokens(shape) for shape in shapes)
        if tokens > self.config.max_image_tokens:
            raise ProtocolError(
                f"camera_shapes {shapes} use {tokens} image tokens; this server allows {self.config.max_image_tokens}"
            )
        if shapes != self.config.camera_shapes:
            logger.warning(
                "Episode declares camera shapes %s instead of the default %s: accepted (%d image tokens), but out of "
                "distribution for a policy trained on the default cameras; task success can drop",
                shapes,
                self.config.camera_shapes,
                tokens,
            )
        if shapes not in self._warm_camera_shapes and self._warm_cameras is not None:
            logger.info("Warming the backend at camera shapes %s (%d image tokens)", shapes, tokens)
            await self._warm_cameras(shapes)
        self._warm_camera_shapes.add(shapes)
        return shapes

    def _chat_from_message(
        self, message: dict[str, Any], camera_shapes: tuple[tuple[int, int, int], ...] | None = None
    ) -> StreamingChat:
        observation = message.get("observation")
        attachment = message.get("attachment")
        enable_thinking = message.get("enable_thinking", True)
        if not enable_thinking and not getattr(self._backend, "supports_chat_reasoning_override", False):
            raise ProtocolError("This backend does not support disabling reasoning for a reply")
        if (observation is None or attachment is not None) and not self._backend.supports_chat_attachments:
            raise ProtocolError("This backend does not support chat attachments or chat without an observation")
        if (
            observation is not None
            and attachment is not None
            and not getattr(self._backend, "supports_chat_attachments_with_observation", False)
        ):
            raise ProtocolError("This backend does not support attachments with a robot observation")
        if any(message.get(name) is not None for name in ("text_temperature", "text_top_k")) and not getattr(
            self._backend, "supports_decode_options_override", False
        ):
            raise ProtocolError("This backend does not support decode-option overrides")
        media = ChatAttachment(**attachment) if attachment is not None else None
        if (
            media is not None
            and media.sampling_options()
            and not getattr(self._backend, "supports_chat_video_sampling", False)
        ):
            raise ProtocolError("This backend does not support video sampling controls")
        return StreamingChat(
            text=message["text"],
            observation=self._observation_from_message(observation, camera_shapes) if observation is not None else None,
            attachment=media,
            enable_thinking=enable_thinking,
            text_temperature=message.get("text_temperature"),
            text_top_k=message.get("text_top_k"),
        )

    def _observation_from_message(
        self, message: dict[str, Any], camera_shapes: tuple[tuple[int, int, int], ...] | None = None
    ) -> StreamingObservation:
        if message.get("minimum_action_turns") is not None and not getattr(
            self._backend, "supports_action_turn_override", False
        ):
            raise ProtocolError("This backend does not support action-turn overrides")
        decode_options = (
            "temperature",
            "top_k",
            "text_temperature",
            "text_top_k",
            "action_temperature",
            "action_top_k",
        )
        if any(message.get(name) is not None for name in decode_options) and not getattr(
            self._backend, "supports_decode_options_override", False
        ):
            raise ProtocolError("This backend does not support decode-option overrides")
        if (
            not message.get("proprioception_enabled", True) or message.get("proprioception_noise", False)
        ) and not getattr(self._backend, "supports_proprioception_options", False):
            raise ProtocolError("This backend does not support proprioception options")
        images = tuple(message["images"])
        if len(images) != len(self.config.camera_keys):
            raise ProtocolError(f"observation has {len(images)} images; expected {len(self.config.camera_keys)}")
        shapes = self.config.camera_shapes if camera_shapes is None else camera_shapes
        if message.get("image_encoding") == "jpeg":
            if sum(h * w * channels for h, w, channels in shapes) > self.config.max_message_size:
                raise ProtocolError("decoded JPEG observations exceed the message size limit")
            decode_start_ns = time.monotonic_ns()
            images = tuple(decode_jpeg_rgb(image, shape) for image, shape in zip(images, shapes, strict=True))
            trace_latency(
                "jpeg_decode_completed",
                message["session_id"],
                message["observation_seq"],
                decode_ms=(time.monotonic_ns() - decode_start_ns) / 1e6,
            )
        for camera_key, image, expected_shape in zip(
            self.config.camera_keys,
            images,
            shapes,
            strict=True,
        ):
            if image.shape != expected_shape:
                raise ProtocolError(f"camera {camera_key!r} has shape {image.shape}; expected {expected_shape}")
        state = message["state"]
        if state.shape != (self.config.state_dim,):
            raise ProtocolError(f"state has shape {state.shape}; expected ({self.config.state_dim},)")
        return StreamingObservation(
            observation_seq=message["observation_seq"],
            capture_time_ns=message["capture_time_ns"],
            deadline_budget_ms=float(message["deadline_budget_ms"]),
            images=images,
            state=state,
            minimum_action_turns=message.get("minimum_action_turns"),
            text_temperature=message.get("text_temperature"),
            text_top_k=message.get("text_top_k"),
            action_temperature=message.get("action_temperature"),
            action_top_k=message.get("action_top_k"),
            temperature=message.get("temperature"),
            top_k=message.get("top_k"),
            proprioception_enabled=message.get("proprioception_enabled", True),
            proprioception_noise=message.get("proprioception_noise", False),
        )

    async def _close_after_flush(
        self, websocket, outgoing, sender: asyncio.Task[None], *, task_done: bool = False
    ) -> None:
        try:
            await self._wait_until_sent(outgoing, sender)
        finally:
            await websocket.close(
                code=1000 if task_done else 1011,
                reason="task complete" if task_done else "streaming backend error",
            )

    @staticmethod
    async def _wait_until_sent(outgoing: asyncio.Queue, sender: asyncio.Task[None]) -> None:
        drained = asyncio.create_task(outgoing.join())
        done, _pending = await asyncio.wait({drained, sender}, return_when=asyncio.FIRST_COMPLETED)
        if sender in done:
            drained.cancel()
            await asyncio.gather(drained, return_exceptions=True)
            await sender
            return
        await drained

    def _event_message(self, context: EpisodeContext, event: SessionEvent) -> dict[str, Any]:
        if isinstance(event, DebugEvent):
            return make_message(
                MessageType.DEBUG,
                context.session_id,
                turn_id=event.turn_id,
                observation_seq=event.observation_seq,
                fields=event.fields,
            )
        if isinstance(event, AutoAdvanceStateEvent):
            return make_message(MessageType.AUTO_ADVANCE_STATE, context.session_id, enabled=event.enabled)
        if isinstance(event, ChatStartedEvent):
            return make_message(
                MessageType.CHAT_STARTED,
                context.session_id,
                turn_id=event.turn_id,
                observation_seq=event.observation_seq,
                text=event.text,
            )
        if isinstance(event, PrefillAppliedEvent):
            return make_message(
                MessageType.PREFILL_APPLIED,
                context.session_id,
                request_id=event.request_id,
                turn_id=event.turn_id,
                observation_seq=event.observation_seq,
                reasoning=event.reasoning,
                author=event.author,
                source="external",
                token_ids=list(event.token_ids),
            )
        if isinstance(event, TaskDoneEvent):
            return make_message(
                MessageType.EPISODE_CLOSED,
                context.session_id,
                reason="task_done",
                turn_id=event.turn_id,
                observation_seq=event.observation_seq,
                token_id=event.token_id,
            )
        if isinstance(event, ObservationStatusEvent):
            return make_message(
                MessageType.OBSERVATION_STATUS,
                context.session_id,
                observation_seq=event.observation_seq,
                status=event.status.value,
            )
        if isinstance(event, RouteEvent):
            return make_message(
                MessageType.ROUTE,
                context.session_id,
                turn_id=event.turn_id,
                observation_seq=event.observation_seq,
                route=event.route.value,
            )
        if isinstance(event, TextDeltaEvent):
            return make_message(
                MessageType.TEXT_DELTA,
                context.session_id,
                turn_id=event.turn_id,
                observation_seq=event.observation_seq,
                token_ids=list(event.token_ids),
                text=event.text,
            )
        if isinstance(event, TextDoneEvent):
            return make_message(
                MessageType.TEXT_DONE,
                context.session_id,
                turn_id=event.turn_id,
                observation_seq=event.observation_seq,
            )
        if isinstance(event, ActionChunkEvent):
            expected_shape = (self.config.action_horizon, self.config.action_dim)
            if event.actions.shape != expected_shape:
                raise ValueError(f"action chunk has shape {event.actions.shape}; expected {expected_shape}")
            if not np.isfinite(event.actions).all():
                raise ValueError("action chunk must contain only finite values")
            return make_message(
                MessageType.ACTION_CHUNK,
                context.session_id,
                turn_id=event.turn_id,
                observation_seq=event.observation_seq,
                capture_time_ns=event.capture_time_ns,
                action_space_id=context.action_space_id,
                actions=event.actions,
                token_ids=list(event.token_ids),
                timing=dict(event.timing),
            )
        if isinstance(event, SessionErrorEvent):
            return make_message(
                MessageType.ERROR,
                context.session_id,
                code=event.code,
                message=event.message,
            )
        raise TypeError(f"unsupported session event {type(event).__name__}")


__all__ = ["StreamingInferenceServer", "StreamingServerCfg"]
