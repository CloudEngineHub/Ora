"""Robot and model messages for version 6 of the MsgPack streaming protocol."""

from __future__ import annotations

import math
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from io import BytesIO
from math import isfinite
from typing import Any, Literal, TypeAlias

import numpy as np

CHAT_ATTACHMENT_MAX_BYTES = 100_000_000


class ActionSinkState(IntEnum):
    """Safety state published beside model-native action chunks."""

    FRESH = 0
    HOLD = 1
    DISENGAGED = 2
    PAUSED = 3
    RESETTING = 4


@dataclass(frozen=True)
class ChatAttachment:
    """One uploaded media file, passed unchanged to the inference server."""

    kind: Literal["image", "video"]
    name: str
    data: bytes
    max_fps: float | None = None
    max_resolution: tuple[int, int] | None = None  # (width, height)
    preview_id: str | None = None

    def sampling_options(self) -> dict[str, Any]:
        """Optional wire fields; Auto preserves the original attachment format."""
        options = {}
        if self.max_fps is not None:
            options["max_fps"] = self.max_fps
        if self.max_resolution is not None:
            options["max_resolution"] = list(self.max_resolution)
        return options

    def __post_init__(self) -> None:
        if type(self.kind) is not str or self.kind not in ("image", "video"):
            raise ValueError("attachment kind must be image or video")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("attachment name must be non-empty")
        if type(self.data) is not bytes or not self.data:
            raise ValueError("attachment data must be non-empty bytes")
        if len(self.data) > CHAT_ATTACHMENT_MAX_BYTES:
            raise ValueError("attachment exceeds the 100 MB limit")
        if self.preview_id is not None and (
            self.kind != "video"
            or not isinstance(self.preview_id, str)
            or not re.fullmatch(r"[0-9a-f]{32}", self.preview_id)
        ):
            raise ValueError("preview_id must be a random 32-digit hexadecimal video identifier")
        if self.kind != "video" and (self.max_fps is not None or self.max_resolution is not None):
            raise ValueError("sampling options require a video attachment")
        if self.max_fps is not None and (
            type(self.max_fps) not in (int, float) or not math.isfinite(self.max_fps) or self.max_fps <= 0
        ):
            raise ValueError("max_fps must be a positive finite number")
        if self.max_resolution is not None:
            size = self.max_resolution
            if not isinstance(size, (tuple, list)) or len(size) != 2 or any(type(v) is not int or v <= 0 for v in size):
                raise ValueError("max_resolution must contain positive integer width and height")
            object.__setattr__(self, "max_resolution", tuple(size))


@dataclass(frozen=True)
class ObservationFrame:
    """One coherent, sequence-tagged robot observation.

    ``local_context`` belongs to the capture source. The bridge retains it
    with in-flight frames and replays, and excludes it from wire messages
    and recording notifications.
    """

    observation_seq: int
    capture_time_ns: int
    images: Sequence[np.ndarray]
    state: np.ndarray
    camera_capture_time_ns: Sequence[int] | None = None
    local_context: object | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if type(self.observation_seq) is not int or self.observation_seq < 0:
            raise ValueError("observation_seq must be a non-negative integer")
        if type(self.capture_time_ns) is not int or self.capture_time_ns < 0:
            raise ValueError("capture_time_ns must be a non-negative integer")

        images = tuple(self.images)
        if not images:
            raise ValueError("images must contain at least one camera frame")
        if any(not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 for image in images):
            raise ValueError("every image must be an HWC uint8 ndarray")
        if not isinstance(self.state, np.ndarray) or self.state.dtype != np.float32 or self.state.ndim != 1:
            raise ValueError("state must be a one-dimensional float32 ndarray")

        capture_times = self.camera_capture_time_ns
        if capture_times is None:
            capture_times = (self.capture_time_ns,) * len(images)
        else:
            capture_times = tuple(capture_times)
        if len(capture_times) != len(images):
            raise ValueError("camera capture timestamps must match the image count")
        if any(type(timestamp) is not int or timestamp < 0 for timestamp in capture_times):
            raise ValueError("camera capture timestamps must be non-negative integers")

        object.__setattr__(self, "images", images)
        object.__setattr__(self, "camera_capture_time_ns", capture_times)


@dataclass(frozen=True)
class ActionChunk:
    """One validated model-native action result."""

    turn_id: int | str
    observation_seq: int
    capture_time_ns: int
    action_space_id: str
    actions: np.ndarray
    timing: Mapping[str, Any]
    observation_state: np.ndarray | None = None

    def __post_init__(self) -> None:
        if type(self.observation_seq) is not int or self.observation_seq < 0:
            raise ValueError("observation_seq must be a non-negative integer")
        if type(self.capture_time_ns) is not int or self.capture_time_ns < 0:
            raise ValueError("capture_time_ns must be a non-negative integer")
        if not isinstance(self.action_space_id, str) or not self.action_space_id:
            raise ValueError("action_space_id must be non-empty")
        if not isinstance(self.actions, np.ndarray) or self.actions.dtype != np.float32 or self.actions.ndim != 2:
            raise ValueError("actions must be a two-dimensional float32 ndarray")
        if not np.isfinite(self.actions).all():
            raise ValueError("actions must contain only finite values")
        if not isinstance(self.timing, Mapping):
            raise ValueError("timing must be a mapping")
        if self.observation_state is not None:
            if (
                not isinstance(self.observation_state, np.ndarray)
                or self.observation_state.dtype != np.float32
                or self.observation_state.ndim != 1
            ):
                raise ValueError("observation_state must be a one-dimensional float32 ndarray")
            if not np.isfinite(self.observation_state).all():
                raise ValueError("observation_state must contain only finite values")


def shared_timestamp_identity_ns(capture_time_ns: int) -> int:
    """Return the exact identity recoverable from a float64 shared timestamp."""
    if type(capture_time_ns) is not int or capture_time_ns <= 0:
        raise ValueError("capture_time_ns must be a positive integer")
    return int(round((capture_time_ns / 1_000_000_000) * 1_000_000_000))


@dataclass(frozen=True)
class ExecutionProgress:
    """Executor progress for one immutable action chunk."""

    chunk_capture_time_ns: int
    rows_completed: int
    row_count: int
    action_start_offset_steps: int

    def __post_init__(self) -> None:
        if type(self.chunk_capture_time_ns) is not int or self.chunk_capture_time_ns <= 0:
            raise ValueError("chunk_capture_time_ns must be a positive integer")
        if type(self.row_count) is not int or self.row_count <= 0:
            raise ValueError("row_count must be a positive integer")
        if type(self.rows_completed) is not int or not 0 <= self.rows_completed <= self.row_count:
            raise ValueError("rows_completed must be an integer in [0, row_count]")
        if (
            type(self.action_start_offset_steps) is not int
            or self.action_start_offset_steps < 0
            or self.action_start_offset_steps > self.row_count
        ):
            raise ValueError("action_start_offset_steps must be an integer in [0, row_count]")


@dataclass(frozen=True)
class ExecutionTerminal:
    """An executor outcome with the actual number of completed action rows."""

    progress: ExecutionProgress
    reason: str
    details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.progress, ExecutionProgress):
            raise TypeError("progress must be ExecutionProgress")
        if not isinstance(self.reason, str) or not self.reason:
            raise ValueError("reason must be a non-empty string")
        if not isinstance(self.details, Mapping):
            raise TypeError("details must be a mapping")


class ExecutionTerminatedError(RuntimeError):
    """Atomic sink refusal after a physical terminal outcome is committed."""

    def __init__(self, outcome: ExecutionTerminal):
        super().__init__(f"Executor terminated: {outcome.reason}")
        self.outcome = outcome


PROTOCOL_VERSION = 6
GENERATED_TOKEN_COUNT_SEMANTICS = "route-and-stop-v1"
_NDARRAY_MARKER = "__ndarray__"
CHAT_CHUNK_BYTES = 1024 * 1024
# A complete upload may also carry one observation within the 50 MiB wire limit.
CHAT_MESSAGE_MAX_BYTES = CHAT_ATTACHMENT_MAX_BYTES + 50 * 1024 * 1024 + 64 * 1024
ASSISTANT_PREFILL_MAX_CHARACTERS = 16_384

DebugValue: TypeAlias = str | int | float | bool | None
DebugFields: TypeAlias = dict[str, DebugValue]


class ProtocolError(ValueError):
    """Raised when a streaming message violates the wire contract."""


def encode_jpeg_rgb(image: np.ndarray, quality: int = 85) -> bytes:
    """Encode one cropped/zoomed RGB observation as a JPEG."""
    from PIL import Image

    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
        raise ProtocolError("JPEG requires an HWC uint8 RGB image")
    output = BytesIO()
    Image.fromarray(image).save(output, format="JPEG", quality=quality)
    return output.getvalue()


def decode_jpeg_rgb(payload: bytes, expected_shape: tuple[int, ...]) -> np.ndarray:
    """Check the JPEG header against the episode contract before allocating pixels."""
    from PIL import Image

    try:
        with Image.open(BytesIO(payload), formats=("JPEG",)) as image:
            if image.mode != "RGB" or (image.height, image.width, 3) != expected_shape:
                raise ProtocolError(f"JPEG camera dimensions or mode differ from expected {expected_shape} RGB")
            return np.array(image)
    except (OSError, Image.DecompressionBombError) as exc:
        raise ProtocolError("Invalid observation JPEG") from exc


class MessageType(str, Enum):
    """Messages exchanged on one episode-scoped bidirectional stream."""

    SERVER_HELLO = "server_hello"
    START_EPISODE = "start_episode"
    EPISODE_STARTED = "episode_started"
    OBSERVATION = "observation"
    OBSERVATION_STATUS = "observation_status"
    USER_CHAT = "user_chat"
    USER_CHAT_PART = "user_chat_part"
    CHAT_STARTED = "chat_started"
    ASSISTANT_PREFILL = "assistant_prefill"
    PREFILL_APPLIED = "prefill_applied"
    SET_AUTO_ADVANCE = "set_auto_advance"
    AUTO_ADVANCE_STATE = "auto_advance_state"
    ROUTE = "route"
    TEXT_DELTA = "text_delta"
    TEXT_DONE = "text_done"
    ACTION_CHUNK = "action_chunk"
    DEBUG = "debug"
    RESET_EPISODE = "reset_episode"
    CLOSE_EPISODE = "close_episode"
    EPISODE_CLOSED = "episode_closed"
    ERROR = "error"


_REQUIRED_FIELDS: dict[MessageType, frozenset[str]] = {
    MessageType.SERVER_HELLO: frozenset(
        {
            "checkpoint_sha256",
            "config_sha256",
            "camera_keys",
            "camera_shapes",
            "state_dim",
            "action_space_id",
            "action_horizon",
            "action_dim",
            "replan_stride",
            "action_start_offset_steps",
            "max_context_tokens",
        }
    ),
    MessageType.START_EPISODE: frozenset({"prompt", "robot_id", "action_space_id"}),
    MessageType.EPISODE_STARTED: frozenset(),
    MessageType.OBSERVATION: frozenset(
        {
            "observation_seq",
            "capture_time_ns",
            "deadline_budget_ms",
            "images",
            "state",
        }
    ),
    MessageType.USER_CHAT: frozenset({"text"}),
    MessageType.USER_CHAT_PART: frozenset({"offset", "total_bytes", "data"}),
    MessageType.CHAT_STARTED: frozenset({"turn_id", "observation_seq", "text"}),
    MessageType.ASSISTANT_PREFILL: frozenset({"request_id", "reasoning", "author", "observation"}),
    MessageType.PREFILL_APPLIED: frozenset(
        {"request_id", "turn_id", "observation_seq", "source", "reasoning", "author", "token_ids"}
    ),
    MessageType.SET_AUTO_ADVANCE: frozenset({"enabled"}),
    MessageType.AUTO_ADVANCE_STATE: frozenset({"enabled"}),
    MessageType.OBSERVATION_STATUS: frozenset({"observation_seq", "status"}),
    MessageType.ROUTE: frozenset({"turn_id", "observation_seq", "route"}),
    MessageType.TEXT_DELTA: frozenset({"turn_id", "token_ids", "text"}),
    MessageType.TEXT_DONE: frozenset({"turn_id", "observation_seq"}),
    MessageType.ACTION_CHUNK: frozenset(
        {
            "turn_id",
            "observation_seq",
            "capture_time_ns",
            "action_space_id",
            "actions",
            "timing",
        }
    ),
    MessageType.DEBUG: frozenset({"turn_id", "observation_seq", "fields"}),
    MessageType.RESET_EPISODE: frozenset(),
    MessageType.CLOSE_EPISODE: frozenset(),
    MessageType.EPISODE_CLOSED: frozenset(),
    MessageType.ERROR: frozenset({"code", "message"}),
}


def validate_debug_fields(fields: Mapping[str, DebugValue]) -> DebugFields:
    """Validate and copy a bounded mapping of scalar diagnostics."""
    if not isinstance(fields, Mapping):
        raise ProtocolError("debug fields must be a mapping")
    if len(fields) > 64:
        raise ProtocolError("debug fields must contain at most 64 entries")
    for key, value in fields.items():
        if type(key) is not str or not key or len(key) > 128:
            raise ProtocolError("debug field keys must be non-empty strings of at most 128 characters")
        if type(value) not in (str, int, float, bool, type(None)):
            raise ProtocolError(f"debug field {key!r} must be a scalar str, int, float, bool, or None")
        if type(value) is str and len(value) > 512:
            raise ProtocolError(f"debug field {key!r} must contain at most 512 characters")
        if type(value) is int and not -(1 << 63) <= value < (1 << 63):
            raise ProtocolError(f"debug field {key!r} must be a signed 64-bit integer")
        if type(value) is float and not isfinite(value):
            raise ProtocolError(f"debug field {key!r} must be finite")
    return dict(fields)


def validate_assistant_prefill_text(*, request_id: str, reasoning: str, author: str) -> None:
    """Validate literal authored text and its bounded attribution fields."""
    for name, value, maximum in (
        ("request_id", request_id, 128),
        ("author", author, 256),
        ("reasoning", reasoning, ASSISTANT_PREFILL_MAX_CHARACTERS),
    ):
        if not isinstance(value, str) or not value.strip() or len(value) > maximum:
            raise ProtocolError(f"{name} must be a non-empty string of at most {maximum} characters")


def make_message(
    message_type: MessageType | str,
    session_id: str,
    **payload: Any,
) -> dict[str, Any]:
    """Build and validate one protocol message."""
    kind = MessageType(message_type)
    message = {
        "protocol_version": PROTOCOL_VERSION,
        "type": kind.value,
        "session_id": session_id,
        **payload,
    }
    validate_message(message)
    return message


def validate_message(message: Mapping[str, Any]) -> MessageType:
    """Validate the common envelope and required fields."""
    if message.get("protocol_version") != PROTOCOL_VERSION:
        raise ProtocolError(
            f"unsupported protocol_version={message.get('protocol_version')!r}; expected {PROTOCOL_VERSION}"
        )
    try:
        kind = MessageType(message.get("type"))
    except ValueError as exc:
        raise ProtocolError(f"unknown message type {message.get('type')!r}") from exc
    session_id = message.get("session_id")
    if not isinstance(session_id, str) or not session_id:
        raise ProtocolError("session_id must be a non-empty string")
    missing = _REQUIRED_FIELDS[kind] - message.keys()
    if missing:
        raise ProtocolError(f"{kind.value} is missing required fields: {sorted(missing)}")

    if kind in (MessageType.SERVER_HELLO, MessageType.START_EPISODE):
        if "debug_fields" in message and type(message["debug_fields"]) is not bool:
            raise ProtocolError("debug_fields must be a boolean")
    if kind is MessageType.SERVER_HELLO and message.get("max_image_tokens") is not None:
        if type(message["max_image_tokens"]) is not int or message["max_image_tokens"] <= 0:
            raise ProtocolError("max_image_tokens must be a positive integer")
    if kind is MessageType.START_EPISODE and message.get("camera_shapes") is not None:
        shapes = message["camera_shapes"]
        if not isinstance(shapes, (list, tuple)) or not all(
            isinstance(shape, (list, tuple)) and len(shape) == 3 and all(type(dim) is int and dim > 0 for dim in shape)
            for shape in shapes
        ):
            raise ProtocolError("camera_shapes must be a list of [height, width, channels] positive integers")
    if kind in (MessageType.ASSISTANT_PREFILL, MessageType.PREFILL_APPLIED):
        validate_assistant_prefill_text(
            request_id=message["request_id"], reasoning=message["reasoning"], author=message["author"]
        )
    if kind is MessageType.ASSISTANT_PREFILL:
        unsupported = message.keys() - (_REQUIRED_FIELDS[kind] | {"protocol_version", "type", "session_id"})
        if unsupported:
            raise ProtocolError(f"assistant prefill has unsupported fields: {sorted(unsupported)}")
        observation = message["observation"]
        if not isinstance(observation, Mapping) or validate_message(observation) is not MessageType.OBSERVATION:
            raise ProtocolError("assistant prefill observation must be an observation message")
        if observation["session_id"] != session_id:
            raise ProtocolError("assistant prefill observation must belong to the same session")
    if kind is MessageType.PREFILL_APPLIED:
        if not isinstance(message["source"], str) or message["source"] != "external":
            raise ProtocolError("prefill source must be external")
        for name in ("turn_id", "observation_seq"):
            if type(message[name]) is not int or message[name] < 0:
                raise ProtocolError(f"{name} must be a non-negative integer")
        token_ids = message["token_ids"]
        if (
            not isinstance(token_ids, list)
            or not token_ids
            or any(type(token_id) is not int or token_id < 0 for token_id in token_ids)
        ):
            raise ProtocolError("prefill token_ids must be a non-empty list of non-negative integers")
    if kind is MessageType.USER_CHAT_PART:
        offset, total, data = message["offset"], message["total_bytes"], message["data"]
        if type(total) is not int or not 0 < total <= CHAT_MESSAGE_MAX_BYTES:
            raise ProtocolError("chunked chat total_bytes exceeds the attachment message limit")
        if type(offset) is not int or not 0 <= offset < total:
            raise ProtocolError("chunked chat offset must be within total_bytes")
        if type(data) is not bytes or not 0 < len(data) <= CHAT_CHUNK_BYTES:
            raise ProtocolError("chat chunks must contain 1 byte to 1 MiB of binary data")
        if offset + len(data) > total:
            raise ProtocolError("chat chunk extends past total_bytes")
    if kind in (MessageType.TEXT_DONE, MessageType.EPISODE_CLOSED) and "generated_token_count" in message:
        count = message["generated_token_count"]
        if type(count) is not int or count <= 0:
            raise ProtocolError("generated_token_count must be a positive integer")
    if kind is MessageType.SERVER_HELLO:
        for name in (
            "chat_supported",
            "chat_attachments",
            "chat_attachment_chunks",
            "chat_attachments_with_observation",
            "chat_video_sampling",
            "chat_video_preview",
            "chat_reasoning_override",
            "assistant_prefill",
            "jpeg_observations",
        ):
            if name in message and type(message[name]) is not bool:
                raise ProtocolError(f"{name} must be a boolean")
    if kind is MessageType.DEBUG:
        for name in ("turn_id", "observation_seq"):
            if type(message[name]) is not int or message[name] < 0:
                raise ProtocolError(f"{name} must be a non-negative integer")
        validate_debug_fields(message["fields"])
    if kind in (MessageType.SET_AUTO_ADVANCE, MessageType.AUTO_ADVANCE_STATE):
        if type(message["enabled"]) is not bool:
            raise ProtocolError("enabled must be a boolean")
    if kind in (MessageType.USER_CHAT, MessageType.CHAT_STARTED):
        if not isinstance(message["text"], str) or not message["text"].strip():
            raise ProtocolError("text must be a non-empty string")
    if kind is MessageType.USER_CHAT:
        if "enable_thinking" in message and type(message["enable_thinking"]) is not bool:
            raise ProtocolError("enable_thinking must be a boolean")
        unsupported = {
            "action_temperature",
            "action_top_k",
            "temperature",
            "top_k",
            "minimum_action_turns",
            "proprioception_enabled",
            "proprioception_noise",
        } & message.keys()
        if unsupported:
            raise ProtocolError(f"chat accepts only text settings: {sorted(unsupported)}")
        observation = message.get("observation")
        attachment = message.get("attachment")
        if "attachments" in message:
            raise ProtocolError("chat accepts one attachment, not attachments")
        if observation is not None:
            if "text_temperature" in message or "text_top_k" in message:
                raise ProtocolError("sensor chat text settings must be nested in observation")
            if not isinstance(observation, Mapping) or validate_message(observation) is not MessageType.OBSERVATION:
                raise ProtocolError("chat observation must be an observation message")
            if observation["session_id"] != session_id:
                raise ProtocolError("chat observation must belong to the same session")
        if attachment is not None:
            if not isinstance(attachment, Mapping) or set(attachment) - {"max_fps", "max_resolution", "preview_id"} != {
                "kind",
                "name",
                "data",
            }:
                raise ProtocolError("attachment must be a mapping with kind, name, data")
            try:
                ChatAttachment(**attachment)
            except ValueError as exc:
                raise ProtocolError(str(exc)) from exc
    if kind in (MessageType.CHAT_STARTED, MessageType.ROUTE, MessageType.TEXT_DONE, MessageType.ACTION_CHUNK):
        seq = message["observation_seq"]
        sensor_free = kind in (MessageType.CHAT_STARTED, MessageType.TEXT_DONE) or (
            kind is MessageType.ROUTE and message["route"] == "text"
        )
        if not (seq is None and sensor_free) and (type(seq) is not int or seq < 0):
            raise ProtocolError("observation_seq must be a non-negative integer (or None for chat text)")
    if kind in (MessageType.OBSERVATION, MessageType.USER_CHAT):
        temperatures = (
            ("text_temperature",)
            if kind is MessageType.USER_CHAT
            else ("temperature", "text_temperature", "action_temperature")
        )
        top_ks = ("text_top_k",) if kind is MessageType.USER_CHAT else ("top_k", "text_top_k", "action_top_k")
        for name in temperatures:
            temperature = message.get(name)
            if temperature is not None and (
                type(temperature) not in (int, float) or not np.isfinite(temperature) or temperature < 0
            ):
                raise ProtocolError(f"{name} must be finite and non-negative")
        for name in top_ks:
            top_k = message.get(name)
            if top_k is not None and (type(top_k) is not int or top_k < 0):
                raise ProtocolError(f"{name} must be a non-negative integer")
    if kind is MessageType.OBSERVATION:
        if "manual" in message and type(message["manual"]) is not bool:
            raise ProtocolError("manual must be a boolean")
        minimum = message.get("minimum_action_turns")
        if minimum is not None and (type(minimum) is not int or minimum < 0):
            raise ProtocolError("minimum_action_turns must be a non-negative integer")
        for name in ("proprioception_enabled", "proprioception_noise"):
            if name in message and type(message[name]) is not bool:
                raise ProtocolError(f"{name} must be a boolean")
        observation_seq = message["observation_seq"]
        if type(observation_seq) is not int or observation_seq < 0:
            raise ProtocolError("observation_seq must be a non-negative integer")
        capture_time_ns = message["capture_time_ns"]
        if type(capture_time_ns) is not int or capture_time_ns < 0:
            raise ProtocolError("capture_time_ns must be a non-negative integer")
        budget = message["deadline_budget_ms"]
        if type(budget) not in (int, float) or not np.isfinite(budget) or budget <= 0:
            raise ProtocolError("deadline_budget_ms must be positive and finite")
        images = message["images"]
        if not isinstance(images, list) or not images:
            raise ProtocolError("images must be a non-empty list")
        encoding = message.get("image_encoding", "raw")
        if encoding == "jpeg":
            if any(not isinstance(image, bytes) or not image for image in images):
                raise ProtocolError("JPEG observations require one nonempty byte string per camera")
        elif encoding != "raw":
            raise ProtocolError("unsupported observation image_encoding")
        elif any(not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 for image in images):
            raise ProtocolError("every image must be an HWC uint8 ndarray")
        state = message["state"]
        if not isinstance(state, np.ndarray) or state.dtype != np.float32 or state.ndim != 1:
            raise ProtocolError("state must be a one-dimensional float32 ndarray")
        if not np.isfinite(state).all():
            raise ProtocolError("state must contain only finite values")

    if kind is MessageType.SERVER_HELLO:
        action_temperature_max = message.get("action_temperature_max")
        if action_temperature_max is not None and (
            type(action_temperature_max) not in (int, float)
            or not isfinite(action_temperature_max)
            or action_temperature_max < 0
        ):
            raise ProtocolError("action_temperature_max must be finite and non-negative or None")
        text_top_k_max = message.get("text_top_k_max")
        if text_top_k_max is not None and (type(text_top_k_max) is not int or text_top_k_max < 1):
            raise ProtocolError("text_top_k_max must be a positive integer or None")
        action_horizon = message["action_horizon"]
        if type(action_horizon) is not int or action_horizon <= 0:
            raise ProtocolError("action_horizon must be a positive integer")
        action_start_offset_steps = message["action_start_offset_steps"]
        if (
            type(action_start_offset_steps) is not int
            or action_start_offset_steps < 0
            or action_start_offset_steps > action_horizon
        ):
            raise ProtocolError("action_start_offset_steps must be an integer in [0, action_horizon]")

    if kind is MessageType.ACTION_CHUNK:
        capture_time_ns = message["capture_time_ns"]
        if type(capture_time_ns) is not int or capture_time_ns < 0:
            raise ProtocolError("capture_time_ns must be a non-negative integer")
        actions = message["actions"]
        if not isinstance(actions, np.ndarray) or actions.dtype != np.float32 or actions.ndim != 2:
            raise ProtocolError("actions must be a two-dimensional float32 ndarray")
        if not np.isfinite(actions).all():
            raise ProtocolError("actions must contain only finite values")

    return kind


def make_assistant_prefill_message(
    server_hello: Mapping[str, Any],
    session_id: str,
    *,
    request_id: str,
    reasoning: str,
    author: str,
    observation: Mapping[str, Any],
) -> dict[str, Any]:
    """Build an authored assistant turn for a server advertising prefill support.

    The server applies this request only at an idle model-session boundary.
    It acknowledges the canonical assistant tokens with ``prefill_applied``.
    The request appends an externally authored turn; it does not rewrite history
    or freeze the simulator.
    """
    if validate_message(server_hello) is not MessageType.SERVER_HELLO:
        raise ProtocolError("assistant prefill requires a server_hello capability message")
    if not server_hello.get("assistant_prefill", False):
        raise ProtocolError("server does not support assistant prefill")
    return make_message(
        MessageType.ASSISTANT_PREFILL,
        session_id,
        request_id=request_id,
        reasoning=reasoning,
        author=author,
        observation=observation,
    )


def pack_message(message: Mapping[str, Any]) -> bytes:
    """Encode one message as raw MsgPack, preserving ndarray bytes."""
    import msgpack

    validate_message(message)
    return msgpack.packb(_pack_value(dict(message)), use_bin_type=True)


def pack_chat_messages(message: Mapping[str, Any], *, chunked: bool) -> Iterator[bytes]:
    """Encode an upload as ordered WebSocket messages, negotiated by the hello."""
    if validate_message(message) is not MessageType.USER_CHAT:
        raise ProtocolError("chat transfer requires a user_chat message")
    payload = pack_message(message)
    if message.get("attachment") is None or len(payload) <= CHAT_CHUNK_BYTES:
        return iter((payload,))
    if not chunked:
        raise ProtocolError("Server must support chunked attachments for uploads larger than 1 MiB")
    if len(payload) > CHAT_MESSAGE_MAX_BYTES:
        raise ProtocolError("attachment message exceeds the combined media, observation, and text limit")
    return (
        pack_message(
            make_message(
                MessageType.USER_CHAT_PART,
                message["session_id"],
                offset=offset,
                total_bytes=len(payload),
                data=payload[offset : offset + CHAT_CHUNK_BYTES],
            )
        )
        for offset in range(0, len(payload), CHAT_CHUNK_BYTES)
    )


class ChatMessageAssembler:
    """Reassemble validated messages into one ordered upload per connection."""

    def __init__(self) -> None:
        self._data = bytearray()
        self._total = 0
        self._session_id: str | None = None

    def receive(self, message: dict[str, Any]) -> dict[str, Any] | None:
        kind = MessageType(message["type"])
        if kind is not MessageType.USER_CHAT_PART:
            if self._data and kind not in (MessageType.RESET_EPISODE, MessageType.CLOSE_EPISODE):
                raise ProtocolError("attachment transfer must finish before another request")
            self._clear()
            return message
        if message["offset"] != len(self._data):
            raise ProtocolError("attachment chunks must arrive in order without gaps or duplicates")
        if not self._data:
            self._total = message["total_bytes"]
            self._session_id = message["session_id"]
        if message["total_bytes"] != self._total or message["session_id"] != self._session_id:
            raise ProtocolError("attachment chunks must belong to the same message and session")
        self._data.extend(message["data"])
        if len(self._data) < self._total:
            return None
        complete = unpack_message(bytes(self._data), max_size=CHAT_MESSAGE_MAX_BYTES)
        if complete["type"] != MessageType.USER_CHAT.value or complete.get("attachment") is None:
            raise ProtocolError("chunked transfer must contain one user_chat with an attachment")
        if complete["session_id"] != self._session_id:
            raise ProtocolError("reassembled chat must belong to the upload session")
        self._clear()
        return complete

    def _clear(self) -> None:
        self._data.clear()
        self._total = 0
        self._session_id = None


def unpack_message(payload: bytes, *, max_size: int = 50 * 1024 * 1024) -> dict[str, Any]:
    """Decode one raw MsgPack message within the wire-size limit."""
    import msgpack

    if len(payload) > max_size:
        raise ProtocolError(f"message exceeds max_size={max_size}")
    message = msgpack.unpackb(payload, raw=False)
    if not isinstance(message, dict):
        raise ProtocolError("wire payload must decode to a mapping")
    # Diagnostics contain only scalars; their keys are not ndarray markers.
    if message.get("type") != MessageType.DEBUG.value:
        message = _unpack_value(message)
    validate_message(message)
    return message


def _pack_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        contiguous = np.ascontiguousarray(value)
        return {
            _NDARRAY_MARKER: True,
            "data": contiguous.tobytes(),
            "dtype": contiguous.dtype.str,
            "shape": list(contiguous.shape),
        }
    if isinstance(value, Mapping):
        return {str(key): _pack_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_pack_value(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _unpack_value(value: Any) -> Any:
    if isinstance(value, dict):
        if value.get(_NDARRAY_MARKER) is True:
            dtype = np.dtype(value["dtype"])
            shape = tuple(value["shape"])
            return np.frombuffer(value["data"], dtype=dtype).reshape(shape).copy()
        return {key: _unpack_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_unpack_value(item) for item in value]
    return value
