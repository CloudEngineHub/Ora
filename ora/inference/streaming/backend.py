"""Backend-neutral contracts for streaming text/action inference."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Protocol, TypeAlias, runtime_checkable

import numpy as np
from ora.robot.protocol import DebugFields, validate_assistant_prefill_text, validate_debug_fields
from ora.robot.protocol import ChatAttachment

ACTION_TOKEN_COUNT = 14


class Route(str, Enum):
    """Assistant route selected by the first generated token."""

    ACTION = "action"
    TEXT = "text"


class ObservationStatus(str, Enum):
    """Scheduling disposition reported for an observation."""

    ACCEPTED = "accepted"
    REPLACED = "replaced"
    REJECTED = "rejected"
    STALE = "stale"


@dataclass(frozen=True)
class EpisodeContext:
    """Immutable episode identity passed to a backend session."""

    session_id: str
    prompt: str
    robot_id: str
    action_space_id: str
    seed: int | None = None
    debug_fields: bool = False

    def __post_init__(self) -> None:
        if not self.session_id:
            raise ValueError("session_id must be non-empty")
        if not self.robot_id:
            raise ValueError("robot_id must be non-empty")
        if not self.action_space_id:
            raise ValueError("action_space_id must be non-empty")
        if self.seed is not None and type(self.seed) is not int:
            raise TypeError("seed must be an integer or None")
        if type(self.debug_fields) is not bool:
            raise TypeError("debug_fields must be a boolean")


@dataclass(frozen=True)
class StreamingObservation:
    """One coherent robot observation admitted to the session actor."""

    observation_seq: int
    capture_time_ns: int
    deadline_budget_ms: float
    images: tuple[np.ndarray, ...]
    state: np.ndarray
    minimum_action_turns: int | None = None
    text_temperature: float | None = None
    text_top_k: int | None = None
    action_temperature: float | None = None
    action_top_k: int | None = None
    temperature: float | None = None
    top_k: int | None = None
    proprioception_enabled: bool = True
    proprioception_noise: bool = False

    def __post_init__(self) -> None:
        for name in ("proprioception_enabled", "proprioception_noise"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")
        if self.minimum_action_turns is not None and (
            type(self.minimum_action_turns) is not int or self.minimum_action_turns < 0
        ):
            raise ValueError("minimum_action_turns must be a non-negative integer or None")
        for name in ("temperature", "text_temperature", "action_temperature"):
            value = getattr(self, name)
            if value is not None and (type(value) not in (int, float) or not np.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and non-negative or None")
        for name in ("top_k", "text_top_k", "action_top_k"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{name} must be a non-negative integer or None")
        if type(self.observation_seq) is not int or self.observation_seq < 0:
            raise ValueError("observation_seq must be a non-negative integer")
        if type(self.capture_time_ns) is not int or self.capture_time_ns < 0:
            raise ValueError("capture_time_ns must be a non-negative integer")
        if not np.isfinite(self.deadline_budget_ms) or self.deadline_budget_ms <= 0:
            raise ValueError("deadline_budget_ms must be positive and finite")
        if not self.images:
            raise ValueError("images must be non-empty")
        if any(image.dtype != np.uint8 or image.ndim != 3 for image in self.images):
            raise ValueError("every image must be an HWC uint8 ndarray")
        if self.state.dtype != np.float32 or self.state.ndim != 1:
            raise ValueError("state must be a one-dimensional float32 ndarray")
        if not np.isfinite(self.state).all():
            raise ValueError("state must contain only finite values")


@dataclass(frozen=True)
class StreamingChat:
    """Operator text optionally grounded by a robot observation and uploaded media."""

    text: str
    observation: StreamingObservation | None = None
    attachment: ChatAttachment | None = None
    text_temperature: float | None = None
    text_top_k: int | None = None
    enable_thinking: bool = True

    def __post_init__(self) -> None:
        if type(self.enable_thinking) is not bool:
            raise ValueError("enable_thinking must be a boolean")
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("chat text must be non-empty")
        if self.observation is not None and not isinstance(self.observation, StreamingObservation):
            raise TypeError("chat observation must be a StreamingObservation or None")
        if self.attachment is not None and not isinstance(self.attachment, ChatAttachment):
            raise TypeError("chat attachment must be a ChatAttachment or None")
        if self.observation is not None and (self.text_temperature is not None or self.text_top_k is not None):
            raise ValueError("observation-based chat must set text sampling on its observation")
        if self.text_temperature is not None and (
            type(self.text_temperature) not in (int, float)
            or not np.isfinite(self.text_temperature)
            or self.text_temperature < 0
        ):
            raise ValueError("text_temperature must be finite and non-negative or None")
        if self.text_top_k is not None and (type(self.text_top_k) is not int or self.text_top_k < 0):
            raise ValueError("text_top_k must be a non-negative integer or None")

    @property
    def observation_seq(self) -> int | None:
        """Robot observation sequence grounding this chat, when present."""
        return self.observation.observation_seq if self.observation is not None else None


@dataclass(frozen=True)
class StreamingAssistantPrefill:
    """Externally authored assistant plan for a new, observation-grounded turn."""

    request_id: str
    reasoning: str
    author: str
    observation: StreamingObservation

    def __post_init__(self) -> None:
        validate_assistant_prefill_text(request_id=self.request_id, reasoning=self.reasoning, author=self.author)
        if not isinstance(self.observation, StreamingObservation):
            raise TypeError("assistant prefill observation must be a StreamingObservation")

    @property
    def observation_seq(self) -> int:
        """Sequence of the robot observation grounding this authored plan."""
        return self.observation.observation_seq


@runtime_checkable
class AssistantPrefillBackendSession(Protocol):
    """Optional backend capability for preserved, externally authored plans."""

    async def prefill_assistant(self, prefill: StreamingAssistantPrefill) -> tuple[int, ...]:
        """Append one complete plan turn and return its canonical assistant token IDs."""
        ...


@dataclass(frozen=True)
class BackendRouteEvent:
    """The first generated token and the route it selects."""

    route: Route
    token_id: int

    def __post_init__(self) -> None:
        if self.token_id < 0:
            raise ValueError("route token_id must be non-negative")


@dataclass(frozen=True)
class BackendTextDeltaEvent:
    """One incrementally decoded display-text fragment."""

    token_ids: tuple[int, ...]
    text: str

    def __post_init__(self) -> None:
        if not self.token_ids:
            raise ValueError("text delta token_ids must be non-empty")
        if any(token_id < 0 for token_id in self.token_ids):
            raise ValueError("text delta token_ids must be non-negative")


@dataclass(frozen=True)
class BackendTaskDoneEvent:
    """Generated task-completion token terminating the current episode."""

    token_id: int

    def __post_init__(self) -> None:
        if self.token_id < 0:
            raise ValueError("task-done token_id must be non-negative")


@dataclass(frozen=True)
class BackendActionResult:
    """Host-ready action tokens, decoded actions, and timing for one turn.

    ``token_ids[0]`` is the already-generated route token. The backend may yield
    this result once all action tokens, decoded actions, and timing metadata are
    host-ready, allowing immediate publication after validation. The generator
    may continue finalizing model state and must be consumed and validated to
    completion before another turn starts or the session becomes idle. A later
    failure closes the session; it cannot retract the published action.
    """

    token_ids: tuple[int, ...]
    actions: np.ndarray
    timing: Mapping[str, float]

    def __post_init__(self) -> None:
        if not self.token_ids:
            raise ValueError("action result token_ids must be non-empty")
        if any(token_id < 0 for token_id in self.token_ids):
            raise ValueError("action token_ids must be non-negative")
        if self.actions.dtype != np.float32 or self.actions.ndim != 2:
            raise ValueError("actions must be a two-dimensional float32 ndarray")
        if not np.isfinite(self.actions).all():
            raise ValueError("actions must contain only finite values")
        if any(not np.isfinite(value) or value < 0 for value in self.timing.values()):
            raise ValueError("timing values must be finite and non-negative")


@dataclass(frozen=True)
class BackendDebugEvent:
    """Optional scalar diagnostics emitted once after an action result."""

    fields: DebugFields

    def __post_init__(self) -> None:
        object.__setattr__(self, "fields", validate_debug_fields(self.fields))


BackendEvent: TypeAlias = (
    BackendRouteEvent | BackendTextDeltaEvent | BackendTaskDoneEvent | BackendActionResult | BackendDebugEvent
)


@runtime_checkable
class StreamingBackendSession(Protocol):
    """Episode-scoped model state used by exactly one session actor."""

    def infer(self, observation: StreamingObservation) -> AsyncGenerator[BackendEvent, None]:
        """Stream a turn whose generator can be closed after task completion."""
        ...

    def infer_chat(self, chat: StreamingChat) -> AsyncGenerator[BackendEvent, None]:
        """Stream a forced text reply, preserving history without robot-completion events."""
        ...

    async def reset(self) -> None:
        """Reset all episode-scoped model and decode state."""
        ...

    async def close(self) -> None:
        """Release resources owned by this backend session."""
        ...


@runtime_checkable
class StreamingBackend(Protocol):
    """Factory for isolated episode-scoped streaming backend sessions."""

    @property
    def supports_chat_attachments(self) -> bool:
        """Whether chat can use uploaded media or text without a robot observation."""
        ...

    @property
    def action_temperature_max(self) -> float | None:
        """Upper bound for action-temperature overrides, or no upper bound."""
        ...

    async def open_session(self, context: EpisodeContext) -> StreamingBackendSession:
        """Create model state for one new episode."""
        ...


@dataclass(frozen=True)
class ObservationStatusEvent:
    """Actor scheduling status for one observation sequence."""

    observation_seq: int
    status: ObservationStatus


@dataclass(frozen=True)
class AutoAdvanceStateEvent:
    """Authoritative automatic-observation admission state."""

    enabled: bool


@dataclass(frozen=True)
class ChatStartedEvent:
    """Operator message associated with its unique assistant turn."""

    turn_id: int
    observation_seq: int | None
    text: str


@dataclass(frozen=True)
class PrefillAppliedEvent:
    """Provenance for a completed external assistant plan, with no generated text."""

    request_id: str
    turn_id: int
    observation_seq: int
    reasoning: str
    author: str
    token_ids: tuple[int, ...]


@dataclass(frozen=True)
class RouteEvent:
    """Public route event for one actor turn."""

    turn_id: int
    observation_seq: int | None
    route: Route


@dataclass(frozen=True)
class TextDeltaEvent:
    """Public text fragment for one actor turn."""

    turn_id: int
    observation_seq: int | None
    token_ids: tuple[int, ...]
    text: str


@dataclass(frozen=True)
class TextDoneEvent:
    """Completion marker for one preserved text turn."""

    turn_id: int
    observation_seq: int | None


@dataclass(frozen=True)
class TaskDoneEvent:
    """Terminal task-completion assertion from one generated assistant turn."""

    turn_id: int
    observation_seq: int
    token_id: int


@dataclass(frozen=True)
class ActionChunkEvent:
    """Complete host-ready action result for one actor turn."""

    turn_id: int
    observation_seq: int
    capture_time_ns: int
    token_ids: tuple[int, ...]
    actions: np.ndarray
    timing: Mapping[str, float]


@dataclass(frozen=True)
class SessionErrorEvent:
    """Terminal session failure translated at the transport boundary."""

    code: str
    message: str


@dataclass(frozen=True)
class DebugEvent:
    """Diagnostics correlated with a completed action turn."""

    turn_id: int
    observation_seq: int
    fields: DebugFields


SessionEvent: TypeAlias = (
    ObservationStatusEvent
    | AutoAdvanceStateEvent
    | ChatStartedEvent
    | PrefillAppliedEvent
    | RouteEvent
    | TextDeltaEvent
    | TextDoneEvent
    | TaskDoneEvent
    | ActionChunkEvent
    | DebugEvent
    | SessionErrorEvent
)
