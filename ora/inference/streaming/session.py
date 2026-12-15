"""Per-episode scheduling for automatic observations and operator chat."""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing

from ora.inference.streaming.backend import (
    ActionChunkEvent,
    AssistantPrefillBackendSession,
    AutoAdvanceStateEvent,
    BackendActionResult,
    BackendDebugEvent,
    BackendEvent,
    BackendRouteEvent,
    BackendTaskDoneEvent,
    BackendTextDeltaEvent,
    ChatStartedEvent,
    DebugEvent,
    ObservationStatus,
    ObservationStatusEvent,
    PrefillAppliedEvent,
    Route,
    RouteEvent,
    SessionErrorEvent,
    SessionEvent,
    StreamingAssistantPrefill,
    StreamingBackendSession,
    StreamingChat,
    StreamingObservation,
    TaskDoneEvent,
    TextDeltaEvent,
    TextDoneEvent,
)

logger = logging.getLogger(__name__)
EventSink = Callable[[SessionEvent], Awaitable[None]]


class EpisodeSessionActor:
    """Serialize turns, queue operator chat, and retain the freshest automatic observation."""

    def __init__(self, backend: StreamingBackendSession, event_sink: EventSink) -> None:
        self._backend = backend
        self._event_sink = event_sink
        self._lifecycle_lock = asyncio.Lock()
        self._state_lock = asyncio.Lock()
        self._active_task: asyncio.Task[None] | None = None
        self._action_published = False
        self._resetting = False
        self._prefill_admitting = False
        self._pending: StreamingObservation | None = None
        self._pending_manual = False
        self._chats: deque[StreamingChat] = deque()
        self._auto_advance = True
        self._latest_observation_seq = -1
        self._next_turn_id = 0
        self._generation = 0
        self._closed = False
        self._task_done = False
        self._idle = asyncio.Event()
        self._idle.set()
        self._closed_event = asyncio.Event()

    @property
    def closed(self) -> bool:
        """Whether the actor can no longer accept observations."""
        return self._closed

    @property
    def busy(self) -> bool:
        """Whether inference, queued work, or episode reset is active."""
        return self._resetting or self._prefill_admitting or self._active_task is not None or self._pending is not None

    @property
    def auto_advance(self) -> bool:
        """Whether automatic robot observations may start another turn."""
        return self._auto_advance

    async def set_auto_advance(self, enabled: bool) -> None:
        """Pause further automatic turns without cancelling the active turn."""
        if type(enabled) is not bool:
            raise ValueError("auto advance must be a boolean")
        async with self._lifecycle_lock:
            async with self._state_lock:
                if self._closed:
                    raise RuntimeError("session actor is closed")
                self._auto_advance = enabled
                discarded = self._discard_automatic_pending() if not enabled else None
            if discarded is not None:
                await self._event_sink(ObservationStatusEvent(discarded.observation_seq, ObservationStatus.REJECTED))
            await self._event_sink(AutoAdvanceStateEvent(enabled))

    def _discard_automatic_pending(self) -> StreamingObservation | None:
        if self._pending_manual:
            return None
        discarded = self._pending
        self._pending = None
        return discarded

    async def submit_chat(self, chat: StreamingChat) -> None:
        """Atomically pause automatic admission and enqueue an operator reply."""
        start_gate: asyncio.Event | None = None
        async with self._lifecycle_lock:
            async with self._state_lock:
                if self._closed or self._task_done:
                    raise RuntimeError("cannot chat in a completed or closed episode")
                if self._resetting:
                    raise RuntimeError("episode reset is in progress")
                if self._prefill_admitting:
                    raise RuntimeError("assistant prefill admission is in progress")
                if chat.observation is not None:
                    # Chat may reuse grounding; subsequent observations still need a fresh sequence.
                    self._latest_observation_seq = max(self._latest_observation_seq, chat.observation.observation_seq)
                self._auto_advance = False
                discarded = self._discard_automatic_pending()
                self._idle.clear()
                if self._active_task is None:
                    start_gate = asyncio.Event()
                    self._active_task = asyncio.create_task(
                        self._run_after_status(chat, self._generation, start_gate),
                        name="streaming-session-chat",
                    )
                else:
                    self._chats.append(chat)
            if discarded is not None:
                await self._event_sink(ObservationStatusEvent(discarded.observation_seq, ObservationStatus.REJECTED))
            await self._event_sink(AutoAdvanceStateEvent(False))
            if start_gate is not None:
                start_gate.set()

    async def submit_assistant_prefill(self, prefill: StreamingAssistantPrefill) -> None:
        """Pause and append an authored plan only at a completed turn boundary."""
        async with self._lifecycle_lock:
            async with self._state_lock:
                if self._closed or self._task_done:
                    raise RuntimeError("cannot prefill a completed or closed episode")
                if (
                    self._resetting
                    or self._prefill_admitting
                    or self._pending is not None
                    or self._chats
                    or (self._active_task is not None and not self._action_published)
                ):
                    raise RuntimeError("assistant prefill requires an idle session")
                if not isinstance(self._backend, AssistantPrefillBackendSession):
                    raise RuntimeError("backend does not support assistant prefill")
                if prefill.observation_seq <= self._latest_observation_seq:
                    raise ValueError("assistant prefill requires a fresh observation sequence")
                self._prefill_admitting = True
                self._auto_advance = False
                self._idle.clear()
                task = self._active_task
        try:
            await self._event_sink(AutoAdvanceStateEvent(False))
            # A published action can reach the client before generator finalization.
            # Reserve admission while that turn releases its backend resources.
            if task is not None:
                await asyncio.shield(task)
            async with self._lifecycle_lock, self._state_lock:
                if self._closed or self._task_done:
                    raise RuntimeError("cannot prefill a completed or closed episode")
                if self._active_task is not None:
                    raise RuntimeError("assistant prefill unexpectedly found an active turn")
                self._latest_observation_seq = prefill.observation_seq
                self._active_task = asyncio.create_task(
                    self._run(prefill, self._generation),
                    name="streaming-session-assistant-prefill",
                )
        finally:
            self._prefill_admitting = False
            if not self._closed and not self._resetting and self._active_task is None:
                self._idle.set()

    async def submit(self, observation: StreamingObservation, *, manual: bool = False) -> ObservationStatus:
        """Admit observations, rejecting further work after task completion."""
        if type(manual) is not bool:
            raise ValueError("manual must be a boolean")
        events: list[ObservationStatusEvent] = []
        start_gate: asyncio.Event | None = None
        async with self._lifecycle_lock:
            async with self._state_lock:
                if self._closed:
                    raise RuntimeError("session actor is closed")
                if self._resetting:
                    raise RuntimeError("episode reset is in progress")
                if self._prefill_admitting:
                    raise RuntimeError("assistant prefill admission is in progress")
                if self._task_done:
                    return ObservationStatus.REJECTED
                if not self._auto_advance and not manual:
                    status = ObservationStatus.REJECTED
                    events.append(ObservationStatusEvent(observation.observation_seq, status))
                elif observation.observation_seq <= self._latest_observation_seq:
                    status = ObservationStatus.STALE
                    events.append(ObservationStatusEvent(observation.observation_seq, status))
                else:
                    self._latest_observation_seq = observation.observation_seq
                    status = ObservationStatus.ACCEPTED
                    if self._active_task is None:
                        self._idle.clear()
                        generation = self._generation
                        start_gate = asyncio.Event()
                        self._active_task = asyncio.create_task(
                            self._run_after_status(observation, generation, start_gate),
                            name=f"streaming-session-observation-{observation.observation_seq}",
                        )
                    else:
                        if self._pending is not None:
                            events.append(
                                ObservationStatusEvent(
                                    self._pending.observation_seq,
                                    ObservationStatus.REPLACED,
                                )
                            )
                        self._pending = observation
                        self._pending_manual = manual
                    events.append(ObservationStatusEvent(observation.observation_seq, status))

        for event in events:
            await self._event_sink(event)
        if start_gate is not None:
            start_gate.set()
        return status

    async def reset(self) -> None:
        """Reset an episode, draining finalization of an already published action."""
        async with self._lifecycle_lock:
            async with self._state_lock:
                if self._closed:
                    raise RuntimeError("session actor is closed")
                if self._resetting:
                    raise RuntimeError("episode reset is in progress")
                if self._prefill_admitting:
                    raise RuntimeError("assistant prefill admission is in progress")
                if (
                    self._pending is not None
                    or self._chats
                    or (self._active_task is not None and not self._action_published)
                ):
                    raise RuntimeError("cannot reset while inference is active")
                self._resetting = True
                self._idle.clear()
                task = self._active_task
        try:
            # Turn completion and failure acquire the lifecycle lock. Admission stays
            # blocked by _resetting while the existing task drains outside that lock.
            if task is not None:
                await asyncio.shield(task)
            async with self._lifecycle_lock:
                if self._closed:
                    raise RuntimeError("session actor is closed")
                task = await self._detach_active_task(reset_turn_ids=True)
                if task is not None:
                    raise RuntimeError("idle reset unexpectedly detached an active task")
                await self._backend.reset()
                self._task_done = False
        finally:
            self._resetting = False
            if not self._closed and self._active_task is None:
                self._idle.set()

    async def close(self) -> None:
        """Drain non-preemptible work and release the backend session exactly once."""
        async with self._lifecycle_lock:
            if self._closed:
                return
            self._closed = True
            task = await self._detach_active_task(reset_turn_ids=False)
        if task is not None:
            await asyncio.shield(task)
        async with self._lifecycle_lock:
            await self._backend.close()
            self._idle.set()
            self._closed_event.set()

    async def wait_idle(self) -> None:
        """Wait until no active or queued turn remains."""
        await self._idle.wait()

    async def wait_closed(self) -> None:
        """Wait for explicit close or a terminal inference error."""
        await self._closed_event.wait()

    async def _detach_active_task(self, *, reset_turn_ids: bool) -> asyncio.Task[None] | None:
        async with self._state_lock:
            self._generation += 1
            task = self._active_task
            self._active_task = None
            self._pending = None
            self._chats.clear()
            self._latest_observation_seq = -1
            if reset_turn_ids:
                self._next_turn_id = 0
            return task

    async def _run_after_status(
        self,
        observation: StreamingObservation | StreamingChat | StreamingAssistantPrefill,
        generation: int,
        start_gate: asyncio.Event,
    ) -> None:
        await start_gate.wait()
        await self._run(observation, generation)

    async def _run(
        self, observation: StreamingObservation | StreamingChat | StreamingAssistantPrefill, generation: int
    ) -> None:
        current = observation
        try:
            while True:
                await self._infer(current)
                async with self._lifecycle_lock, self._state_lock:
                    self._action_published = False
                    if self._closed or generation != self._generation:
                        return
                    if self._task_done:
                        self._active_task = None
                        self._idle.set()
                        return
                    if self._chats:
                        current = self._chats.popleft()
                        continue
                    if self._pending is None:
                        self._active_task = None
                        if not self._resetting and not self._prefill_admitting:
                            self._idle.set()
                        return
                    current = self._pending
                    self._pending = None
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self._fail(exc, generation)

    async def _infer(self, request: StreamingObservation | StreamingChat | StreamingAssistantPrefill) -> None:
        if isinstance(request, StreamingAssistantPrefill):
            turn_id = self._next_turn_id
            self._next_turn_id += 1
            token_ids = await self._backend.prefill_assistant(request)
            if not token_ids or any(type(token_id) is not int or token_id < 0 for token_id in token_ids):
                raise RuntimeError("assistant prefill must return non-empty canonical token IDs")
            await self._event_sink(
                PrefillAppliedEvent(
                    request_id=request.request_id,
                    turn_id=turn_id,
                    observation_seq=request.observation_seq,
                    reasoning=request.reasoning,
                    author=request.author,
                    token_ids=token_ids,
                )
            )
            return
        if isinstance(request, StreamingChat):
            await self._event_sink(ChatStartedEvent(self._next_turn_id, request.observation_seq, request.text))
            generator = self._backend.infer_chat(request)
        else:
            generator = self._backend.infer(request)
        async with aclosing(generator) as events:
            await self._consume_turn_events(request, events)

    async def _consume_turn_events(
        self, request: StreamingObservation | StreamingChat, events: AsyncIterator[BackendEvent]
    ) -> None:
        turn_id = self._next_turn_id
        self._next_turn_id += 1
        route_event: BackendRouteEvent | None = None
        action_result: BackendActionResult | None = None
        debug_emitted = False

        async for event in events:
            if isinstance(event, BackendTaskDoneEvent):
                if isinstance(request, StreamingChat):
                    raise RuntimeError("operator chat must not complete the robot episode")
                if route_event is not None and route_event.route is not Route.TEXT:
                    raise RuntimeError("task completion must come from a text route")
                async with self._state_lock:
                    self._task_done = True
                    self._pending = None
                    self._chats.clear()
                await self._event_sink(
                    TaskDoneEvent(
                        turn_id=turn_id,
                        observation_seq=request.observation_seq,
                        token_id=event.token_id,
                    )
                )
                return

            if route_event is None:
                if not isinstance(event, BackendRouteEvent):
                    raise RuntimeError("backend must emit a route event first")
                if isinstance(request, StreamingChat) and event.route is not Route.TEXT:
                    raise RuntimeError("operator chat must select a text route")
                route_event = event
                await self._event_sink(
                    RouteEvent(
                        turn_id=turn_id,
                        observation_seq=request.observation_seq,
                        route=event.route,
                    )
                )
                continue

            if route_event.route is Route.ACTION:
                assert isinstance(request, StreamingObservation)
                if isinstance(event, BackendDebugEvent):
                    if action_result is None or debug_emitted:
                        raise RuntimeError("action diagnostics must follow the action result exactly once")
                    debug_emitted = True
                    await self._event_sink(DebugEvent(turn_id, request.observation_seq, event.fields))
                    continue
                if not isinstance(event, BackendActionResult) or action_result is not None:
                    raise RuntimeError("action route must emit exactly one complete action result")
                if event.token_ids[0] != route_event.token_id:
                    raise RuntimeError("action result slot 0 does not match the route token")
                action_result = event
                await self._event_sink(
                    ActionChunkEvent(
                        turn_id=turn_id,
                        observation_seq=request.observation_seq,
                        capture_time_ns=request.capture_time_ns,
                        token_ids=event.token_ids,
                        actions=event.actions,
                        timing=event.timing,
                    )
                )
                self._action_published = True
                # Keep the turn active until the backend finishes updating model state.
                continue

            if not isinstance(event, BackendTextDeltaEvent):
                raise RuntimeError("text route may emit only text delta events")
            await self._event_sink(
                TextDeltaEvent(
                    turn_id=turn_id,
                    observation_seq=request.observation_seq,
                    token_ids=event.token_ids,
                    text=event.text,
                )
            )

        if route_event is None:
            raise RuntimeError("backend completed without selecting a route")
        if route_event.route is Route.ACTION:
            if action_result is None:
                raise RuntimeError("action route completed without a host-ready action result")
            return
        await self._event_sink(
            TextDoneEvent(
                turn_id=turn_id,
                observation_seq=request.observation_seq,
            )
        )

    async def _fail(self, exc: Exception, generation: int) -> None:
        logger.error("session failed", exc_info=exc)  # the client gets one line; the traceback stays in the server log
        async with self._lifecycle_lock:
            async with self._state_lock:
                if self._closed or generation != self._generation:
                    return
                self._closed = True
                self._generation += 1
                self._active_task = None
                self._pending = None
                self._chats.clear()
            try:
                await self._backend.close()
            finally:  # a close that fails too (a dead CUDA context) must still tell the client, not leave it waiting
                self._idle.set()
                await self._event_sink(
                    SessionErrorEvent(
                        code="backend_error",
                        message=f"{type(exc).__name__}: {exc}",
                    )
                )
                self._closed_event.set()
