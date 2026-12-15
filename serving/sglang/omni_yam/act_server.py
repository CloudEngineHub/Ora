from __future__ import annotations
import asyncio
import base64
import pybase64
import json
import orjson
import logging
import threading
import time
import uuid
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
import numpy as np
from ora.inference.streaming.backend import BackendActionResult, BackendRouteEvent, BackendTaskDoneEvent, BackendTextDeltaEvent, EpisodeContext, Route, StreamingBackend, StreamingObservation
from omni_yam.kinematics import GRIPPER_INDICES, YamKinematics, canonical_from_open_grippers, open_grippers_from_canonical
logger = logging.getLogger(__name__)
CAMERA_KEYS = ('base_0_rgb', 'left_wrist_0_rgb', 'right_wrist_0_rgb')
REQUEST_CAMERAS = ('top_cam', 'left_cam', 'right_cam')
# Our robocurve image's camera setup, applied to the station's native 640x480 frames: each frame is aspect-cropped
# (centered) to 16:9 and resized with INTER_AREA to a 1280x720 render; the top camera is cropped 960x540 at
# (160, 180) with no zoom; the wrists are uncropped and zoomed x0.5. Model inputs: 960x540, 640x360, 640x360.
RENDER = (720, 1280)
CROPS = ((160, 180, 960, 540), None, None)
ZOOMS = (1.0, 0.5, 0.5)
RENDERS = ((540, 960), (360, 640), (360, 640))  # the model input shapes
NATIVE_FRAME = (480, 640)
MOUNT_HEIGHT_M = 0.76
TEXT_TEMPERATURE, TEXT_TOP_K = (0.1, 10)
ACTION_TEMPERATURE, ACTION_TOP_K = (0.6, 25)
HORIZON = 5
START_OFFSET_STEPS = 5
NEW_TRIAL_PAUSE_S = 5.0
ZERO_POSE_RAD = 0.1
STALE_TRIAL_S = 60.0
MAX_REQUEST_BYTES = 64 << 20
ARM_INDICES = [index for index in range(14) if index not in GRIPPER_INDICES]

def model_images(frames: tuple[np.ndarray, ...]) -> tuple[np.ndarray, ...]:
    # Prepared images use the exact same crop/INTER_AREA pipeline at the bridge.
    if tuple(frame.shape for frame in frames) == tuple((*hw, 3) for hw in RENDERS):
        if any(frame.dtype != np.uint8 for frame in frames):
            raise ValueError('prepared images must be uint8 RGB')
        return tuple(np.ascontiguousarray(frame) for frame in frames)
    from ora.robot.cameras import model_inputs
    for name, frame in zip(REQUEST_CAMERAS, frames, strict=True):
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError(f'{name} must be an RGB uint8 HxWx3 image, got {frame.dtype} {frame.shape}')
        if frame.shape[:2] not in (NATIVE_FRAME, RENDER):
            raise ValueError(f'{name} must be a native 640x480 or 1280x720 frame, got {frame.shape[1]}x{frame.shape[0]}')
    from ora.robot.cameras import resize_camera_rgb
    rendered = [resize_camera_rgb(np.ascontiguousarray(frame), RENDER, 'center') for frame in frames]
    images = model_inputs(rendered, CROPS, ZOOMS)
    images = tuple((np.ascontiguousarray(image) for image in images))
    if tuple((image.shape[:2] for image in images)) != RENDERS:
        raise RuntimeError(f'camera inputs {[image.shape for image in images]} differ from {RENDERS}')
    return images

class AsyncChunkServer:

    def __init__(self, backend: StreamingBackend, *, embodiment_id: str, horizon: int, start_offset_steps: int, kinematics: YamKinematics | None=None, mount_height_m: float=MOUNT_HEIGHT_M, max_text_turns: int=4, clock=time.monotonic, loop: asyncio.AbstractEventLoop | None=None) -> None:
        if horizon != HORIZON or start_offset_steps != START_OFFSET_STEPS:
            raise ValueError('the server assumes the trained 5-row horizon and 5-tick action offset')
        self._backend = backend
        self._embodiment_id = embodiment_id
        self._kinematics = YamKinematics(mount_height_m=mount_height_m) if kinematics is None else kinematics
        self._mount_height_m = mount_height_m
        self._max_text_turns = max_text_turns
        self._clock = clock
        self._lock = threading.Lock()
        self._loop = asyncio.new_event_loop() if loop is None else loop
        if loop is None:
            threading.Thread(target=self._loop.run_forever, name='yam-act-backend', daemon=True).start()
        self._session = None
        self._instruction: str | None = None
        self._last_request: float | None = None
        self.trials = 0
        self._trial_reset()

    def act(self, frames: tuple[np.ndarray, ...], state: np.ndarray, instruction: str) -> np.ndarray:
        if not instruction.strip():
            raise ValueError('the instruction is empty')
        measured = canonical_from_open_grippers(state)
        images = model_images(frames)
        with self._lock:
            now = self._clock()
            if self._new_trial(instruction, measured, now):
                self._start_trial(instruction)
            self._last_request = now
            self.requests += 1
            if self._pending is None:
                hold = measured if self._tail is None else self._tail
                rows = [hold.copy() for _ in range(HORIZON)]
            else:
                pending, self._pending = (self._pending, None)
                planned = pending.result()
                rows = planned if planned is not None else [self._tail.copy() for _ in range(HORIZON)]
            self._tail = rows[-1].copy()
            self._previous = rows[-2].copy()
            if not self._done:
                self._pending = asyncio.run_coroutine_threadsafe(self._plan(images, measured, self._tail.copy(), self._previous.copy()), self._loop)
            return np.stack([open_grippers_from_canonical(row) for row in rows]).astype(np.float32)

    def act_current(self, frames, state, instruction):
        """One request owns one observation; client owns the five-step lookahead."""
        if not instruction.strip():
            raise ValueError('the instruction is empty')
        measured = canonical_from_open_grippers(state)
        images = model_images(frames)
        with self._lock:
            now = self._clock()
            if self._new_trial(instruction, measured, now):
                self._start_trial(instruction)
            if self._pending is not None:
                raise ValueError('reset before switching execution modes')
            self._last_request = now
            self.requests += 1
            seed = measured.copy() if self._tail is None else self._tail.copy()
            previous = seed.copy() if self._previous is None else self._previous.copy()
            started = time.perf_counter()
            if self._done:
                rows = None
            else:
                rows = self._run(self._plan_current(images, measured, seed, previous))
            if rows is None:
                return {'actions': encode_array(np.zeros((1, 14), np.float32)),
                        'done': True, 'stationary_arms': [False, False],
                        'execution': 'client_pipelined'}
            self._tail, self._previous = rows[-1].copy(), rows[-2].copy()
            return {'actions': encode_array(np.stack([open_grippers_from_canonical(r) for r in rows]).astype(np.float32)),
                    'done': False, 'stationary_arms': list(map(bool, self._stationary)),
                    'execution': 'client_pipelined', 'plan_ms': (time.perf_counter()-started)*1000,
                    'timing': {**getattr(self, 'timing', {}), 'ik_ms': self._ik_ms}}

    async def _plan_current(self, images, measured, seed, previous):
        state = (await asyncio.to_thread(self._kinematics.encode, measured)).astype(np.float32)
        actions = await self._decide(images, state)
        if actions is None:
            self._done = True
            return None
        t = time.perf_counter()
        rows, self._stationary = await asyncio.to_thread(self._kinematics.plan, actions, state, seed, previous)
        self._ik_ms = (time.perf_counter() - t) * 1e3
        # Playback performs stationary-arm settling, not a server-side hard hold.
        return rows

    def reset(self, instruction: str | None=None) -> None:
        with self._lock:
            self._start_trial(instruction)

    def close(self) -> None:
        with self._lock:
            self._drop_pending()
            self._run(self._close_session())

    def status(self) -> dict[str, Any]:
        return {'status': 'ok', 'horizon': HORIZON, 'control_hz': 30, 'execution': 'async', 'playback_speed': 1.0, 'text_temperature': TEXT_TEMPERATURE, 'action_temperature': ACTION_TEMPERATURE, 'mount_height_m': self._mount_height_m, 'trials': self.trials, 'requests': self.requests}

    def _new_trial(self, instruction: str, measured: np.ndarray, now: float) -> bool:
        if self._session is None or instruction != self._instruction:
            return True
        pause = now - self._last_request
        at_zero = bool(np.max(np.abs(measured[ARM_INDICES])) <= ZERO_POSE_RAD)
        return pause >= STALE_TRIAL_S or (pause >= NEW_TRIAL_PAUSE_S and at_zero)

    def _start_trial(self, instruction: str | None) -> None:
        self._drop_pending()
        self._run(self._close_session())
        if instruction is not None:
            self._instruction = instruction
            context = EpisodeContext(session_id=uuid.uuid4().hex, prompt=instruction, robot_id='yam-hardware', action_space_id=self._embodiment_id)
            self._session = self._run(self._backend.open_session(context))
            self.trials += 1
            logger.info('trial %d: %r', self.trials, instruction)
        else:
            self._instruction = None
        self._trial_reset()

    def _trial_reset(self) -> None:
        self._pending: Future | None = None
        self._tail: np.ndarray | None = None
        self._previous: np.ndarray | None = None
        self._held: tuple[int, np.ndarray] | None = None
        self._sequence = 0
        self._done = False
        self.requests = 0
        self._kinematics.reset()

    def _drop_pending(self) -> None:
        if self._pending is not None:
            pending, self._pending = (self._pending, None)
            try:
                pending.result()
            except Exception:
                logger.exception("discarded the previous trial's last inference")

    def _run(self, coroutine):
        return asyncio.run_coroutine_threadsafe(coroutine, self._loop).result()

    async def _close_session(self) -> None:
        if self._session is not None:
            session, self._session = (self._session, None)
            await session.close()

    async def _plan(self, images, measured, seed, previous) -> list[np.ndarray] | None:
        state = (await asyncio.to_thread(self._kinematics.encode, measured)).astype(np.float32)
        actions = await self._decide(images, state)
        if actions is None:
            self._done = True
            return None
        rows, stationary = await asyncio.to_thread(self._kinematics.plan, actions, state, seed, previous)
        return self._hold_stationary_arm(rows, stationary, seed)

    async def _decide(self, images, state) -> np.ndarray | None:
        capture_time_ns = time.monotonic_ns()
        for _ in range(self._max_text_turns + 1):
            observation = StreamingObservation(observation_seq=self._sequence, capture_time_ns=capture_time_ns, deadline_budget_ms=1000.0 / 6.0, images=images, state=state, text_temperature=TEXT_TEMPERATURE, text_top_k=TEXT_TOP_K, action_temperature=ACTION_TEMPERATURE, action_top_k=ACTION_TOP_K)
            self._sequence += 1
            route, actions, task_done, text = (None, None, False, [])
            async for event in self._session.infer(observation):
                if isinstance(event, BackendRouteEvent):
                    route = event.route
                elif isinstance(event, BackendTaskDoneEvent):
                    task_done = True
                elif isinstance(event, BackendActionResult):
                    actions = np.asarray(event.actions, dtype=np.float64)
                elif isinstance(event, BackendTextDeltaEvent):
                    text.append(event.text)
            if text:
                logger.info('reasoning: %s', ''.join(text).strip()[-300:])
            if task_done:
                logger.info('the policy declared the task done; holding the last target')
                return None
            if actions is not None:
                self.timing = {**getattr(event, 'timing', {}), 'turns': _ + 1}
                if actions.shape != (HORIZON, 20):
                    raise RuntimeError(f'backend returned actions {actions.shape}, expected ({HORIZON}, 20)')
                return actions
            if route is not Route.TEXT:
                raise RuntimeError(f'turn ended on route {route} without actions')
        raise RuntimeError(f'no action chunk after {self._max_text_turns} reasoning turns')

    def _hold_stationary_arm(self, rows, stationary, start) -> list[np.ndarray]:
        arm = 0 if stationary[0] else 1 if stationary[1] else None
        if arm is None:
            self._held = None
            return rows
        joints = slice(0, 6) if arm == 0 else slice(7, 13)
        if self._held is None or self._held[0] != arm:
            self._held = (arm, np.asarray(start)[joints].copy())
        held = []
        for row in rows:
            row = row.copy()
            row[joints] = self._held[1]
            held.append(row)
        return held

def decode_array(value: Any, name: str) -> np.ndarray:
    if isinstance(value, list):
        return np.asarray(value)
    if not isinstance(value, dict) or set(value) != {'__numpy__', 'dtype', 'shape'}:
        raise ValueError(f'{name} has an invalid array encoding')
    dtype, shape = (np.dtype(value['dtype']), tuple(value['shape']))
    if dtype.kind not in 'biuf' or not shape or any((type(size) is not int or size < 1 for size in shape)):
        raise ValueError(f'{name} has an invalid dtype or shape')
    data = pybase64.b64decode(value["__numpy__"], validate=True)  # SIMD, 25x the stdlib
    if len(data) != int(np.prod(shape)) * dtype.itemsize:
        raise ValueError(f'{name} has an invalid byte length')
    return np.frombuffer(data, dtype=dtype).reshape(shape).copy()

MAX_CAMERA_PIXELS = 1280 * 720


def decode_camera(value: Any, name: str) -> np.ndarray:
    """A camera as an encoded numpy array, or JPEG: raw bytes (msgpack body) or {"__jpeg__": base64} (JSON body).
    JPEG decodes with Pillow/libjpeg-turbo, the robot protocol decoder (ora.robot.protocol) (same bytes -> same pixels)."""
    if isinstance(value, dict) and set(value) == {"__jpeg__"}:
        value = pybase64.b64decode(value["__jpeg__"], validate=True)
    if not isinstance(value, (bytes, bytearray, memoryview)):
        return decode_array(value, name)
    from io import BytesIO

    from PIL import Image

    try:
        with Image.open(BytesIO(value), formats=("JPEG",)) as image:
            if image.mode != "RGB" or image.width * image.height > MAX_CAMERA_PIXELS:
                raise ValueError(f"{name} must be an RGB JPEG of at most 1280x720, got {image.mode} {image.size}")
            return np.asarray(image)
    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError(f"{name} is not a valid JPEG") from error


def encode_array(value: np.ndarray) -> dict[str, Any]:
    value = np.ascontiguousarray(value)
    return {'__numpy__': base64.b64encode(value.tobytes()).decode('ascii'), 'dtype': value.dtype.str, 'shape': list(value.shape)}

def parse_act(payload: dict[str, Any]) -> tuple[tuple[np.ndarray, ...], np.ndarray, str]:
    missing = [key for key in (*REQUEST_CAMERAS, 'state', 'instruction') if key not in payload]
    if missing:
        raise ValueError(f'missing fields: {missing}')
    frames = tuple((decode_camera(payload[name], name) for name in REQUEST_CAMERAS))
    frames = tuple((frame.astype(np.uint8) if frame.dtype != np.uint8 else frame for frame in frames))
    state = decode_array(payload['state'], 'state').astype(np.float64).reshape(-1)
    if state.shape != (14,) or not np.isfinite(state).all():
        raise ValueError(f'state must be 14 finite values, got {state.shape}')
    grippers = state[list(GRIPPER_INDICES)]
    if np.any(grippers < 0) or np.any(grippers > 1):
        raise ValueError('grippers must be in [0, 1]')
    return (frames, state, str(payload['instruction']))

def make_handler(server: AsyncChunkServer):

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, format, *args):
            logger.debug(format, *args)

        def _reply(self, code: int, body: dict[str, Any]) -> None:
            data = json.dumps(body, separators=(',', ':')).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _payload(self) -> dict[str, Any]:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 <= length <= MAX_REQUEST_BYTES:
                raise ValueError('request body too large')
            payload = orjson.loads(self.rfile.read(length) or b'{}')
            if not isinstance(payload, dict):
                raise ValueError('the request body must be a JSON object')
            return payload

        def do_GET(self):
            if self.path.rstrip('/') == '/health':
                return self._reply(200, server.status())
            self._reply(404, {'error': 'not found'})

        def do_POST(self):
            route = self.path.rstrip('/')
            try:
                payload = self._payload()
                if route == '/act':
                    frames, state, instruction = parse_act(payload)
                    started = time.perf_counter()
                    if payload.get('execution') == 'client_pipelined':
                        result = server.act_current(frames, state, instruction)
                        result['observation_seq'] = payload.get('observation_seq')
                        result['latency_ms'] = (time.perf_counter()-started)*1000
                        return self._reply(200, result)
                    if payload.get('execution') not in (None, 'async'):
                        raise ValueError('unsupported execution mode')
                    actions = server.act(frames, state, instruction)
                    latency = (time.perf_counter() - started) * 1000.0
                    return self._reply(200, {'actions': encode_array(actions), 'latency_ms': latency})
                if route == '/reset':
                    server.reset(payload.get('instruction'))
                    return self._reply(200, server.status())
                return self._reply(404, {'error': 'not found'})
            except ValueError as error:
                return self._reply(400, {'error': str(error)})
            except Exception as error:
                logger.exception('request failed')
                return self._reply(500, {'error': f'{type(error).__name__}: {error}'})
    return Handler

def serve(server: AsyncChunkServer, host: str, port: int) -> ThreadingHTTPServer:
    httpd = ThreadingHTTPServer((host, port), make_handler(server))
    httpd.daemon_threads = True
    return httpd
