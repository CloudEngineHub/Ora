"""CPU side of a robot shard (omni_yam.front): request parsing, camera crops and mink IK per robot.

The shard owns the YamKinematics (IK continuity state) of its robots and runs with one BLAS thread, so N robots plan
in parallel on N cores without the 100+-thread pools a per-robot bridge spawned. No torch, no SGLang.
"""
import time

import msgpack
import numpy as np
import orjson

from omni_yam.act_server import MAX_REQUEST_BYTES, model_images, parse_act
from omni_yam.kinematics import YamKinematics, canonical_from_open_grippers

_KIN: dict[int, YamKinematics] = {}
_MOUNT = [None]


def init(mount_height_m) -> None:
    _MOUNT[0] = mount_height_m


def _kin(robot: int) -> YamKinematics:
    k = _KIN.get(robot)
    if k is None:
        k = _KIN[robot] = YamKinematics(mount_height_m=_MOUNT[0])
    return k


def warm(robot: int) -> None:
    _kin(robot)


def prep(robot: int, body: bytes, msgpack_body: bool = False):
    """/act body (JSON, or msgpack with JPEG bytes) -> model images, canonical measured joints, encoded EEF state."""
    t = time.perf_counter()
    if len(body) > MAX_REQUEST_BYTES:
        raise ValueError("request body too large")
    try:
        payload = msgpack.unpackb(body, raw=False) if msgpack_body else orjson.loads(body or b"{}")
    except (ValueError, msgpack.UnpackException) as error:
        raise ValueError(f"invalid request body: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError("the request body must be a JSON object")
    frames, state, instruction = parse_act(payload)
    if not instruction.strip():
        raise ValueError("the instruction is empty")
    measured = canonical_from_open_grippers(state)
    images = model_images(frames)
    enc = _kin(robot).encode(measured).astype(np.float32)
    meta = {"execution": payload.get("execution"), "observation_seq": payload.get("observation_seq"),
            "prep_ms": (time.perf_counter() - t) * 1e3}
    return images, measured, enc, instruction, meta


def plan(robot: int, actions, state, seed, previous):
    t = time.perf_counter()
    rows, stationary = _kin(robot).plan(actions, state, seed, previous)
    return rows, stationary, (time.perf_counter() - t) * 1e3


def reset(robot: int) -> None:
    _kin(robot).reset()
