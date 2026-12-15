"""MCAP serialization of a playground episode; imported only in the recorder process (recording.py).

The episode uses the schema v2 topics listed in docs/playground.md. Camera topics are foxglove.CompressedVideo
(H.264 Annex B, one access unit per message, SPS/PPS on every keyframe), not per-frame PNGs.
"""

from __future__ import annotations

import json
import math
import subprocess
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
from foxglove_schemas_protobuf.CompressedVideo_pb2 import CompressedVideo
from foxglove_schemas_protobuf.JointStates_pb2 import JointStates
from foxglove_schemas_protobuf.Log_pb2 import Log
from mcap.writer import Writer
from mcap_protobuf.schema import register_schema

from ora.playground.recording import CMD, EFF, Q, VEL

JOINT_NAMES = [f"{s}_joint{i}" for s in ("left",) for i in range(1, 7)] + ["left_left_finger"] + \
    [f"right_joint{i}" for i in range(1, 7)] + ["right_left_finger"]  # canonical 14 (1 = closed grippers)
ARMS, GRIPPERS = [i for i in range(14) if i not in (6, 13)], [6, 13]
CAMERAS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
IMAGES = ("head", "left_wrist", "right_wrist")
SCHEMA = "http://json-schema.org/draft-07/schema#"


def plain(v):
    """Strict JSON: wire ndarrays and numpy values to lists / scalars, non-finite floats to null."""
    if isinstance(v, dict):
        if v.get("__ndarray__"):
            return plain(np.frombuffer(v["data"], dtype=np.dtype(v["dtype"])).reshape(v["shape"]))
        return {str(k): plain(x) for k, x in v.items() if not isinstance(x, (bytes, bytearray))}
    if isinstance(v, np.ndarray):
        return plain(v.tolist())
    if isinstance(v, np.generic):
        return plain(v.item())
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def json_schema(v):
    if isinstance(v, dict):
        return {"type": "object", "properties": {k: json_schema(x) for k, x in v.items()}, "additionalProperties": True}
    if isinstance(v, list):
        return {"type": "array", "items": json_schema(next((x for x in v if x is not None), None))}
    if v is None:
        return {}
    return {"type": "boolean" if isinstance(v, bool) else "string" if isinstance(v, str) else ["number", "null"]}


def stamp(msg, ns):
    msg.seconds, msg.nanos = divmod(int(ns), 1_000_000_000)


def revision() -> dict:
    root = Path(__file__).resolve().parents[2]
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=2)
        if r.returncode == 0:
            dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root, capture_output=True,
                                   text=True, timeout=2).stdout.strip()  # fmt: skip
            return {"one_model_commit": r.stdout.strip(), "one_model_dirty": bool(dirty)}
    except (OSError, subprocess.TimeoutExpired):
        pass
    rev = root / "REVISION"  # a git-archive'd tree
    return {"one_model_commit": rev.read_text().strip()} if rev.is_file() else {}


class H264:
    """One camera: libx264, zero latency (one packet per frame, no B-frames), a keyframe every ``gop`` frames."""

    def __init__(self, h, w, gop=30, crf=20):
        import av

        self.av, self.n, self.shape = av, 0, (h, w)
        c = self.ctx = av.CodecContext.create("libx264", "w")
        c.height, c.width, c.pix_fmt, c.time_base, c.gop_size, c.thread_count = h + h % 2, w + w % 2, "yuv420p", Fraction(1, 30), gop, 1
        c.options = {"preset": "veryfast", "tune": "zerolatency", "crf": str(crf)}

    def encode(self, rgb: np.ndarray) -> tuple[bytes, bool]:
        h, w = self.shape
        if h % 2 or w % 2:  # 4:2:0 needs even sizes: repeat the last row / column
            rgb = np.pad(rgb, ((0, h % 2), (0, w % 2), (0, 0)), mode="edge")
        frame = self.av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24").reformat(format="yuv420p")
        frame.pts, self.n = self.n, self.n + 1
        packets = self.ctx.encode(frame)
        return b"".join(bytes(p) for p in packets), any(p.is_keyframe for p in packets)


class EpisodeLog:
    def __init__(self, stream, meta: dict):
        self.writer = Writer(stream, chunk_size=1 << 20)
        self.writer.start(library="ora playground recorder v2")
        self.start_ns = int(meta.get("start_monotonic_ns") or time.monotonic_ns())
        self.offset = time.time_ns() - time.monotonic_ns()  # fixed per file: log times are Unix ns
        self.channels, self.counts, self.turns, self.video, self.last_capture = {}, {}, {}, {}, None
        self.episode("start", {**meta, **revision(), "schema_version": 2, "unix_minus_monotonic_ns": self.offset,
                               "joint_names": JOINT_NAMES, "camera_keys": list(CAMERAS)}, self.start_ns)  # fmt: skip
        self.episode("conventions", {
            "clock": "MCAP log/publish times are Unix ns: monotonic source times plus a fixed per-file offset",
            "state": "/state, /action_intp: JointStates of the 12 arm joints (rad, rad/s, Nm), every control tick; "
                     "normalized grippers (1 = closed) in /motor.gripper; 14D rows keep grippers at 6 and 13",
            "sim_time": "/motor.sim_time_s: the simulated clock (lockstep stands still while a chunk is late)",
            "images": "/observation/image/*: H.264 (foxglove.CompressedVideo) of each policy capture the station handed "
                      "out (the model frames before the wire JPEG), once per capture; /policy/observation.capture_seq "
                      "says which capture each model observation carried (a reasoning replay repeats it)",
            "joint_commands": "/policy/action: raw 20D EEF chunk before IK; /action.position.step_N: planned 14-joint knots "
                              "after IK; /action_intp: the per-tick command; /state: measured"}, self.start_ns)  # fmt: skip

    # ---- low level
    def wall(self, ns):
        return max(0, int(ns) + self.offset)

    def _write(self, topic, data, ns, source_ns=None):
        n = self.counts.get(topic, 0)
        self.writer.add_message(self.channels[topic], self.wall(ns), data, publish_time=self.wall(ns if source_ns is None else source_ns),
                                sequence=n % 2**32)  # fmt: skip
        self.counts[topic] = n + 1

    def json(self, topic, payload, ns, source_ns=None):
        payload = plain(payload)
        if topic not in self.channels:
            schema = {"$schema": SCHEMA, **json_schema(payload)}
            if topic == "/episode":
                schema["properties"]["data"] = {"type": "object", "additionalProperties": True}
            sid = self.writer.register_schema("ora.playground." + topic.strip("/").replace("/", "."), "jsonschema",
                                              json.dumps(schema).encode())  # fmt: skip
            self.channels[topic] = self.writer.register_channel(topic, "json", sid)
        self._write(topic, json.dumps(payload, allow_nan=False, separators=(",", ":")).encode(), ns, source_ns)

    def proto(self, topic, msg, ns, source_ns=None):
        if topic not in self.channels:
            self.channels[topic] = self.writer.register_channel(topic, "protobuf", register_schema(self.writer, type(msg)))
        self._write(topic, msg.SerializeToString(), ns, source_ns)

    def episode(self, event, data, ns):
        self.json("/episode", {"event": event, "data": data}, ns)

    def log(self, text, ns, level=4):
        msg = Log(level=level, message=str(text)[:4000], name="playground", file="", line=0)
        stamp(msg.timestamp, self.wall(ns))
        self.proto("/logs", msg, ns)

    # ---- records
    def handle(self, kind, payload, ns):
        if kind == "ticks":
            self.ticks(payload)
        elif kind == "chunk":
            self.chunk(payload, ns)
        elif kind == "event":
            self.event(payload, ns)
        elif kind == "execution":
            self.json("/execution", payload, ns)
            if payload.get("fault"):
                self.log(payload["fault"], ns)
        else:
            self.episode(kind, payload, ns)

    def joints(self, topic, ns, fields):
        msg = JointStates()
        stamp(msg.timestamp, self.wall(ns))
        for i in ARMS:
            j = msg.joints.add(name=JOINT_NAMES[i])
            for name, row in fields.items():
                if math.isfinite(row[i]):
                    setattr(j, name, float(row[i]))
        self.proto(topic, msg, ns, ns)

    def ticks(self, rows):
        for r in rows:
            ns = int(r[0] * 1e9)
            q, cmd, vel, eff = r[Q], r[CMD], r[VEL], r[EFF]
            self.joints("/state", ns, {"position": q, "velocity": vel, "effort": eff})
            if np.isfinite(cmd).any():
                self.joints("/action_intp", ns, {"position": cmd})
            grip = {"names": ["left", "right"], "position": q[GRIPPERS]}
            for key, v in (("velocity", vel), ("effort", eff), ("action_intp", cmd)):
                if np.isfinite(v[GRIPPERS]).all():
                    grip[key] = v[GRIPPERS]
            self.json("/motor", {"gripper": grip, "sim_time_s": r[1]}, ns, ns)

    def observation(self, meta, images, ns):
        src = int(meta["copy_monotonic_s"] * 1e9) if meta.get("copy_monotonic_s") else ns
        self.json("/observation", meta, ns, src)
        for key, name, im in zip(CAMERAS, IMAGES, images or ()):  # None: the station had no free slot (dropped)
            enc = self.video.get(name)
            if enc is None or enc.shape != im.shape[:2]:  # a new camera pipeline: a new stream, starting on a keyframe
                enc = self.video[name] = H264(*im.shape[:2])
            data, _ = enc.encode(im)
            msg = CompressedVideo(frame_id=key, format="h264", data=data)
            stamp(msg.timestamp, self.wall(src))
            self.proto(f"/observation/image/{name}", msg, ns, src)

    def chunk(self, p, ns):
        actions = np.asarray(p.pop("actions"), np.float64).reshape(-1, 20) if p.get("actions") is not None else np.zeros((0, 20))
        plan = p.pop("plan", None)
        self.json("/policy/action", {**p, "eef": {f"step_{i}": row for i, row in enumerate(actions)}, "received_monotonic_ns": ns}, ns)
        if plan is not None:
            knots = np.asarray(plan.pop("knots"))
            self.json("/action", {**p, **plan, "joint_names": JOINT_NAMES,
                                  "position": {f"step_{i}": row for i, row in enumerate(knots)}}, ns)  # fmt: skip

    def event(self, ev, ns):
        """A model protocol message the client forwarded (record_event)."""
        kind = ev.get("type")
        if kind == "observation":  # what the model was sent (images stripped); capture_seq links /observation
            seq = ev.get("capture_seq")
            self.json("/policy/observation", {**ev, "replay": seq is not None and seq == self.last_capture, "received_monotonic_ns": ns}, ns)
            self.last_capture = seq if seq is not None else self.last_capture
            return
        if kind not in ("text_delta", "text_done"):
            self.episode(kind or "event", {**{k: v for k, v in ev.items() if k not in ("actions", "images")}, "received_monotonic_ns": ns}, ns)
        turn = ev.get("turn_id")
        if kind == "route" and ev.get("route") == "text":
            self.turns[turn] = {"session_id": ev.get("session_id"), "turn_id": turn, "observation_seq": ev.get("observation_seq"),
                                "text": "", "started_monotonic_ns": ns}  # fmt: skip
        elif kind == "text_delta" and turn in self.turns:
            self.turns[turn]["text"] += str(ev.get("text", ""))
        elif kind == "text_done" and turn in self.turns:
            self._reasoning(turn, ns, True)
        elif kind == "error":
            self.log(ev.get("message") or ev, ns)

    def _reasoning(self, turn, ns, complete):
        self.json("/policy/reasoning", {**self.turns.pop(turn), "completed": complete, "ended_monotonic_ns": ns}, ns)

    def finish(self, reason, stats, ns):
        for turn in list(self.turns):  # interrupted turns keep their partial text
            self._reasoning(turn, ns, False)
        self.episode("end", {"reason": reason, "stats": stats, "message_counts": dict(self.counts)}, ns)
        self.writer.finish()
