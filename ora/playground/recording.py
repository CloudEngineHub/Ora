"""Episode MCAP recording for playground stations (schema v2).

The station only enqueues; it never waits for the recorder:
- control thread: ``TickRing.push`` copies one row into a preallocated ring (no lock, no allocation, no IO);
- event loop / camera threads: ``Recorder.put`` is a bounded ``put_nowait`` of a small message (a full queue drops
  and counts); ``observation`` only numbers the capture and hands it to the recorder's copy thread, which copies
  the frames into a free shared-memory slot (numpy releases the GIL for it), so no pixels are pickled and the
  policy frame's send never waits; no free slot = the capture's frames are dropped and counted;
- a drain thread ships ring rows to the writer in blocks every 20 ms (overrun = dropped rows, counted);
- one spawned, niced writer process per episode file owns all serialization, H.264 encoding and disk IO
  (mcap_log.py); ``close`` (never called on a control thread) finalizes it with a deadline, else kills it and
  leaves ``<file>.partial``. A stalled or dead writer therefore costs the robot nothing but lost records.
"""

from __future__ import annotations

import collections
import importlib.util
import multiprocessing as mp
import os
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import shared_memory
from pathlib import Path

import numpy as np

DEPS = ("mcap", "mcap_protobuf", "foxglove_schemas_protobuf", "av")
# ring row: wall monotonic s, sim time s, then measured q / command / velocity / effort (canonical 14, NaN = n/a)
Q, CMD, VEL, EFF = (slice(2 + 14 * i, 16 + 14 * i) for i in range(4))
COLS = 2 + 4 * 14
SLOTS = 32  # policy captures in flight to the writer (~5 s at 6 Hz: covers its start); pages are touched lazily
# model -> client protocol messages the client forwards to a recording station as record_event (arrays stripped)
REC_DOWN = {"route", "text_delta", "text_done", "action_chunk", "observation_status", "debug", "error", "episode_started",
            "episode_closed", "chat_started", "prefill_applied"}


def available() -> str | None:
    """None if the writer's packages are importable, else what is missing (checked without importing them)."""
    missing = [m for m in DEPS if importlib.util.find_spec(m) is None]
    return f"recording needs {', '.join(missing)} (see envs/abc-sim)" if missing else None


class TickRing:
    """Single producer (the control thread), single consumer (the drain thread)."""

    def __init__(self, size: int = 1 << 14):
        self.buf, self.size, self.n = np.full((size, COLS), np.nan), size, 0

    def push(self, t, sim_t, q, cmd=None, vel=None, eff=None):
        r = self.buf[self.n % self.size]
        r[0], r[1], r[Q] = t, np.nan if sim_t is None else sim_t, q
        r[CMD] = np.nan if cmd is None else cmd
        if vel is not None:
            r[VEL] = vel
        if eff is not None:
            r[EFF] = eff
        self.n += 1  # publish the row (a plain int store under the GIL)


def slot_view(shm, slot, slot_bytes, shapes):
    """The frames of ``slot`` as arrays over the shared memory (byte 0..SLOTS-1: busy flags)."""
    off, out = SLOTS + slot * slot_bytes, []
    for s in shapes:
        out.append(np.ndarray(s, np.uint8, shm.buf, off))
        off += int(np.prod(s))
    return out


class SimStateLog:
    """Sim episodes: the compiled scene (``<stem>.mjb``, meshes and textures included) and the full state at ``hz``
    (time, qpos, mocap poses) in ``<stem>.simstate.npz``, for an offline re-render (e.g. Blender) of the episode.
    ``tap`` runs on the control thread: one array copy per sample, no IO; the files are written off it."""

    def __init__(self, mcap_path, model, hz: float = 30.0):
        import mujoco

        self.stem, self.dt, self.next, self.rows = str(mcap_path)[: -len(".mcap")], 1.0 / hz, 0.0, []
        self.nq, self.nmocap = model.nq, model.nmocap
        self._save = threading.Thread(target=mujoco.mj_saveModel, args=(model, self.stem + ".mjb", None), daemon=True)
        self._save.start()  # the model is read only; its pages are shared with the live scene

    def tap(self, data):
        if data.time + 1e-9 >= self.next:
            self.next = data.time + self.dt
            self.rows.append((data.time, data.qpos.copy(), data.mocap_pos.copy(), data.mocap_quat.copy()))

    def close(self) -> dict:
        self._save.join(timeout=30)
        rows = self.rows
        np.savez(self.stem + ".simstate.npz", time=np.array([r[0] for r in rows]),
                 qpos=np.array([r[1] for r in rows]).reshape(len(rows), self.nq),
                 mocap_pos=np.array([r[2] for r in rows]).reshape(len(rows), self.nmocap, 3),
                 mocap_quat=np.array([r[3] for r in rows]).reshape(len(rows), self.nmocap, 4))
        return {"simstate": self.stem + ".simstate.npz", "model": self.stem + ".mjb", "samples": len(rows)}


class Recorder:
    """One episode file. ``put``/``observation``/``ring.push`` never block; ``close`` blocks its caller (a worker thread)."""

    def __init__(self, path, meta: dict, queue_size: int = 512):
        self.path, self.dropped, self.error = Path(path), collections.Counter(), None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        meta = {**meta, "start_monotonic_ns": time.monotonic_ns()}
        ctx = mp.get_context("spawn")  # never fork a process holding EGL contexts and control threads
        self.q = ctx.Queue(queue_size)
        self.q._ignore_epipe = True  # a killed writer: the feeder thread exits quietly
        self.ring, self.read, self.seq, self.closed, self.sim = TickRing(), 0, 0, False, None
        self.shm, self.slot_bytes, self._claim = None, 0, threading.Lock()
        self._copy = ThreadPoolExecutor(1, thread_name_prefix="mcap-copy")  # frames into shared memory
        self._result, send = ctx.Pipe(duplex=False)
        self.proc = ctx.Process(target=_writer, args=(str(self.path), meta, self.q, send, os.getpid()), name="mcap-writer",
                                daemon=True)  # fmt: skip
        self._send, self._stop = send, threading.Event()
        # the spawn itself (fork + exec) and the drain run off the caller's thread; the queue already accepts
        self._drain = threading.Thread(target=self._run, name="mcap-drain", daemon=True)
        self._drain.start()

    def put(self, kind: str, payload) -> bool:
        if self.closed:
            return False
        try:
            self.q.put_nowait((kind, payload, time.monotonic_ns()))
            return True
        except queue.Full:
            self.dropped[kind] += 1
            return False

    # station records ----------------------------------------------------------------------------------------------
    def observation(self, cap: dict, request_id, quality: int) -> int:
        """A policy capture (the model frames + proprio the station hands out); returns its capture_seq at once."""
        self.seq = seq = self.seq + 1
        meta = {"capture_seq": seq, "request_id": request_id, "state": cap.get("state"), "q": cap.get("q"),
                "copy_monotonic_s": cap.get("t_copy"), "image_shapes": [list(im.shape) for im in cap["images"]],
                "wire": "raw" if quality == 0 else f"jpeg q{quality}", "metrics": dict(cap.get("metrics") or {})}  # fmt: skip
        try:
            self._copy.submit(self._observe, meta, list(cap["images"]))
        except RuntimeError:  # closing
            pass
        return seq

    def _observe(self, meta, images):  # the copy thread
        slot = self._frames(images)
        if slot is None:
            self.dropped["frames"] += 1
        meta.update(frames=slot is not None, slot=slot, shm=self.shm and self.shm.name, slot_bytes=self.slot_bytes)
        if not self.put("observation", meta) and slot is not None:
            self.shm.buf[slot] = 0  # never reached the writer: free the slot

    def _frames(self, images) -> int | None:
        """Copy the frames into a free slot (one memcpy each, the GIL released); None = no free slot."""
        need = sum(im.nbytes for im in images)
        with self._claim:  # vs. a concurrent capture and close(); the copies are a few hundred us
            if self.closed:
                return None
            if self.shm is None:  # sized by the first capture (a later, bigger camera pipeline drops its frames)
                self.slot_bytes = -(-need // 4096) * 4096
                self.shm = shared_memory.SharedMemory(create=True, size=SLOTS + SLOTS * self.slot_bytes)
                self.shm.buf[:SLOTS] = bytes(SLOTS)
            free = [i for i in range(SLOTS) if not self.shm.buf[i]] if need <= self.slot_bytes else []  # lowest first
            if not free:
                return None
            self.shm.buf[free[0]] = 1  # busy until the writer has encoded it
            for dst, im in zip(slot_view(self.shm, free[0], self.slot_bytes, [im.shape for im in images]), images):
                np.copyto(dst, im)
            return free[0]

    def chunk(self, m: dict, actions, job=None):
        """An execute: the raw 20D chunk (before IK) and, with ``submit``, the planned joint knots (after IK)."""
        ident = {k: m[k] for k in ("id", "turn_id", "observation_seq", "speed", "pipeline", "capture") if k in m}
        plan = None if job is None or getattr(job, "knots", None) is None else {
            "identity": job.identity, "knots": job.knots, "stationary": job.stationary, "prepared_monotonic_s": job.prepared_at}
        self.put("chunk", {**ident, "actions": np.asarray(actions), "plan": plan, "skipped": bool(getattr(job, "skipped", False))})

    # lifecycle -----------------------------------------------------------------------------------------------------
    def _run(self):
        try:
            self.proc.start()
        except Exception as exc:  # noqa: BLE001 - reported, the station keeps running
            self.error = f"recorder failed to start: {exc}"
            return
        finally:
            self._send.close()
        while not self._stop.wait(0.02):
            self._ship()
            if not self.proc.is_alive() and self.error is None:
                self.error = "recorder exited; partial file retained"
        self._ship()

    def _ship(self):
        n, size = self.ring.n, self.ring.size
        lo = max(self.read, n - size + 64)  # rows the producer may be overwriting are skipped, not torn
        lost = lo - self.read
        if n > lo and not self.put("ticks", self.ring.buf[np.arange(lo, n) % size]):  # fancy index = a private copy
            lost += n - lo
        self.dropped["ticks"] += lost
        self.read = n

    def status(self) -> dict:
        out = {"path": str(self.path), "name": self.path.name, "captures": self.seq, "dropped": {k: v for k, v in self.dropped.items() if v}}
        return {**out, "error": self.error} if self.error else out

    def close(self, reason: str = "stopped", timeout: float = 30.0) -> dict:
        """Flush the ring, send ``finish``, wait for the writer (``timeout`` s), else kill it (partial file kept)."""
        if self.closed:
            return self.status()
        self._copy.shutdown(wait=True)  # copies never block: at most a few in flight
        self._stop.set()
        self._drain.join(timeout=2)
        with self._claim:
            self.closed = True
        out = self.status()
        try:
            self.q.put(("finish", {"reason": reason, "dropped": out["dropped"]}, time.monotonic_ns()), timeout=3)
            result = self._result.recv() if self._result.poll(timeout) else {"error": "writer flush timed out"}
        except (queue.Full, EOFError, OSError) as exc:
            result = {"error": f"writer not draining ({type(exc).__name__})"}
        self.proc.join(timeout=2)
        if self.proc.is_alive():
            self.proc.kill()  # only the recorder process; SIGKILL also ends a stopped one
            self.proc.join(timeout=2)
        self.q.cancel_join_thread()
        self.q.close()
        self._result.close()
        with self._claim:
            if self.shm is not None:
                self.shm.close()
                self.shm.unlink()
        if self.sim is not None:
            try:
                out.update(self.sim.close())
            except Exception as exc:  # noqa: BLE001 - the MCAP is still saved
                out["simstate_error"] = repr(exc)[:200]
        if "error" in result:
            out["error"] = f"{result['error']}; partial file: {self.path}.partial"
        else:
            out.update(bytes=self.path.stat().st_size, messages=result["messages"])
        return out


def _writer(path, meta, incoming, result, parent):
    """The writer process: niced, single-threaded encoders, the file finalized only by an atomic link."""
    os.nice(10)
    from ora.playground.mcap_log import EpisodeLog

    final, partial, shm = Path(path), Path(path + ".partial"), None
    try:
        if final.exists():
            raise FileExistsError(final)
        with partial.open("xb") as stream:
            log, finish, last = EpisodeLog(stream, meta), None, time.monotonic()
            while finish is None:
                try:
                    kind, payload, ns = incoming.get(timeout=0.05)
                    if kind == "finish":
                        finish = (payload, ns)
                    elif kind == "observation":
                        slot, name = payload.pop("slot"), payload.pop("shm")
                        images = None
                        if slot is not None:
                            shm = shm or shared_memory.SharedMemory(name)
                            images = slot_view(shm, slot, payload.pop("slot_bytes"), payload["image_shapes"])
                        log.observation(payload, images, ns)
                        if slot is not None:
                            del images
                            shm.buf[slot] = 0  # encoded: the station may reuse it
                    else:
                        log.handle(kind, payload, ns)
                except queue.Empty:
                    pass
                if time.monotonic() - last >= 1:
                    last = time.monotonic()
                    if os.getppid() != parent:  # the station died: finalize what arrived
                        finish = ({"reason": "station exited", "dropped": {}}, time.monotonic_ns())
            log.finish(finish[0]["reason"], {"producer_dropped": finish[0]["dropped"]}, finish[1])
            stream.flush()
            os.fsync(stream.fileno())
        os.link(partial, final)  # never overwrites, even if someone created the name meanwhile
        partial.unlink()
        result.send({"messages": sum(log.counts.values())})
    except BaseException as exc:  # noqa: BLE001 - reported to the station
        try:
            result.send({"error": f"{type(exc).__name__}: {exc}"})
        except OSError:
            pass
    finally:
        if shm is not None:
            shm.close()
