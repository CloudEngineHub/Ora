r"""Serving front: one asyncio process for every robot and client of a node, data-parallel over N GPU engines.

    robots  --HTTP /act /reset /health--> robot shards (W procs, 1 loop each) --\    /-- engine 0 (GPU a)
    clients --WebSocket (playground, ABC, robots)--> front main (byte proxy) ----+--+--- engine 1 (GPU b) ...

Replaces one bridge process per robot (private loop thread + ThreadingHTTPServer + full BLAS pool each). A shard
serves its robots' ports on one uvloop, parses/crops/plans IK in place (1 BLAS thread, no torch, ~450 MB) and talks
to the engines directly: no extra hop for the ~4 MB observation. A robot trial or a WebSocket connection is placed on
the engine with the fewest live sessions (one counter shared by every process) and stays there (its KV cache lives
on that engine). WebSocket traffic is proxied at the byte level, so every client control is unchanged.
Robot semantics (trial detection, async/client-pipelined execution, stationary hold) are AsyncChunkServer's.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"  # inherited by the workers before they import numpy

import argparse
import asyncio
import logging
import multiprocessing as mp
import time
import uuid

import numpy as np
import orjson
from aiohttp import web

from ora.inference.streaming.backend import EpisodeContext
from omni_yam import worker
from omni_yam.act_server import (ARM_INDICES, HORIZON, MAX_REQUEST_BYTES, MOUNT_HEIGHT_M, NEW_TRIAL_PAUSE_S,
                                 STALE_TRIAL_S, ZERO_POSE_RAD, AsyncChunkServer, encode_array)  # fmt: skip
from omni_yam.kinematics import open_grippers_from_canonical
from omni_yam.remote import RemoteBackend

logger = logging.getLogger("omni.front")
EMBODIMENT = "xdof_bimanual_chunk_rel_eef_rot6d_measured_anchor"


class Router:
    """Least-live-sessions placement over the engines (counter shared across processes); sessions stay put."""

    def __init__(self, engines, live, jpeg) -> None:
        self.backends = [RemoteBackend(s) for s, _ in engines]
        self.ws_ports, self.live, self.jpeg = [int(p) for _, p in engines], live, jpeg

    def image_encoding(self) -> dict:
        """Camera encoding clients should send (one node-wide setting, the UI's control): JPEG quality or raw."""
        q = self.jpeg.value
        return {"format": "jpeg", "quality": q} if q > 0 else {"format": "raw"}

    def set_image_encoding(self, payload) -> dict:
        if not isinstance(payload, dict) or payload.get("format") not in ("jpeg", "raw"):
            raise ValueError('image_encoding needs {"format": "jpeg" | "raw", "quality": 1..95}')
        q = payload.get("quality", 85) if payload["format"] == "jpeg" else 0
        if payload["format"] == "jpeg" and (type(q) is not int or not 1 <= q <= 95):
            raise ValueError("JPEG quality must be an integer in 1..95")
        self.jpeg.value = q
        logger.info("image encoding -> %s", self.image_encoding())
        return self.image_encoding()

    def take(self) -> int:
        with self.live.get_lock():
            i = min(range(len(self.ws_ports)), key=self.live.__getitem__)
            self.live[i] += 1
        return i

    def give(self, i: int) -> None:
        with self.live.get_lock():
            self.live[i] -= 1


class Robot:
    """AsyncChunkServer on the shared loop: same state machine, IK/crops on its worker, session on a routed engine."""

    _decide = AsyncChunkServer._decide
    _hold_stationary_arm = AsyncChunkServer._hold_stationary_arm

    def __init__(self, idx: int, port: int, router: Router, mount_height_m) -> None:
        self.idx, self.port, self.router = idx, port, router
        self._mount_height_m, self._max_text_turns, self._embodiment_id = mount_height_m, 4, EMBODIMENT
        self._lock = asyncio.Lock()
        self._session = self._engine = self._instruction = self._last_request = None
        self.trials = self.requests = 0
        self._ik_ms, self._stationary, self.timing = 0.0, (False, False), {}
        self._clear()

    async def _w(self, fn, *args):  # CPU step off the loop thread: the shard's other robots keep their I/O
        return await asyncio.to_thread(fn, self.idx, *args)

    def _clear(self) -> None:
        self._pending = self._tail = self._previous = self._held = None
        self._sequence, self._done, self.requests = 0, False, 0

    async def _trial_reset(self) -> None:
        self._clear()
        await self._w(worker.reset)

    def _new_trial(self, instruction, measured, now) -> bool:
        if self._session is None or instruction != self._instruction:
            return True
        pause = now - self._last_request
        at_zero = bool(np.max(np.abs(measured[ARM_INDICES])) <= ZERO_POSE_RAD)
        return pause >= STALE_TRIAL_S or (pause >= NEW_TRIAL_PAUSE_S and at_zero)

    async def _drop_pending(self) -> None:
        if self._pending is not None:
            pending, self._pending = self._pending, None
            try:
                await pending
            except Exception:
                logger.exception("robot %d: discarded the previous trial's last inference", self.port)

    async def _close_session(self) -> None:
        if self._session is not None:
            session, self._session = self._session, None
            try:
                await session.close()
            finally:
                self.router.give(self._engine)

    async def _start_trial(self, instruction) -> None:
        await self._drop_pending()
        await self._close_session()
        self._instruction = instruction
        if instruction is not None:
            context = EpisodeContext(session_id=uuid.uuid4().hex, prompt=instruction, robot_id="yam-hardware",
                                     action_space_id=EMBODIMENT)  # fmt: skip
            self._engine = self.router.take()
            try:
                self._session = await self.router.backends[self._engine].open_session(context)
            except BaseException:
                self.router.give(self._engine)
                raise
            self.trials += 1
            logger.info("robot %d trial %d on engine %d: %r", self.port, self.trials, self._engine, instruction)
        await self._trial_reset()

    async def _plan_rows(self, images, state, seed, previous):
        actions = await self._decide(images, state)
        if actions is None:
            self._done = True
            return None
        rows, stationary, self._ik_ms = await self._w(worker.plan, actions, state, seed, previous)
        return rows, stationary

    async def _plan(self, images, state, seed, previous):  # server-pipelined: hold a stationary arm here
        out = await self._plan_rows(images, state, seed, previous)
        return None if out is None else self._hold_stationary_arm(out[0], out[1], seed)

    async def act(self, body: bytes, msgpack_body: bool = False) -> dict:
        t0 = time.perf_counter()
        images, measured, state, instruction, meta = await self._w(worker.prep, body, msgpack_body)
        mode = meta["execution"]
        if mode not in (None, "async", "client_pipelined"):
            raise ValueError("unsupported execution mode")
        async with self._lock:
            now = time.monotonic()
            if self._new_trial(instruction, measured, now):
                await self._start_trial(instruction)
            if mode == "client_pipelined":
                if self._pending is not None:
                    raise ValueError("reset before switching execution modes")
                self._last_request = now
                self.requests += 1
                seed = measured.copy() if self._tail is None else self._tail.copy()
                previous = seed.copy() if self._previous is None else self._previous.copy()
                started = time.perf_counter()
                out = None if self._done else await self._plan_rows(images, state, seed, previous)
                if out is None:
                    return {"actions": encode_array(np.zeros((1, 14), np.float32)), "done": True,
                            "stationary_arms": [False, False], "execution": "client_pipelined",
                            "observation_seq": meta["observation_seq"], "latency_ms": (time.perf_counter() - t0) * 1e3}
                rows, self._stationary = out
                self._tail, self._previous = rows[-1].copy(), rows[-2].copy()
                return {"actions": encode_array(np.stack([open_grippers_from_canonical(r) for r in rows]).astype(np.float32)),
                        "done": False, "stationary_arms": list(map(bool, self._stationary)),
                        "execution": "client_pipelined", "plan_ms": (time.perf_counter() - started) * 1e3,
                        "timing": {**self.timing, "ik_ms": self._ik_ms, "prep_ms": meta["prep_ms"], "engine": self._engine},
                        "observation_seq": meta["observation_seq"], "latency_ms": (time.perf_counter() - t0) * 1e3}  # fmt: skip
            self._last_request = now
            self.requests += 1
            if self._pending is None:
                hold = measured if self._tail is None else self._tail
                rows = [hold.copy() for _ in range(HORIZON)]
            else:
                pending, self._pending = self._pending, None
                planned = await pending
                rows = planned if planned is not None else [self._tail.copy() for _ in range(HORIZON)]
            self._tail, self._previous = rows[-1].copy(), rows[-2].copy()
            if not self._done:
                self._pending = asyncio.ensure_future(self._plan(images, state, self._tail.copy(), self._previous.copy()))
            actions = np.stack([open_grippers_from_canonical(r) for r in rows]).astype(np.float32)
            return {"actions": encode_array(actions), "latency_ms": (time.perf_counter() - t0) * 1e3}

    async def reset(self, instruction) -> None:
        async with self._lock:
            await self._start_trial(instruction)

    def status(self) -> dict:
        return {"status": "ok", "horizon": HORIZON, "control_hz": 30, "execution": "async", "playback_speed": 1.0,
                "text_temperature": 0.1, "action_temperature": 0.6, "mount_height_m": self._mount_height_m,
                "trials": self.trials, "requests": self.requests, "engine": self._engine,
                "image_encoding": self.router.image_encoding()}  # fmt: skip


def _reply(code: int, body: dict) -> web.Response:
    return web.Response(status=code, body=orjson.dumps(body, option=orjson.OPT_SERIALIZE_NUMPY),
                        content_type="application/json")


def robot_app(robot: Robot) -> web.Application:
    async def guarded(fn):
        try:
            return _reply(200, await fn())
        except ValueError as e:
            return _reply(400, {"error": str(e)})
        except Exception as e:  # noqa: BLE001 - the robot gets the error, the front keeps serving
            logger.exception("robot %d: request failed", robot.port)
            return _reply(500, {"error": f"{type(e).__name__}: {e}"})

    async def act(request):
        body = await request.read()
        return await guarded(lambda: robot.act(body, request.content_type == "application/msgpack"))

    async def image_encoding(request):
        if request.method == "GET":
            return _reply(200, robot.router.image_encoding())
        body = await request.read()
        return await guarded(lambda: _async(robot.router.set_image_encoding(orjson.loads(body or b"{}"))))

    async def reset(request):
        body = await request.read()

        async def run():
            payload = orjson.loads(body or b"{}")
            if not isinstance(payload, dict):
                raise ValueError("the request body must be a JSON object")
            await robot.reset(payload.get("instruction"))
            return robot.status()

        return await guarded(run)

    async def health(_):
        return _reply(200, robot.status())

    app = web.Application(client_max_size=MAX_REQUEST_BYTES)
    for path, fn in (("/act", act), ("/reset", reset)):
        app.router.add_post(path, fn)
        app.router.add_post(path + "/", fn)
    app.router.add_get("/health", health)
    app.router.add_get("/health/", health)
    app.router.add_route("*", "/image_encoding", image_encoding)
    return app


async def _async(value):
    return value


async def control(router: Router, method: bytes, reader, writer) -> None:
    """GET/POST /image_encoding on the public client port (the UI's control), plain HTTP/1.1, CORS-open."""
    length = 0
    while (line := await reader.readline()) not in (b"\r\n", b"\n", b""):
        k, _, v = line.decode("latin-1").partition(":")
        if k.strip().lower() == "content-length":
            length = int(v)
    try:
        if method == b"POST":
            code, body = 200, router.set_image_encoding(orjson.loads(await reader.readexactly(length) if length else b"{}"))
        else:
            code, body = 200, router.image_encoding()
    except ValueError as e:
        code, body = 400, {"error": str(e)}
    data = b"" if method == b"OPTIONS" else orjson.dumps(body)
    writer.write(b"HTTP/1.1 %d %s\r\nContent-Type: application/json\r\nContent-Length: %d\r\n"
                 b"Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                 b"Access-Control-Allow-Headers: Content-Type\r\nConnection: close\r\n\r\n"
                 % (code, b"OK" if code == 200 else b"Bad Request", len(data)) + data)
    await writer.drain()
    writer.close()


async def ws_proxy(router: Router, reader, writer) -> None:
    """One client connection = one engine for its lifetime; bytes are copied verbatim both ways.
    /image_encoding is answered here (node-wide setting), everything else belongs to the engine."""
    line = await reader.readline()
    parts = line.split()
    if len(parts) >= 2 and parts[1].split(b"?")[0].rstrip(b"/") == b"/image_encoding":
        return await control(router, parts[0], reader, writer)
    i = router.take()
    try:
        up_r, up_w = await asyncio.open_connection("127.0.0.1", router.ws_ports[i], limit=1 << 22)
    except OSError:
        router.give(i)
        writer.close()
        return
    up_w.write(line)

    async def pipe(src, dst):
        try:
            while data := await src.read(1 << 20):
                dst.write(data)
                await dst.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            dst.close()

    try:
        await asyncio.gather(pipe(reader, up_w), pipe(up_r, writer))
    finally:
        router.give(i)


def parse_ports(spec: str) -> list[int]:
    return [p for part in spec.split(",") if part
            for p in (range(int(part.split("-")[0]), int(part.split("-")[1]) + 1) if "-" in part else [int(part)])]


async def shard_async(ports, first, engines, live, jpeg, mount_height_m) -> None:
    router = Router(engines, live, jpeg)
    worker.init(mount_height_m)
    robots = [Robot(first + k, p, router, mount_height_m) for k, p in enumerate(ports)]
    for r in robots:
        worker.warm(r.idx)
        runner = web.AppRunner(robot_app(r), access_log=None)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", r.port, backlog=64).start()
    await asyncio.Event().wait()


def shard_main(ports, first, engines, live, jpeg, mount_height_m) -> None:
    import ctypes
    import signal

    import uvloop

    ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG: a shard never outlives the front

    logging.basicConfig(level=logging.INFO, format=f"%(asctime)s front[{ports[0]}] %(levelname)s: %(message)s")
    asyncio.run(shard_async(ports, first, engines, live, jpeg, mount_height_m), loop_factory=uvloop.new_event_loop)


async def main_async(args) -> None:
    engines = [tuple(e.split("@")) for e in args.engine]  # socket@ws_port
    ctx = mp.get_context("spawn")
    live = ctx.Array("i", len(engines))
    jpeg = ctx.Value("i", args.jpeg_quality)
    router = Router(engines, live, jpeg)
    ports = parse_ports(args.yam_ports)
    w = max(1, min(len(ports), args.workers or os.cpu_count() // 4))
    groups = [list(range(k, len(ports), w)) for k in range(w)] if ports else []
    shards = [ctx.Process(target=shard_main, args=([ports[i] for i in g], g[0], engines, live, jpeg, args.mount_height_m),
                          daemon=True) for g in groups]  # fmt: skip
    for p in shards:
        p.start()
    if args.ws_port:
        await asyncio.start_server(lambda rd, wr: ws_proxy(router, rd, wr), args.host, args.ws_port, limit=1 << 22)
    loop = asyncio.get_running_loop()
    for port in ports:  # ready = every robot port accepts connections
        while True:
            try:
                (await asyncio.open_connection("127.0.0.1", port))[1].close()
                break
            except OSError:
                if any(not p.is_alive() for p in shards):
                    raise SystemExit("a robot shard exited during startup")
                await asyncio.sleep(0.3)
    logger.info("front: %d robots on %s in %d shards, ws :%s, engines %s", len(ports), args.yam_ports or "-",
                len(shards), args.ws_port or "-", args.engine)  # fmt: skip
    print("OMNI_FRONT_READY", flush=True)
    while all(p.is_alive() for p in shards):
        await asyncio.sleep(1.0)
    raise SystemExit("a robot shard died")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", action="append", required=True, help="SOCKET@WS_PORT of one engine, repeated (DP)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--yam-ports", default="", help="robot /act ports, e.g. 8202-8211")
    ap.add_argument("--ws-port", type=int, default=0, help="client WebSocket port (proxied to the engines)")
    ap.add_argument("--workers", type=int, default=0, help="robot shard processes (default: one per robot, <= cpus/4)")
    ap.add_argument("--jpeg-quality", type=int, default=85, help="default client camera encoding: JPEG quality, 0 = raw")
    ap.add_argument("--mount-height-m", type=float, default=None,
                    help="IK mount height (the bridge default: the model file's own)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s front %(levelname)s: %(message)s")
    import uvloop

    asyncio.run(main_async(args), loop_factory=uvloop.new_event_loop)


if __name__ == "__main__":
    main()
