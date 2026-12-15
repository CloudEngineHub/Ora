"""Engine <-> per-robot bridge IPC over a Unix socket: length-prefixed pickle (numpy = memcpy, no JSON/base64).

The engine process runs only the SGLang loop; each robot's /act bridge (HTTP parsing, camera crops, IK) lives in its
own process, so robots never contend with the engine (or each other) for one GIL.
"""
import asyncio
import pickle
import struct


async def send(w, obj) -> None:
    b = pickle.dumps(obj, protocol=5)
    w.write(struct.pack("<Q", len(b)))
    w.write(b)
    await w.drain()


async def recv(r):
    (n,) = struct.unpack("<Q", await r.readexactly(8))
    return pickle.loads(await r.readexactly(n))


async def serve_backend(backend, path: str):
    """Engine side: one connection = one robot session on the shared engine loop."""

    async def handle(r, w):
        session = None
        try:
            while True:
                op, arg = await recv(r)
                try:
                    if op == "open":
                        session = await backend.open_session(arg)
                        out = None
                    elif op == "infer":
                        out = [e async for e in session.infer(arg)]
                    elif op == "close":
                        if session is not None:
                            await session.close()
                        session, out = None, None
                    else:
                        raise ValueError(f"unknown op {op}")
                    await send(w, ("ok", out))
                except Exception as e:  # noqa: BLE001 - the bridge re-raises it for its HTTP reply
                    await send(w, ("err", f"{type(e).__name__}: {e}"))
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            if session is not None:
                await session.close()
            w.close()

    return await asyncio.start_unix_server(handle, path=path, limit=1 << 26)


class RemoteSession:
    def __init__(self, r, w) -> None:
        self.r, self.w = r, w

    async def _call(self, op, arg=None):
        await send(self.w, (op, arg))
        status, out = await recv(self.r)
        if status != "ok":
            raise RuntimeError(out)
        return out

    async def infer(self, observation):
        for event in await self._call("infer", observation):
            yield event

    async def close(self) -> None:
        try:
            await self._call("close")
        finally:
            self.w.close()


class RemoteBackend:
    """Bridge side: StreamingBackend facade; every session is its own socket connection to the engine."""

    def __init__(self, path: str) -> None:
        self.path = path

    async def open_session(self, context) -> RemoteSession:
        r, w = await asyncio.open_unix_connection(self.path, limit=1 << 26)
        s = RemoteSession(r, w)
        await s._call("open", context)
        return s
