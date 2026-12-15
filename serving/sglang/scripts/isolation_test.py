"""Context-isolation test: N clients with distinct images/state/prompt; run each alone, then all at once.

With --deterministic on the server (batch-invariant kernels + per-turn seeds), every client's transcript (route,
reasoning text, action tokens and actions) must be identical solo vs concurrent. Any cross-session leakage of
recurrent state, attention history or positions changes it.
Usage: python isolation_test.py ws://127.0.0.1:18060 --clients 4 --turns 12
"""

import argparse
import asyncio
import json
import uuid

import numpy as np

from ora.robot.protocol import encode_jpeg_rgb, make_message, pack_message, unpack_message

PROMPTS = ["pick up the red cup", "put the bowl in the bin", "fold the towel", "open the drawer",
           "stack the blocks", "wipe the table", "hand over the bottle", "close the lid"]  # fmt: skip


def synthetic_images(shapes, seed):
    """Generate repeatable gradient and circle patterns for each camera."""
    rng = np.random.default_rng(seed)
    images = []
    for h, w, _ in shapes:
        y, x = np.mgrid[0:h, 0:w]
        base = np.stack([(x / w) * 180 + 40, (y / h) * 160 + 50, np.full((h, w), 120.0)], axis=-1)
        for _ in range(4):
            cy, cx, r = rng.integers(0, h), rng.integers(0, w), rng.integers(min(h, w) // 10, min(h, w) // 4)
            mask = (y - cy) ** 2 + (x - cx) ** 2 < r * r
            base[mask] = rng.integers(0, 255, 3)
        images.append(np.clip(base, 0, 255).astype(np.uint8))
    return images


def message(kind, session_id, **payload):
    return pack_message(make_message(kind, session_id, **payload))


async def client(url, i, turns):
    import websockets

    out = []
    async with websockets.connect(url, max_size=None, open_timeout=30) as ws:
        hello = unpack_message(await ws.recv())
        sid = f"iso{i}-{uuid.uuid4().hex[:6]}"
        await ws.send(message("start_episode", sid, prompt=PROMPTS[i % len(PROMPTS)], robot_id=f"iso{i}",
                              action_space_id=hello["action_space_id"], seed=1000 + i))  # fmt: skip
        rng = np.random.default_rng(i)
        shapes = [tuple(s) for s in hello["camera_shapes"]]
        for seq in range(turns):
            imgs = [encode_jpeg_rgb(f) for f in synthetic_images(shapes, 100 * i + seq // 3)]  # scene changes every 3 turns
            state = rng.normal(0, 0.1, hello["state_dim"]).astype(np.float32)
            await ws.send(message("observation", sid, observation_seq=seq, capture_time_ns=0, deadline_budget_ms=5000.0,
                                  images=imgs, image_encoding="jpeg", state=state))  # fmt: skip
            turn = []
            while True:
                msg = unpack_message(await asyncio.wait_for(ws.recv(), 300))
                kind = msg.get("type")
                if kind == "route":
                    turn.append(("route", msg.get("route")))
                elif kind == "text_delta":
                    turn.append(("text", msg.get("text")))
                elif kind == "action_chunk":
                    a = np.asarray(msg.get("actions"), np.float32)
                    turn.append(("action", list(msg.get("token_ids") or []), a.round(5).tolist()))
                    break
                elif kind in ("text_done",):
                    break
                elif kind == "error":
                    raise RuntimeError(msg.get("message", "server returned an error"))
                elif kind in ("episode_closed", "task_done"):
                    turn.append((kind, msg.get("message")))
                    out.append(turn)
                    return out
            out.append(turn)
        await ws.send(message("close_episode", sid))
    return out


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--clients", type=int, default=4)
    ap.add_argument("--turns", type=int, default=12)
    ap.add_argument("--dump", default=None, help="write the solo transcripts (json) for cross-version comparison")
    a = ap.parse_args()
    solo = [await client(a.url, i, a.turns) for i in range(a.clients)]
    if a.dump:
        open(a.dump, "w").write(json.dumps(solo))
    conc = await asyncio.gather(*(client(a.url, i, a.turns) for i in range(a.clients)))
    ok = True
    for i, (s, c) in enumerate(zip(solo, conc)):
        same = json.dumps(s) == json.dumps(c)
        kinds = [t[-1][0] for t in s]
        diff = next((k for k, (x, y) in enumerate(zip(s, c)) if json.dumps(x) != json.dumps(y)), None)
        print(f"client {i}: {len(s)} turns ({kinds.count('action')} action, {kinds.count('text')} text) "
              f"solo==concurrent: {same}" + ("" if same else f" (first diff at turn {diff})"))  # fmt: skip
        ok &= same
    distinct = len({json.dumps(s) for s in solo}) == len(solo)
    print(f"transcripts distinct across clients: {distinct}")
    if not (ok and distinct):
        raise SystemExit("ISOLATION FAIL")
    print("ISOLATION PASS")


if __name__ == "__main__":
    asyncio.run(main())
