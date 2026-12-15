"""Station backgrounds: a small procedural package in abc_sim.background's format (room wallpapers + table tiles).

abc_sim already supports visual-only background quads on the three walls and the table top (texture slots
written in place, no recompile, physics unchanged). This builds a package for it once per machine (a few
seconds, cached under $ABC_SIM_CACHE_DIR or ~/.cache/abc_sim) with short nicknames. "studio" / "white" mean the
plain cell: the station hides those quads, so the default scene retains its original appearance.
"""

import base64
import io
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

VERSION = "v2"

TEXEL = 0.0025  # m per texel; slot sizes follow (abc_sim.background.slot_sizes)
SPANS = {"wall_far": (1.284, 1.25), "wall_left": (0.892, 1.25), "wall_right": (0.892, 1.25)}
TILE = (520, 238)  # table slot (1.3 m x 0.595 m)


def noise(h, w, cells, seed):  # smooth value noise in [0, 1]
    r = np.random.default_rng(seed).random((max(2, h // cells), max(2, w // cells)))
    return np.asarray(Image.fromarray((r * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC), np.float32) / 255


def fbm(h, w, seed, base=64, octaves=4):
    out, amp, tot = np.zeros((h, w), np.float32), 1.0, 0.0
    for o in range(octaves):
        out += amp * noise(h, w, max(2, base >> o), seed + o); tot += amp; amp *= 0.5
    return out / tot


def mix(a, b, t):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    return a + (b - a) * t[..., None]


def img(x):
    return Image.fromarray((np.clip(x, 0, 1) * 255).astype(np.uint8))


def wood(h, w, dark, light, seed, freq=11.0, along_v=False, plank=0.12):
    """Long grain along u (fine lines, gently warped), planks along v with thin seams."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    a = x / w if along_v else y / h
    P = max(4, round(plank / TEXEL))
    k = np.random.default_rng(seed).random(max(h, w) // P + 2)[((x if along_v else y) // P).astype(int)]
    warp = fbm(h, w, seed, 160, 3) * 1.2 + k * 3.0
    g = (0.5 + 0.5 * np.sin((a * freq * 6 + warp) * np.pi * 2)) ** 3
    t = 0.30 + 0.30 * g + 0.25 * k + 0.15 * fbm(h, w, seed + 3, 4, 2)
    c = mix(dark, light, t)
    seam = ((x if along_v else y) % P) < 1
    return np.where(seam[..., None], c * 0.55, c)


def stone(h, w, c0, c1, seed, base=48):
    return mix(c0, c1, fbm(h, w, seed, base, 5))


def marble(h, w, seed):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    v = np.abs(np.sin((x / w * 3 + y / h * 1.5 + fbm(h, w, seed, 80, 5) * 4) * np.pi)) ** 0.25
    return mix((0.55, 0.56, 0.58), (0.95, 0.95, 0.94), v * 0.85 + fbm(h, w, seed + 5, 8, 2) * 0.15)


def bricks(h, w, seed, bw=0.215, bh=0.0725, mortar=0.010):
    px = lambda m: max(1, round(m / TEXEL))
    BW, BH, M = px(bw), px(bh), px(mortar)
    y, x = np.mgrid[0:h, 0:w]
    yy = (h - 1 - y)  # bottom row = table edge
    row = yy // BH
    xx = (x + (row % 2) * BW // 2)
    col = xx // BW
    tint = np.random.default_rng(seed).random((row.max() + 2, col.max() + 2))[row, col]
    brick = mix((0.46, 0.20, 0.14), (0.64, 0.32, 0.22), tint * 0.7 + fbm(h, w, seed, 10, 3) * 0.3)
    is_m = ((yy % BH) < M) | ((xx % BW) < M)
    return np.where(is_m[..., None], mix((0.66, 0.63, 0.58), (0.74, 0.71, 0.66), fbm(h, w, seed + 1, 6, 2)), brick)


def paint(h, w, c, seed, amt=0.05):
    return np.asarray(c, np.float32) * (1 - amt + 2 * amt * fbm(h, w, seed, 64, 4))[..., None]


def slats(h, w, seed, sw=0.09):
    S = max(1, round(sw / TEXEL)); y, x = np.mgrid[0:h, 0:w]
    base = wood(h, w, (0.42, 0.24, 0.14), (0.62, 0.40, 0.25), seed, freq=4.0, along_v=True, plank=10.0)
    k = np.random.default_rng(seed).random(w // S + 2)[x // S]
    base = base * (0.85 + 0.25 * k)[..., None]
    return np.where(((x % S) < 2)[..., None], base * 0.45, base)


def panels(h, w, seed, pw=0.60, ph=0.40):
    PW, PH = round(pw / TEXEL), round(ph / TEXEL); y, x = np.mgrid[0:h, 0:w]
    c = stone(h, w, (0.62, 0.62, 0.61), (0.78, 0.78, 0.77), seed, 40)
    seam = ((x % PW) < 2) | (((h - 1 - y) % PH) < 2)
    return np.where(seam[..., None], c * 0.6, c)


ROOMS = {  # nickname -> (detail, generator(h, w, seed))
    "loft": ("red brick", lambda h, w, s: bricks(h, w, s)),
    "sage": ("sage paint", lambda h, w, s: paint(h, w, (0.56, 0.62, 0.53), s)),
    "dusk": ("deep navy paint", lambda h, w, s: paint(h, w, (0.16, 0.20, 0.30), s, 0.07)),
    "sand": ("warm plaster", lambda h, w, s: stone(h, w, (0.74, 0.65, 0.52), (0.84, 0.76, 0.63), s, 90)),
    "gallery": ("concrete panels", lambda h, w, s: panels(h, w, s)),
    "cedar": ("wood slats", lambda h, w, s: slats(h, w, s)),
}
TABLES = {
    "walnut": ("dark walnut", lambda h, w, s: wood(h, w, (0.20, 0.11, 0.06), (0.40, 0.25, 0.15), s)),
    "oak": ("golden oak", lambda h, w, s: wood(h, w, (0.50, 0.34, 0.18), (0.72, 0.55, 0.34), s)),
    "birch": ("pale birch", lambda h, w, s: wood(h, w, (0.74, 0.64, 0.50), (0.90, 0.83, 0.70), s)),
    "slate": ("grey slate", lambda h, w, s: stone(h, w, (0.17, 0.19, 0.21), (0.32, 0.35, 0.38), s, 30)),
    "marble": ("white marble", lambda h, w, s: marble(h, w, s) * 0.85),
    "concrete": ("poured concrete", lambda h, w, s: stone(h, w, (0.48, 0.48, 0.47), (0.64, 0.64, 0.62), s, 12)),
}

DEFAULT_ROOM, DEFAULT_TABLE = "studio", "white"  # the reference cell (no slot quads)
UI_ROOM, UI_TABLE = "loft", "marble"  # a sim station's first background (the eval suite sets the reference cell)


def package_dir() -> Path:
    base = os.environ.get("ABC_SIM_CACHE_DIR") or Path.home() / ".cache" / "abc_sim"
    return Path(base) / "agent_ui_backgrounds" / VERSION


def ensure_package() -> Path:
    """Build the package if missing; returns its directory (holds index.json)."""
    out = package_dir()
    if (out / "index.json").exists():
        return out
    idx = {"texel_m": TEXEL, "wallpapers": {}, "tables": {}}
    for i, (nick, (_, gen)) in enumerate(ROOMS.items()):
        d = f"rooms/{nick}/a"
        (out / d).mkdir(parents=True, exist_ok=True)
        for k, (u, v) in SPANS.items():
            img(gen(round(v / TEXEL), round(u / TEXEL), 100 + i)).save(out / d / f"{k}.jpg", quality=92)
        idx["wallpapers"][nick] = {"instances": [{"id": f"{nick}/a", "dir": d}]}
    for i, (nick, (_, gen)) in enumerate(TABLES.items()):
        d = f"tables/{nick}/a"
        (out / d).mkdir(parents=True, exist_ok=True)
        img(gen(TILE[1], TILE[0], 200 + i)).save(out / d / "tile.jpg", quality=92)
        idx["tables"][nick] = {"instances": [{"id": f"{nick}/a", "dir": d}]}
    tmp = out / "index.json.tmp"
    tmp.write_text(json.dumps(idx, indent=1))
    tmp.rename(out / "index.json")
    return out


def _swatch(path: Path | None, rgb=(242, 237, 245)) -> str:
    im = Image.open(path).convert("RGB") if path else Image.new("RGB", (64, 48), rgb)
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((40, 40), Image.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


EMPTY_ROOM = "empty"  # no walls at all (the cell's own walls hidden too; visual only)


def catalog(root: Path) -> dict:
    """{rooms: [{id, label, detail, swatch}], tables: [...]} for the UI picker (defaults first)."""
    item = lambda k, d, p: {"id": k, "label": k, "detail": d, "swatch": _swatch(p)}
    empty = {"id": EMPTY_ROOM, "label": "empty", "detail": "no walls", "swatch": _swatch(None, (242, 235, 213))}
    return {"rooms": [empty, item(DEFAULT_ROOM, "plain cell", None)] + [item(k, d, root / f"rooms/{k}/a/wall_far.jpg") for k, (d, _) in ROOMS.items()],
            "tables": [item(DEFAULT_TABLE, "plain table", None)] + [item(k, d, root / f"tables/{k}/a/tile.jpg") for k, (d, _) in TABLES.items()]}  # fmt: skip
