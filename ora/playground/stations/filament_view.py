"""The station's 3D view, drawn on the server: MuJoCo's Filament renderer (headless Vulkan) in the playground's
viser look, so any browser shows it as JPEG frames, no client GPU.

The look is three.js's (r186, as the viser client draws it), reproduced exactly, not approximated:
  * materials: an untextured geom reaches the page as vertex colours with no material, which three's GLTFLoader draws
    with its default one: metalness 1, roughness 1 (F0 = the geom's 8-bit rgba, linear; no diffuse). A textured mesh
    is metallic 0, roughness 1 (F0 0.04), its texture read as sRGB (whatever the model tags it) times the geom's rgba;
  * lights: viser's default directional lights (3.0 from three [-0.2, 1, -0.2], 0.4 from [0, -1, 0]) and its
    environment map at mjviser's intensity (ENV_INTENSITY). At roughness 1 three looks the map up along the surface
    normal, for diffuse and specular alike, so the map is one radiance per normal: ENV_SH, measured from the page;
  * three's shading differs from Filament's in its multiscattering (its own DFG table, another formula under the
    environment map) and in a (1 - F) on the Lambert term. Both are folded into the materials, exact for the mean
    over view angles: a metal's base colour and occlusion per colour (_metal), a dielectric's DIFFUSE;
  * tone mapping: three's ACESFilmic + sRGB, as a 2^24 lookup table on Filament's linear output (exposure scaled by
    EXPOSURE so nothing clips);
  * background and floor: never tone mapped; the floor is the lowest world plane, its colour fading out over 7 m from
    the origin, blended over the background as the browser's framebuffer does.
The floor is one textured plane in the Filament scene (its albedo inverts the lighting and tone mapping, so the
output is the floor's exact colour), the background the clear colour calibrated to the same; one colour pass per
frame, then the table lookup, the shadows and the prediction dots. The look is worked out once, at import or load.
Meshes are shaded as the page shades them, one normal per face (the page's meshes carry no normals, so three shades
each face flat; the model's own normals are one per vertex, averaged, and round a hex nut into a blob): every mesh geom
keeps the model's renderable (its pose follows the model) and gets our own unshared-vertex mesh, cached by content.
Shadows are the page's as well (viser's cascaded light on three's PCF shadow maps), worked out here from depth views:
Filament's own shadow maps cannot be given the page's lattices, bias and faces.
  * casters: the moving bodies only. The page's three shadow maps (one per cascade, each a light of a third of the
    main light) hold their back faces as seen from the light, on lattices fixed in the world (texels of about 1, 2 and
    6 cm). One orthographic depth view along the light, mirrored so that it draws back faces, on a lattice K_SUB times
    the finest, holds all three; it is drawn again when a body has moved;
  * the lookup is three's: the bias (SHADOW_BIAS; which way it acts follows the page's depth buffer, which the page
    reports), then five bilinear taps on a disk one texel wide. The page turns the disk by a per-pixel noise; here it
    is the mean over that turn (_pcf), so the page's grain is not in the frames;
  * receivers: what a pixel shows is found from one depth view of all bodies and the floor's plane, on a grid of at
    most MASK_PIXELS (MASK_MOVE_PIXELS while the camera is steered or the scene moves). Fixed bodies are darkened on
    screen, after tone mapping, as the page's black overlay darkens them (SHADOW_FIXED times one minus the product of
    the three lookups); the floor as the page's grid shader composes its own (_floor_shade);
  * a moving body in shadow loses the main light's share (one minus the mean of the three lookups) before tone
    mapping. On the full frame (camera and scene at rest) two more colour passes, the scenery black, with and without
    the main light, give that share sample by sample (_relight); on the lighter frames in between the movers take
    the fixed bodies' overlay instead.
"""

from __future__ import annotations

import collections
import functools
import hashlib
import math
import os
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from view_parts import view_groups  # the stations directory is on sys.path

GROUND_RGB = (242, 235, 213)  # the UI base beige (background)
FLOOR_RGB = (226, 214, 180)  # the floor's darker beige
CHUNK_RGB = (211, 125, 139)  # the predicted action chunk's dots: the UI's red (app.css --fail) halfway to its tint (--fail-c)
CHUNK_GAP = 0.012  # m between two dots along the predicted path
FADE = 7.0  # m: the floor fades out over this distance from the origin
FOVY = 75.0  # deg: viser's camera
EXPOSURE = 0.45  # Filament output = EXPOSURE * three's scene-linear radiance (white under every light stays < 1)
K_DIR = 5.226e-5  # Filament linear output per lux per unit albedo / pi (directional light), measured
K_IMG = 5.234e-5  # ... of a white metal per unit of the image light's reflections map and intensity, measured
IMG_INTENSITY = 20000.0
ENV_INTENSITY = 0.8  # mjviser's environment_intensity, on viser's default map (warehouse)
DIFFUSE = 0.96  # three's Lambert term carries 1 - F (F0 0.04); Filament's does not
# viser's environment map as three's PMREM serves it at roughness 1: radiance per unit intensity by world direction, real
# orthonormal spherical harmonics to order 4 (_sh), measured from the page (a white metal sphere, default lights off)
ENV_SH = np.array([[2.9808, 2.8562, 2.4932], [-0.5710, -0.4792, -0.4188], [0.9227, 0.9335, 0.9004], [-0.4570, -0.4565, -0.3981],
                   [0.1753, 0.1983, 0.1842], [-0.1952, -0.1792, -0.1589], [-0.1016, -0.0854, -0.0878], [-0.1997, -0.2001, -0.1832],
                   [-0.0831, -0.0544, -0.0496], [0.0202, 0.0157, 0.0157], [0.0872, 0.0908, 0.0828], [-0.0035, -0.0103, -0.0080],
                   [-0.0952, -0.0936, -0.0900], [-0.0389, -0.0354, -0.0325], [-0.0099, -0.0053, -0.0047], [-0.0507, -0.0433, -0.0388],
                   [0.0152, 0.0130, 0.0116], [0.0032, 0.0028, 0.0026], [0.0240, 0.0228, 0.0200], [0.0025, 0.0010, 0.0014],
                   [-0.0147, -0.0159, -0.0140], [0.0029, 0.0037, 0.0034], [0.0057, 0.0045, 0.0045], [-0.0055, -0.0045, -0.0041],
                   [0.0082, 0.0077, 0.0066]])  # fmt: skip
# the split-sum terms (scale, bias) at roughness 1 by dotNV = (k + 0.5) / 16: three's DFG table as the page samples it
# (its last column), and Filament's, measured (metals of several reflectances under a constant map)
DFG_THREE = np.array([
    [0.8599, 0.7549, 0.6836, 0.6284, 0.5840, 0.5464, 0.5142, 0.4861, 0.4614, 0.4395, 0.4197, 0.4021, 0.3860, 0.3711, 0.3577, 0.3452],
    [0.0390, 0.0270, 0.0194, 0.0142, 0.0104, 0.0076, 0.0056, 0.0040, 0.0029, 0.0020, 0.0014, 0.0009, 0.0006, 0.0003, 0.0002, 0.0001]]).T  # fmt: skip
DFG_FILAMENT = np.array([
    [0.8677, 0.7617, 0.6898, 0.6342, 0.5759, 0.5346, 0.4966, 0.4671, 0.4406, 0.4174, 0.3971, 0.3784, 0.3594, 0.3443, 0.3309, 0.3152],
    [0.0394, 0.0273, 0.0196, 0.0144, 0.0099, 0.0071, 0.0052, 0.0038, 0.0027, 0.0019, 0.0013, 0.0008, 0.0006, 0.0003, 0.0002, 0.0001]]).T  # fmt: skip
MSAA = 4
SSAA, SSAA_PIXELS = 2, 2560 * 1600  # supersampling factor, up to this many rendered pixels
FLOOR_TEX = 512  # px: the floor's radial fade texture
BG_CACHE = 96  # background slot images kept on the GPU (8 rooms x 3 walls + the tables, twice over)
FLAT_CACHE = 2_000_000  # faces of flat-shaded meshes kept across scenes (LRU; 108 bytes a face on the GPU, and again staged)
TIE = 3e-4  # m: a part mounted on the scenery is drawn this much nearer the camera (where their faces are coplanar)
SHADOW_FIXED, SHADOW_FLOOR = 0.2, 0.18  # the page's shadow overlays: their opacity on a fixed body (mjviser's), on the floor
CASCADES, SHADOW_MAP, SHADOW_FAR = 3, 1024, 20.0  # viser's cascaded light: shadow maps, their side (texels), the view depth they split (m)
SHADOW_BIAS = 1e-5 * (2000 - 1e-4)  # m: its shadow bias, 1e-5 of the shadow cameras' depth range. three adds it to the stored depth
#   whichever way that runs: where the page's depth buffer is reversed (viser asks for it; WebGL's EXT_clip_control) a
#   caster also shades what is up to this far in front of its back, elsewhere only what is this far behind
CAM_NEAR, CAM_FAR = 0.01, 1000.0  # m: viser's camera planes (the cascades split them)
MASK_PIXELS, MASK_MOVE_PIXELS = 480 * 270, 256 * 144  # shadows are worked out on at most this many pixels: at rest, while steering
K_SUB, K_SIDE = 3, 2048  # the light's depth view: pixels per texel of the finest map (odd: texel centres are pixel centres), its largest side
FAR_AWAY = 1e9  # m: no caster
BLACK = 8  # levels: in the key passes the scenery is black but for faint reflections; a sample over this holds some mover
NOISE = 1  # levels: the renderer's output wavers by this much
LUT_PATH = Path(os.environ.get("PLAYGROUND_VIEW_LUT", Path.home() / f".cache/playground/aces_srgb_lut_{EXPOSURE:g}.npy"))


# three.js colour maths ------------------------------------------------------------------------------------------------
def srgb_decode(v):
    v = np.asarray(v, np.float64)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def srgb_encode(x):
    x = np.clip(np.asarray(x, np.float64), 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


ACES_IN = np.array([[0.59719, 0.35458, 0.04823], [0.07600, 0.90834, 0.01566], [0.02840, 0.13383, 0.83777]])
ACES_OUT = np.array([[1.60475, -0.53108, -0.07367], [-0.10208, 1.10813, -0.00605], [-0.00327, -0.07276, 1.07602]])


def aces(x):
    """three's ACESFilmicToneMapping (exposure 1): scene-linear (..., 3) -> display-linear, clamped."""
    v = (np.asarray(x, np.float64) / 0.6) @ ACES_IN.T
    v = (v * (v + 0.0245786) - 0.000090537) / (v * (0.983729 * v + 0.4329510) + 0.238081)
    return np.clip(v @ ACES_OUT.T, 0, 1)


def aces_inverse(y):
    """Scene-linear x with aces(x) = y (display-linear, (..., 3)), in closed form (the output matrix is invertible)."""
    w = np.asarray(y, np.float64) @ np.linalg.inv(ACES_OUT).T
    a, b0, c, d, e = 0.0245786, 0.000090537, 0.983729, 0.4329510, 0.238081
    qa, qb, qc = 1 - w * c, a - w * d, -(b0 + w * e)
    v = (-qb + np.sqrt(qb * qb - 4 * qa * qc)) / (2 * qa)
    return 0.6 * v @ np.linalg.inv(ACES_IN).T


def srgb_encode_hdr(x):  # Filament decodes material colours as sRGB, values above 1 included
    x = np.maximum(np.asarray(x, np.float64), 0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def _lut() -> np.ndarray:
    """(2^24, 3) uint8 BGR: Filament's 8-bit sRGB output (r + 256 g + 65536 b) -> three's tone-mapped 8-bit sRGB."""
    if LUT_PATH.exists():
        return np.load(LUT_PATH)  # in memory: np.take from RAM is ~4x a memory map
    lin = srgb_decode(np.arange(256) / 255) / EXPOSURE
    out = np.empty((256, 256, 256, 3), np.uint8)  # [b, g, r]
    g, r = np.meshgrid(lin, lin, indexing="ij")
    for b in range(256):  # one blue plane at a time: 64K pixels
        x = np.stack([r, g, np.full_like(r, lin[b])], -1)
        out[b] = np.rint(srgb_encode(aces(x)) * 255)[..., ::-1]
    out = out.reshape(-1, 3)
    LUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = LUT_PATH.with_suffix(f".{os.getpid()}.npy")
    np.save(tmp, out)
    os.replace(tmp, LUT_PATH)
    return out


def _viser_rotation() -> np.ndarray:
    """viser's set_up_direction("+z"): R_threeworld_world (the default lights live in three's world frame)."""
    def rot(axis, angle):
        axis = np.asarray(axis, float) / np.linalg.norm(axis)
        k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k

    up, three_up = np.array([0.0, 0, 1]), np.array([0.0, 1, 0])
    r = rot(np.cross(up, three_up), np.arccos(np.clip(up @ three_up, -1, 1)))
    want = np.array([-1.0, 0, -1]) / np.sqrt(2)
    cur = r @ (np.ones(3) / np.sqrt(3)) * np.array([1.0, 0, 1])
    cur /= np.linalg.norm(cur)
    return rot([0, 1, 0], np.arctan2(np.cross(cur, want)[1], cur @ want)) @ r


def _lights():
    """viser's default directional lights: [(unit vector to the light, world frame), three's intensity]."""
    r = _viser_rotation()  # three = r @ world
    return [(r.T @ np.asarray(pos) / np.linalg.norm(pos), inten) for pos, inten in (([-0.2, 1.0, -0.2], 3.0), ([0.0, -1.0, 0.0], 0.4))]


def _light_frame() -> np.ndarray:
    """The main light's frame in the world (rows x, y, z; z points to the light), as the page's shadow cameras are
    oriented: three's lookAt along the light with up +y (three's frame)."""
    z = _lights()[0][0]
    x = np.cross(_viser_rotation().T @ [0.0, 1.0, 0.0], z)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])


@functools.lru_cache(maxsize=8)
def _cascades(aspect: float) -> list:
    """viser's ShadowCascades for a camera of this aspect: per cascade (the side of its square shadow camera (m), the
    8 corners of its slice of the view frustum in camera coordinates: x right, y up, z forward)."""
    t, far = np.tan(np.radians(FOVY) / 2), min(CAM_FAR, SHADOW_FAR)
    corner = np.array([[1, 1, 1], [1, -1, 1], [-1, -1, 1], [-1, 1, 1]]) * [t * aspect, t, 1]
    near, end = corner * CAM_NEAR, corner * far
    uniform = [(CAM_NEAR + (far - CAM_NEAR) * i / CASCADES) / far for i in range(1, CASCADES)]
    log = [CAM_NEAR * (far / CAM_NEAR) ** (i / CASCADES) / far for i in range(1, CASCADES)]
    breaks = [0.0, *((u + g) / 2 for u, g in zip(uniform, log)), 1.0]  # its "practical" split
    out = []
    for a, b in zip(breaks, breaks[1:]):
        n, f = near + (end - near) * a, near + (end - near) * b
        out.append((float(max(np.linalg.norm(f[0] - f[2]), np.linalg.norm(f[0] - n[2]))), np.concatenate([n, f])))
    return out


@functools.lru_cache(maxsize=None)
def _pcf() -> np.ndarray:
    """three's PCF as a kernel: a shadow texel's weight by its offset from the sample, (129, 129) on a 1/32-texel grid
    over [-2, 2]^2. Five bilinear taps at the Vogel radii of a disk of one texel, turned by a per-pixel angle: the mean
    over that angle, i.e. the bilinear tent averaged over five rings."""
    c, th, out = np.arange(-64, 65)[:, None] / 32, (np.arange(256) + 0.5) * np.pi / 128, 0.0
    for k in range(5):
        r = np.sqrt((k + 0.5) / 5)
        out = out + np.maximum(0, 1 - np.abs(c - r * np.sin(th))) @ np.maximum(0, 1 - np.abs(c - r * np.cos(th))).T / (5 * 256)
    return out.astype(np.float32)


def _floor_shade(fade, shade) -> np.ndarray:
    """The page's floor in shadow, as its grid shader composes it: black of opacity SHADOW_FLOOR * fade * shade over the
    plane (opacity fade) in linear light, the result encoded and blended over the background. -> (N, 3) BGR: the share
    of the floor's colour as drawn (unshaded) that the shadow takes."""
    a = SHADOW_FLOOR * fade * shade
    alpha = (a + fade * (1 - a))[:, None]
    floor, ground, fade = srgb_decode(np.array(FLOOR_RGB[::-1]) / 255), np.array(GROUND_RGB[::-1]) / 255, fade[:, None]
    shaded = srgb_encode(floor * (fade - fade * a[:, None]) / np.maximum(alpha, 1e-9)) * alpha + ground * (1 - alpha)
    return 1 - shaded / (np.array(FLOOR_RGB[::-1]) / 255 * fade + ground * (1 - fade))


_FLOOR_SHADE = _floor_shade(*(v.ravel() / 255 for v in np.mgrid[:256, :256])).reshape(256, 256, 3).astype(np.float32)  # by fade, shade (8 bits)


def _spread(v, m, empty=0.0) -> np.ndarray:
    """v (defined where m is 1) carried one pixel into where m is 0: the mean of its defined neighbours, else ``empty``."""
    den, m = cv2.blur(m, (3, 3)).reshape(m.shape + (1,) * (v.ndim - 2)), m.reshape(m.shape + (1,) * (v.ndim - 2))
    return np.where(m > 0, v, np.where(den > 1e-6, cv2.blur(v * m, (3, 3)) / np.maximum(den, 1e-6), empty)).astype(np.float32)


def _sh(n, order: int = 4) -> np.ndarray:
    """(N, (order + 1)^2) real orthonormal spherical harmonics of unit vectors n (degree ascending, m = -degree .. degree)."""
    x, y, z = np.asarray(n, float).reshape(-1, 3).T
    phi, s, out = np.arctan2(y, x), np.sqrt(np.maximum(1 - z * z, 0)), []
    for deg in range(order + 1):
        for m in range(-deg, deg + 1):
            a = abs(m)
            p0, p1 = np.zeros_like(z), math.prod(range(1, 2 * a, 2)) * s**a  # P_a^a, then upward in degree
            for k in range(a + 1, deg + 1):
                p0, p1 = p1, ((2 * k - 1) * z * p1 - (k + a - 1) * p0) / (k - a)
            norm = math.sqrt((2 * deg + 1) / (4 * math.pi) * math.factorial(deg - a) / math.factorial(deg + a)) * (math.sqrt(2) if a else 1)
            out.append(norm * p1 * (np.sin(a * phi) if m < 0 else np.cos(a * phi)))
    return np.stack(out, 1)


def env_radiance(n) -> np.ndarray:
    """three's scene-linear radiance of the environment map along world directions n (..., 3) at roughness 1."""
    n = np.asarray(n, float)
    return ENV_INTENSITY * np.maximum(_sh(n) @ ENV_SH, 0).reshape(*n.shape[:-1], 3)


def _image_frame(d) -> np.ndarray:
    """World directions (..., 3) -> the frame of Filament's image light (Y up: x, z, -y), measured."""
    return np.stack([d[..., 0], d[..., 2], -d[..., 1]], -1)


def _world_frame(d) -> np.ndarray:
    """The inverse: image-light directions -> world."""
    return np.stack([d[..., 0], -d[..., 2], d[..., 1]], -1)


def _sh9(d) -> np.ndarray:
    """Filament's 9 irradiance basis functions (the KTX "sh" key, pre-convolved) of image-light directions d (N, 3)."""
    x, y, z = d.T
    return np.stack([np.ones_like(x), y, z, x, y * x, y * z, 3 * z * z - 1, z * x, x * x - y * y], 1)


_MU = (np.arange(16) + 0.5) / 16  # dotNV of the DFG rows
_W = _MU / _MU.sum()  # their weight: a convex body's pixels see dotNV with density ~ dotNV


def _three_metal(c):
    """three's metal of reflectance c (...,) by dotNV (..., 16): its factor on a directional light's GGX lobe (F0 times
    the multiscattering compensation) and on the environment map (computeMultiscattering)."""
    (a, b), c = DFG_THREE.T, np.asarray(c, float)[..., None]
    return c * (1 + c * (1 / (a + b) - 1)), (c * a + b) / (1 - (1 - a - b) * (c + (1 - c) / 21))


def _filament_metal(c):
    """The same two factors of Filament's metal of base colour c: energy compensation on both."""
    (a, b), c = DFG_FILAMENT.T, np.asarray(c, float)[..., None]
    comp = 1 + c * (1 / (a + b) - 1)
    return c * comp, (c * a + b) * comp


def _metal_gain() -> float:
    """The reflections map's gain: over the greys, the largest factor three's environment light needs on Filament's once
    the base colour matches the directional lights (the occlusion of _metal takes the others down from it)."""
    c = np.arange(256) / 255
    direct, env = (x @ _W for x in _three_metal(c))
    lo, hi = np.zeros(256), np.ones(256)
    for _ in range(40):
        mid = (lo + hi) / 2
        low = _filament_metal(mid)[0] @ _W < direct
        lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
    return float((env / (_filament_metal((lo + hi) / 2)[1] @ _W)).max())


CUBE_GAIN = _metal_gain()


def _bounce(v, f0):
    """Filament's factor on the image light of a surface of reflectance f0 at occlusion v (multi-bounce, Jimenez 2016)."""
    return np.maximum(v, ((v * (2.0404 * f0 - 0.3324) - 4.7951 * f0 + 0.6417) * v + 2.7552 * f0 + 0.6903) * v)


@functools.lru_cache(maxsize=None)
def _metal(c8: tuple) -> tuple:
    """three's metal of 8-bit colour c8 as Filament's: (base colour (3,), 8-bit occlusion). Means over view angles (_W):
    per occlusion value the base colour under which the environment light matches, per channel; of those, the one
    whose directional light is nearest three's (a grey matches both)."""
    c = np.asarray(c8) / 255
    direct, env = (x @ _W for x in _three_metal(c))
    v = (np.arange(128, 256) / 255)[:, None]
    lo, hi = np.zeros((128, 3)), np.ones((128, 3))
    for _ in range(24):
        mid = (lo + hi) / 2
        low = CUBE_GAIN * _bounce(v, mid) * (_filament_metal(mid)[1] @ _W) < env
        lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
    base = (lo + hi) / 2
    got_d, got_e = (x @ _W for x in _filament_metal(base))
    err = ((got_d - direct) / np.maximum(direct, 1e-3)) ** 2 + ((CUBE_GAIN * _bounce(v, base) * got_e - env) / env) ** 2
    k = int(np.argmin(err.sum(1)))
    return base[k], 128 + k


def _dielectric_env() -> float:
    """three's factor on a dielectric's diffuse environment light over Filament's (1 - their F0 0.04 specular)."""
    (a, b), three = DFG_FILAMENT.T, _three_metal(0.04)[1]
    return float(((1 - three) / (1 - b - 0.04 * a)) @ _W)


def _flags_model(extra=None):
    import mujoco

    flags = {"cg.tone_mapping": "linear", "cg.output_color_space": "srgb", "dithering.type": "none", "aa.fxaa": 0, "aa.tsaa": 0,
             "ao.enabled": 0, "bloom.enabled": 0, "fog.enabled": 0, "vignette.enabled": 0, "haze.enabled": 0, "skybox.enabled": 0,
             "reflections.enabled": 0, "fallback.environment_light_intensity": 0, "fallback.head_light_intensity": 0,
             "fallback.scene_light_intensity": 0, **(extra or {})}  # fmt: skip
    items = "".join(f'<text name="filament.{k}" data="{v}"/>' if isinstance(v, str) else f'<numeric name="filament.{k}" data="{float(v)}"/>'
                    for k, v in flags.items())  # fmt: skip
    # a light with intensity > 0 puts Filament in photometric mode (no headlight / ambient); it sits far below the floor
    return mujoco.MjModel.from_xml_string(f"<mujoco><custom>{items}</custom><worldbody><light type='directional' dir='0 0 -1' "
                                          "intensity='1e-9'/><geom type='box' size='.01 .01 .01' pos='0 0 -500'/></worldbody></mujoco>")


def _cube_dirs(n: int) -> np.ndarray:
    """(6, n, n, 3) unit directions of a cubemap's texels: faces +x -x +y -y +z -z, rows top to bottom (OpenGL)."""
    c = (np.arange(n) + 0.5) / n * 2 - 1
    s, t = np.meshgrid(c, c)
    one = np.ones_like(s)
    d = np.stack([np.stack(f, -1) for f in ((one, -t, -s), (-one, -t, s), (s, one, t), (s, -one, -t), (s, -t, one), (-s, -t, -one))])
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def _ktx(sh, cube, size: int = 32) -> bytes:
    """The image light as a KTX1 cubemap (half-float RGB, two levels; roughness 1 reads the last): ``sh`` its 9
    irradiance coefficients, ``cube(directions) -> radiance`` its reflections, both in the image light's frame."""
    import struct

    kv = b"sh\0" + "".join(f"{a:.9g} {b:.9g} {c:.9g}\n" for a, b, c in sh).encode() + b"\0"
    kv = struct.pack("<I", len(kv)) + kv + bytes(-len(kv) % 4)
    out = [bytes([0xAB, 0x4B, 0x54, 0x58, 0x20, 0x31, 0x31, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A]),
           struct.pack("<13I", 0x04030201, 0x140B, 2, 0x1907, 0x881B, 0x1907, size, size, 0, 0, 6, 2, len(kv)), kv]  # GL_HALF_FLOAT, GL_RGB, GL_RGB16F
    for n in (size, size // 2):
        out.append(struct.pack("<I", n * n * 6))
        out.append(np.ascontiguousarray(cube(_cube_dirs(n)), np.float16).tobytes())
    return b"".join(out)


_SRGB8 = np.arange(256) / 255.0  # 8-bit sRGB -> [0, 1]
_LINEAR = srgb_decode(_SRGB8).astype(np.float32)  # 8-bit sRGB -> linear
_ENCODE = np.rint(srgb_encode(np.arange(65536) / 65535) * 255).astype(np.uint32)  # 16-bit linear -> 8-bit sRGB


def _tangent_quats(n) -> np.ndarray:
    """(N, 4) float32 (x, y, z, w), each rotating +z onto its unit normal of n (N, 3): Filament's tangent frames."""
    q = np.empty((len(n), 4), np.float32)
    q[:, 0], q[:, 1], q[:, 2], q[:, 3] = -n[:, 1], n[:, 0], 0.0, 1.0 + n[:, 2]  # (z x n, 1 + z . n)
    q[n[:, 2] < -0.999999] = (1.0, 0.0, 0.0, 0.0)
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def resolve_rgba(model, g) -> np.ndarray:
    """mjviser's colour: the geom's rgba, or its material's when the geom keeps MuJoCo's default grey."""
    rgba, mat = model.geom_rgba[g], model.geom_matid[g]
    return model.mat_rgba[mat] if mat >= 0 and np.array_equal(rgba, [0.5, 0.5, 0.5, 1.0]) else rgba


def floor_geom(model) -> int | None:
    """The lowest plane on the world body (else on any fixed body): viser's floor."""
    import mujoco

    planes = [g for g in np.flatnonzero(model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)
              if model.body_weldid[model.geom_bodyid[g]] == 0 and model.body_mocapid[model.body_rootid[model.geom_bodyid[g]]] < 0]  # fmt: skip
    world = [g for g in planes if model.geom_bodyid[g] == 0] or planes
    return min(world, key=lambda g: model.geom_pos[g, 2], default=None)


def camera_basis(cam: dict):
    """{lookat, distance, azimuth, elevation (deg)} (MuJoCo free-camera convention) -> (position, forward, up)."""
    az, el = np.radians(cam["azimuth"]), np.radians(cam["elevation"])
    fwd = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    pos = np.asarray(cam["lookat"], float) - cam["distance"] * fwd
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    return pos, fwd, np.cross(right, fwd)


def camera_from_pose(position, look_at) -> dict:
    v = np.asarray(look_at, float) - np.asarray(position, float)
    d = float(np.linalg.norm(v))
    return {"lookat": [float(x) for x in look_at], "distance": d, "azimuth": float(np.degrees(np.arctan2(v[1], v[0]))),
            "elevation": float(np.degrees(np.arcsin(v[2] / d)))}  # fmt: skip


def chunk_dots(points: np.ndarray, gap: float = CHUNK_GAP) -> np.ndarray:
    """The predicted path as spaced dots: a step is kept once it is ``gap`` from the last one kept, so a chunk reads as
    a short dotted curve at any speed (every step drawn piles up where the arm moves slowly)."""
    keep = [0]
    for i in range(1, len(points)):
        if np.linalg.norm(points[i] - points[keep[-1]]) >= gap:
            keep.append(i)
    return points[keep]


class FilamentView:
    """One station's view renderer. Not thread safe: one thread (the station's view thread) calls load / render."""

    NEAR, FAR = 0.01, 100.0

    def __init__(self):
        from mujoco.studio import window  # noqa: F401  registers Filament's materials
        from mujoco import mjrf
        from mujoco.rendering.filament import renderer as fr

        self.mjrf, self.fr = mjrf, fr
        self.ctx = mjrf.Context(mjrf.ContextConfig(graphics_api=mjrf.GraphicsApi.GRAPHICS_API_VULKAN))
        self.R = fr.Renderer(self.ctx)
        self.lut = _lut()
        self.size, self.buf, self.model, self.scene = None, None, None, None
        self.rend = self.res = self.sc = self.lights = self.floor = None
        self.bg = {}  # background slot renderables by content (LRU)
        self.flat, self.flat_faces = collections.OrderedDict(), 0  # flat-shaded meshes by content (LRU), their faces
        self.meshes, self.proud = [], []  # the scene's flat meshes (held while drawn); (renderable, geom) of mounted parts
        self.skins, self.textures, self.occlusion = [], {}, {}  # the geoms' (renderable, material); sRGB copies by texture id; occlusion by value
        self.floor_z, self.clear = None, None
        self.fixed, self.movers, self.ground, self.mgeoms = [], [], [], []  # (renderable, material): fixed bodies, movers, the floor; the movers' geoms
        self.aux, self.cast = {}, None  # our other render targets; the casters' maps, kept until a mover moves
        self.rays = None  # the shadow grid's rays, kept while the camera rests
        self.cores = max(2, min(4, len(os.sched_getaffinity(0))))  # the view's own cores: a frame's rows are worked on in as many spans
        self.frame, self.pool = _light_frame(), ThreadPoolExecutor(self.cores, thread_name_prefix="view-tone")
        self.black = mjrf.Material(color=np.array([0, 0, 0, 1], np.float32), metallic=1.0, roughness=1.0)  # all but black: see BLACK
        self.gone = mjrf.Material(color=np.array([0, 0, 0, 1], np.float32))
        self.gone.decor = True  # decor is left out of depth views
        self._flags = _flags_model()
        self._lights_spec = self._light_spec()
        self.lock = threading.Lock()

    # lights ----------------------------------------------------------------------------------------------------------
    @staticmethod
    def _light_spec():
        """Filament lights equal to viser's, in world frame, at EXPOSURE: [(direction, lux)], and the image light: its 9
        SH coefficients (diffuse: the map's first 3 bands, for the dielectrics) and its reflections (the metals)."""
        dirs = [(-to, EXPOSURE * inten / K_DIR) for to, inten in _lights()]
        unit = EXPOSURE / (IMG_INTENSITY * K_IMG)  # of three's scene-linear radiance
        d = _cube_dirs(16).reshape(-1, 3)
        solid = 1 / np.abs(d).max(1) ** 3  # a cube texel's solid angle ~ 1 / |p|^3: weights of a fit uniform over the sphere
        sh = np.linalg.lstsq(_sh9(d) * solid[:, None], env_radiance(_world_frame(d)) * solid[:, None], rcond=None)[0] * unit * _dielectric_env() / DIFFUSE
        return dirs, sh, lambda d: unit * CUBE_GAIN * env_radiance(_world_frame(d))

    def _add_lights(self, sc):
        """viser's lights, created once (Filament keeps what a context creates) and added to each new scene."""
        if self.lights is None:
            self.lights = self._make_lights()
        for L in self.lights[0]:
            sc.add_light(L)

    def _make_lights(self):
        mjrf = self.mjrf
        out = []
        dirs, sh, cube = self._lights_spec
        for d, lux in dirs:
            L = self.ctx.create_light(mjrf.LightParams(type=mjrf.LightType.LIGHT_DIRECTIONAL, color=np.ones(3, np.float32),
                                                       intensity=float(lux), cast_shadow=False))  # fmt: skip
            L.set_pose(np.zeros(3, np.float32), d.astype(np.float32))
            out.append(L)
        blob = _ktx(sh, cube)
        tex = self.ctx.create_texture(mjrf.TextureConfig(width=len(blob), height=0, format=mjrf.PixelFormat.PIXEL_FORMAT_KTX,
                                                         color_space=mjrf.ColorSpace.COLORSPACE_LINEAR,
                                                         sampler_type=mjrf.SamplerType.TEXTURE_CUBE))  # fmt: skip
        td = mjrf.TextureData()
        td.set_image(blob)
        tex.upload(td)
        L = self.ctx.create_light(mjrf.LightParams(type=mjrf.LightType.LIGHT_IMAGE, texture=tex, color=np.ones(3, np.float32),
                                                   intensity=IMG_INTENSITY, cast_shadow=False))  # fmt: skip
        return out + [L], [tex, td]  # the lights; what they hold

    # scene -----------------------------------------------------------------------------------------------------------
    def load(self, model, data, tids=()) -> None:
        """A new model (task / robot / background): upload its meshes and textures, viser's materials. tids: textures
        written into model.tex_data after compile (background slots), uploaded again from tex_data."""
        import mujoco

        mjrf = self.mjrf
        with self.lock:
            self.rend = self.res = self.sc = None  # free the previous model first: its renderables, meshes, scene
            if self.scene is not None:
                self.R._scenes.pop(self.scene, None)
            name = f"m{id(model)}"
            sc = self.R.scene(name)
            sc.configure_from_model(self._flags)
            sc.set_msaa(MSAA)
            self.res = mjrf.ModelResources(self.ctx, model)
            self.rend = mjrf.ModelRenderables(sc, self.res)
            opt = mujoco.MjvOption()
            opt.geomgroup[:] = [1, 1, 1, 0, 1, 0]  # collision groups 3+ hidden (mjviser); view-only visuals shown (view_groups)
            groups = view_groups(model)
            opt.sitegroup[:] = 0
            for f in (mujoco.mjtVisFlag.mjVIS_LIGHT, mujoco.mjtVisFlag.mjVIS_CAMERA):
                opt.flags[f] = 0
            self.rend.set_options(opt)
            self.rend.update(data)
            plane, self.skins, self.textures = int(mujoco.mjtGeom.mjGEOM_PLANE), [], {}
            meshes, self.proud = {}, []
            self.fixed, self.movers, self.ground, self.mgeoms, self.cast, self.rays = [], [], [], [], None, None
            for g in range(model.ngeom):
                r = self.rend.get_renderable(mujoco.mjtObj.mjOBJ_GEOM, g)
                if r is None:
                    continue
                if model.geom_type[g] == plane or groups[g] >= 3:  # every plane: the floor is drawn analytically, the rest
                    sc.remove_renderable(r)  # dropped (mjviser); a geom the 3D views do not draw
                    continue
                self._skin(model, g, r)
                body = int(model.geom_bodyid[g])
                if model.body_weldid[body] == 0 and model.body_mocapid[model.body_rootid[body]] < 0:  # mjviser's fixed body:
                    self.fixed.append(self.skins[-1])  # casts no shadow, takes the overlay
                else:
                    self.movers.append(self.skins[-1])
                    self.mgeoms.append(g)
                if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                    mid = int(model.geom_dataid[g])
                    if mid not in meshes:
                        meshes[mid] = self._flat(model, mid)
                    r.set_mesh(meshes[mid][0], 0, meshes[mid][1])  # kept by ModelRenderables.update: the pose stays the model's
                    if body and model.body_weldid[body] == 0:  # fixed to the world, not the world itself: a mount
                        self.proud.append((r, g))
            self.meshes = list(meshes.values())  # the previous scene's go now, after its renderables
            self.sc = sc
            self._retexture(model, data, set(tids))
            self._add_lights(sc)
            f = floor_geom(model)
            self.floor_z = None if f is None else float(model.geom_pos[f, 2])
            if self.floor_z is not None:
                self._add_floor(sc, self.floor_z)
                self.ground = [(self.floor[1], self.floor[1].get_material())]
            self.model, self.scene, self.sc = model, name, sc

    def _retexture(self, model, data, tids):
        """Geoms whose RGB texture is in tids (rewritten in model.tex_data after compile: the background slots) as our own
        textured meshes: ModelResources keeps the textures as compiled, and its renderables keep their first texture.
        Textures, meshes and renderables are cached by content (BG_CACHE entries): a swap back costs nothing."""
        if not tids:
            return
        import mujoco

        role = int(mujoco.mjtTextureRole.mjTEXROLE_RGB)
        for g in range(model.ngeom):
            mat = model.geom_matid[g]
            t = int(model.mat_texid[mat, role]) if mat >= 0 else -1
            r = self.rend.get_renderable(mujoco.mjtObj.mjOBJ_GEOM, g) if t in tids and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH else None
            if r is None:
                continue
            self.sc.remove_renderable(r)
            if model.geom_group[g] >= 3:  # a hidden slot
                continue
            mid = model.geom_dataid[g]
            w, h, c = (int(x) for x in (model.tex_width[t], model.tex_height[t], model.tex_nchannel[t]))
            img = model.tex_data[model.tex_adr[t]:model.tex_adr[t] + w * h * c]
            n = data.geom_xmat[g].reshape(3, 3) @ self._mesh_normal(model, g)
            sl = slice(model.mesh_vertadr[mid], model.mesh_vertadr[mid] + model.mesh_vertnum[mid])
            key = (w, h, c, zlib.crc32(img), tuple(np.round(n, 4)), zlib.crc32(np.ascontiguousarray(model.mesh_vert[sl])))
            hit = self.bg.pop(key, None)
            if hit is None:
                tex, keep = self._texture(img.reshape(h, w, c)[..., :3])
                hit = (self._mesh_geom(model, g, tex, self._flat_gain(n), keep), keep)
            self.bg[key] = hit  # most recent last
            while len(self.bg) > BG_CACHE:
                self.bg.pop(next(iter(self.bg)))
            hit[0].set_pose(data.geom_xpos[g].astype(np.float32), data.geom_xmat[g].astype(np.float32))
            self.sc.add_renderable(hit[0])
            self.fixed.append((hit[0], hit[0].get_material()))

    @staticmethod
    def _mesh_normal(model, g):  # the first face's normal (a background quad is flat), geom frame
        mid = model.geom_dataid[g]
        v = model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
        a, b, c = v[model.mesh_face[model.mesh_faceadr[mid]]]
        n = np.cross(b - a, c - a)
        return n / max(np.linalg.norm(n), 1e-12)

    def _texture(self, img):
        """An (h, w, 3) sRGB image as a texture -> (texture, [what it holds])."""
        mjrf = self.mjrf
        h, w = img.shape[:2]
        tex = self.ctx.create_texture(mjrf.TextureConfig(width=w, height=h, format=mjrf.PixelFormat.PIXEL_FORMAT_RGB8,
                                                         color_space=mjrf.ColorSpace.COLORSPACE_SRGB, sampler_type=mjrf.SamplerType.TEXTURE_2D))  # fmt: skip
        td = mjrf.TextureData()
        td.set_image(np.ascontiguousarray(img).tobytes())
        tex.upload(td)
        return tex, [tex, td]

    def _flat(self, model, mid: int):
        """Mesh ``mid`` with one normal per face: unshared vertices (position, tangent frame, UV: zeros without texture
        coordinates, the materials read the attribute) -> (mesh, vertex count, its staged data). Cached by content, so
        a scene switch builds only meshes this view has never drawn (the robot and the table stay across tasks);
        FLAT_CACHE faces are kept, the least recently used go first."""
        mjrf = self.mjrf
        v0, nv, f0, nf, t0, nt = (int(a[mid]) for a in (model.mesh_vertadr, model.mesh_vertnum, model.mesh_faceadr, model.mesh_facenum,
                                                        model.mesh_texcoordadr, model.mesh_texcoordnum))  # fmt: skip
        parts = [model.mesh_vert[v0:v0 + nv], model.mesh_face[f0:f0 + nf]]
        if nt > 0:
            parts += [model.mesh_texcoord[t0:t0 + nt], model.mesh_facetexcoord[f0:f0 + nf]]
        h = hashlib.blake2b(np.array([nv, nf, nt], np.int64), digest_size=16)
        for a in parts:
            h.update(np.ascontiguousarray(a))
        key = h.digest()
        hit = self.flat.get(key)
        if hit is not None:
            self.flat.move_to_end(key)
            return hit
        pos = parts[0][parts[1]].astype(np.float32, copy=False)  # (faces, corners, xyz)
        a, b = pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0]
        n = np.stack([a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1], a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2], a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]], 1)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
        quat = np.repeat(_tangent_quats(n), 3, 0)  # tangent frame: +z to the face normal
        k = 3 * len(pos)
        uvs = parts[2][parts[3].ravel()].astype(np.float32, copy=False).tobytes() if nt > 0 else bytes(8 * k)
        A, T = mjrf.VertexAttributeUsage, mjrf.VertexAttributeType
        attrs = [(A.VERTEX_ATTRIBUTE_USAGE_POSITION, T.VERTEX_ATTRIBUTE_TYPE_FLOAT3), (A.VERTEX_ATTRIBUTE_USAGE_TANGENTS, T.VERTEX_ATTRIBUTE_TYPE_FLOAT4),
                 (A.VERTEX_ATTRIBUTE_USAGE_UV, T.VERTEX_ATTRIBUTE_TYPE_FLOAT2)]  # fmt: skip
        cfg = mjrf.MeshConfig(max_vertices=k, max_indices=k, attributes=[mjrf.VertexAttribute(usage=u, type=t) for u, t in attrs], interleaved=False,
                              index_type=mjrf.IndexType.INDEX_TYPE_U32, primitive_type=mjrf.MeshPrimitiveType.MESH_PRIMITIVE_TYPE_TRIANGLES)  # fmt: skip
        md = mjrf.MeshData(compute_bounds=True)
        md.set_vertices(cfg, pos.tobytes() + quat.tobytes() + uvs)
        md.set_indices(cfg, np.arange(k, dtype=np.uint32).tobytes())
        mesh = self.ctx.create_mesh(cfg)
        mesh.upload(md)
        self.flat[key] = hit = (mesh, k, md)
        self.flat_faces += k // 3
        while self.flat_faces > FLAT_CACHE and len(self.flat) > 1:  # one still drawn is held by its scene (self.meshes, self.bg)
            self.flat_faces -= self.flat.popitem(last=False)[1][1] // 3
        return hit

    def _mesh_geom(self, model, g, tex, scale, keep):
        """A mesh geom with UVs as a lit textured renderable (viser's material: albedo = the texture times the geom's
        rgba; scale: the factor that makes Filament's diffuse light three's)."""
        mjrf = self.mjrf
        flat = self._flat(model, int(model.geom_dataid[g]))
        r = self.ctx.create_renderable(self.mjrf.RenderableParams(cast_shadow=False, receive_shadow=False))
        r.set_mesh(flat[0], 0, flat[1])
        m = mjrf.Material(color=np.array([*srgb_encode_hdr(scale * resolve_rgba(model, g)[:3]), 1.0], np.float32), metallic=0.0, roughness=1.0)
        m.reflectance, m.color_texture = 0.0, tex
        r.set_material(m)
        keep.append(flat)
        return r

    def _dielectric(self, n):
        """Filament's output on a dielectric face of world normal n, in three's units: albedo * [0] + [1]. [0]: the
        diffuse light (directional lights, the image light's SH), [1]: their F0 0.04 specular; view-angle means."""
        (a, b), unit = DFG_FILAMENT.T, EXPOSURE / (IMG_INTENSITY * K_IMG)
        e, comp = b + 0.04 * a, 1 + 0.04 * (1 / (a + b) - 1)
        diffuse = (_sh9(_image_frame(np.asarray(n, float))[None]) @ self._lights_spec[1])[0] / unit * ((1 - e) @ _W)
        spec = CUBE_GAIN * env_radiance(n) * ((e * comp) @ _W)
        for to, inten in _lights():
            nl = max(0.0, float(to @ n))
            diffuse, spec = diffuse + inten * nl / np.pi, spec + inten * nl * 0.04 * ((comp * 0.5 / (nl + _MU)) @ _W) / np.pi
        return diffuse, spec

    def _flat_gain(self, n):
        """The colour factor of a flat textured face of world normal n: three's diffuse light on it (the whole map, its
        Lambert term's 1 - F) over Filament's (3 SH bands of the map). A curved mesh gets DIFFUSE: the same, band-limited."""
        three = env_radiance(n) * float((1 - _three_metal(0.04)[1]) @ _W) + sum(inten * max(0.0, float(to @ n)) for to, inten in _lights()) * DIFFUSE / np.pi
        return three / self._dielectric(n)[0]

    def _add_floor(self, sc, z):
        """viser's floor at height z, built once per height and added to each new scene."""
        if self.floor is None or self.floor[0] != z:
            self.floor = None  # the old one goes first
            self.floor = (z, *self._make_floor(z))
        sc.add_renderable(self.floor[1])

    def _make_floor(self, z):
        """viser's floor: FLOOR_RGB fading over FADE m from the origin into the background, as a lit plane whose albedo
        texture inverts the lighting and the tone mapping (the colour on screen is the target's, within 8 bits)."""
        mjrf = self.mjrf
        n = FLOOR_TEX
        c = (np.arange(n) + 0.5) / n * 2 * FADE - FADE
        dist = np.sqrt(c[None, :] ** 2 + c[:, None] ** 2 + z * z)
        a = 1 - np.minimum(dist / FADE, 1)
        target = (np.array(GROUND_RGB, float) + a[..., None] * (np.subtract(FLOOR_RGB, GROUND_RGB))) / 255  # sRGB 8-bit blend, as the framebuffer
        diffuse, spec = self._dielectric(np.array([0.0, 0.0, 1.0]))
        alb = (aces_inverse(srgb_decode(target)) - spec) / diffuse
        scale = alb.reshape(-1, 3).max(0) * 1.0001
        img = np.ascontiguousarray(np.rint(srgb_encode(alb / scale) * 255).astype(np.uint8))
        tex = self.ctx.create_texture(mjrf.TextureConfig(width=n, height=n, format=mjrf.PixelFormat.PIXEL_FORMAT_RGB8,
                                                         color_space=mjrf.ColorSpace.COLORSPACE_SRGB, sampler_type=mjrf.SamplerType.TEXTURE_2D))  # fmt: skip
        td = mjrf.TextureData()
        td.set_image(img.tobytes())
        tex.upload(td)
        A, T = mjrf.VertexAttributeUsage, mjrf.VertexAttributeType
        attrs = [(A.VERTEX_ATTRIBUTE_USAGE_POSITION, T.VERTEX_ATTRIBUTE_TYPE_FLOAT3), (A.VERTEX_ATTRIBUTE_USAGE_TANGENTS, T.VERTEX_ATTRIBUTE_TYPE_FLOAT4),
                 (A.VERTEX_ATTRIBUTE_USAGE_UV, T.VERTEX_ATTRIBUTE_TYPE_FLOAT2)]  # fmt: skip
        cfg = mjrf.MeshConfig(max_vertices=4, max_indices=6, attributes=[mjrf.VertexAttribute(usage=u, type=t) for u, t in attrs], interleaved=False,
                              index_type=mjrf.IndexType.INDEX_TYPE_U32, primitive_type=mjrf.MeshPrimitiveType.MESH_PRIMITIVE_TYPE_TRIANGLES)  # fmt: skip
        pos = np.array([[-FADE, -FADE, 0], [FADE, -FADE, 0], [FADE, FADE, 0], [-FADE, FADE, 0]], np.float32)
        quat = np.tile(np.array([0, 0, 0, 1], np.float32), (4, 1))  # tangent frame = identity: normal +z
        uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
        md = mjrf.MeshData(compute_bounds=True)
        md.set_vertices(cfg, pos.tobytes() + quat.tobytes() + uv.tobytes())
        md.set_indices(cfg, np.array([0, 1, 2, 0, 2, 3], np.uint32).tobytes())
        mesh = self.ctx.create_mesh(cfg)
        mesh.upload(md)
        r = self.ctx.create_renderable(mjrf.RenderableParams(cast_shadow=False, receive_shadow=False))
        r.set_mesh(mesh, 0, 6)
        r.set_pose(np.array([0, 0, z], np.float32), np.eye(3, dtype=np.float32).ravel())
        m = mjrf.Material(color=np.array([*srgb_encode_hdr(scale), 1.0], np.float32), metallic=0.0, roughness=1.0)
        m.reflectance, m.color_texture = 0.0, tex
        r.set_material(m)
        return r, [tex, td, mesh, md]

    def _skin(self, model, g, r):
        """viser's material on a model geom. ModelRenderables.update puts the model's own back, so render re-applies it."""
        import mujoco

        m = r.get_material()
        rgba, mat = resolve_rgba(model, g), model.geom_matid[g]
        mesh = model.geom_dataid[g] if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH else -1
        roles = [int(mujoco.mjtTextureRole.mjTEXROLE_RGB), int(mujoco.mjtTextureRole.mjTEXROLE_RGBA)]
        tex = next((int(t) for t in model.mat_texid[mat, roles] if t >= 0), -1) if mat >= 0 else -1
        if mesh >= 0 and model.mesh_texcoordnum[mesh] > 0 and tex >= 0:  # mjviser: a textured mesh
            m.color = np.array([*srgb_encode(DIFFUSE * np.clip(rgba[:3], 0, 1)), 1.0], np.float32)  # Filament decodes material colours as sRGB
            m.metallic = 0.0
            if model.tex_colorspace[tex] != mujoco.mjtColorSpace.mjCOLORSPACE_SRGB:  # the page reads every texture as sRGB
                m.color_texture = self._srgb_texture(model, tex)
        else:  # vertex colours (8-bit): three's default material, a metal
            base, occlusion = _metal(tuple(int(x) for x in np.clip(rgba[:3], 0, 1) * 255))
            m.color = np.array([*srgb_encode(base), 1.0], np.float32)
            m.metallic, m.occlusion_texture = 1.0, self._occlusion_texture(occlusion)
        m.roughness, m.reflectance = 1.0, 0.0
        m.emissive = -1.0  # viser's materials have no emission (MuJoCo's would wash a texture out)
        r.set_material(m)
        self.skins.append((r, m))

    def _srgb_texture(self, model, t: int):
        if t not in self.textures:
            w, h, c = (int(x) for x in (model.tex_width[t], model.tex_height[t], model.tex_nchannel[t]))
            self.textures[t] = self._texture(model.tex_data[model.tex_adr[t]:model.tex_adr[t] + w * h * c].reshape(h, w, c)[..., :3])
        return self.textures[t][0]

    def _occlusion_texture(self, value: int):
        if value not in self.occlusion:
            mjrf = self.mjrf
            tex = self.ctx.create_texture(mjrf.TextureConfig(width=1, height=1, format=mjrf.PixelFormat.PIXEL_FORMAT_R8,
                                                             color_space=mjrf.ColorSpace.COLORSPACE_LINEAR,
                                                             sampler_type=mjrf.SamplerType.TEXTURE_2D))  # fmt: skip
            td = mjrf.TextureData()
            td.set_image(bytes([value]))
            tex.upload(td)
            self.occlusion[value] = (tex, td)
        return self.occlusion[value][0]

    def refresh(self, model, data) -> None:
        """Textures / visibility changed in place (a background swap): re-upload."""
        self.load(model, data)

    # frame -----------------------------------------------------------------------------------------------------------
    def _targets(self, w, h):
        if self.size != (w, h):
            self.buf = np.zeros((h, w, 4), np.uint8)
            self.R.target("v", self.buf, self.mjrf.PixelFormat.PIXEL_FORMAT_RGBA8)
            self.size = (w, h)

    def _gl_camera(self, pos, fwd, up, w, h):
        top = self.NEAR * np.tan(np.radians(FOVY) / 2)
        return self.mjrf.Camera(pos=pos.astype(np.float32), forward=fwd.astype(np.float32), up=up.astype(np.float32), frustum_center=0.0,
                                frustum_width=top * w / h, frustum_bottom=-top, frustum_top=top, frustum_near=self.NEAR, frustum_far=self.FAR)  # fmt: skip

    def _calibrate_clear(self):
        """The clear colour whose output tone-maps to GROUND_RGB: Filament's clear isn't a pass-through, so search it
        per channel (bisection on a 16 px frame of an empty scene), once per process."""
        sc = self.R.scene("clear")
        sc.configure_from_model(self._flags)
        b = np.zeros((16, 16, 4), np.uint8)
        self.R.target("clear", b, self.mjrf.PixelFormat.PIXEL_FORMAT_RGBA8)
        want = np.array(GROUND_RGB[::-1], int)
        lo, hi = np.zeros(3), np.full(3, 4.0)
        cam = self._gl_camera(np.array([0.0, 0, 1]), np.array([1.0, 0, 0]), np.array([0.0, 0, 1]), 16, 16)  # a valid frustum
        for _ in range(22):
            mid = (lo + hi) / 2
            self.ctx.set_clear_color(mid[::-1].astype(np.float32))  # RGB
            self.R.render([self.fr.View(scene="clear", target="clear", camera=cam, shadows=False, reflections=False, skybox=False, haze=False)])
            k = b.view(np.uint32)[8, 8, 0] & 0xFFFFFF
            got = self.lut[k].astype(int)  # BGR
            lo, hi = np.where(got < want, mid, lo), np.where(got < want, hi, mid)
        best = []
        for c in range(3):  # the bracket's ends: keep the one whose output is nearest (8-bit steps)
            errs = []
            for v in (lo[c], hi[c]):
                x = (lo + hi) / 2
                x[c] = v
                self.ctx.set_clear_color(x[::-1].astype(np.float32))
                self.R.render([self.fr.View(scene="clear", target="clear", camera=cam, shadows=False, reflections=False, skybox=False, haze=False)])
                errs.append(abs(int(self.lut[b.view(np.uint32)[8, 8, 0] & 0xFFFFFF][c]) - want[c]))
            best.append((lo[c], hi[c])[int(np.argmin(errs))])
        self.clear = np.array(best[::-1], np.float32)
        self.ctx.set_clear_color(self.clear)
        self.R.render([self.fr.View(scene="clear", target="clear", camera=cam, shadows=False, reflections=False, skybox=False, haze=False)])
        self.back = tuple(int(v) for v in np.median(b[..., :3].reshape(-1, 3), 0))  # the background, as the colour pass holds it
        self.R._scenes.pop("clear", None)  # one scene from here on: depth views free the materials of a scene they do not draw
        self.R._reads.pop("clear", None)

    def render(self, data, cam: dict, size, dots=(), fine=True, rest=True, reversed_depth=True) -> np.ndarray:
        """One frame (h, w, 3) uint8 BGR for the JPEG encoder. cam: {lookat, distance, azimuth, elevation}. fine: the
        camera rests (supersampled); rest: so does the scene since the last frame. A frame that is both is the full one:
        its moving bodies are relit in shadow (while either moves they take the scenery's shadow overlay)."""
        w, h = int(size[0]), int(size[1])
        k = SSAA if fine and w * h * SSAA * SSAA <= SSAA_PIXELS else 1  # supersampled, then area-averaged: sharper than MSAA alone
        with self.lock:
            if getattr(self, "clear", None) is None:
                self._calibrate_clear()
            self._targets(w * k, h * k)
            pos, fwd, up = camera_basis(cam)
            self.rend.update(data)
            for r, m in self.skins:
                r.set_material(m)
            # A mount's faces can lie exactly in the scenery's (an arm's base plate, level with the rail it is sunk in):
            # a depth tie, settled by rounding pixel by pixel. The renderer has no depth bias, so the mount is drawn
            # TIE nearer the eye instead: along the view ray, so nothing moves on screen.
            for r, g in self.proud:
                p = data.geom_xpos[g]
                d = pos - p
                r.set_pose((p + TIE * d / max(float(np.linalg.norm(d)), 1e-9)).astype(np.float32), data.geom_xmat[g].astype(np.float32))
            cam = self._gl_camera(pos, fwd, up, w, h)
            full = fine and rest and bool(self.movers)  # the full frame's shadows are composed on the colour pass' own samples
            grid = self._depths(data, cam, w, h, full) if self.movers else None
            # a lighter frame's shadows are worked out under the colour pass, the full frame's after its key passes
            shade = self.pool.submit(self._shade, pos, fwd, up, w, h, grid, 0, reversed_depth) if grid and not full else None
            self.ctx.set_clear_color(self.clear)
            self._view("v", cam)
            out, s = np.empty((h * k, w * k, 3) if full else (h, w, 3), np.uint8), k if full else 1
            spans = [(h * i // self.cores * s, h * (i + 1) // self.cores * s) for i in range(self.cores)]
            tone = [self.pool.submit(self._tone, out, a, b, 1 if full else k, None if full else shade) for a, b in spans]
            if full:  # under the tone lookup
                self._keys(cam, w * k, h * k)
                shade = self._shade(pos, fwd, up, w, h, grid, k, reversed_depth)
            for t in tone:
                t.result()
            if full:
                self._relight(out, *shade)
                out = cv2.resize(out, (w, h), interpolation=cv2.INTER_AREA) if k > 1 else out
            if dots:
                self._dots(out, dots, pos, fwd, up, w, h)
            return out

    def _tone(self, out, a, b, k, shade=None):
        """Rows a..b of ``out``: the tone lookup of the colour pass, area-averaged where the pass has k x k samples a
        pixel; then a lighter frame's shadows (shade: their overlay, being worked out on another thread)."""
        px = self.buf.view(np.uint32)[a * k:b * k, :, 0] & 0xFFFFFF
        if k > 1:
            out[a:b] = cv2.resize(np.take(self.lut, px, axis=0), (out.shape[1], b - a), interpolation=cv2.INTER_AREA)
        else:
            np.take(self.lut, px, axis=0, out=out[a:b])
        if shade is not None:
            self._darken(out, shade.result(), a, b)

    # shadows ---------------------------------------------------------------------------------------------------------
    @staticmethod
    def _wear(skins, material=None):
        for r, m in skins:
            r.set_material(material or m)

    def _aux(self, name, shape, fmt):
        """A render target of our own by name (float32 depth, or RGBA8), remade when its shape changes."""
        a = self.aux.get(name)
        if a is None or a.shape != shape:
            a = self.aux[name] = np.zeros(shape, np.uint8 if len(shape) == 3 else np.float32)
            self.R.target(name, a, fmt)
        return a

    def _view(self, target, cam, depth=False):
        mode = self.mjrf.DrawMode.DRAW_MODE_DEPTH if depth else self.mjrf.DrawMode.DRAW_MODE_DEFAULT
        self.R.render([self.fr.View(scene=self.scene, target=target, camera=cam, draw_mode=mode, shadows=False, reflections=False,
                                    skybox=False, haze=False)])  # fmt: skip

    def _cast(self, data, texels):
        """What casts shadows, as the page's shadow maps hold it (the scenery is hidden for this view) -> (the rectangle
        the movers are in (x0, x1, y0, y1; light frame), a grid of 8 x 8 pixel blocks of this view (block (m), first block
        (x, y)) with the nearest caster a lookup there can reach, per cascade (its texel (m), its first texel (x, y), the
        movers' back-face depth along the light at the texel centres, that depth's min and max over the 5 x 5 texels a
        lookup can touch, the lookup of a receiver behind them all on a quarter-texel grid))."""
        mjrf, (x, y, z) = self.mjrf, self.frame
        c, r = data.geom_xpos[self.mgeoms] @ self.frame.T, self.model.geom_rbound[self.mgeoms][:, None]
        lo, hi = (c - r).min(0), (c + r).max(0)  # the movers' box in the light's frame
        p = texels[0] / K_SUB
        if (hi - lo)[:2].max() / p + 4 > K_SIDE:  # movers this far apart: the finest map's own lattice
            p = texels[0]
        i0 = np.floor(lo[:2] / p).astype(int) - 1  # the view's first pixel on the lattice (pixel centres at (i + 0.5) p)
        n = np.minimum(np.ceil(hi[:2] / p).astype(int) + 1 - i0, K_SIDE)
        old = self.aux["k"].shape if "k" in self.aux else (0, 0)  # the target only grows (64 px steps): no churn as the arms move
        k = self._aux("k", tuple(max(-(-int(a) // 64) * 64, b) for a, b in zip(n[::-1], old)), mjrf.PixelFormat.PIXEL_FORMAT_R32F)
        (ny, nx), near, far = k.shape, 0.5, float(hi[2] - lo[2]) + 1.5
        eye = (i0[0] + nx / 2) * p * x + (i0[1] + ny / 2) * p * y + (hi[2] + 1) * z  # 1 m up the light from the nearest caster
        cam = mjrf.Camera(pos=eye.astype(np.float32), forward=(-z).astype(np.float32), up=y.astype(np.float32), frustum_center=0.0,
                          frustum_width=nx * p / 2, frustum_bottom=ny * p / 2, frustum_top=-ny * p / 2, frustum_near=near, frustum_far=far)  # fmt: skip
        cam.orthographic = 1  # bottom above top: a mirrored view draws the back faces (nearest the light), its rows go up y
        self._view("k", cam, depth=True)
        depth = np.where(k > 0, near + (1 - k) * (far - near) - (hi[2] + 1), FAR_AWAY).astype(np.float32)  # along the light, from the origin
        reach = math.ceil(3.1 * texels[-1] / (8 * p)) + 1  # blocks a lookup in the coarsest map reaches over
        near = cv2.erode(np.pad(depth.reshape(ny // 8, 8, nx // 8, 8).min((1, 3)), reach, constant_values=FAR_AWAY),
                         np.ones((2 * reach + 1, 2 * reach + 1), np.uint8))  # fmt: skip
        kernel, box, out = np.pad(_pcf()[::8, ::8], 2), np.ones((5, 5), np.uint8), []
        for t in texels:
            a0 = np.floor(lo[:2] / t).astype(int) - 4  # 4 empty texels around the casters: a lookup that touches one stays inside
            m = np.ceil(hi[:2] / t).astype(int) + 4 - a0
            cols, rows = (np.floor((a0[i] + np.arange(m[i]) + 0.5) * t / p).astype(int) - i0[i] for i in (0, 1))  # the texel centres' pixels
            okc, okr = (cols >= 0) & (cols < nx), (rows >= 0) & (rows < ny)
            d = np.full((m[1], m[0]), FAR_AWAY, np.float32)
            d[np.ix_(okr, okc)] = depth[np.ix_(rows[okr], cols[okc])]
            has = d < FAR_AWAY
            behind, solid = np.ones((4 * m[1] + 1, 4 * m[0] + 1), np.float32), has.astype(np.float32)
            for i in range(4):  # the kernel over the casters at each quarter-texel offset
                for j in range(4):
                    behind[i:-1:4, j:-1:4] = 1 - cv2.filter2D(solid, -1, np.ascontiguousarray(kernel[i::4, j::4][::-1, ::-1]), borderType=cv2.BORDER_CONSTANT)
            out.append((t, a0, d, np.dstack([cv2.erode(d, box), cv2.dilate(np.where(has, d, -FAR_AWAY).astype(np.float32), box)]), behind))
        return (lo[0], hi[0], lo[1], hi[1]), (8 * p, i0 / 8 - reach), near, out

    def _squares(self, pos, fwd, up, aspect):
        """Where the page's shadow cameras are for this view: per cascade (centre x, y in the light frame, half side)."""
        out = []
        for side, v in _cascades(aspect):
            p = (pos + v[:, :1] * np.cross(fwd, up) + v[:, 1:2] * up + v[:, 2:] * fwd) @ self.frame[:2].T
            t = side / SHADOW_MAP
            c = np.floor((p.min(0) + p.max(0)) / 2 / t) * t  # the slice's box centre, snapped to the texel lattice
            out.append((c[0], c[1], side / 2))
        return out

    @staticmethod
    def _lit(cast, squares, rect, x, y, z):
        """three's shadow lookup for receivers at (x, y), biased depth z along the light (light frame; (N,)) ->
        (CASCADES, N): the share of each cascade's light that arrives. A texel shades a receiver behind its depth."""
        n, rows = len(x), -(-len(x) // 4096)  # as images 4096 wide: the lookups are remaps
        x, y, z = (np.concatenate([a, np.full(rows * 4096 - n, -FAR_AWAY, np.float32)]).reshape(rows, 4096) for a in (x, y, z))
        kernel, taps, out, nowhere = _pcf(), np.arange(-1, 3), [], cv2.BORDER_CONSTANT
        side = kernel.shape[1]
        for (t, a0, d, reach, behind), (cx, cy, half) in zip(cast, squares):
            u, v = x * np.float32(4 / t) - np.float32(4 * a0[0]), y * np.float32(4 / t) - np.float32(4 * a0[1])  # quarter texels: texel a's centre is 4 a + 2
            s = cv2.remap(behind, u, v, cv2.INTER_LINEAR, borderMode=nowhere, borderValue=1)
            u, v = (u - 2) / 4, (v - 2) / 4  # in texels
            near, far = cv2.split(cv2.remap(reach, u, v, cv2.INTER_NEAREST, borderMode=nowhere, borderValue=(FAR_AWAY, -FAR_AWAY)))
            s[z <= far] = 1  # not behind every caster a lookup here touches: lit if in front of them all, else ...
            mid = np.flatnonzero((z > near) & (z <= far))  # ... behind some: tap by tap
            if len(mid):
                um, vm, (ny, nx) = u.ravel()[mid], v.ravel()[mid], d.shape
                fu, fv = np.floor(um).astype(np.int32), np.floor(vm).astype(np.int32)
                bu, bv = np.rint((um - fu) * 32).astype(np.int32), np.rint((vm - fv) * 32).astype(np.int32)
                texels = np.take(d, (fv * nx + fu)[:, None] + (taps[:, None] * nx + taps).ravel(), mode="clip")  # the 4 x 4 a lookup touches
                w = np.take(kernel, ((64 - bv) * side + 64 - bu)[:, None] + (32 * side * taps[:, None] + 32 * taps).ravel(), mode="clip")
                s.ravel()[mid] = 1 - (w * (texels < z.ravel()[mid, None])).sum(1)
            if rect[0] < cx - half or rect[1] > cx + half or rect[2] < cy - half or rect[3] > cy + half:  # movers beyond this cascade's map
                s[(np.abs(x - cx) > half) | (np.abs(y - cy) > half)] = 1
            out.append(s.ravel()[:n])
        return np.stack(out)

    def _rays(self, pos, fwd, up, w, h, mw, mh):
        """Per pixel of the shadow grid (mh, mw), kept while the camera rests: its ray in the light frame per unit of view
        depth (x, y, depth along the light), and the floor's view depth along it (inf: none)."""
        key = (pos.tobytes(), fwd.tobytes(), w, h, mw, mh, self.floor_z)
        if self.rays is None or self.rays[0] != key:
            t, right = np.tan(np.radians(FOVY) / 2), np.cross(fwd, up)
            xs, ys = (v.astype(np.float32) for v in (((2 * np.arange(mw) + 1) / mw - 1) * (t * w / h), (1 - (2 * np.arange(mh) + 1) / mh) * t))

            def ray(e):
                return ys[:, None] * np.float32(up @ e) + (np.float32(fwd @ e) + xs * np.float32(right @ e))

            floor = np.full((mh, mw), np.inf, np.float32)
            if self.floor_z is not None and pos[2] > self.floor_z:
                down = ray(np.array([0.0, 0.0, 1.0]))
                floor[down < 0] = (self.floor_z - pos[2]) / down[down < 0]
            self.rays = (key, (ray(self.frame[0]), ray(self.frame[1]), ray(-self.frame[2]), floor))
        return self.rays[1]

    def _depths(self, data, cam, w, h, full):
        """The depth views a frame's shadows start from: the casters' (when a mover has moved), then this camera's on the
        shadow grid, the floor left out -> the grid's (mw, mh)."""
        key = (w / h, data.geom_xpos[self.mgeoms].tobytes(), data.geom_xmat[self.mgeoms].tobytes())
        q = math.ceil(math.sqrt(w * h / (MASK_PIXELS if full else MASK_MOVE_PIXELS)))
        mw, mh = -(-w // q), -(-h // q)
        try:
            self.ctx.set_clear_color(np.zeros(3, np.float32))  # 0 where nothing is
            if self.cast is None or self.cast[0] != key:
                self._wear(self.fixed + self.ground, self.gone)
                self.cast = (key, self._cast(data, [side / SHADOW_MAP for side, _ in _cascades(w / h)]))
                self._wear(self.fixed)
            self._wear(self.ground, self.gone)  # the floor is a plane: worked out in _shade
            self._aux("z", (mh, mw), self.mjrf.PixelFormat.PIXEL_FORMAT_R32F)
            self._view("z", cam, depth=True)
        finally:
            self._wear(self.fixed + self.ground)
        return mw, mh

    def _keys(self, cam, w, h):
        """The key passes: the colour pass again (w x h samples) with the scenery and the background black (target p),
        then without the main light too (b)."""
        main = self.lights[0][0]
        for name in "pb":
            self._aux(name, (h, w, 4), self.mjrf.PixelFormat.PIXEL_FORMAT_RGBA8)
        try:
            self.ctx.set_clear_color(np.zeros(3, np.float32))
            self._wear(self.fixed + self.ground, self.black)
            self._view("p", cam)
            main.set_active(False)
            self._view("b", cam)
        finally:
            main.set_active(True)
            self._wear(self.fixed + self.ground)

    def _shade(self, pos, fwd, up, w, h, grid, k, reversed_depth):
        """The page's shadows on this frame, from its depth view (_depths; grid: its size). k = 0 -> the overlay
        at the frame's size (_darken; None: no shadow in view): the movers take the scenery's. Else (the full frame, after its key
        passes; k: the colour pass' samples a pixel side) -> on the grid (the share the overlay takes of the scenery, the
        share of the main light a mover keeps), each carried a cell over its class' edge: _relight cuts them sample by sample."""
        (mw, mh), zs, p = grid, self.aux["z"], self.aux.get("p")
        rect, (block, b0), near, cast = self.cast[1]
        rx, ry, rz, zg = self._rays(pos, fwd, up, w, h, mw, mh)
        n, f, bias = self.NEAR, self.FAR, SHADOW_BIAS if reversed_depth else -SHADOW_BIAS
        zv = np.minimum((n * f) / (zs * (f - n) + n), zg)  # view depth of the nearest surface: a body, else the floor's plane
        floor = zv == zg
        hit = (zs > 0) | floor
        px, py, pz = (float(v) for v in self.frame @ pos)
        x, y, z = px + zv * rx, py + zv * ry, bias - pz + zv * rz  # light frame; z: the biased depth along the light
        reach = cv2.remap(near, x * np.float32(1 / block) - np.float32(b0[0] + 0.5), y * np.float32(1 / block) - np.float32(b0[1] + 0.5),
                          cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=FAR_AWAY)  # fmt: skip
        at = np.flatnonzero((z > reach) & hit)  # receivers behind a caster in reach
        dark, keep, mover = np.zeros((mh, mw, 3), np.float32), np.ones((mh, mw), np.float32), np.zeros((mh, mw), bool)
        if k:  # a grid cell is a mover where most of the light of the sample at its centre is the key pass' (the black scenery reflects a little)
            mid = np.ix_(*((2 * np.arange(m) + 1) * n // (2 * m) for m, n in ((mh, h * k), (mw, w * k))))
            mover = hit & ~floor & (2 * _LINEAR[p[mid][..., :3]].sum(2) > _LINEAR[self.buf[mid][..., :3]].sum(2))
        if len(at):
            x, y, z = x.ravel()[at], y.ravel()[at], z.ravel()[at]
            s, mv, fl = self._lit(cast, self._squares(pos, fwd, up, w / h), rect, x, y, z), mover.ravel()[at], floor.ravel()[at]
            shade = 1 - s.prod(0)  # what the page's shadow mask takes
            took = np.repeat((SHADOW_FIXED * shade * ~mv)[:, None], 3, 1)  # a fixed body's overlay (a mover's too, unless relit)
            fade = 1 - np.minimum(np.sqrt(x[fl] ** 2 + y[fl] ** 2 + (z[fl] - bias) ** 2) / FADE, 1)  # the floor's, by the distance from the origin
            took[fl] = _FLOOR_SHADE[np.rint(255 * fade).astype(np.intp), np.rint(255 * shade[fl]).astype(np.intp)]
            dark.reshape(-1, 3)[at] = took
            keep.ravel()[at[mv]] = s.mean(0)[mv]
        if not k:  # the overlay at the frame's size, ready before the colour pass is
            rows = self._rows((h, w), dark)
            return None if rows is None else (rows, self._gain(dark, (h, w), rows))
        return _spread(dark, (hit & ~mover).astype(np.float32)), _spread(keep, mover.astype(np.float32), 1.0)

    @staticmethod
    def _rows(shape, *fields):
        """The rows of an image (h, w) that the grid fields' non-zero cells reach once interpolated (a slice), or None."""
        rows = np.flatnonzero(np.any([f.reshape(len(f), -1).any(1) for f in fields], 0))
        return slice(max(0, (rows[0] - 1) * shape[0] // len(fields[0])), -(-(rows[-1] + 2) * shape[0] // len(fields[0]))) if len(rows) else None

    @staticmethod
    def _gain(dark, shape, rows):
        """1 - dark (the grid) on an image's pixels (8 bits: a 255th of the overlay at most), its rows ``rows``."""
        return cv2.resize(np.rint(255 * (1 - dark)).astype(np.uint8), shape[1::-1], interpolation=cv2.INTER_LINEAR)[rows]

    @staticmethod
    def _darken(out, over, a, b):
        """The page's shadow overlays on rows a..b of a frame. over: (the rows they reach, what those rows keep, of 255) or None."""
        if over is not None:
            rows, gain = over
            a, b = max(rows.start, a), min(rows.stop, b)
            if a < b:
                out[a:b] = cv2.multiply(out[a:b], gain[a - rows.start:b - rows.start], scale=1 / 255, dtype=cv2.CV_8U)

    def _relight(self, tone, dark, keep):
        """The full frame's shadows, on the colour pass' own samples (tone: its tone-mapped image, changed in place). A
        sample can hold both scenery and a mover (multisampling), so a sample is not one or the other: the key passes
        give the movers' part of it with (p) and without (b) the main light. That part loses the main light's share
        1 - keep before the tone lookup; the rest, the scenery's share of the sample's light, takes its overlay after."""
        rows = self._rows(tone.shape, dark, 1 - keep)
        if rows is None:
            return
        tone, a, p, b = tone[rows], self.buf[rows], self.aux["p"][rows], self.aux["b"][rows]
        gain, kept = self._gain(dark, self.buf.shape, rows), self._gain(1 - keep, self.buf.shape, rows)

        def over(v, t):  # a colour channel above t
            return cv2.bitwise_not(cv2.inRange(v, (0, 0, 0, 0), (t, t, t, 255)))

        mover = over(p, BLACK)  # samples with some mover in them
        lo, hi = ((*(min(max(v + d, 0), 255) for v in self.back), alpha) for d, alpha in ((-NOISE, 0), (NOISE, 255)))
        still = cv2.bitwise_not(cv2.bitwise_or(mover, cv2.inRange(a, lo, hi)))  # scenery alone (not the background): its overlay
        cv2.copyTo(cv2.multiply(tone, gain, scale=1 / 255, dtype=cv2.CV_8U), still, tone)
        # the others that change: the main light adds to the mover and it keeps less than all of it, or scenery under an overlay is in the sample too
        shaded = cv2.bitwise_and(over(cv2.subtract(p, b), 2 * NOISE), cv2.compare(kept, 254, cv2.CMP_LE))
        mixed = cv2.bitwise_and(over(cv2.subtract(a, p), 2 * NOISE), cv2.bitwise_not(cv2.inRange(gain, (255, 255, 255), (255, 255, 255))))
        at = np.flatnonzero(cv2.bitwise_and(mover, cv2.bitwise_or(shaded, mixed)))
        a, p, b, tone, gain, kept = a.reshape(-1, 4), p.reshape(-1, 4), b.reshape(-1, 4), tone.reshape(-1, 3), gain.reshape(-1, 3), kept.ravel()

        def work(at):
            x, y, z = (np.take(_LINEAR, np.take(v, at, 0)[:, :3]) for v in (a, p, b))
            e = np.take(_ENCODE, np.rint(np.clip(x - (y - z) * (1 - np.take(kept, at)[:, None] * np.float32(1 / 255)), 0, 1) * 65535).astype(np.int32))
            share = np.clip((x - y).sum(1) / np.maximum(x.sum(1), 1e-6), 0, 1)[:, None]  # the scenery's
            tone[at] = np.rint(np.take(self.lut, e[:, 0] | e[:, 1] << 8 | e[:, 2] << 16, 0) * (1 - share * (1 - np.take(gain, at, 0) * np.float32(1 / 255))))

        if len(at):
            rest = self.pool.submit(work, at[len(at) // 2:])  # on two cores
            work(at[:len(at) // 2])
            rest.result()

    def _dots(self, out, dots, pos, fwd, up, w, h, radius=1.75):
        """World points [(n, 3)] over the scene as small faint-red dots (the predicted action chunk)."""
        import cv2

        for pts in dots:
            uv = self._project(np.asarray(pts, float), pos, fwd, up, w, h)
            for c in () if uv is None else np.rint(uv * 16).astype(np.int32):
                cv2.circle(out, (int(c[0]), int(c[1])), int(radius * 16), CHUNK_RGB[::-1], -1, cv2.LINE_AA, 4)

    @staticmethod
    def _project(p, pos, fwd, up, w, h):
        right = np.cross(fwd, up)
        v = p - pos
        z = v @ fwd
        if (z <= 1e-3).any():
            return None
        t = np.tan(np.radians(FOVY) / 2)
        x, y = (v @ right) / z / (t * w / h), (v @ up) / z / t
        return np.stack([(x + 1) / 2 * w, (1 - y) / 2 * h], -1)
