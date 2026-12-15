"""Shared ABC camera pipelines, task catalogue and station viewer."""
from __future__ import annotations

import functools
import importlib.util
import json
import math
import os
import time
from pathlib import Path

import numpy as np

# Camera presets besides "ABC sim" (the variant's default): per camera render [h, w], crop (x, y, w, h) px, zoom.
CAMERA_PRESETS = {"YAM box": [{"render": (720, 1280), "crop": (160, 180, 960, 540), "zoom": 1.0},
                                 {"render": (720, 1280), "crop": None, "zoom": 0.5},
                                 {"render": (720, 1280), "crop": None, "zoom": 0.5}]}  # fmt: skip
MIN_PIXELS, MAX_PIXELS, MIN_ZOOM, MAX_ZOOM = 16, 4096, 0.1, 4.0  # the camera_pipeline limits
ARMS = [{"id": "yam", "label": "YAM bimanual", "detail": "i2rt YAM, 6 DoF per arm"}]
# The viewer looks toward the centre of the cell.
VIEW_CAMERA = {"position": (-0.84, 0.0, 1.85), "look_at": (0.50, 0.0, 0.72)}  # behind and above the arms: the whole cell in view
# LinearBot: its lift column stands behind the arms (x -0.13..0.13, 1.7 m tall), so the view sits in front of it, just ahead of the top camera at the mast head
VIEW_CAMERAS = {"linearbot": {"position": (0.20, 0.0, 1.68), "look_at": (0.62, 0.0, 0.72)}}  # by platform
VIEW_FOVY = 75.0  # deg, the view's vertical field of view (the one VIEW_CAMERA was framed with)
VIEW_MAX = (1600, 2560)  # [h, w] px: the largest view frame (a 2x-density page at 1280 x 800 css px)
VIEW_MOVE_PIXELS = 1280 * 720  # while the page steers (drag / zoom) frames are drawn at most this large: fluid;
VIEW_SETTLE = 0.18  # s after the last camera message the full-size frame follows: sharp
VIEW_EPS = 2e-4  # rad / m: a pose that moved less draws the same frame (arms holding still never re-render)
STATION_XML = Path(__file__).resolve().parents[3] / "serving/sglang/omni_yam/data/mujoco/yam/yam_station_visual.xml"


def pin(role: str) -> None:
    """The calling thread (and the threads it starts from now on) to PLAYGROUND_CPUS_<ROLE> (e.g. "96,97"): a station's
    server / physics / camera / view threads each on their own cores, apart from each other and from inference."""
    cpus = os.environ.get(f"PLAYGROUND_CPUS_{role.upper()}")
    if cpus:
        os.sched_setaffinity(0, {int(c) for c in cpus.split(",")})


def free_camera(c: dict) -> dict:
    """{position, look_at} -> MuJoCo's free camera {lookat, distance, azimuth, elevation} (degrees)."""
    p, at = np.asarray(c["position"], float), np.asarray(c["look_at"], float)
    f = at - p
    d = float(np.linalg.norm(f))
    return {"lookat": at.tolist(), "distance": d, "azimuth": math.degrees(math.atan2(f[1], f[0])), "elevation": math.degrees(math.asin(f[2] / d))}


CELL_WALLS = ("back_wall", "left_wall", "right_wall")  # the ABC cell's own white walls


def _zoomed(size: int, zoom: float) -> int:
    return max(1, int(np.floor(size * zoom + 0.5)))


def pipeline_out(cam: dict) -> tuple[int, int]:
    """(h, w) the model receives: the camera_pipeline.input_shape."""
    h, w = cam["render"] if cam.get("crop") is None else (cam["crop"][3], cam["crop"][2])
    z = float(cam.get("zoom", 1.0))
    return (h, w) if z == 1.0 else (_zoomed(h, z), _zoomed(w, z))


def pipeline_errors(cam: dict) -> list[str]:
    """the camera_pipeline.pipeline_errors for one camera."""
    (h, w), crop, z, errors = cam["render"], cam.get("crop"), float(cam.get("zoom", 1.0)), []
    if not (MIN_PIXELS <= w <= MAX_PIXELS and MIN_PIXELS <= h <= MAX_PIXELS):
        errors.append(f"render size must be {MIN_PIXELS}-{MAX_PIXELS} pixels per side")
    if crop is not None:
        x, y, cw, ch = crop
        if cw < MIN_PIXELS or ch < MIN_PIXELS:
            errors.append(f"crop must be at least {MIN_PIXELS}x{MIN_PIXELS}")
        if x < 0 or y < 0 or x + cw > w or y + ch > h:
            errors.append(f"crop {cw}x{ch} at ({x}, {y}) leaves the {w}x{h} render")
    if not (np.isfinite(z) and MIN_ZOOM <= z <= MAX_ZOOM):
        errors.append(f"zoom must be {MIN_ZOOM}-{MAX_ZOOM}")
    elif not errors and not all(MIN_PIXELS <= v <= MAX_PIXELS for v in pipeline_out(cam)):
        errors.append(f"model input must be {MIN_PIXELS}-{MAX_PIXELS} pixels per side")
    return errors


def _resize(image: np.ndarray, hw) -> np.ndarray:
    import cv2

    return cv2.resize(image, (hw[1], hw[0]), interpolation=cv2.INTER_LINEAR)


def native_source(native: tuple[int, int], render: tuple[int, int]) -> tuple[int, int] | None:
    """Smallest (h, w) at the sensor's native aspect (w, h) covering ``render``; None when the aspect already matches.
    The sim's pinhole cameras only render their native aspect (an 8:5 ZED cannot render 16:9 directly), so a 1280x720
    request renders 1280x800 and centre-crops, as the real sensor's 720p mode does."""
    nw, nh = native
    g = math.gcd(nw, nh)
    uw, uh = nw // g, nh // g
    if render[1] * uh == render[0] * uw:
        return None
    k = max(math.ceil(render[1] / uw), math.ceil(render[0] / uh))
    return (k * uh, k * uw)


def _fit(image: np.ndarray, render: tuple[int, int]) -> np.ndarray:
    """Source -> render: centre-crop to the render aspect, then abc_sim's PIL bilinear resize."""
    (h, w), (rh, rw) = image.shape[:2], render
    if w * rh != h * rw:  # different aspect: centre crop
        cw, ch = (round(h * rw / rh), h) if w * rh > h * rw else (w, round(w * rh / rw))
        x, y = (w - cw) // 2, (h - ch) // 2
        image = image[y : y + ch, x : x + cw]
    if image.shape[:2] != (rh, rw):
        from PIL import Image

        image = np.asarray(Image.fromarray(np.ascontiguousarray(image)).resize((rw, rh), Image.Resampling.BILINEAR))
    return image


def model_input(image: np.ndarray, cam: dict) -> np.ndarray:
    """source -> render (centre crop to aspect + PIL bilinear) -> crop -> zoom (cv2 linear)."""
    if image.shape[:2] != tuple(cam["render"]):
        image = _fit(image, tuple(cam["render"]))
    if cam.get("crop") is not None:
        x, y, w, h = cam["crop"]
        image = image[y : y + h, x : x + w]
    z = float(cam.get("zoom", 1.0))
    return image if z == 1.0 else _resize(image, (_zoomed(image.shape[0], z), _zoomed(image.shape[1], z)))


def _wire(c: dict) -> dict:
    return {"source": list(c["source"]) if c.get("source") else None, "render": list(c["render"]),
            "crop": list(c["crop"]) if c.get("crop") is not None else None, "zoom": float(c.get("zoom", 1.0)), "out": list(pipeline_out(c))}  # fmt: skip


def _backgrounds():
    """stations/backgrounds.py (this adapter is loaded by path, so load its sibling the same way)."""
    spec = importlib.util.spec_from_file_location("agent_ui_station_backgrounds", Path(__file__).with_name("backgrounds.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Hardware = station x gripper x top camera x wrist cameras, each its own choice. A variant id is a station (a
# ora preset name), optionally with swaps: "molmoact2|grip=crank|top=zed|wrist=d405". Swapped sensors keep
# their own calibrated mount and optics, taken from the preset that carries them (YamVariantCfg.cameras overrides).
# The crank gripper carries the ABC scene's own wrist D405s; the linear 4310 carries D405s on its i2rt mount.
SENSOR_PRESET = {"d405": "yam_cell_d405", "zed": "yam_cell_zed", "d435": "molmoact2"}
SENSOR_LABEL = {"d405": "D405", "zed": "ZED", "d435": "D435"}
HOUSING_SENSOR = {"d405_top": "d405", "d405_head": "d405", "d405_wrist_linear_4310": "d405", "zed_x_stereo": "zed", "zed_gs_wide": "zed", "d435": "d435"}
TOP_SENSORS, WRIST_SENSORS, GRIPPERS = ("d405", "zed", "d435"), ("d405",), ("crank", "linear")
# One cell: the ABC evaluation's scene is a YAM cell. Its own parts (crank grippers, the task XML's cameras) are the
# default, so what the model sees is the benchmark's; the linear grippers are a swap on it (the calibrated YAM cell hardware).
TEMPLATES = [{"id": "abc_crank", "label": "YAM cell", "detail": "YAM cell · crank gripper · D405 (the ABC evaluation's scene)"},
             {"id": "molmoact2", "label": "MolmoAct 2", "detail": "MolmoAct 2 kit · linear 4310 · D435i top + D405 wrists"},
             {"id": "linearbot", "label": "LinearBot", "detail": "LinearBot · linear 4310 · D405 at the mast head + D405 wrists"}]  # fmt: skip


def parse_variant(vid: str) -> tuple[str, dict[str, str]]:
    base, *swaps = vid.split("|")
    opts = dict(x.split("=", 1) for x in swaps if "=" in x)
    if (set(opts) - {"grip", "top", "wrist"} or opts.get("top", "d405") not in TOP_SENSORS or opts.get("wrist", "d405") not in WRIST_SENSORS
            or opts.get("grip", "crank") not in GRIPPERS):  # fmt: skip
        raise ValueError(f"bad hardware swap in {vid!r}")
    return base, opts


def _own_gripper(base: str) -> str:
    return "crank" if base == "abc_crank" else "linear"


@functools.lru_cache(maxsize=None)
def variant_cfg(vid: str):
    """ora's YamVariantCfg for a variant id (station + gripper / camera swaps)."""
    from ora.sim.abc.hardware import YamVariantCfg

    base, opts = parse_variant(vid)
    grip = opts.get("grip", _own_gripper(base))
    top = {"top": YamVariantCfg(name=SENSOR_PRESET[opts["top"]]).resolved_cameras()["top"]} if "top" in opts else {}
    if top and base == "linearbot":  # this robot has one place for a top camera (the mast head): any sensor sits there
        own = YamVariantCfg(name=base).resolved_cameras()["top"]
        top = {"top": top["top"].model_copy(update={"position": own.position, "quaternion": own.quaternion,
                                                    "provenance": f"{top['top'].provenance} Mounted at the LinearBot mast head."})}
    if grip == "crank":  # the task XML's crank grippers and their wrist D405s; the top camera is the station's or a swap
        return YamVariantCfg(name=base, cameras=top) if base == "abc_crank" else YamVariantCfg(name=base, cameras=top, gripper_model="scene")
    name = "yam_cell_d405" if base == "abc_crank" else base  # the ABC cell with linear grippers is the YAM cell hardware
    cams = dict(top)
    if "wrist" in opts:
        src = YamVariantCfg(name=SENSOR_PRESET[opts["wrist"]]).resolved_cameras()
        cams |= {"left": src["left"], "right": src["right"]}
    return YamVariantCfg(name=name, cameras=cams)


@functools.lru_cache(maxsize=None)
def _sensors(vid: str) -> tuple:
    cams = variant_cfg(vid).resolved_cameras()  # a camera the task XML keeps (the ABC scene's own) is a D405
    return tuple((k, HOUSING_SENSOR[cams[c].housing] if c in cams else "d405") for k, c in (("top", "top"), ("wrist", "left")))


def sensors_of(vid: str) -> dict[str, str]:  # asked on every describe(): resolved once per variant (it reads the calibration files)
    return dict(_sensors(vid))


def canonical_variant(vid: str) -> str:
    """Drop swaps equal to the station's own parts, so "yam_cell_d405|grip=linear|top=d405" is "yam_cell_d405"."""
    base, opts = parse_variant(vid)
    if base == "yam_cell_d405":  # the one cell (TEMPLATES): its linear grippers are a swap on the ABC scene
        base, opts = "abc_crank", {"grip": "linear", **opts}
    grip = [f"grip={opts['grip']}"] if opts.get("grip", _own_gripper(base)) != _own_gripper(base) else []
    own = sensors_of("|".join([base, *grip]))
    keep = [f"{k}={opts[k]}" for k in ("top", "wrist") if k in opts and opts[k] != own[k]]
    return "|".join([base, *grip, *keep])


def hardware_options(vid: str) -> dict:
    """The Robot panel's sections: stations (each with its own parts), gripper, top / wrist camera choices, and the
    current pick."""
    base, opts = parse_variant(vid)
    cur = sensors_of(vid)
    return {"templates": [{**t, "gripper": t.get("gripper") or _own_gripper(t["id"]), **sensors_of(t["id"])} for t in TEMPLATES], "base": base,
            "gripper": opts.get("grip", _own_gripper(base)),
            "grippers": [{"id": "crank", "label": "Crank", "detail": "ABC crank gripper (carries the wrist D405s)"},
                         {"id": "linear", "label": "Linear 4310", "detail": "i2rt linear gripper"}],
            "top": cur["top"], "wrist": cur["wrist"],
            "tops": [{"id": k, "label": SENSOR_LABEL[k]} for k in TOP_SENSORS], "wrists": [{"id": k, "label": SENSOR_LABEL[k]} for k in WRIST_SENSORS]}  # fmt: skip


def panel_variants() -> list[str]:
    """Every hardware combination the Robot panel can pick (station x gripper x top camera x wrist cameras), canonical ids,
    each station's own parts first."""
    swaps = [f"{t['id']}|grip={g}|top={top}|wrist={w}" for t in TEMPLATES for g in GRIPPERS for top in TOP_SENSORS for w in WRIST_SENSORS]
    return list(dict.fromkeys([t["id"] for t in TEMPLATES] + [canonical_variant(v) for v in swaps]))


def hardware_variants() -> list[dict]:
    """ora's YAM hardware presets: listed in the Robot panel."""
    from ora.sim.abc.hardware import VARIANT_LABELS, YamVariantCfg

    out = []
    for name, label in VARIANT_LABELS.items():
        meta = YamVariantCfg(name=name).metadata()
        housings = sorted({c.get("housing") or "" for c in meta["cameras"].values()} - {""})
        detail = f"{'crank' if meta['gripper'] == 'scene' else 'linear 4310'} gripper · {meta['station']}"
        label = label.replace("RoboDojo ZED", "ZED")
        out.append({"id": name, "label": label, "gripper": meta["gripper"], "variant": "crank" if meta["gripper"] == "scene" else "linear",
                    "detail": detail + (f" · {', '.join(housings)}" if housings else " · task XML cameras")})  # fmt: skip
    return out


class StationView:
    """The station's 3D view, drawn here (MuJoCo's Filament renderer in viser's look, filament_view) and sent to the
    page as JPEG frames, so any
    browser shows it with or without a GPU: the viewer camera (VIEW_CAMERA; a robot's own in VIEW_CAMERAS)
    as a free orbit camera the page steers, at the page's size, and the predicted action chunk as red dots.
    A frame is drawn only when what it shows changed: the pose (past VIEW_EPS), camera, size, chunk dots or scene."""

    def __init__(self, station=STATION_XML):  # station: the model the chunk anchors are encoded in
        self.render_executor = None  # station_server's single view worker owns the Filament context
        import mujoco

        self.station = mujoco.MjModel.from_xml_path(str(station))  # predictions: station frame -> sim frame
        self.model, self.home, self.camera, self.size = None, free_camera(VIEW_CAMERA), None, (720, 1280)
        self.lines, self.version, self.scene, self.data, self.fv, self.loaded, self.dirty = [], 0, 0, None, None, None, False
        self.tids = ()  # the textures the station rewrote after compile (background slots)
        self.steered, self.coarse = 0.0, False  # the page's last camera message; the last frame was a steering one
        self.drawn, self.rough = None, False  # the last frame's (model, pose); it was a lighter one (steering, or the scene moved)
        self.reversed = True  # the page's WebGL depth buffer is reversed (its shadows differ: filament_view.SHADOW_BIAS)
        self.on_aim, self.followed = None, False  # the browser's own view (viser): told our camera; ours came from it

    def describe(self) -> dict:  # hello / reset reply: the robot's viewpoint, the frame limit, the scene's number
        return {"camera": self.home, "fovy": VIEW_FOVY, "max": [VIEW_MAX[1], VIEW_MAX[0]], "scene": self.scene}

    def bind(self, model) -> None:
        """A new scene (every reset): no chunk dots; a robot with its own viewpoint (or back from one) re-aims the view."""
        import mujoco

        if model is not self.model:
            names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(model.ngeom)]
            home = free_camera(next((c for k, c in VIEW_CAMERAS.items() if any(n.startswith(f"{k}_platform_") for n in names)), VIEW_CAMERA))
            if home != self.home:
                self.home, self.camera = home, None
                self._aim()
            self.model = model
        self.lines = []
        self.scene += 1
        self.version += 1

    def steer(self, m: dict) -> None:
        """The page: ``camera`` {lookat, distance, azimuth, elevation} (None: the robot's viewpoint), ``size`` [w, h] px,
        ``reversed``: its WebGL depth buffer is (the frames' shadows follow the page's own)."""
        if "reversed" in m:
            self.reversed = bool(m["reversed"])
        if "camera" in m:
            self.steered = time.monotonic()
            c = m["camera"]
            if c is None:
                self.camera = None
            else:
                v = [float(x) for x in c["lookat"]] + [float(c["distance"]), float(c["azimuth"]), float(c["elevation"])]
                if len(v) != 6 or not all(math.isfinite(x) for x in v):
                    raise ValueError(f"bad view camera {c!r}"[:200])
                self.camera = {"lookat": v[:3], "distance": min(max(v[3], 0.05), 50.0), "azimuth": v[4] % 360.0, "elevation": min(max(v[5], -89.0), 89.0)}
            self._aim()
        if "size" in m:
            w, h = (int(x) for x in m["size"])
            s = min(1.0, VIEW_MAX[1] / max(w, 1), VIEW_MAX[0] / max(h, 1))
            self.size = (max(64, int(h * s)), max(64, int(w * s)))  # the page's own pixels: drawn 1:1, never rescaled
        self.version += 1

    def _aim(self) -> None:  # our camera moved (the page steered, a robot's own viewpoint): the browser's own view follows
        self.followed = False
        if self.on_aim is not None:
            self.on_aim(self.camera or self.home)

    def follow(self, camera: dict) -> None:
        """The browser's own view moved its camera: the frames show the same one (unless the page is steering them)."""
        if time.monotonic() - self.steered > 1.0:
            self.camera, self.followed = camera, True
            self.version += 1

    def predictions(self, actions, anchor_state) -> None:
        """The predicted chunk as spaced dots: per arm the anchor plus each row's translation, station frame -> sim frame."""
        lines = []
        if self.model is not None and anchor_state is not None and len(actions):
            actions, dots = np.asarray(actions, np.float64), _filament_view().chunk_dots
            for arm, c in (("left", 0), ("right", 10)):  # anchored 20D Rot6D chunk: anchor + per-row translation deltas
                lines.append(dots(anchor_state[c : c + 3] + actions[:, c : c + 3] + self.model.body(f"{arm}_arm").pos - self.station.body(f"{arm}_arm").pos))
        self.lines = lines
        self.version += 1

    def snapshot(self, data) -> tuple:  # (version, scene, pose): what a frame shows; copy it under the sim's lock
        return self.version, self.scene, np.concatenate((data.qpos, data.mocap_pos.ravel(), data.mocap_quat.ravel()))

    def changed(self, last, model, snap) -> bool:  # last: (version, scene, pose, model) of the frame the page has
        return (last is None or last[0] != snap[0] or last[3] is not model or len(last[2]) != len(snap[2])
                or float(np.max(np.abs(snap[2] - last[2]), initial=0.0)) >= VIEW_EPS or (self.rough and not self.moving()))

    def moving(self) -> bool:  # the page is steering the camera right now
        return time.monotonic() - self.steered < VIEW_SETTLE

    def touch(self) -> None:  # the scene's look changed (a background swap): the next frame redraws
        self.version += 1

    def retexture(self, tids=()) -> None:  # a background swap (textures / visibility): the next frame reloads the scene
        self.dirty, self.tids = True, tuple(tids)
        self.touch()

    def posed(self, model, pose):
        """The view's own MjData at ``pose``: the kinematics a frame draws (geoms, lights, tendons, flex)."""
        import mujoco

        if self.data is None or self.data[0] is not model:
            self.data = (model, mujoco.MjData(model))
        d, nq, nm = self.data[1], model.nq, model.nmocap
        d.qpos[:] = pose[:nq]
        d.mocap_pos[:] = pose[nq : nq + 3 * nm].reshape(nm, 3)
        d.mocap_quat[:] = pose[nq + 3 * nm :].reshape(nm, 4)
        mujoco.mj_kinematics(model, d)
        mujoco.mj_comPos(model, d)
        mujoco.mj_camlight(model, d)
        if model.ntendon:
            mujoco.mj_tendon(model, d)
        if model.nflex:
            mujoco.mj_flex(model, d)
        return d

    def frame(self, model, data) -> np.ndarray:
        """The frame (BGR, the page's size) of ``data`` posed: Filament in viser's look (filament_view), on the calling
        thread's own Vulkan context (the station server's view thread). A new model or a retexture reloads the scene."""
        if self.fv is None:
            pin("view")  # before the context: Filament's own threads (spawned now) inherit the cores
            self.fv = _filament_view().FilamentView()
        if self.loaded is not model or self.dirty:
            self.dirty = False
            self.fv.load(model, data, self.tids)
            self.loaded = model
        h, w = self.size
        self.coarse = self.moving()  # steering: a lighter frame now (never supersampled, at most VIEW_MOVE_PIXELS),
        k = min(1.0, math.sqrt(VIEW_MOVE_PIXELS / (w * h))) if self.coarse else 1.0  # ... the full one once the camera rests (changed())
        if k < 1.0:
            h, w = max(64, int(h * k) // 8 * 8), max(64, int(w * k) // 8 * 8)
        pose = np.concatenate((data.qpos, data.mocap_pos.ravel(), data.mocap_quat.ravel()))
        rest = self.drawn is not None and self.drawn[0] is model and float(np.max(np.abs(pose - self.drawn[1]), initial=0.0)) < VIEW_EPS
        self.drawn, self.rough = (model, pose), self.coarse or not rest  # a lighter frame is followed by the full one (changed())
        return self.fv.render(data, self.camera or self.home, (w, h), list(self.lines), fine=not self.coarse, rest=rest,
                              reversed_depth=self.reversed)

    def close(self) -> None:
        if self.render_executor is not None:
            self.render_executor.submit(self._close_renderer).result()
        else:
            self._close_renderer()

    def _close_renderer(self) -> None:
        self.fv = self.loaded = None


@functools.cache
def _filament_view():
    """stations/filament_view.py, loaded by path (this module is too: abc_da / yam_real)."""
    spec = importlib.util.spec_from_file_location("playground_filament_view", Path(__file__).with_name("filament_view.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FEATURED = ("put_plastic_bottles_in_bin", "conveyor_pick", "sort_nuts_and_bolts", "sort_lego_blocks", "multi_drawer_search")  # first in the task menus, in this order


def task_catalog() -> list[dict]:
    """Group scoreable station tasks by their evaluation suite: per task its id (name), default prompt, an optional
    display name (label) and whether it is listed last (postponed), both from task_display.json."""
    import abc_sim

    from ora.sim.abc.assets import missing_for_scene
    from ora.sim.abc.tasks.reasoning_pnp.registry import register_reasoning_pnp
    from ora.sim.abc.tasks.reasoning_pnp.suites import EVAL_SUITES, suite_names

    register_reasoning_pnp()
    ready = {}
    # PLAYGROUND_TASK_DISPLAY=0: ids in the catalog's own order (no display names, nothing postponed or hidden)
    display = {"names": {}, "postponed": []}
    if os.environ.get("PLAYGROUND_TASK_DISPLAY", "1") != "0":
        display = json.loads(Path(__file__).with_name("task_display.json").read_text())
    names, late = display["names"], {name: i for i, name in enumerate(display["postponed"])}
    reasoning = {task: suite for suite in EVAL_SUITES for task in suite_names(suite)}
    suites = {suite: [] for suite in ("ABC", *EVAL_SUITES)}
    for spec in abc_sim.list_task_specs():
        if spec.evaluator_name is None:
            continue
        name = spec.name
        suite = reasoning.get(name, "ABC")
        if spec.env_task not in ready:
            ready[spec.env_task] = not missing_for_scene(spec.env_task)
        suites[suite].append({"name": name, "prompt": spec.prompt or "", "ready": ready[spec.env_task],
                              **({"label": names[name]} if name in names else {}), **({"postponed": True} if name in late else {})})  # fmt: skip
    rank = {name: i for i, name in enumerate(FEATURED)}
    order = lambda t: (1, late[t["name"]]) if t["name"] in late else (0, rank.get(t["name"], len(rank)))  # noqa: E731
    return [{"suite": k, "tasks": sorted(v, key=order)} for k, v in suites.items() if v and k not in display.get("hidden_suites", ())]
