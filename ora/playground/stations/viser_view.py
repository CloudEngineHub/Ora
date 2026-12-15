"""The station's 3D view, drawn in the browser: an mjviser ViserMujocoScene of the live sim
model on a loopback viser server (WebGL in the page: native resolution, the camera moves with no round trip).

The page shows it when the browser has WebGL; the station's own frames (filament_view) show until its meshes are in
and where there is no WebGL. Both share one camera: the page's (StationView) is aimed here, a drag here is reported back.
A scene is built on this view's own thread (never the reset, never the physics thread); state() says which is in.
The browser gets the model's meshes as viser draws them (only the densest scans are reduced), and a switch sends only
what differs from the scene it has (_Nodes); a mark node after each scene tells the page when that scene is loaded.
"""

from __future__ import annotations

import collections
import copy
import functools
import hashlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from filament_view import CHUNK_RGB, FLOOR_RGB, GROUND_RGB, SHADOW_FLOOR, camera_basis, camera_from_pose, chunk_dots  # the stations directory is on sys.path
from view_parts import view_groups

TEXTURE_SIDE = 2048  # px cap for textures sent to the browser (as JPEG where they have no alpha)
KEEP_FACES = 32000  # a mesh up to this many faces goes to the browser as it is
KEEP_AREA = 0.99  # a denser plain mesh is reduced only if that keeps this share of its surface
GRIDS = (512, 384, 256, 192, 128, 96, 64)  # vertex-clustering cells along a mesh's longest side, finest first
UV_CELLS = 32  # a textured mesh's vertices merge only within one cell of this grid over its UV square (never across a seam)
MARK = "/scene/"  # the node that ends a scene's messages: /scene/<number> (the page is told once the meshes before it are loaded)


def _cached_merge(merge, size: int = 768):
    """mjviser's merge_geoms memoized by content: a robot / task / background switch builds a whole new scene, but most
    of its bodies (arms, table, objects, walls) are the same meshes as before, so only new ones are converted, reduced
    and merged again. Key: per geom its type, size, pose, colour, material + texture pixels, and mesh data (gl_scene);
    the mesh carries it (metadata "content"), so _Nodes knows a mesh the browser already has."""
    import mujoco
    from gl_scene import mesh_key

    memo: collections.OrderedDict = collections.OrderedDict()

    def key(m, ids) -> bytes:
        h = hashlib.blake2b(digest_size=16)
        for g in ids:
            mat = int(m.geom_matid[g])
            for a in (m.geom_type[g:g + 1], m.geom_size[g], m.geom_pos[g], m.geom_quat[g], m.geom_rgba[g]):
                h.update(np.ascontiguousarray(a))
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                h.update(mesh_key(m, int(m.geom_dataid[g])))
            if mat >= 0:
                h.update(np.ascontiguousarray(m.mat_rgba[mat]))
                for t in np.unique(m.mat_texid[mat][m.mat_texid[mat] >= 0]):
                    n = int(m.tex_height[t] * m.tex_width[t] * m.tex_nchannel[t])
                    h.update(np.ascontiguousarray(m.tex_data[m.tex_adr[t]:m.tex_adr[t] + n]))
        return h.digest()

    def cached(mj_model, geom_ids):
        k = key(mj_model, geom_ids)
        if k not in memo:
            memo[k] = merge(mj_model, geom_ids)
            memo[k].metadata["content"] = k.hex()
            if len(memo) > size:
                memo.popitem(last=False)
        memo.move_to_end(k)
        mesh = memo[k].copy()
        image = getattr(getattr(mesh.visual, "material", None), "baseColorTexture", None)
        if image is not None and image.mode in ("RGB", "L"):
            image.format = "JPEG"  # trimesh's GLB export then writes a JPEG: a tenth of its PNG, in bytes and in time
        return mesh

    return cached


def _area(vertices: np.ndarray, faces: np.ndarray) -> float:
    return float(np.linalg.norm(np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]]), axis=1).sum()) / 2


def _decimate(vertices: np.ndarray, faces: np.ndarray, uvs):
    """Vertex clustering for a mesh over KEEP_FACES faces (scanned objects: one bottle is 300k faces, a mug 115k), on the
    finest grid that brings it under: finer than a screen shows. Every other mesh goes as it is, as viser draws it:
    clustering bends flat faces and rounds edges, which shows on machined parts (a bolt's thread, a link's lettering).
    A dense plain mesh that would lose surface (KEEP_AREA: thin walls falling into one cell, as in the cell's extrusion
    frame) is such a part and goes as it is too. A textured mesh never merges across a UV seam: its print would tear."""
    if len(faces) <= KEEP_FACES:
        return vertices, faces, uvs
    lo, span = vertices.min(0), float(np.ptp(vertices, 0).max()) or 1.0
    count = np.bincount
    mean = lambda a, inv: np.stack([count(inv, a[:, k]) for k in range(a.shape[1])], 1) / count(inv)[:, None]  # noqa: E731
    for n in GRIDS:
        q = np.minimum(((vertices - lo) / span * n).astype(np.int64), n)
        key = (q[:, 0] * (n + 1) + q[:, 1]) * (n + 1) + q[:, 2]
        if uvs is not None:
            u = np.clip(np.floor(np.asarray(uvs) * UV_CELLS).astype(np.int64), -4 * UV_CELLS, 5 * UV_CELLS - 1) + 4 * UV_CELLS
            key = (key * 9 * UV_CELLS + u[:, 0]) * 9 * UV_CELLS + u[:, 1]
        _, inv = np.unique(key, return_inverse=True)
        inv = inv.reshape(-1)
        f = inv[faces]
        f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
        f = f[np.sort(np.unique(np.sort(f, 1), axis=0, return_index=True)[1])]  # drop duplicate triangles
        if len(f) <= KEEP_FACES:
            break
    v = mean(vertices, inv)
    if uvs is None and _area(v, f) < KEEP_AREA * _area(vertices, faces):
        return vertices, faces, uvs
    return v.astype(vertices.dtype), f.astype(faces.dtype), None if uvs is None else mean(np.asarray(uvs), inv).astype(np.asarray(uvs).dtype)


def _light_scenes(side: int = TEXTURE_SIDE) -> None:
    """What goes to the browser, once per process: textures at most ``side`` px (as JPEG, _cached_merge: as PNG they were
    most of a scene's bytes), the densest meshes reduced, merges cached, no convex-hull overlays."""
    import mjviser.conversions as conv
    import mjviser.scene as mscene

    if getattr(conv._extract_texture_image, "_small", False):
        return
    full, mesh_data = conv._extract_texture_image, conv._extract_mesh_data

    def small(mj_model, texid):
        image = full(mj_model, texid)
        if image is not None and max(image.size) > side:
            image = image.copy()
            image.thumbnail((side, side))
        return image

    small._small = True
    conv._extract_texture_image = small
    mscene.ViserMujocoScene._compute_hull_body_meshes = lambda self: setattr(self, "_hull_mesh_bodies", set())
    conv._extract_mesh_data = lambda mj_model, geom_idx: _decimate(*mesh_data(mj_model, geom_idx))
    conv.merge_geoms = mscene.merge_geoms = _cached_merge(conv.merge_geoms)


class _Nodes:
    """The scene's nodes across rebuilds. A robot / task / background switch builds a whole new mjviser scene, yet most of
    what it adds (the cell, the arms, the cameras, the walls) the browser already has: a mesh that comes again under its
    name with the same content and options keeps its node and nothing is sent; what a rebuild does not add again is
    removed at its end. mjviser adds through the server's scene API, so every add_* of it passes through here."""

    def __init__(self, api):
        self.api, self.nodes, self.added = api, {}, None  # name -> (what it is, handle); the names of the rebuild under way
        self.inside = False  # within an add: viser's own adds there (a node's anchors) are not ours
        for fn in [n for n in dir(api) if n.startswith("add_")]:
            setattr(api, fn, functools.partial(self._add, getattr(api, fn)))

    def _add(self, add, name, *args, **kw):
        if self.added is None or self.inside:  # not a rebuild (the chunk dots, the scene mark): not kept here
            return add(name, *args, **kw)
        content = getattr(args[0] if args else None, "metadata", {}).get("content")  # a merged mesh's (_cached_merge)
        what = content and (add.__name__, content, *((k, np.asarray(v).tobytes()) for k, v in sorted(kw.items())))
        old = self.nodes.get(name)
        if what and old is not None and old[0] == what:
            handle = old[1]  # the browser has it
        else:
            self.inside = True
            try:
                handle = add(name, *args, **kw)
            finally:
                self.inside = False
        self.nodes[name] = (what, handle)
        self.added.add(name)
        return handle

    def begin(self) -> None:
        self.added = set()

    def end(self) -> bool:
        """The rebuild is over: what it did not add again goes, with the anchor viser made above it once that is empty.
        False, and nothing is removed, if such a node has children to keep (a mesh that came again as several under its
        name): the scene has to start afresh."""
        added, self.added = self.added, None
        stale = sorted((n for n in self.nodes if n not in added), key=lambda n: -n.count("/"))  # children first
        if any(k.startswith(n + "/") for n in stale for k in added):
            return False
        for name in stale:
            self.nodes.pop(name)[1].remove()
        for anchor in {n.rsplit("/", 1)[0] for n in stale}:
            if anchor.count("/") > 1 and anchor not in self.nodes and not any(k.startswith(anchor + "/") for k in self.nodes):
                self.api.add_frame(anchor, show_axes=False).remove()
        return True

    def clear(self) -> None:  # the scene was reset: the browser has nothing
        self.nodes, self.added, self.inside = {}, None, False


class ViserView:
    """camera: the view's free camera {lookat, distance, azimuth, elevation} (every client is aimed at it); on_camera(c):
    a client moved its own. pose(): the sim's (model, qpos + mocap) now. pin(role): CPU pinning of our threads.
    station: the model the chunk anchors are encoded in."""

    def __init__(self, port: int, station, camera: dict, on_camera=None, pose=None, pin=None):
        import mujoco
        import viser

        def start():  # viser's own threads (its event loop, the mesh serializers) on the view's cores, never the station server's
            if pin is not None:
                pin("view")
            self.server = viser.ViserServer(host="127.0.0.1", port=port, label="Station", verbose=False)

        t = threading.Thread(target=start, name="viser-start")
        t.start()
        t.join()
        self.server.gui.configure_theme(dark_mode=False, show_logo=False, show_share_button=False)  # floating panel, hidden by the UI
        self.ground = np.full((8, 8, 3), GROUND_RGB, np.uint8)  # plain card beige behind the scene
        self.port, self.model, self.scene, self.lines, self.last = self.server.get_port(), None, None, [], 0.0
        self.nodes, self.mark, self.marked = _Nodes(self.server.scene), None, 0  # what the browser has; the scene mark, its number
        self.station = mujoco.MjModel.from_xml_path(str(station))  # predictions: station frame -> sim frame
        self.camera, self.on_camera, self.aimed = camera, on_camera, 0.0
        self.guard, self.pool = threading.Lock(), ThreadPoolExecutor(1, thread_name_prefix="viser-scene")
        self.shown, self.built, self.want = 0, 0, 0  # the scene number in the browser, scenes sent, the newest asked for
        self.pose, self.pin, self.data, self.stale, self.stop = pose, pin, None, False, threading.Event()
        if pose is not None:
            threading.Thread(target=self._poses, name="viser-pose", daemon=True).start()

        @self.server.on_client_connect
        def connect(client):
            self._aim(client)

            @client.camera.on_update
            def moved(cam):
                if self.on_camera is None or time.monotonic() - self.aimed < 0.5:  # our own aim, echoed
                    return
                c = camera_from_pose(np.asarray(cam.position, float), np.asarray(cam.look_at, float))
                if any(abs(a - b) > 1e-4 for a, b in zip(self._flat(c), self._flat(self.camera))):
                    self.camera = c
                    self.on_camera(c)

    @staticmethod
    def _flat(c: dict) -> list:
        return [*c["lookat"], c["distance"], c["azimuth"], c["elevation"]]

    def _aim(self, client):
        pos, _, _ = camera_basis(self.camera)
        self.aimed = time.monotonic()
        client.camera.up_direction = (0.0, 0.0, 1.0)
        client.camera.position, client.camera.look_at = tuple(float(x) for x in pos), tuple(float(x) for x in self.camera["lookat"])

    def aim(self, camera: dict) -> None:
        """The view's camera moved elsewhere (the page's frames, a robot's own viewpoint): every client follows."""
        self.camera = camera
        for client in self.server.get_clients().values():
            self._aim(client)

    def state(self) -> dict:  # shown: the reset whose scene the browser has; built: scenes sent so far
        return {"scene": self.shown, "built": self.built}

    def show(self, model, pose, number: int, done=None) -> None:
        """Scene ``number`` (a reset): build and send ``model`` at ``pose`` (qpos + mocap) on the scene thread, unless it
        is the model already in; done() once state() says so."""
        self.want = number
        self.pool.submit(self._show, model, np.array(pose), number, done)

    def _show(self, model, pose, number, done):
        import mujoco

        if number != self.want:  # a newer scene is queued behind this one
            return
        try:
            if self.pin is not None:
                self.pin("view")
            _light_scenes()
            d, nq, nm = mujoco.MjData(model), model.nq, model.nmocap
            d.qpos[:], d.mocap_pos[:], d.mocap_quat[:] = pose[:nq], pose[nq:nq + 3 * nm].reshape(nm, 3), pose[nq + 3 * nm:].reshape(nm, 4)
            mujoco.mj_forward(model, d)
            with self.guard, self.server.atomic():
                for handle in self.lines:
                    handle.remove()
                self.lines = []
                if model is not self.model:
                    self.model = None
                    self._build(model)
                    self.model, self.built = model, self.built + 1
                self.data = d
                self.scene.update_from_mjdata(d)
                self._mark(number)
            self.server.flush()
            if self.stale:  # a background swap came while this scene was being built
                self.stale = False
                self.refresh_fixed(model)
            self.shown = number
        except Exception as exc:  # noqa: BLE001 - display only: the station runs on, its own frames show
            print(f"[station] viser view: {type(exc).__name__}: {exc}"[:300], flush=True)
        if done is not None:
            done()

    def _build(self, model) -> None:
        """The scene of ``model`` over the one the browser has (_Nodes: only what differs is sent), or afresh where it
        does not fit over it."""
        from mjviser import ViserMujocoScene

        shown = copy.copy(model)  # ours: collision groups (hidden) are not shipped at all, the sim's model stays as it is
        shown.geom_group[:] = view_groups(model)  # view-only visuals in, what they stand in for out
        shown.geom_rgba[shown.geom_group >= 3, 3] = 0
        for afresh in (False, True):
            if afresh:
                self.server.scene.reset()
                self.nodes.clear()
                self.mark = None
            self.nodes.begin()
            self.scene = ViserMujocoScene(self.server, shown, num_envs=1)
            self.scene.camera_tracking_enabled = False
            self._skin(model)
            if self.nodes.end():
                break

    def _mark(self, number: int) -> None:
        """The node that ends scene ``number``'s messages (a reset's number): the page's hook in viser's client reports
        the scene to the UI once every mesh sent before the mark is loaded, and the browser's view comes in front."""
        if self.mark is not None:
            self.mark.remove()
        self.mark, self.marked = self.server.scene.add_frame(f"{MARK}{number}", show_axes=False), number

    def _poses(self):
        """The live pose, 30 Hz, on this view's own thread (never the physics thread): a copy of the sim's state from
        pose(), its kinematics on our own MjData. Idle while no browser is attached or a scene is being built."""
        import mujoco

        if self.pin is not None:
            self.pin("view")
        last = None
        while not self.stop.wait(1 / 30):
            if self.model is None or not self.server.get_clients():
                last = None
                continue
            model, pose = self.pose()
            if model is not self.model or (last is not None and len(last) == len(pose) and float(np.max(np.abs(pose - last), initial=0.0)) < 2e-4):
                continue
            if not self.guard.acquire(blocking=False):
                continue
            try:
                if model is self.model:
                    d, nq, nm = self.data, model.nq, model.nmocap
                    d.qpos[:], d.mocap_pos[:], d.mocap_quat[:] = pose[:nq], pose[nq:nq + 3 * nm].reshape(nm, 3), pose[nq + 3 * nm:].reshape(nm, 4)
                    mujoco.mj_kinematics(model, d)
                    mujoco.mj_comPos(model, d)
                    with self.server.atomic():
                        self.scene.update_from_mjdata(d)
                    last = pose
            except Exception as exc:  # noqa: BLE001 - display only
                print(f"[station] viser view: {type(exc).__name__}: {exc}"[:300], flush=True)
            finally:
                self.guard.release()

    def _skin(self, model) -> None:
        """Plain beige card background and one solid darker-beige floor (the lowest world plane, no grid lines); the
        other world planes (mjviser draws every plane as an infinite grid, e.g. the tabletop) are dropped."""
        import mujoco
        from mjviser.conversions import get_body_name, is_fixed_body

        self.server.scene.set_background_image(self.ground, format="png")
        planes = [g for g in np.flatnonzero(model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE) if is_fixed_body(model, model.geom_bodyid[g])]
        world = [g for g in planes if model.geom_bodyid[g] == 0] or planes
        floor = min(world, key=lambda g: model.geom_pos[g, 2], default=None)
        for g in planes:  # same node names as mjviser, so these replace its grids
            path = f"/fixed_bodies/{get_body_name(model, model.geom_bodyid[g])}/{mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g)}"
            if g != floor:
                self.server.scene.add_frame(path, show_axes=False)
                continue  # the floor: one solid darker beige, no lines, fading out into the background
            self.server.scene.add_grid(path, infinite_grid=True, fade_distance=7.0, fade_from="origin", plane_color=FLOOR_RGB, plane_opacity=1.0,
                                       cell_color=FLOOR_RGB, section_color=FLOOR_RGB, cell_thickness=0.0, section_thickness=0.0, shadow_opacity=SHADOW_FLOOR,
                                       position=model.geom_pos[g], wxyz=model.geom_quat[g])  # fmt: skip

    def refresh_fixed(self, model) -> None:
        """A background swap (the model's wall / table textures were rewritten): its scene is built again over the one
        the browser has, so only the meshes that changed are sent; the arms, objects and the browser's camera stay."""
        with self.guard:
            if model is not self.model:  # its scene is still being built: that build sends the new look
                self.stale = True
                return
            with self.server.atomic():
                self._build(model)
                self.scene.update_from_mjdata(self.data)
                self._mark(self.marked)  # the new meshes are before the mark again
            self.server.flush()

    def predictions(self, actions, anchor_state) -> None:
        """The predicted chunk as spaced faint-red dots: per arm the anchor plus each row's translation, station frame -> sim frame."""
        with self.guard:
            for handle in self.lines:
                handle.remove()
            self.lines = []
            if self.model is None or anchor_state is None or not len(actions):
                return
            for arm, c in (("left", 0), ("right", 10)):  # anchored 20D Rot6D chunk: anchor + per-row translation deltas
                points = anchor_state[c : c + 3] + actions[:, c : c + 3] + self.model.body(f"{arm}_arm").pos - self.station.body(f"{arm}_arm").pos
                self.lines.append(self.server.scene.add_point_cloud(f"/prediction/{arm}", points=chunk_dots(points).astype(np.float32), colors=CHUNK_RGB,
                                                                    point_size=0.007, point_shape="circle", point_shading="flat"))  # fmt: skip

    def close(self) -> None:
        self.stop.set()
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.server.stop()
