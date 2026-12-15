"""One GL context per station for its whole life: every camera size renders from one MjrContext, and mesh display
lists are content-addressed and reused across model switches (reset / task / robot), so a switch uploads only
meshes this context has never seen.

mujoco.Renderer renders into the MjrContext's offscreen FBO (sized by the model's offwidth/offheight) through a
(0, 0, w, h) rect, so per-size Renderers on one context draw the same pixels as one context each. Building a
MjrContext is ~95% mjr_uploadMesh (immediate-mode display-list compile, CPU bound); textures etc. are ~40 ms.
Per switch:
- meshes no default-option camera can draw (only group-3 collision geoms) are not uploaded;
- a drawn mesh whose content key (blake2b over vertex / face / normal / texcoord arrays) is cached: the new context
  compiles it empty, then its list slot is recompiled to call the cached list (same GL commands);
- a new mesh uploads normally and its list is adopted into the cache (the context's free() skips adopted lists).
Convex-hull lists stay empty (drawn only with mjVIS_CONVEXHULL, never set here).
ABC_GL_CACHE_FACES caps the cached faces per context (LRU).
"""
from __future__ import annotations

import hashlib
import os
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import mujoco
import numpy as np
from mujoco import gl_context
from mujoco.rendering.classic.renderer import Renderer

CAP = int(float(os.environ.get("ABC_GL_CACHE_FACES", "6e6")))
_pool = ThreadPoolExecutor(8, thread_name_prefix="mesh-hash")  # hashlib releases the GIL on large buffers


def drain_gl_errors(where):
    """MuJoCo's renderer never checks GL errors, so one can be left pending; PyOpenGL's checked calls here would raise
    it as theirs (a half-done switch). Clear and log it, as mujoco.Renderer would carry on."""
    from OpenGL import GL

    errs = []
    while (e := GL.glGetError()) != GL.GL_NO_ERROR and len(errs) < 16:
        errs.append(int(e))
    if errs:
        print(f"[gl_scene] pending GL error(s) {errs} before {where} (left by an unchecked call), cleared", flush=True)


def mesh_key(m, i) -> bytes:
    f0, nf, v0, nv = m.mesh_faceadr[i], m.mesh_facenum[i], m.mesh_vertadr[i], m.mesh_vertnum[i]
    n0, nn, t0, nt = m.mesh_normaladr[i], m.mesh_normalnum[i], m.mesh_texcoordadr[i], m.mesh_texcoordnum[i]
    h = hashlib.blake2b(digest_size=16)
    for a in (m.mesh_vert[v0:v0 + nv], m.mesh_face[f0:f0 + nf], m.mesh_normal[n0:n0 + nn], m.mesh_facenormal[f0:f0 + nf]):
        h.update(np.ascontiguousarray(a))
    h.update(b"t" if t0 >= 0 else b"-")
    if t0 >= 0:
        h.update(np.ascontiguousarray(m.mesh_texcoord[t0:t0 + nt]))
        h.update(np.ascontiguousarray(m.mesh_facetexcoord[f0:f0 + nf]))
    return h.digest()


def drawn_meshes(m, keep_geoms=()) -> np.ndarray:
    """Mesh ids a camera with default options draws (geom groups 0-2), plus those of ``keep_geoms``."""
    g = np.flatnonzero(m.geom_type == mujoco.mjtGeom.mjGEOM_MESH)
    keep = m.geom_group[g] <= 2
    for gid in keep_geoms:
        keep |= g == gid
    return np.unique(m.geom_dataid[g[keep]])


class ContextLost(RuntimeError):
    """The GL context was reset by the driver (a GPU fault, e.g. Xid 109 / 31): rebuild it."""


_ROBUST = (0x31B2, 1, 0x31BD, 0x31BF)  # EGL_CONTEXT_OPENGL_ROBUST_ACCESS, EGL_CONTEXT_OPENGL_RESET_NOTIFICATION_STRATEGY: LOSE_CONTEXT_ON_RESET


def _context():
    """mujoco's EGL context, created robust: a GPU fault then resets this context (glGetGraphicsResetStatus reports it)
    instead of being fatal to the process. Other platforms / a driver refusing the attributes: mujoco's own."""
    if os.environ.get("MUJOCO_GL") != "egl" or os.environ.get("ABC_GL_ROBUST", "1") != "1":
        return gl_context.GLContext(64, 64)
    import ctypes

    from mujoco import egl
    from mujoco.egl import egl_ext as EGL

    ctx = egl.GLContext(64, 64)  # display + config as mujoco; its plain context is replaced below
    cfg, n = (EGL.EGLConfig * 1)(), ctypes.c_long()
    EGL.eglChooseConfig(egl.EGL_DISPLAY, egl.EGL_ATTRIBUTES, cfg, 1, n)
    robust = EGL.eglCreateContext(egl.EGL_DISPLAY, cfg[0], EGL.EGL_NO_CONTEXT, (ctypes.c_int * 5)(*_ROBUST, EGL.EGL_NONE))
    if not robust:
        print("[gl_scene] driver refused a robust EGL context; using a plain one", flush=True)
        return ctx
    EGL.eglDestroyContext(egl.EGL_DISPLAY, ctx._context)
    ctx._context = robust
    return ctx


class _View(Renderer):  # one camera size on the shared context; the StationGL owns and frees the GL objects
    def close(self):
        pass

    def __del__(self):
        pass


class StationGL:
    def __init__(self):
        self.gl = _context()  # the offscreen FBO lives in the MjrContext, sized by the model
        self.con = self.model = self.scene = None
        self.views: dict = {}
        self.lists: OrderedDict = OrderedDict()  # mesh key -> (list id, faces)
        self.faces = 0
        self.adopted: set = set()  # list ids inside self.con's range that the cache owns

    def bind(self, model, sizes, edit, keep_geoms=()):
        """Render ``model`` at ``sizes`` [(h, w)]. ``edit()`` is a context manager that holds the physics lock while
        the model's mesh face counts are zeroed for the upload (yields False if it cannot: then a full upload)."""
        from OpenGL import GL

        if model is not self.model:
            drawn = drawn_meshes(model, keep_geoms)
            keys = dict(zip(drawn.tolist(), _pool.map(lambda i: mesh_key(model, i), drawn.tolist())))
            hits = {i: self.lists[k][0] for i, k in keys.items() if k in self.lists}
            skip = np.setdiff1d(np.arange(model.nmesh), [i for i in keys if i not in hits])
            self.gl.make_current()
            drain_gl_errors("bind")
            # free the old context FIRST: its range has holes (hull slots mjr_uploadMesh freed), and glGenLists may
            # hand those names to the new context; sweeping the old range after the new context exists would delete
            # the new context's lists. The cached lists are not in any range.
            self._free_con()
            self.con = self.model = self.scene = None
            self.views = {}
            with edit() as ok:
                if ok:
                    saved = model.mesh_facenum.copy(), model.mesh_graphadr.copy()
                    model.mesh_facenum[skip], model.mesh_graphadr[:] = 0, -1
                try:
                    con = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150.value)
                finally:
                    if ok:
                        model.mesh_facenum[:], model.mesh_graphadr[:] = saved
            mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN.value, con)
            con.readDepthMap = mujoco.mjtDepthMap.mjDEPTH_ZEROFAR
            adopted = set()
            drain_gl_errors("cache adopt")
            if ok:
                for i, lid in hits.items():
                    GL.glNewList(con.baseMesh + 2 * i, GL.GL_COMPILE)
                    GL.glCallList(lid)
                    GL.glEndList()
                    self.lists.move_to_end(keys[i])
                for i, k in keys.items():
                    if i not in hits:
                        lid, nf = con.baseMesh + 2 * i, int(model.mesh_facenum[i])
                        self.lists[k] = (lid, nf)
                        self.faces += nf
                        adopted.add(lid)
            self.con, self.model, self.adopted = con, model, adopted
            self.scene = mujoco.MjvScene(model=model, maxgeom=10000)
            self._evict(set(hits.values()) | adopted)
            self.views = {}
        for hw in sizes:
            if hw not in self.views:
                if hw[0] > model.vis.global_.offheight or hw[1] > model.vis.global_.offwidth:
                    raise ValueError(f"render {hw} exceeds the offscreen buffer {model.vis.global_.offheight}x"
                                     f"{model.vis.global_.offwidth}")
                v = object.__new__(_View)
                v._gl_context, v._mjr_context, v._model, v._scene = self.gl, self.con, model, self.scene
                v._width, v._height, v._rect = hw[1], hw[0], mujoco.MjrRect(0, 0, hw[1], hw[0])
                v._scene_option, v._depth_rendering, v._segmentation_rendering = mujoco.MjvOption(), False, False
                self.views[hw] = v
        return {hw: self.views[hw] for hw in sizes}

    def reset_status(self) -> int:  # GL_NO_ERROR, or GUILTY / INNOCENT / UNKNOWN_CONTEXT_RESET (0x8253..0x8255)
        from OpenGL import GL
        from OpenGL.error import GLError

        try:
            return int(GL.glGetGraphicsResetStatus())
        except GLError as e:  # PyOpenGL's glGetError check caught a stale error of an earlier (MuJoCo) call, which
            return int(e.result or 0)  # MuJoCo never checks; the call itself still returned the reset status

    def check(self):
        if s := self.reset_status():  # reported once per reset
            raise ContextLost(f"GL context reset (status {s:#x})")

    def abandon(self):
        """Drop a reset context: its objects are gone with it, so no GL frees (they would fail); destroy the EGL context."""
        try:
            from mujoco import egl
            from mujoco.egl import egl_ext as EGL

            EGL.eglMakeCurrent(egl.EGL_DISPLAY, EGL.EGL_NO_SURFACE, EGL.EGL_NO_SURFACE, EGL.EGL_NO_CONTEXT)
            EGL.eglDestroyContext(egl.EGL_DISPLAY, self.gl._context)
        except Exception as e:  # noqa: BLE001 - best effort: a lost context may refuse even this
            print(f"[gl_scene] abandon: {e!r}", flush=True)
        self.gl = self.con = self.model = self.scene = None
        self.views, self.lists, self.adopted, self.faces = {}, OrderedDict(), set(), 0

    def release(self):  # drop the current model's context and views; the cached lists and the GL context stay
        self._free_con()
        self.model = self.scene = None
        self.views, self.adopted = {}, set()

    def _evict(self, live):
        from OpenGL import GL

        for k in list(self.lists):
            if self.faces <= CAP:
                break
            lid, nf = self.lists[k]
            if lid in live:
                continue
            del self.lists[k]
            self.faces -= nf
            if lid not in self.adopted:  # an adopted list of the live context's range is freed with it
                GL.glDeleteLists(lid, 1)
            else:
                self.adopted.discard(lid)

    def _free_con(self):
        """Free the context but keep the lists the cache adopted from its range."""
        from OpenGL import GL

        con = self.con
        if con is None:
            return
        self.gl.make_current()
        drain_gl_errors("free context")
        base, rng = con.baseMesh, con.rangeMesh
        con.rangeMesh = 0  # mjr_freeContext: glDeleteLists(base, 0) is a no-op; the range is freed below
        con.free()
        cached = {lid for lid, _ in self.lists.values()}
        start = None
        for lid in range(base, base + rng + 1):
            if lid < base + rng and lid not in cached:
                start = lid if start is None else start
            elif start is not None:
                GL.glDeleteLists(start, lid - start)
                start = None
        self.con = None

    def upload_textures(self, model, tids):
        self.gl.make_current()
        for tid in tids:
            mujoco.mjr_uploadTexture(model, self.con, tid)

    def close(self):
        from OpenGL import GL

        if self.gl is None:
            return
        self._free_con()
        self.gl.make_current()
        drain_gl_errors("close")
        for lid, _ in self.lists.values():
            GL.glDeleteLists(lid, 1)
        self.lists.clear()
        self.gl.free()
        self.gl = None
