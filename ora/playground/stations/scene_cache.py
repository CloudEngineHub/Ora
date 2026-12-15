"""Exact compiled-model cache for abc_sim scenes: a reset / task / robot switch skips MuJoCo's compiler.

abc_sim recompiles the scene on every randomized reset (and the linear-gripper variants re-compose the MjSpec:
~75% of a variant reset is mj_makeModel copying mesh buffers). The compiled model is a pure function of its
inputs, so it is cached by content:
- key: sha256 over the compiler inputs (scene XML after the background rewrite, base dir, env class, gripper and
  variant configs, MuJoCo version);
- value: the pristine compiled model (before _bind_model's in-place edits), stored ONCE per node as a scene image in
  ABC_MJB_CACHE (default /dev/shm/abc-mjb): the mjModel struct + buffer in MuJoCo's in-memory layout (mjshare/).
  Every station process maps it copy-on-write (~1 ms, no copy): the pages are shared through the page cache, and a
  process's in-place edits (shadow flags, slot textures, wall groups) copy only the pages written. Memory: one copy
  per unique scene (C) + per client only its written pages and MjData (c). Re-saved image == the .mjb MuJoCo writes,
  physics bitwise equal (mjshare/test.py).
Every key also carries SOURCE: the abc-rigor and ora commits plus a hash of any uncommitted tracked change
(the XML text does not cover the mesh / texture files it references; a copied tree without git: every file's path,
size and mtime). abc_sim's per-process lru_caches of asset metadata (a throwaway compile per bottle / mug / tin
variant for its bounds: ~1 s on a new seed) are memoized here too, as the exact repr of their float tuples (memo()).
ABC_MJB_CACHE=0 disables.
"""
from __future__ import annotations

import ast
import contextlib
import copy
import functools
import hashlib
import os
import subprocess
import sys
import threading
import zipfile
from pathlib import Path

import mujoco
import numpy as np

DIR = os.environ.get("ABC_MJB_CACHE", "/dev/shm/abc-mjb")
ENABLED = DIR != "0"
_lock = threading.Lock()
stats = {"disk": 0, "compiled": 0}


def _source() -> str:
    """Commits + uncommitted tracked changes of the repos whose files the scenes read."""
    import abc_sim
    import ora

    h = hashlib.sha256()
    om = Path(ora.__file__).resolve().parent
    for repo, sub in ((Path(abc_sim.__file__).resolve().parents[1], "."), (om.parent, "ora/sim")):  # scene inputs
        for cmd in (["rev-parse", f"HEAD:{sub}"], ["diff", "HEAD", "--no-ext-diff", "--", sub]):
            r = subprocess.run(["git", "-C", str(repo), *cmd], capture_output=True, check=False)
            if r.returncode != 0:  # not a git checkout (a copied tree): every file's path, size and mtime instead
                for f in sorted((repo / sub).rglob("*")):
                    if f.is_file() and "__pycache__" not in f.parts and ".git" not in f.parts:
                        st = f.stat()
                        h.update(f"{f.relative_to(repo)}\0{st.st_size}\0{st.st_mtime_ns}\n".encode())
                break
            h.update(r.stdout)
    return h.hexdigest()


SOURCE = None


def key(*parts) -> str:
    global SOURCE
    if SOURCE is None:
        SOURCE = _source()
    h = hashlib.sha256(mujoco.__version__.encode() + SOURCE.encode())
    for p in parts:
        h.update(b"\x00")
        h.update(p.encode() if isinstance(p, str) else repr(p).encode())
    return h.hexdigest()[:40]


_lib = None


def _share():
    """libmjshare (mjshare/mjshare.c.in, its pointer list generated from this MuJoCo's mjmodel.h), built once per node
    into the cache dir."""
    import ctypes

    global _lib
    if _lib is None:
        src = Path(__file__).resolve().parent / "mjshare"
        h = hashlib.sha256((src / "mjshare.c.in").read_bytes() + (src / "gen.py").read_bytes()).hexdigest()[:12]
        so = Path(DIR) / f"libmjshare-{mujoco.__version__}-{h}.so"
        if not so.exists():
            inc = Path(mujoco.__file__).parent
            so.parent.mkdir(parents=True, exist_ok=True)
            c, tmp = so.with_suffix(f".{os.getpid()}.c"), so.with_suffix(f".{os.getpid()}.tmp")
            subprocess.run([sys.executable, str(src / "gen.py"), str(inc / "include/mujoco/mjmodel.h"), str(src / "mjshare.c.in"), str(c)],
                           check=True, capture_output=True)
            subprocess.run(["gcc", "-O2", "-fPIC", "-shared", f"-I{inc / 'include'}", "-o", str(tmp), str(c),
                            str(inc / f"libmujoco.so.{mujoco.__version__}"), f"-Wl,-rpath,{inc}"], check=True, capture_output=True)
            os.replace(tmp, so)
            c.unlink()
        lib = ctypes.CDLL(str(so))
        lib.mjshare_open.restype, lib.mjshare_open.argtypes = ctypes.c_void_p, (ctypes.c_char_p,)
        lib.mjshare_save.restype, lib.mjshare_save.argtypes = ctypes.c_int, (ctypes.c_void_p, ctypes.c_char_p)
        lib.mjshare_live.restype = ctypes.c_long
        _lib = lib
    return _lib


def open_image(path: str):
    """The scene image at ``path`` as an MjModel mapped copy-on-write (None if missing / not this MuJoCo's layout):
    every process shares its pages through the page cache; a process's in-place edits copy just the pages written."""
    ptr = _share().mjshare_open(str(path).encode())
    return mujoco.MjModel._from_model_ptr(ptr) if ptr else None  # mj_deleteModel unmaps (mjshare's free hook)


def save_image(model, path: str):
    if _share().mjshare_save(model._address, str(path).encode()) != 0:
        raise OSError(f"mjshare_save failed: {path}")


def get(k: str, build, extra: str | None = None):
    """(model, extra text) for key ``k``; ``build() -> (model, extra)`` compiles on a miss."""
    path, model = Path(DIR) / f"{k}.img", None
    try:  # a concurrent eviction may remove the files: then compile
        model = open_image(path)
        if model is not None:
            txt = path.with_suffix(".txt")
            text = txt.read_text() if txt.exists() else None
            os.utime(path)  # LRU stamp for _evict
            stats["disk"] += 1
    except OSError:
        model = None
    if model is None:
        model, text = _compile(k, path, build)
    return model, text  # a copy-on-write view of the pristine bytes: in-place edits stay private to the caller


FORK = os.environ.get("ABC_MJB_FORK", "1") == "1"
SPECULATIVE = False  # set in a prefetch child: its scenes are the first evicted until a client really opens one
LOCK_WAIT = float(os.environ.get("ABC_MJB_LOCK_WAIT", "300"))


def _write(path, model, text):
    Path(DIR).mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    if text is not None:
        ttmp = tmp.with_suffix(".ttmp")
        ttmp.write_text(text)
        os.replace(ttmp, path.with_suffix(".txt"))
    save_image(model, tmp)
    if SPECULATIVE:
        os.utime(tmp, (0, 0))  # oldest in _evict's LRU order; a hit stamps it (get)
    os.replace(tmp, path)  # atomic: concurrent writers of one key write identical bytes


def _compile(k, path, build):
    """A miss. One compile per key node-wide (lock file; the others wait for the image), run in a forked child that
    writes the image and exits: the compiler's memory (spec, buffers, ~0.5 GB for a bottles scene) dies with it, the
    client keeps only its mapping. The caller then takes the hit path (open the image), the path verified exact."""
    import time

    stats["compiled"] += 1
    Path(DIR).mkdir(parents=True, exist_ok=True)
    lock = path.with_suffix(".lock")
    t0 = time.monotonic()
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with contextlib.suppress(OSError):
                os.write(fd, str(os.getpid()).encode())  # its owner: gone, the lock is taken over at once (_gone)
            break
        except FileExistsError:  # someone compiles this key: wait for the image (a stale lock: take over)
            m = open_image(path)
            if m is not None:
                txt = path.with_suffix(".txt")
                return m, txt.read_text() if txt.exists() else None
            try:
                if time.time() - lock.stat().st_mtime > LOCK_WAIT or _gone(lock):
                    lock.unlink()
            except OSError:
                pass
            if time.monotonic() - t0 > LOCK_WAIT:
                break
            time.sleep(0.02)
    try:
        if FORK and _compile_child(path, build):
            m = open_image(path)
            if m is not None:
                txt = path.with_suffix(".txt")
                return m, txt.read_text() if txt.exists() else None
        model, text = build()  # in process (ABC_MJB_FORK=0, or the child failed)
        try:
            _write(path, model, text)
        except OSError as e:  # the cache cannot take it (full, read-only): this client still gets its scene
            print(f"[scene_cache] not cached ({e}); the scene stays private to this client", file=sys.stderr, flush=True)
            return model, text
        shared = open_image(path)
        return (shared if shared is not None else model), text
    finally:
        try:
            os.close(fd)
            lock.unlink()
        except (OSError, UnboundLocalError):
            pass
        _evict()


def _gone(lock) -> bool:
    """The process that took this compile lock no longer runs (killed mid-compile, as by a station restart)."""
    try:
        os.kill(int(lock.read_text()), 0)
    except ProcessLookupError:
        return True
    except (OSError, ValueError):  # another user's process, or a lock with no pid (yet): its age decides
        pass
    return False


def _compile_child(path, build) -> bool:
    import warnings

    r, w = os.pipe()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # multi-threaded fork: the child only compiles + writes
        pid = os.fork()
    if pid == 0:  # child: no GL, no threads of its own; os._exit skips the parent's atexit / GL teardown
        ok = b"ok"
        try:
            os.close(r)
            own_slots(())  # none of a prefetch's
            model, text = build()
            _write(path, model, text)
        except BaseException as e:  # noqa: BLE001
            ok = repr(e).encode()[:2000] or b"error"
        finally:
            try:
                os.write(w, ok)
            finally:
                os._exit(0)
    os.close(w)
    msg = b""
    while chunk := os.read(r, 4096):
        msg += chunk
    os.close(r)
    os.waitpid(pid, 0)
    if msg != b"ok":
        print(f"[scene_cache] compile child failed ({msg[:300]!r}); compiling in process", file=sys.stderr, flush=True)
    return msg == b"ok"


PREFETCH_SLOTS = int(os.environ.get("ABC_PREFETCH_SLOTS", "4"))  # node-wide concurrent prefetch compiles


_SLOTS: set[int] = set()  # this process's open prefetch slots


def prefetch_slot():
    """A node-wide prefetch slot (an flock'ed fd; release_slot() it) or None when all are busy: bounds the transient
    memory of speculative compiles independently of the number of clients."""
    import fcntl

    if PREFETCH_SLOTS <= 0:
        return None
    Path(DIR).mkdir(parents=True, exist_ok=True)
    for i in range(PREFETCH_SLOTS):
        fd = os.open(Path(DIR) / f"prefetch.slot{i}", os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            _SLOTS.add(fd)
            return fd
        except OSError:
            os.close(fd)
    return None


def release_slot(fd) -> None:
    _SLOTS.discard(fd)
    with contextlib.suppress(OSError):
        os.close(fd)


def own_slots(fds) -> None:
    """In a forked child: of the slots its parent had open, only ``fds`` stay open. A slot is taken while any copy of
    its fd is open, so one inherited from another prefetch of the parent would stay taken until this child exits."""
    for fd in _SLOTS - set(fds):
        release_slot(fd)


MAX_BYTES = int(float(os.environ.get("ABC_MJB_MAX_GB", "64")) * (1 << 30))


def usage() -> tuple[int, int]:
    """(bytes of cached scenes, the cap they are held under): ABC_MJB_MAX_GB, and never past 90% of the cache's own
    filesystem (a /dev/shm smaller than the cap)."""
    try:
        used = sum(e.stat().st_size for e in os.scandir(DIR) if e.name.endswith(".img"))
        fs = os.statvfs(DIR)
        return used, min(MAX_BYTES, int(fs.f_blocks * fs.f_frsize * 0.9))
    except OSError:
        return 0, MAX_BYTES


def _evict():  # node-wide size cap: drop the least recently used scenes (a dropped key just recompiles)
    try:
        files = [(e.stat().st_mtime, e.stat().st_size, e.path) for e in os.scandir(DIR) if e.name.endswith(".img")]
    except OSError:
        return
    total, cap = sum(f[1] for f in files), usage()[1]
    for _, size, p in sorted(files):
        if total <= cap:
            break
        for q in (p, p[:-4] + ".txt"):  # a mapped image stays valid for its users until they drop it
            try:
                os.remove(q)
            except OSError:
                pass
        total -= size


def _keep(path: Path, write) -> None:
    """``write(tmp)``, then an atomic rename to ``path``; a cache that cannot take it (full) stays as it is."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        write(tmp)
        os.replace(tmp, path)
    except OSError:
        pass


def _savez(arrays: dict):
    def write(tmp):
        with open(tmp, "wb") as f:
            np.savez(f, **arrays)

    return write


def _plain(v) -> bool:  # values whose repr round-trips exactly through ast.literal_eval
    if isinstance(v, (tuple, list)):
        return all(_plain(x) for x in v)
    return v is None or type(v) in (bool, int, float, str)


def _arrays(v) -> bool:  # named numeric arrays (np.savez's own "file" argument aside): an .npz holds them exactly
    ok = lambda k, a: type(k) is str and k != "file" and type(a) is np.ndarray and a.dtype.kind in "biuf"  # noqa: E731
    return isinstance(v, dict) and bool(v) and all(ok(k, a) for k, a in v.items())


def memo(fn):
    """Node-wide memo of a pure asset-metadata function of plain arguments: plain results as their repr, a dict of named
    arrays as an .npz; other results are not stored."""
    tag = f"{fn.__module__}.{fn.__qualname__}\x00{hashlib.sha256(fn.__code__.co_code).hexdigest()}"

    @functools.wraps(fn)
    def wrapper(*args, **kw):
        if not _plain(list(args) + list(kw.values())):
            return fn(*args, **kw)
        path = Path(DIR) / "meta" / f"{key('meta', tag, repr(args), repr(sorted(kw.items())))}.txt"
        try:
            return ast.literal_eval(path.read_text())
        except (OSError, ValueError, SyntaxError):
            pass
        try:
            with np.load(path.with_suffix(".npz")) as z:
                return {k: z[k] for k in z.files}
        except (OSError, ValueError, zipfile.BadZipFile):
            pass
        v = fn(*args, **kw)
        if _plain(v):
            _keep(path, lambda tmp: tmp.write_text(repr(v)))
        elif _arrays(v):
            _keep(path.with_suffix(".npz"), _savez(v))
        return v

    return wrapper


COMPILED_METADATA = {"dishrack": ("_dishrack_compiled_metadata",)}  # not lru_cache'd there: an asset compiled per call


def _memo_assets():
    """Route abc_sim.randomization.assets' lru_cache'd metadata functions, and COMPILED_METADATA's, through memo()
    (also in importers)."""
    import importlib
    import pkgutil

    import abc_sim.randomization.assets as pkg

    swap = {}
    for info in pkgutil.iter_modules(pkg.__path__):
        mod = importlib.import_module(f"{pkg.__name__}.{info.name}")
        for name, f in list(vars(mod).items()):
            cached = isinstance(f, functools._lru_cache_wrapper) and getattr(f, "__module__", None) == mod.__name__
            if cached or name in COMPILED_METADATA.get(info.name, ()):
                new = functools.lru_cache(maxsize=None)(memo(f.__wrapped__ if cached else f))
                setattr(mod, name, new)
                swap[id(f)] = (f, new)  # f kept alive: its id stays unique
    _swap(swap)


def _swap(swap) -> None:  # abc_sim modules that imported a replaced function by name before the swap
    for mod in list(sys.modules.values()):
        if getattr(mod, "__name__", "").startswith("abc_sim"):
            for name, f in list(vars(mod).items()):
                if id(f) in swap and swap[id(f)][0] is f:
                    setattr(mod, name, swap[id(f)][1])


VARIANT_SCANS = (  # module, function(category) -> the directories of that category's asset variants (or it raises)
    ("abc_sim.randomization.tasks.conveyor_pick", "_conveyor_pick_get_variants"),
    ("abc_sim.randomization.tasks.grab_clutter", "_grab_clutter_get_variants"),
    ("abc_sim.randomization.tasks.put_relative", "_put_relative_get_variants"),
)


def _memo_variants():
    """A task that draws its objects from an asset library lists the library on every load: a directory scan that
    parses every variant's XML on the shared filesystem (0.5 s for the clutter task, seconds when the filesystem is
    busy). The lists are kept node-wide, as the directories' paths."""
    import importlib

    swap = {}
    for module, name in VARIANT_SCANS:
        mod = importlib.import_module(module)
        fn = getattr(mod, name)
        tag = f"{module}.{name}\x00{mod.__file__}"  # the paths lead into this checkout, as this process sees it

        def scan(category, fn=fn, tag=tag):
            path = Path(DIR) / "meta" / f"{key('variants', tag, category)}.txt"
            try:
                return [Path(p) for p in ast.literal_eval(path.read_text())]
            except (OSError, ValueError, SyntaxError):
                pass
            found = fn(category)
            _keep(path, lambda tmp: tmp.write_text(repr([str(p) for p in found])))
            return found

        setattr(mod, name, scan)
        swap[id(fn)] = (fn, scan)
    _swap(swap)


def _memo_apertures():
    """abc_sim's mug-hanging evaluator measures each mug's handle opening from its collision meshes in Python (0.4 s a
    mug, on every load of the task). Kept node-wide by the meshes' exact content: the same arrays, read back."""
    import abc_sim.task_eval.mug_hanging_geometry as geo
    import abc_sim.task_eval.mug_tree_v2 as tree

    measure, fields = geo.measure_handle_aperture, ("origin", "resolution", "opening", "contact_opening", "x_faces")

    def measure_handle_aperture(model, data, mug_body_id):
        h = hashlib.sha256()
        for _, vertices, faces in geo._collision_meshes(model, data, mug_body_id):  # all the measurement reads
            h.update(f"{vertices.shape}{vertices.dtype}{faces.shape}{faces.dtype}".encode() + vertices.tobytes() + faces.tobytes())
        path = Path(DIR) / "meta" / f"{key('aperture', h.hexdigest())}.npz"
        try:
            with np.load(path) as z:
                return geo.HandleAperture(z["origin"], float(z["resolution"]), z["opening"], z["contact_opening"], z["x_faces"])
        except (OSError, ValueError, KeyError, zipfile.BadZipFile):
            pass
        aperture = measure(model, data, mug_body_id)
        _keep(path, _savez({k: getattr(aperture, k) for k in fields}))
        return aperture

    tree.measure_handle_aperture = measure_handle_aperture


def _cache_appearance():
    """abc_sim compiles the painted-block scene of the spelling tasks' appearance variants straight from its XML, on
    every load and outside the env's compile point. Here it is a cached scene like the others: compiled as abc_sim
    does where the env keeps its composed XML (LinearGripperEnv: all it adds is in that XML, its asset dirs absolute),
    and by the env's own compile point otherwise, so what its class adds as it compiles (view_parts' camera parts) is
    in this scene too."""
    import abc_sim.randomization.tasks.blocks as blocks

    from ora.sim.abc.tasks.gripper_env import LinearGripperEnv

    restore = blocks.BlocksRandomizer._restore_visuals

    def _restore_visuals(self, appearance):
        env = self._env_ref
        if appearance is not None and self._appearance_model is None and env is not None:
            xml, base = blocks.appearance_xml(self._base_scene_xml_string), self._base_scene_xml_dir
            if isinstance(env, LinearGripperEnv):
                xml = blocks._resolve_scene_xml_paths(env.background_xml(xml), base)
                build = lambda: (mujoco.MjModel.from_xml_string(xml), None)  # noqa: E731
                self._appearance_model = get(key("appearance", xml), build)[0]
            else:
                self._appearance_model = env._compile_scene_xml(xml, base_dir=base)
        return restore(self, appearance)  # paints this load's blocks on its (copy-on-write) model and binds a copy

    blocks.BlocksRandomizer._restore_visuals = _restore_visuals


def _probe(env) -> str:  # the background rewrite's configuration, as the XML it inserts into an empty scene
    bg = getattr(env, "_background", None)
    return "" if bg is None else bg.xml("<mujoco><asset/><worldbody/></mujoco>")


@contextlib.contextmanager
def seeded_construction(task: str, seed: int = 0):
    """make_env's randomizer.prepare_env() samples the task's scene unseeded; the station's reset(seed) re-samples it
    (its own seeded rng), so that first draw is thrown away and only costs a compile, a cache miss every time. Seeded
    here it is one cached scene per task: the episodes are unchanged."""
    import abc_sim

    r = abc_sim.get_task_randomizer(abc_sim.resolve_task(task).env_task)
    orig = getattr(type(r), "prepare_env", None) if r is not None else None
    if orig is None:
        yield
        return
    cls, s0 = type(r), seed

    def prepare_env(self):
        rand = self.randomize
        self.randomize = lambda model, data, seed=s0, **kw: rand(model, data, seed=s0 if seed is None else seed, **kw)
        try:
            orig(self)
        finally:
            del self.randomize

    cls.prepare_env = prepare_env
    try:
        yield
    finally:
        cls.prepare_env = orig


def cfgs(env) -> tuple:
    """The configs a scene's key carries besides its XML: gripper, hardware variant, and a class's own scene_tag (the
    version of what it adds to the scene when that is neither in the XML nor in a config)."""
    g, v, tag = getattr(env, "gripper_cfg", None), getattr(env, "variant_cfg", None), getattr(env, "scene_tag", None)
    return (g.model_dump_json() if g is not None else "", v.model_dump_json() if v is not None else "", *([tag] if tag else []))


def cache_compile(cls) -> None:
    """Cache ``cls``'s own _compile_scene_xml (an env class that overrides abc_sim's compile point)."""
    if not ENABLED:
        return
    orig = cls._compile_scene_xml

    def _compile_scene_xml(self, xml_string, *, base_dir=None):
        k = key("compile", type(self).__name__, xml_string, _probe(self), str(base_dir), *cfgs(self))
        return get(k, lambda: (orig(self, xml_string, base_dir=base_dir), None))[0]

    cls._compile_scene_xml = _compile_scene_xml


def install():
    """Patch abc_sim's MuJoCoYAMEnv and ora's LinearGripperEnv compile points (idempotent)."""
    if not ENABLED:
        return
    from abc_sim.env import MuJoCoYAMEnv
    from ora.sim.abc.tasks.gripper_env import LinearGripperEnv

    if getattr(MuJoCoYAMEnv, "_omni_scene_cache", False):
        return

    cache_compile(MuJoCoYAMEnv)
    cache_compile(LinearGripperEnv)

    base_setup, lin_setup = MuJoCoYAMEnv.setup_model, LinearGripperEnv.setup_model

    def setup_model(self):  # construction of an env whose scene is the task's XML file (no background rewrite)
        if self._scene_xml_string is None and self._background is None and type(self).setup_model is setup_model:
            p = Path(self._scene_xml)
            k = key("file", str(p.resolve()), p.read_bytes())
            model = get(k, lambda: (mujoco.MjModel.from_xml_path(str(p)), None))[0]
            return self._bind_model(model)
        return base_setup(self)

    def lin_setup_model(self):  # spec compose + compile + the XML it records, cached together
        src = self._scene_xml_string if self._scene_xml_string is not None else Path(self._scene_xml).read_text()
        k = key("linear-setup", type(self).__name__, self._scene_xml_string is None, str(self._scene_xml), src, _probe(self), *cfgs(self))
        box = {}

        def build():
            bind = self._bind_model
            self._bind_model = lambda model: (box.setdefault("m", copy.deepcopy(model)), bind(model))
            try:
                lin_setup(self)
            finally:
                del self._bind_model
            box["bound"] = True
            return box["m"], self._scene_xml_string

        model, text = get(k, build)
        if box.get("bound"):  # compiled now: lin_setup already bound its own model
            return
        self._scene_xml_string = text
        self._bind_model(model)

    MuJoCoYAMEnv.setup_model, LinearGripperEnv.setup_model = setup_model, lin_setup_model

    # abc_sim's per-env compiled-scene caches (bottles, mugs, chess, dish rack) deep-copy every compiled scene (up to
    # ~0.5 GB) into the randomizer and again on a hit: a private copy per client. The shared cache returns the same
    # pristine model for the same XML, so those reloads go through it (one node-wide copy)
    import importlib

    for name in ("bottles", "mugs", "chess", "dishrack"):
        mod = importlib.import_module(f"abc_sim.randomization.tasks.{name}")
        for cls in vars(mod).values():
            if isinstance(cls, type) and "_try_reload_cached_scene_model" in vars(cls):
                cls._try_reload_cached_scene_model = lambda self, cache_key: False
                cls._store_compiled_scene_model = lambda self, cache_key, *, scaled=False: None
    _memo_assets()
    _memo_variants()
    _memo_apertures()
    _cache_appearance()
    MuJoCoYAMEnv._omni_scene_cache = True
