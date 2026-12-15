"""Self-test of the shared scene images: python mjshare/test.py [scene.xml | model.mjb]
(default: the largest image in ABC_MJB_CACHE). Checks that a saved + reopened image re-saves to the exact .mjb
MuJoCo writes, steps bitwise equal, keeps writes private, and that N opens share their pages (Pss / Private_Dirty)."""
import os, sys, tempfile, time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # stations/
import scene_cache  # noqa: E402


def mem():
    keys = ("Rss", "Pss", "Private_Dirty", "Private_Clean")
    return {l.split(":")[0]: int(l.split()[1]) >> 10 for l in open("/proc/self/smaps_rollup") if l.split(":")[0] in keys}


src = sys.argv[1] if len(sys.argv) > 1 else max(Path(scene_cache.DIR).glob("*.img"), key=os.path.getsize, default=None)
if src is None:
    sys.exit(f"no scene images in {scene_cache.DIR}: pass a scene XML or .mjb")
src = str(src)
a = scene_cache.open_image(src) if src.endswith(".img") else (
    mujoco.MjModel.from_binary_path(src) if src.endswith(".mjb") else mujoco.MjModel.from_xml_path(src))
tmp = Path(tempfile.mkdtemp())
ref, img, back = tmp / "ref.mjb", tmp / "t.img", tmp / "back.mjb"
mujoco.mj_saveModel(a, str(ref), None)
t = time.perf_counter(); scene_cache.save_image(a, str(img)); ts = time.perf_counter() - t
t = time.perf_counter(); b = scene_cache.open_image(str(img)); to = time.perf_counter() - t
mujoco.mj_saveModel(b, str(back), None)
ok = [back.read_bytes() == ref.read_bytes()]
print(f"{ref.stat().st_size >> 20} MB  save {1e3 * ts:.0f} ms  open {1e3 * to:.3f} ms  re-saved == mjb: {ok[-1]}")
da, db = mujoco.MjData(a), mujoco.MjData(b); rng = np.random.default_rng(0)
for _ in range(500):
    u = rng.uniform(-1, 1, a.nu); da.ctrl[:] = u; db.ctrl[:] = u; mujoco.mj_step(a, da); mujoco.mj_step(b, db)
ok.append(np.array_equal(da.qpos, db.qpos) and np.array_equal(da.qvel, db.qvel))
print("500 steps bitwise:", ok[-1])
cs = b.light_castshadow.copy(); b.light_castshadow[:] = False
c = scene_cache.open_image(str(img)); ok.append(np.array_equal(c.light_castshadow, cs) and not b.light_castshadow.any())
print("writes stay private:", ok[-1])
del b, c, da, db
m0 = mem(); many = [scene_cache.open_image(str(img)) for _ in range(10)]
for x in many:
    x.light_castshadow[:] = False
m1 = mem(); print("10 shared opens:", {k: m1[k] - m0[k] for k in m1}, "MB (Rss counts shared pages; Pss / Private_Dirty = real)")
del many; print("live images after free:", scene_cache._share().mjshare_live())
for p in (ref, img, back):
    p.unlink()
tmp.rmdir()
print("MJSHARE_OK" if all(ok) else "MJSHARE_FAIL")
sys.exit(0 if all(ok) else 1)
