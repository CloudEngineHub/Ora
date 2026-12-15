"""Warm the node-wide ABC scene cache (stations/scene_cache.py) before users arrive.

W worker processes each run a real DaAbcStation (the exact code path users hit, so every key matches) over its share
of task x robot (every Robot-panel combination) x seed x {plain cell, background slots}, so a first switch maps a cached scene instead of compiling.
Scenes land once in ABC_MJB_CACHE (default /dev/shm/abc-mjb), capped by ABC_MJB_MAX_GB (LRU); the pass stops at the cap
(about 105 MB a scene: the stations' own parts come first, then gripper and camera swaps).

  python ora/playground/tools/prewarm_scenes.py --workers 6 --seeds 0
  python ora/playground/tools/prewarm_scenes.py --tasks spell_yam,hang_mug_on_mug_rack --variants abc_crank,yam_cell_d405
"""
import argparse, importlib.util, multiprocessing as mp, os, sys, time
from pathlib import Path

STATIONS = Path(__file__).resolve().parents[1] / "stations"


def station_module():
    spec = importlib.util.spec_from_file_location("abc_da", STATIONS / "abc_da.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def worker(i, jobs, q, full):
    os.environ["ABC_PREFETCH"] = "0"  # this pass compiles exactly the listed scenes
    m = station_module()
    import scene_cache
    a = None
    for task, variant, seed, bg in jobs:
        if full.is_set():  # the cache is at its cap: one more scene would evict one warmed before it
            break
        t0 = time.perf_counter(); c0 = scene_cache.stats["compiled"]; err = None
        try:
            if a is None:
                a = m.DaAbcStation(task, seed, variant, view=False)
            else:
                a.reset(seed, task, variant)
            a.background(*(a.bg_ui if bg else a.bg_default))  # the UI default (slot quads: one key per layout) and the plain cell
        except Exception as e:  # noqa: BLE001 - logged, the pass goes on
            err = repr(e)[:200]
        q.put((i, task, variant, seed, bg, time.perf_counter() - t0, scene_cache.stats["compiled"] - c0, err))
    if a is not None:
        a.close()
    q.put(None)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seeds", default="0", help="comma list or a-b range")
    p.add_argument("--tasks", default="all", help="comma list, or all ready tasks of the catalog")
    p.add_argument("--variants", default="all", help="comma list, or all hardware variants")
    p.add_argument("--first", default="", help="comma list of tasks warmed first, on every variant (the UI's default task)")
    args = p.parse_args()
    sys.path.insert(0, str(STATIONS))
    spec = importlib.util.spec_from_file_location("abc_station_base", STATIONS / "abc.py")
    base = importlib.util.module_from_spec(spec); spec.loader.exec_module(base)
    tasks = [t["name"] for s in base.task_catalog() for t in s["tasks"] if t.get("ready", True)] if args.tasks == "all" \
        else args.tasks.split(",")
    # everything the Robot panel can pick (a first switch to any gripper / camera swap is warm), then the plain presets
    variants = list(dict.fromkeys(base.panel_variants() + [v["id"] for v in base.hardware_variants()])) if args.variants == "all" else args.variants.split(",")
    lo, _, hi = args.seeds.partition("-")
    seeds = list(range(int(lo), int(hi) + 1)) if hi else [int(s) for s in args.seeds.split(",")]
    first = [t for t in args.first.split(",") if t in tasks]
    combos = [(t, v, s, b) for t in first for v in variants for s in seeds for b in (True, False)]  # a first robot swap is warm
    combos += [(t, v, s, b) for v in variants for t in tasks if t not in first for s in seeds for b in (True, False)]
    n = max(1, min(args.workers, len(combos)))
    shares = [combos[i::n] for i in range(n)]
    print(f"prewarm: {len(combos)} scenes ({len(tasks)} tasks x {len(variants)} variants x {len(seeds)} seeds"
          f" x 2 backgrounds) on {n} workers", flush=True)
    import scene_cache
    ctx = mp.get_context("spawn"); q, full = ctx.Queue(), ctx.Event()
    ps = [ctx.Process(target=worker, args=(i, shares[i], q, full)) for i in range(n)]
    [x.start() for x in ps]
    done = left = 0; t0 = time.time(); compiled = errors = 0
    while left < n:
        r = q.get()
        if r is None:
            left += 1
            continue
        done += 1; compiled += r[6]; errors += bool(r[7])
        if r[7] or done % 25 == 0 or done == len(combos):
            print(f"[{done}/{len(combos)} {time.time() - t0:.0f}s] {r[1]} {r[2]} seed={r[3]} bg={r[4]} {r[5]:.1f}s"
                  f"{' ERROR ' + r[7] if r[7] else ''}", flush=True)
        if done % 25 == 0 and not full.is_set():
            used, cap = scene_cache.usage()
            if used > 0.97 * cap:  # stop short of the cap: past it every new scene evicts an older one
                full.set()
                print(f"prewarm: the scene cache is at its cap ({used / 2**30:.0f} of {cap / 2**30:.0f} GB, ABC_MJB_MAX_GB): "
                      f"stopping here; the scenes left compile on first use", flush=True)
    [x.join() for x in ps]
    used, cap = scene_cache.usage()
    print(f"PREWARM_DONE {done} of {len(combos)} scenes, {compiled} compiled, {errors} errors, {time.time() - t0:.0f}s, "
          f"cache {used / 2**30:.0f} of {cap / 2**30:.0f} GB", flush=True)


if __name__ == "__main__":
    main()
