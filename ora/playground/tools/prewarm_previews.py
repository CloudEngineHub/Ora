"""Render every task's list preview (the top-camera shot the Scene panel shows) into the node-wide cache before users
arrive: the stations then answer ``task_preview`` from the cache (a file read), never a scene build.

  python ora/playground/tools/prewarm_previews.py --workers 8
"""
import argparse, importlib.util, multiprocessing as mp, sys, time
from pathlib import Path

STATIONS = Path(__file__).resolve().parents[1] / "stations"


def station_module():
    spec = importlib.util.spec_from_file_location("abc_da", STATIONS / "abc_da.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def worker(tasks, q):
    m = station_module()
    catalog = m.base.task_catalog()  # also registers every suite's tasks in this process

    class Shots:  # task_preview's needs: the catalog and an env builder
        _make_env = staticmethod(m.DaAbcStation._make_env)

    Shots.catalog = catalog
    for task in tasks:
        t0 = time.perf_counter(); err = None; n = 0
        try:
            n = len(m.DaAbcStation.task_preview(Shots, task))
        except Exception as e:  # noqa: BLE001 - logged, the pass goes on
            err = repr(e)[:200]
        q.put((task, time.perf_counter() - t0, n, err))
    q.put(None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tasks", help="comma list (default: every task of the catalog whose assets are installed)")
    a = ap.parse_args()
    m = station_module()
    catalog = m.base.task_catalog()
    tasks = a.tasks.split(",") if a.tasks else [t["name"] for suite in catalog for t in suite["tasks"] if t.get("ready", True)]
    q, t0 = mp.get_context("spawn").Queue(), time.perf_counter()
    procs = [mp.get_context("spawn").Process(target=worker, args=(tasks[i::a.workers], q)) for i in range(min(a.workers, len(tasks)))]
    for p in procs:
        p.start()
    live, done, bad = len(procs), 0, 0
    while live:
        r = q.get()
        if r is None:
            live -= 1
            continue
        done += 1; bad += r[3] is not None
        print(f"[{done}/{len(tasks)}] {r[0]}: {r[1]:.2f} s, {r[2] >> 10} KB" + (f"  FAILED {r[3]}" if r[3] else ""), flush=True)
    print(f"PREVIEWS_READY {done - bad}/{len(tasks)} in {time.perf_counter() - t0:.0f} s", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
