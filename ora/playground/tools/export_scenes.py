"""Export the simulation's station scenes for a real station's 3D view: one compiled model per hardware variant.

Each file contains the station model at seed zero, including its meshes and textures.
The real station view hides the task objects, cell walls and floor.
A real station given the directory (station_server.py --scenes DIR) draws exactly these, so its 3D view shows the robot
the simulation shows; without one it draws the rig's own plain model. A binary model loads only in the MuJoCo version
that wrote it: export with the version the real station runs (the tool prints it).

  MUJOCO_GL=egl python ora/playground/tools/export_scenes.py OUT [--bases abc_crank,molmoact2,linearbot] [--task NAME]
"""
import argparse
import copy
import sys
from pathlib import Path

import mujoco

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ora.playground.stations import abc_da, view_parts


def station_model(task: str, variant: str, keep_table: bool) -> mujoco.MjModel:
    env = abc_da.DaAbcStation._make_env(task, variant, 0)
    try:
        env.reset(seed=0, randomize=True)
        model = copy.copy(env.model)
    finally:
        env.close()

    model.geom_group[:] = view_parts.view_groups(model)
    for geom_id in range(model.ngeom):
        geom = model.geom(geom_id)
        root = model.body(model.body_rootid[model.geom_bodyid[geom_id]])
        start, count = model.body_jntadr[root.id], model.body_jntnum[root.id]
        movable = mujoco.mjtJoint.mjJNT_FREE in model.jnt_type[start:start + count]
        table = root.name == "play_table" or geom.name.startswith("open_table_leg")
        if (movable or (table and not keep_table) or model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_PLANE
                or geom.name in abc_da.base.CELL_WALLS or model.geom_rgba[geom_id, 3] == 0):
            model.geom_group[geom_id] = 5
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--bases", default="abc_crank,molmoact2,linearbot")
    p.add_argument("--task", default="put_plastic_bottles_in_bin")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    seen = set()
    for b in a.bases.split(","):
        for g in abc_da.base.GRIPPERS:
            for t in abc_da.base.TOP_SENSORS:
                vid = abc_da.base.canonical_variant(f"{b}|grip={g}|top={t}|wrist=d405")
                if vid in seen:
                    continue
                seen.add(vid)
                m = station_model(a.task, vid, keep_table=(b == "abc_crank"))
                path = view_parts.scene_file(a.out, vid)
                mujoco.mj_saveModel(m, str(path))
                print(f"{vid} -> {path.name} {path.stat().st_size / 1e6:.1f} MB", flush=True)
    print(f"mujoco {mujoco.__version__}: {len(seen)} scenes in {a.out}", flush=True)


if __name__ == "__main__":
    main()
