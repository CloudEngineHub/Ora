"""Which abc_sim mesh/texture packages each scene needs, and whether they are installed.

The simulator tracks code and scene XMLs in git; meshes are separate packages listed in
``abc_sim/models/assets_manifest.json`` and installed by the abc-rigor submodule's ``prepare.py``
(from the public asset mirror, or from local tarballs with ``--sim-source``). This module only
checks the install markers ``prepare.py`` writes; it never downloads.

    python -m ora.sim.abc.assets --all            # print the install command for every scene
    python -m ora.sim.abc.assets --task sort_lego_blocks --check
"""

from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path

import abc_sim

MODELS_DIR = Path(abc_sim.__file__).resolve().parent / "models"
CHECKOUT = MODELS_DIR.parents[1]
MANIFEST_PATH = MODELS_DIR / "assets_manifest.json"
MARKER_DIR = MODELS_DIR / "assets" / ".abc_sim_asset_packages"
INSTALL_COMMAND = f"python {CHECKOUT / 'prepare.py'} --sim-package"

# Every scene loads YAM arm meshes; scene packages use the pinned simulator's
# bundled task assets, including task_inhand_transfer's handheld objects.
BASE_PACKAGES = ("i2rt_yam",)
SCENE_PACKAGES: dict[str, tuple[str, ...]] = {
    "shape_matching": (),
    "pack_and_pour_fruit": ("task_grab_clutter",),
    "pack_suitcase": ("task_grab_clutter",),
    "bottles": (),
    "put_bottles": ("task_water_bottles",),
    "lift_bottles_upright": ("task_water_bottles", "task_grab_clutter"),
    "dishrack": ("task_dishrack",),
    "mug_flip": ("mug", "tray", "task_mug_flip"),
    "sweep": ("brush_flat", "dustpan", "garbage_can", "paper_ball"),
    # Handheld object categories are bundled in this task package.
    "inhand_transfer": ("task_inhand_transfer",),
    "grab_clutter": ("task_grab_clutter", "task_bins"),
    "multi_drawer_search": ("task_multi_drawer_search", "task_bins", "blocks"),
    "nuts_bolts_sorting": ("task_nuts_bolts", "task_bins"),
    "lego_blocks_sorting": ("task_bins",),
    "ball_tray_balancing": (),
    "conveyor_pick": ("task_conveyor_pick",),
    "rl_conveyor_pick": ("task_conveyor_pick",),
    "count_into_opaque_box": (),
    "put_relative": ("task_put_relative",),
    "mug_tree": ("mug", "mug_tree", "task_mug_tree"),
    "pour": ("cup_stacking", "mug"),
    "chess": ("chess", "task_chess"),
    "blocks": ("blocks",),
    "building_blocks": ("building_blocks",),
    "drawer": ("drawer", "marker"),
}


def load_manifest() -> dict[str, dict]:
    payload = json.loads(MANIFEST_PATH.read_text())
    if payload["format"] != "abc_sim_assets_manifest/v1":
        raise ValueError(f"unexpected asset manifest format {payload['format']!r}")
    return {entry["name"]: entry for entry in payload["packages"]}


def packages_for_scene(scene: str) -> tuple[str, ...]:
    return (*BASE_PACKAGES, *SCENE_PACKAGES[scene])


def scene_packages() -> tuple[str, ...]:
    """Every package some scene loads; the manifest's other upstream packages are not needed."""
    return tuple(dict.fromkeys(name for scene in SCENE_PACKAGES for name in packages_for_scene(scene)))


def is_installed(name: str, manifest: dict[str, dict]) -> bool:
    """Same test as ``prepare.py``: the marker matches the manifest sha256 and the unpacked dirs exist."""
    entry = manifest[name]
    marker = MARKER_DIR / f"{name}.sha256"
    if not marker.is_file() or marker.read_text().strip() != entry["sha256"]:
        return False
    destination = CHECKOUT / entry["extract_dir"]
    return all((destination / item).exists() for item in entry["contains"])


def missing_for_scene(scene: str) -> tuple[str, ...]:
    manifest = load_manifest()
    return tuple(name for name in packages_for_scene(scene) if not is_installed(name, manifest))


def install_command(packages: tuple[str, ...] | list[str]) -> str:
    return f"{INSTALL_COMMAND} {shlex.join(dict.fromkeys(packages))}"


def ensure_scene_assets(scene: str) -> None:
    """Fail loudly before MuJoCo does when a scene's meshes were never installed."""
    missing = missing_for_scene(scene)
    if missing:
        raise FileNotFoundError(
            f"ABC scene {scene!r} needs asset packages {list(missing)}; run `{install_command(missing)}`"
        )


def requested_packages(all_scenes: bool, scenes: list[str], tasks: list[str]) -> list[str]:
    """Packages for ``--all`` / ``--scene`` / ``--task`` command-line selections."""
    from ora.sim.abc.tasks.registry import resolve_task_spec

    if all_scenes:
        return list(scene_packages())
    scenes = list(scenes) + [resolve_task_spec(task).env_task for task in tasks]
    if not scenes:
        raise SystemExit("pass --all, --scene NAME, or --task NAME")
    return [name for scene in scenes for name in packages_for_scene(scene)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--all", action="store_true", help="every package some scene loads")
    parser.add_argument("--scene", action="append", default=[], help="scene family, e.g. lego_blocks_sorting")
    parser.add_argument("--task", action="append", default=[], help="task name, e.g. sort_lego_blocks")
    parser.add_argument("--check", action="store_true", help="report install state instead of the install command")
    args = parser.parse_args()
    packages = requested_packages(args.all, args.scene, args.task)
    if args.check:
        manifest = load_manifest()
        for name in dict.fromkeys(packages):
            print(f"{'installed' if is_installed(name, manifest) else 'MISSING  '} {name}")
        return
    print(install_command(packages))


if __name__ == "__main__":
    main()
