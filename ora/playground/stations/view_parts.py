"""Parts only the station's 3D views draw on the crank scene (the ABC evaluation's task XML).

The task XML's cameras are bare D405 blocks. The 3D views show them as the YAM cell's own: the housing and its mount,
as on the linear gripper's scene, so the two differ in their grippers alone. The parts are extra geoms in VIEW_GROUP, a
geom group no MuJoCo camera draws by default, with no mass and no contacts, in the camera's optical-frame body (which
has no geoms of its own): the cameras, what the model sees and the physics stay the task XML's. The 3D views draw them
in place of the block (view_groups). ora.sim is not touched: the envs are built here.
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

import numpy as np

VIEW_GROUP, PREFIX = 4, "_view_camera"  # the parts' geom group, and their names: <camera>_view_camera_<part>
HOUSINGS = {"top": "d405_top", "left": "d405_wrist_linear_4310", "right": "d405_wrist_linear_4310"}  # the YAM cell's D405s
TAG = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]  # in the scene cache keys of the envs built here


def view_groups(model) -> np.ndarray:
    """Each geom's group as the 3D views draw the model: 0-2 drawn, 3+ not. View-only parts are drawn (as group 2);
    the bare block of each camera they show (the visuals of its <name>_camera_d405 body) is not."""
    import mujoco

    groups = np.array(model.geom_group)
    view = np.flatnonzero(groups == VIEW_GROUP)
    if len(view):
        names = {(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").partition(PREFIX)[0] for g in view}
        blocks = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{n}_camera_d405") for n in names]
        groups[np.isin(model.geom_bodyid, [b for b in blocks if b >= 0]) & (groups <= 2)] = 3
        groups[view] = 2
    return groups


def add_camera_visuals(spec, names) -> None:
    """The task XML's cameras ``names`` (top / left / right) get the YAM cell's D405 housing and mount, in VIEW_GROUP,
    as geoms of the camera's optical-frame body (a body with no geoms of its own, so no body that collides changes).
    The top camera's are built in that frame (the two cells' top cameras are 0.5 mm apart). A wrist camera's sit where
    the YAM cell carries its wrist camera on link 6, the pose its mount is built for (the mount bolts to the wrist):
    the task XML's wrist optical frame, which the model sees through, is 29 mm and 25 degrees from it."""
    import mujoco
    from ora.sim.abc import hardware as hw

    bodies = {body.name: body for body in spec.bodies}
    cell = hw.YamVariantCfg(name="yam_cell_d405").resolved_cameras()
    unit = lambda q: np.asarray(q, float) / np.linalg.norm(q)  # noqa: E731
    for name in names:
        frame, block, prefix = bodies.get(f"{name}_camera_frame"), bodies.get(f"{name}_camera_d405"), f"{name}{PREFIX}"
        if frame is None or block is None or any(g.name.startswith(prefix) for g in frame.geoms):  # no such camera; a
            continue  # scene composed before (an env keeps its composed XML for the next reset): the parts are in it
        component, offset, mount = hw._HOUSINGS[HOUSINGS[name]]
        pos, quat = np.zeros(3), np.array([1.0, 0, 0, 0])  # the housing's optical frame, in the task XML's
        if name != "top" and block.parent.name == cell[name].parent:  # the YAM cell's pose on link 6, seen from that body
            p, q, ip, iq = np.zeros(3), np.zeros(4), np.zeros(3), np.zeros(4)
            mujoco.mju_mulPose(p, q, np.asarray(block.pos, float), unit(block.quat), np.asarray(frame.pos, float), unit(frame.quat))
            mujoco.mju_negPose(ip, iq, p, q)
            mujoco.mju_mulPose(pos, quat, ip, iq, np.asarray(cell[name].position, float), unit(cell[name].quaternion))
        at = np.zeros(3)
        mujoco.mju_rotVecQuat(at, np.asarray(offset, float), quat)
        hw._add_component(spec, frame, prefix, component, pos + at, hw._multiply(quat, (0, 0, 0, 1)))
        if mount is not None:
            mesh = f"hardware_{mount}"
            if not any(m.name == mesh for m in spec.meshes):
                spec.add_mesh(name=mesh, file=str(hw._SOURCE / f"{mount}.stl"))
            frame.add_geom(name=f"{prefix}_mount", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh, pos=pos, quat=quat, contype=0,
                           conaffinity=0, density=0, rgba=[0.28, 0.29, 0.30, 1])  # fmt: skip
        for geom in frame.geoms:
            if geom.name.startswith(prefix):
                geom.group = VIEW_GROUP


def scene_file(directory, variant) -> Path:
    """The exported sim scene of a canonical hardware variant (tools/export_scenes.py), in ``directory``."""
    return Path(directory) / (re.sub(r"[^a-z0-9_]+", "-", variant.lower()).strip("-") + ".mjb")


def rig_scene(xml, variant_cfg, hide=()):
    """A real rig's 3D scene as hardware variant ``variant_cfg``: the rig's MJCF (the cell and the arms, no task)
    through the sim scenes' own composition (scene.compose_grippers, hardware.YamVariant, the view-only camera parts),
    so a real station draws the sim's model of that robot. ``hide``: bodies / geoms not drawn (group 3). No abc_sim."""
    import mujoco
    from ora.sim.abc import hardware as hw
    from ora.sim.abc.grippers import YamGripperCfg
    from ora.sim.abc.scene import compose_grippers

    spec = mujoco.MjSpec.from_file(str(xml))
    if variant_cfg.gripper != "scene":
        spec = compose_grippers(spec, YamGripperCfg(model=variant_cfg.gripper))
    spec = hw.YamVariant(variant_cfg).compose(spec)
    add_camera_visuals(spec, [n for n in HOUSINGS if n not in variant_cfg.resolved_cameras()])
    model = spec.compile()
    for name in hide:
        body, geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name), mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        model.geom_group[(model.geom_bodyid == body) if body >= 0 else []] = 3
        if geom >= 0:
            model.geom_group[geom] = 3
    return model


def crank_env(variant_cfg, **kwargs):
    """The crank scene's env for ``variant_cfg`` (abc_sim.make_env's environment_factory): abc_sim's own env for the
    ABC scene itself, ora's SceneVariantEnv where the station or the top camera is another; each compiled with
    the view-only camera parts. Both keep their class's own compile points, so the scene cache holds them (TAG)."""
    return (_classes()[1](variant_cfg=variant_cfg, **kwargs) if variant_cfg.resolved_cameras() else _classes()[0](**kwargs))


_CLASSES = None


def _classes():
    global _CLASSES
    if _CLASSES is None:
        import abc_sim
        import mujoco
        import scene_cache
        from abc_sim.env import MuJoCoYAMEnv
        from ora.sim.abc.tasks.gripper_env import SceneVariantEnv

        class CrankViewEnv(MuJoCoYAMEnv):  # the ABC scene: compiled as abc_sim does, from the same XML, plus the parts
            scene_tag = TAG

            def setup_model(self):  # the task's XML file: through the one compile point a reset's XML takes
                if self._scene_xml_string is None and self._background is None:
                    return self._bind_model(self._compile_scene_xml(self._scene_xml.read_text(), base_dir=self._scene_xml.parent))
                return super().setup_model()

            def _compile_scene_xml(self, xml_string, *, base_dir=None):
                prev = os.getcwd()
                os.chdir(base_dir or Path(abc_sim.__file__).parent / "models")  # asset paths, as abc_sim resolves them
                try:
                    spec = mujoco.MjSpec.from_string(self.background_xml(xml_string))
                    add_camera_visuals(spec, HOUSINGS)
                    return spec.compile()
                finally:
                    os.chdir(prev)

        class CrankVariantViewEnv(SceneVariantEnv):  # another station / top camera: the wrists the crank keeps
            scene_tag = TAG

            def _compose_scene_spec(self, spec, base):
                spec = super()._compose_scene_spec(spec, base)
                add_camera_visuals(spec, [n for n in HOUSINGS if n not in self.variant_cfg.resolved_cameras()])
                return spec

        scene_cache.cache_compile(CrankViewEnv)
        _CLASSES = CrankViewEnv, CrankVariantViewEnv
    return _CLASSES
