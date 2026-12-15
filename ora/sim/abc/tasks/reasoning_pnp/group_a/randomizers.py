"""Apply seeded group-A scenes and sample collision-free two-dimensional supplies."""

from __future__ import annotations

from copy import copy
from typing import Any

import mujoco
import numpy as np

from ora.sim.abc.tasks.reasoning_pnp._common import ConstructionRandomizer
from ora.sim.abc.tasks.reasoning_pnp.group_a import layout
from ora.sim.abc.tasks.reasoning_pnp.group_a.common import COLORS
from ora.sim.abc.tasks.reasoning_pnp.group_a.scene_builder import build_scene_xml
from ora.sim.abc.tasks.reasoning_pnp.protocol import Region


def _marker_half_xy(model: Any, geom: str) -> tuple[float, float]:
    """Half-extents of a compiled pad marker."""

    hx, hy, _ = model.geom_size[model.geom(geom).id]
    return float(hx), float(hy)


class _GroupARandomizer(ConstructionRandomizer):
    JOINTS: tuple[str, ...] = ()

    def supply_bounds(self, inst: layout.Instance) -> tuple[float, float, float, float]:
        return layout.WORKSPACE_BOUNDS

    def loose_joints(self, inst: layout.Instance) -> tuple[str, ...]:
        return self.JOINTS

    def apply_scene(self, model: Any, data: Any, inst: layout.Instance) -> None:
        super().apply_scene(model, data, inst)
        for material, color in inst.goal.get("material_colors", {}).items():
            self._set_material(model, material, COLORS[color])
        for body, yaw in inst.goal.get("marker_yaws", {}).items():
            model.body_quat[model.body(body).id] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]

    @staticmethod
    def _set_material(model: Any, mat_name: str, rgba) -> None:
        mid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, mat_name)
        if mid < 0:
            raise ValueError(f"material {mat_name!r} missing from group-A scene")
        model.mat_rgba[mid] = rgba


class EqualTowersRandomizer(_GroupARandomizer):
    STEM = "equal_towers"
    GENERATOR = staticmethod(layout.equal_towers_instance)
    JOINTS = layout.EQT_A_JOINTS + layout.EQT_B_JOINTS

    @staticmethod
    def scene_xml(seed: int) -> str:
        """Build a complete scene with the seed's two pad sizes."""
        return build_scene_xml(layout.equal_towers_scene(seed))

    def randomize(self, model, data, seed=None, request=None):
        if request is not None:
            from ora.sim.abc.tasks.reasoning_pnp.group_a.equal_towers_config import EqualTowersConfig

            config = EqualTowersConfig.model_validate(request)
            return config.apply(model, data, self, seed=0 if seed is None else int(seed))
        return super().randomize(model, data, seed=seed)

    def make_instance(self, model: Any, seed: int) -> layout.Instance:
        halves = (_marker_half_xy(model, "eqt_pa_mark"), _marker_half_xy(model, "eqt_pb_mark"))
        return layout.equal_towers_instance(seed, halves)

    def destination_regions(self, inst: layout.Instance) -> tuple[Region, ...]:
        return tuple(
            Region(
                tuple(inst.goal[f"patch_{group}"]),
                tuple(inst.goal[f"patch_{group}_half"]),
                inst.goal[f"patch_{group}_yaw"],
            )
            for group in ("a", "b")
        )

    def apply_scene(self, model: Any, data: Any, inst: layout.Instance) -> None:
        super().apply_scene(model, data, inst)
        for group, body in (("a", layout.EQT_PA_BODY), ("b", layout.EQT_PB_BODY)):
            yaw = inst.goal[f"patch_{group}_yaw"]
            model.body_quat[model.body(body).id] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]


class ClearPassageRandomizer(_GroupARandomizer):
    STEM = "clear_passage"
    GENERATOR = staticmethod(layout.clear_passage_instance)
    JOINTS = layout.PASS_JOINTS

    @staticmethod
    def scene_xml(seed: int) -> str:
        """Build a complete scene with the seed's pad size."""
        return build_scene_xml(layout.clear_passage_scene(seed))

    def make_instance(self, model: Any, seed: int) -> layout.Instance:
        return layout.clear_passage_instance(seed, _marker_half_xy(model, "pass_patch_mark"))

    def destination_regions(self, inst: layout.Instance) -> tuple[Region, ...]:
        return (Region(tuple(inst.goal["patch_center"]), tuple(inst.goal["patch_half"]), inst.goal["patch_yaw"]),)

    def apply_scene(self, model: Any, data: Any, inst: layout.Instance) -> None:
        super().apply_scene(model, data, inst)
        yaw = inst.goal["patch_yaw"]
        model.body_quat[model.body(layout.PASS_MARKER_BODY).id] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]

    def finalize_instance(self, inst: layout.Instance, states: dict) -> None:
        inst.reference_poses.update({joint: states[joint] for joint in inst.goal["distractor_joints"]})


class ThreeStepsRandomizer(_GroupARandomizer):
    STEM = "three_steps"
    GENERATOR = staticmethod(layout.three_steps_instance)
    JOINTS = layout.STEP_JOINTS

    @staticmethod
    def scene_xml(seed: int) -> str:
        """Build a complete scene with the seed's cube side and matching column markers."""
        return build_scene_xml(layout.three_steps_scene(seed))

    def make_instance(self, model: Any, seed: int) -> layout.Instance:
        halves = {_compiled_box_half(model, body) for body in layout.STEP_CUBE_BODIES}
        markers = {_marker_half_xy(model, f"step_c{k}_mark") for k in range(3)}
        if len(halves) != 1 or len(markers) != 1:
            raise ValueError("three-steps scenes must hold six equal cubes and three equal column markers")
        (marker_x, marker_y), cube_half = markers.pop(), halves.pop()
        if marker_x != marker_y or marker_x != layout.three_steps_marker_half(cube_half):
            raise ValueError(f"three-steps markers {marker_x, marker_y} do not match the {cube_half} cubes")
        return layout.three_steps_instance(seed, cube_half, marker_x)

    def destination_regions(self, inst: layout.Instance) -> tuple[Region, ...]:
        """The whole row, so no loose cube starts between two columns."""
        half = inst.goal["marker_half"]
        pitch = inst.goal["pitch_mm"] / 1000
        return (Region(tuple(inst.goal["row_center"]), (half, pitch + half), inst.goal["row_yaw"]),)


class CantileverRandomizer(_GroupARandomizer):
    STEM = "cantilever"
    GENERATOR = staticmethod(layout.cantilever_instance)
    JOINTS = (layout.CANT_BASE_J, layout.CANT_BAR_J)

    @staticmethod
    def scene_xml(seed: int) -> str:
        """Build a complete scene with the seed's support and beam geometry."""
        return build_scene_xml(layout.cantilever_scene(seed))

    def make_instance(self, model: Any, seed: int) -> layout.Instance:
        pieces = []
        for joint in range(model.njnt):
            if model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
                continue
            name = model.joint(joint).name
            body = int(model.jnt_bodyid[joint])
            geom = model.geom(f"{model.body(body).name}_col").id
            visual = model.geom(f"{model.body(body).name}_vis").id
            shape = {
                int(mujoco.mjtGeom.mjGEOM_BOX): "box",
                int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder",
            }[int(model.geom_type[geom])]
            size = model.geom_size[geom]
            half = tuple(size) if shape == "box" else (size[0], size[0], size[1])
            pieces.append(
                layout.Box(
                    model.body(body).name,
                    name,
                    half,
                    model.material(int(model.geom_matid[visual])).name.removeprefix("s30a_"),
                    float(model.body_mass[body]),
                    tuple(model.body_pos[body, :2]),
                    shape=shape,
                )
            )
        if tuple(piece.joint for piece in pieces) != self.JOINTS:
            raise ValueError("Cantilever scenes must declare exactly one support followed by the beam")
        return layout.cantilever_instance(seed, tuple(pieces))

    def destination_regions(self, inst: layout.Instance) -> tuple[Region, ...]:
        return ()


class HeightMapRandomizer(_GroupARandomizer):
    STEM = "height_map"
    GENERATOR = staticmethod(layout.height_map_instance)
    JOINTS = layout.HMAP_JOINTS

    def __init__(self, options=None) -> None:
        from ora.sim.abc.tasks.reasoning_pnp.group_a.height_map_options import HeightMapOptions

        super().__init__()
        self.options = None if options is None else HeightMapOptions.model_validate(options)

    def clone(self):
        return type(self)(self.options)

    @staticmethod
    def scene_xml(seed: int = 0, *, options=None) -> str:
        """Build the selected compiled cell layout, or use the seed's default variant."""
        from ora.sim.abc.tasks.reasoning_pnp.group_a.height_map_options import HeightMapOptions

        resolved = None if options is None else HeightMapOptions.model_validate(options)
        return build_scene_xml(layout.height_map_scene(seed, options=resolved))

    def make_instance(self, model: Any, seed: int) -> layout.Instance:
        cells = [model.geom_pos[model.geom(f"hmap_cell{i}_mark").id, :2] for i in range(4)]
        offsets = tuple((float(x), float(y)) for x, y in cells)
        return layout.height_map_instance(seed, offsets, options=self.options)

    def randomize(self, model, data, seed=None, request=None):
        if self.options is None:
            return super().randomize(model, data, seed=seed, request=request)
        from abc_sim.randomization.core import RandomizationState

        from ora.sim.abc.tasks.reasoning_pnp.group_a.height_map_options import apply_height_map_supply

        inst = self.make_instance(model, int(seed) if seed is not None else 0)
        scratch_model = copy(model)
        scratch = mujoco.MjData(scratch_model)
        scratch.qpos[:] = data.qpos
        self.apply_scene(scratch_model, scratch, inst)
        states = apply_height_map_supply(scratch_model, scratch, self.options, self.destination_regions(inst))
        self._ensure_certified(scratch_model, inst)
        metadata = inst.to_metadata()
        metadata["resolved_options"] = self.options.model_dump(mode="json")
        state = self.finalize_state(
            scratch_model,
            RandomizationState(seed=int(seed) if seed is not None else 0, object_states=states, metadata=metadata),
        )
        self._validate_scene(model, state)
        data.qvel[:] = scratch.qvel
        return self._restore_scene(model, data, state)

    def destination_regions(self, inst: layout.Instance) -> tuple[Region, ...]:
        half = (inst.goal["cell_half"], inst.goal["cell_half"])
        return tuple(Region(tuple(center), half, inst.goal["board_yaw"]) for center in inst.goal["cells"])


class RectangleRandomizer(_GroupARandomizer):
    STEM = "rectangle"
    GENERATOR = staticmethod(layout.rectangle_instance)
    JOINTS = layout.RECT_LONG_J + layout.RECT_SHORT_J

    @staticmethod
    def scene_xml(seed: int) -> str:
        """Build a complete scene with the seed's piece sizes and matching outline."""
        return build_scene_xml(layout.rectangle_scene(seed))

    def make_instance(self, model: Any, seed: int) -> layout.Instance:
        long_halves = {_compiled_box_half(model, joint.removesuffix("_joint")) for joint in layout.RECT_LONG_J}
        short_halves = {_compiled_box_half(model, joint.removesuffix("_joint")) for joint in layout.RECT_SHORT_J}
        if len(long_halves) != 1 or len(short_halves) != 1:
            raise ValueError("rectangle scenes must hold two equal bars and two equal squares")
        return layout.rectangle_instance(seed, long_halves.pop(), short_halves.pop())

    def destination_regions(self, inst: layout.Instance) -> tuple[Region, ...]:
        half = (inst.goal["rect_w"] / 2, inst.goal["rect_h"] / 2)
        return (Region(tuple(inst.goal["rect_center"]), half, inst.goal["rect_yaw"]),)


def _compiled_box_half(model: Any, body: str) -> tuple[float, float, float]:
    """Half-extents of a compiled box body's collision geometry."""

    return tuple(float(v) for v in model.geom_size[model.geom(f"{body}_col").id])


class _GridRandomizer(_GroupARandomizer):
    JOINTS = layout.GRID_ANSWER_JOINTS

    @classmethod
    def scene_xml(cls, seed: int) -> str:
        """Build a complete scene with the seed's cube side."""
        return build_scene_xml(layout.grid_scene(cls.STEM, seed))

    def make_instance(self, model: Any, seed: int) -> layout.Instance:
        halves = {_compiled_box_half(model, body) for body in layout.GRID_CLUE_BODIES + layout.GRID_ANSWER_BODIES}
        if len(halves) != 1:
            raise ValueError(f"grid scene cubes differ in size: {sorted(halves)}")
        return layout.grid_instance(self.STEM, seed, halves.pop())

    def supply_bounds(self, inst: layout.Instance) -> tuple[float, float, float, float]:
        return layout.GRID_SUPPLY_BOUNDS

    def destination_regions(self, inst: layout.Instance) -> tuple[Region, ...]:
        return tuple(Region(tuple(center), tuple(inst.goal["cube_half"][:2])) for center in inst.goal["targets"])

    def apply_scene(self, model: Any, data: Any, inst: layout.Instance) -> None:
        super().apply_scene(model, data, inst)
        z = layout.z_on_table(inst.goal["cube_half"][2])
        for k, body_name in enumerate(inst.goal["clue_bodies"]):
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            if bid < 0:
                raise ValueError(f"clue body {body_name!r} missing from grid scene")
            model.body_pos[bid] = [*inst.goal["clue_cells"][k], z]
            model.body_quat[bid] = [1.0, 0.0, 0.0, 0.0]
            color = COLORS[inst.goal["colors"][k]]
            self._set_material(model, f"{body_name}_mat", color)
            self._set_material(model, f"{layout.GRID_ANSWER_BODIES[k]}_mat", color)


class MirrorRandomizer(_GridRandomizer):
    STEM = "mirror"
    GENERATOR = staticmethod(lambda seed: layout.grid_instance("mirror", seed))


class RotateRandomizer(_GridRandomizer):
    STEM = "rotate"
    model_state_fields = (*_GridRandomizer.model_state_fields, "mat_texid")

    def randomize_explicit(self, model, data, configuration: dict):
        """Reset to exact choices; reject invalid combinations without resampling."""
        from ora.sim.abc.tasks.reasoning_pnp.group_a.rotate_config import (
            RotateConfiguration,
            apply_configuration,
        )

        return apply_configuration(self, model, data, RotateConfiguration.from_dict(configuration))

    GENERATOR = staticmethod(lambda seed: layout.grid_instance("rotate", seed))

    def apply_scene(self, model: Any, data: Any, inst: layout.Instance) -> None:
        super().apply_scene(model, data, inst)
        # One shared surface style leaves colour as the matching cue.
        texture_id = model.texture(f"s30a_rotate_{inst.goal['texture']}").id
        for body in layout.GRID_CLUE_BODIES + layout.GRID_ANSWER_BODIES:
            model.mat_texid[model.mat(f"{body}_mat").id, mujoco.mjtTextureRole.mjTEXROLE_RGB] = texture_id


class OffsetRandomizer(_GridRandomizer):
    STEM = "offset"
    GENERATOR = staticmethod(lambda seed: layout.grid_instance("offset", seed))

    @classmethod
    def explicit_scene_xml(cls, selection: dict[str, Any]) -> str:
        """Compile the selected cube size without searching scene seeds."""
        from ora.sim.abc.tasks.reasoning_pnp.group_a.copy_offset_options import validate_selection

        resolved = validate_selection(selection)
        return build_scene_xml(layout.grid_scene("offset", cube_side_mm=resolved["cube_side_mm"]))

    def randomize(self, model, data, seed=None, request=None):
        if request is None:
            return super().randomize(model, data, seed=seed)
        from ora.sim.abc.tasks.reasoning_pnp.group_a.copy_offset_options import apply_selection

        return apply_selection(self, model, data, request, seed=int(seed) if seed is not None else 0)


class HalfTurnRandomizer(_GridRandomizer):
    STEM = "halfturn"
    GENERATOR = staticmethod(lambda seed: layout.grid_instance("halfturn", seed))


__all__ = [
    "EqualTowersRandomizer",
    "ClearPassageRandomizer",
    "ThreeStepsRandomizer",
    "CantileverRandomizer",
    "HeightMapRandomizer",
    "RectangleRandomizer",
    "MirrorRandomizer",
    "RotateRandomizer",
    "OffsetRandomizer",
    "HalfTurnRandomizer",
]
