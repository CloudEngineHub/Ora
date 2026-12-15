"""Deterministic, explicit configurations for the native Cantilever task."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationState

from ora.sim.abc.tasks.reasoning_pnp.group_a import layout
from ora.sim.abc.tasks.reasoning_pnp.group_a.randomizers import CantileverRandomizer
from ora.sim.abc.tasks.reasoning_pnp.group_a.scene_builder import build_scene_xml
from ora.sim.abc.tasks.reasoning_pnp.protocol import (
    _collision_geoms,
    _footprints_collide,
    _geom_footprint,
    _joint_root,
)


def option_schema() -> dict[str, dict[str, Any]]:
    """Return every explicit dimension, including bounded continuous coordinates."""
    discrete = {
        "support_family": list(layout.CANT_SUPPORT_FAMILIES),
        "support_span_mm": [round(v * 1000, 8) for v in layout._CANT_SUPPORT_SPANS],
        "support_height_mm": [round(v * 1000, 8) for v in layout._CANT_SUPPORT_HEIGHTS],
        "support_depth_ratio": [1.0, *layout._CANT_SUPPORT_DEPTH_RATIOS["rectangle"]],
        "beam_length_mm": [round(v * 1000, 8) for v in layout._CANT_BEAM_LENGTHS],
        "beam_width_mm": [round(v * 1000, 8) for v in layout._CANT_BEAM_WIDTHS],
        "beam_thickness_mm": [round(v * 1000, 8) for v in layout._CANT_BEAM_THICKNESSES],
        "overhang_mm": [round(v * 1000, 8) for v in layout.CANT_OVERHANGS],
        "edge": ["left", "right"],
        "support_color": list(layout.PASS_PALETTE),
        "beam_color": list(layout.PASS_PALETTE),
    }
    result = {key: {"options": values} for key, values in discrete.items()}
    ranges = {"reference_x": (0.51, 0.59), "reference_y": (-0.12, 0.12)}
    for piece in ("support", "beam"):
        ranges.update({f"{piece}_x": (0.44, 0.6675), f"{piece}_y": (-0.4, 0.4), f"{piece}_yaw": (-np.pi, np.pi)})
    result.update(
        {key: {"min": lo, "max": hi, "unit": "rad" if "yaw" in key else "m"} for key, (lo, hi) in ranges.items()}
    )
    return result


@dataclass(frozen=True)
class CantileverConfig:
    """Fully resolved geometry, task goal, colors, and initial pickup poses.

    Explicit numeric endpoints are accepted; footprint, clearance, spread and
    native reference-certification constraints still apply. No value is sampled.
    """

    support_family: str = "square"
    support_span_mm: int = 90
    support_height_mm: int = 30
    support_depth_ratio: float = 1.0
    beam_length_mm: int = 160
    beam_width_mm: int = 36
    beam_thickness_mm: int = 20
    overhang_mm: int = 40
    edge: str = "right"
    support_color: str = "red"
    beam_color: str = "blue"
    reference_x: float = 0.55
    reference_y: float = 0.0
    support_x: float = 0.49
    support_y: float = -0.24
    support_yaw: float = 0.0
    beam_x: float = 0.62
    beam_y: float = 0.24
    beam_yaw: float = np.pi / 2

    def __post_init__(self) -> None:
        for key, spec in option_schema().items():
            value = getattr(self, key)
            if "options" in spec:
                if value not in spec["options"]:
                    raise ValueError(f"{key}: select one of {spec['options']}")
            elif (
                not isinstance(value, (int, float)) or not np.isfinite(value) or not spec["min"] <= value <= spec["max"]
            ):
                raise ValueError(f"{key}: expected a finite value in [{spec['min']}, {spec['max']}]")
        if self.support_depth_ratio not in layout._CANT_SUPPORT_DEPTH_RATIOS[self.support_family]:
            raise ValueError("Support depth ratio must be 1 for square/cylinder or an offered rectangle depth ratio")
        if self.support_color == self.beam_color:
            raise ValueError("Support and beam colors must be distinct")
        if abs(self.overhang_mm + self.support_span_mm / 2 - self.beam_length_mm / 2) > self.support_span_mm / 2 - 8:
            raise ValueError("Overhang is infeasible: beam centre must retain the native 8 mm reference margin")

    def scene(self) -> layout.SceneDef:
        """Build selected geometry from the same two-piece native scene template."""
        template = layout.cantilever_scene(0)
        support, beam = template.boxes
        span = self.support_span_mm / 2000
        support = replace(
            support,
            half=(span * self.support_depth_ratio, span, self.support_height_mm / 2000),
            shape="cylinder" if self.support_family == "cylinder" else "box",
        )
        beam = replace(
            beam, half=(self.beam_length_mm / 2000, self.beam_width_mm / 2000, self.beam_thickness_mm / 2000)
        )
        return replace(template, boxes=(support, beam))

    def scene_xml(self) -> str:
        """Generate native scene XML without changing selected parameters."""
        return build_scene_xml(self.scene())

    def instance(self) -> layout.Instance:
        """Generate the native prompt, goal, and certified reference specification."""
        return layout.cantilever_instance(
            0,
            self.scene().boxes,
            overhang_m=self.overhang_mm / 1000,
            direction=-1 if self.edge == "right" else 1,
            colors=(self.support_color, self.beam_color),
            center=(self.reference_x, self.reference_y),
        )

    def apply(self, model: mujoco.MjModel, data: mujoco.MjData) -> RandomizationState:
        """Apply exact poses and colors, rejecting invalid native pickup layouts.

        Use a model compiled from ``scene_xml``. Validation never resamples or
        clamps an explicit selection. The returned state supports native replay.
        """
        inst = self.instance()
        # The native evaluator validates every selected dimension against model geometry.
        from ora.sim.abc.tasks.reasoning_pnp.group_a import GROUP_TASKS

        task = next(t for t in GROUP_TASKS if t.sim_task_spec.name == inst.task_name)
        evaluator = task.evaluator_cls(model=model, spec=task.sim_task_spec)
        evaluator.configure_from_randomization(model, {"metadata": inst.to_metadata()})
        rz = CantileverRandomizer()
        rz.apply_scene(model, data, inst)
        states = {}
        roots = set()
        for label, piece in zip(("support", "beam"), self.scene().boxes, strict=True):
            root, adr = _joint_root(model, piece.joint)
            roots.add(root)
            yaw = getattr(self, f"{label}_yaw")
            pose = {
                "pos": [getattr(self, f"{label}_x"), getattr(self, f"{label}_y"), layout.TABLE_TOP_Z + piece.half[2]],
                "quat": [float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))],
            }
            data.qpos[adr : adr + 7] = [*pose["pos"], *pose["quat"]]
            states[piece.joint] = pose
        data.qvel[:] = 0
        mujoco.mj_forward(model, data)
        geoms = _collision_geoms(model)
        geom_roots = model.body_rootid[model.geom_bodyid]
        obstacles = [_geom_footprint(model, data, int(g)) for g in geoms if int(geom_roots[g]) not in roots]
        placed = []
        xmin, xmax, ymin, ymax = layout.WORKSPACE_BOUNDS
        for piece in self.scene().boxes:
            root, _ = _joint_root(model, piece.joint)
            footprints = [_geom_footprint(model, data, int(g)) for g in geoms if int(geom_roots[g]) == root]
            for footprint in footprints:
                v = footprint.vertices
                if not np.all((v[:, 0] >= xmin) & (v[:, 0] <= xmax) & (v[:, 1] >= ymin) & (v[:, 1] <= ymax)):
                    raise ValueError(f"{piece.joint}: full pickup footprint must lie inside workspace bounds")
                if any(_footprints_collide(footprint, other, rz.scatter_clearance_m) for other in obstacles + placed):
                    raise ValueError(f"{piece.joint}: pickup collides or violates 5 mm clearance")
            placed.extend(footprints)
        xy = np.asarray([pose["pos"][:2] for pose in states.values()])
        if np.any(np.ptp(xy, axis=0) < rz.scatter_min_span):
            raise ValueError("Pickup centers need at least 100 mm spread on both x and y")
        rz._ensure_certified(model, inst)
        metadata = inst.to_metadata()
        metadata["explicit_configuration"] = asdict(self)
        return rz.finalize_state(model, RandomizationState(seed=0, object_states=states, metadata=metadata))
