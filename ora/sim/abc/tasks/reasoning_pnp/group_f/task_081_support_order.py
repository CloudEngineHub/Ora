"""Plan the Support Order.

A target "castle" is two identical pedestal blocks standing on the table with a
long bridge laid across both their tops, optionally capped by a small block
resting on the middle of the bridge. The build must respect the support DAG: the
pedestals (the bridge's predecessors) must be placed AND released before the
bridge is rested on them. Holding the bridge in the air while sliding the
pedestals underneath, then releasing, is invalid even though the final shape
matches.

Ordering uses a ``StageLatch`` that records a stage in which both marked cells
hold a released, standing pedestal while the bridge still rests on the table. The
record persists for the episode once the prerequisite stage has been observed. Terminal
success is ``final_castle & stage recorded & released``. The two pedestals look
alike and may stand on either cell. The goal carries
``prestage_reference_poses`` for this intermediate configuration.

Reset variation: the pedestal spacing (1 mm steps the compiled bridge spans), the
assembly translation and yaw (cells, bridge and top are scored in the bridge's own
frame), whether the top block is part of the target, and the pedestal, bridge and
top colours, which the prompt names.

Scene variants: ``Randomizer.scene_xml(seed)`` compiles the pedestal height and
the bridge length in whole millimetres; ``make_instance`` reads them back.
"""

from __future__ import annotations

from itertools import product
from typing import Any

import numpy as np

from ora.sim.abc.tasks.reasoning_pnp._predicates import rests_on, rests_on_surface
from ora.sim.abc.tasks.reasoning_pnp.group_a.layout import _schedule
from ora.sim.abc.tasks.reasoning_pnp.group_f import castle_route as castle
from ora.sim.abc.tasks.reasoning_pnp.group_f.common import (
    COLORS,
    MARKER_Z,
    TABLE_TOP_Z,
    Box,
    Instance,
    ReasoningStateEvaluator,
    Region,
    SceneDef,
    StageLatch,
    TaskRandomizer,
    pose,
    region_marker,
    z_on_table,
)
from ora.sim.abc.tasks.reasoning_pnp.group_f.scene_builder import build_scene_xml

STEM = "support_order"
NAME = f"reasoning_pnp_f_{STEM}"

_PED_HALF = (0.02, 0.02, 0.03)  # 40 x 40 x 60 mm upright pedestal (registry scene)
_BRIDGE_HALF = (0.07, 0.02, 0.0125)  # 140 x 40 x 25 mm bridge (registry scene)
_TOP_HALF = (0.02, 0.02, 0.0125)  # 40 x 40 x 25 mm top block
_PED_MASS, _BRIDGE_MASS, _TOP_MASS = 0.15, 0.10, 0.05

# Compiled scene-variant options (full sizes, whole millimetres).
PEDESTAL_HEIGHTS = (0.040, 0.044, 0.048, 0.050, 0.052, 0.056, 0.060, 0.064, 0.068, 0.070)
BRIDGE_LENGTHS = castle.BEAM_LENGTHS
DEFAULT_GEOMETRY = {"ped_half": _PED_HALF, "bridge_half": _BRIDGE_HALF}

_CX, _CY = 0.55, 0.00

PED0_J = f"s30f_{STEM}_ped0_joint"
PED1_J = f"s30f_{STEM}_ped1_joint"
BRIDGE_J = f"s30f_{STEM}_bridge_joint"
TOP_J = f"s30f_{STEM}_top_joint"
_PED0_B = f"s30f_{STEM}_ped0"
_PED1_B = f"s30f_{STEM}_ped1"
_BRIDGE_B = f"s30f_{STEM}_bridge"
_TOP_B = f"s30f_{STEM}_top"
_CELL_MARKERS = ("s30f_marker_pedestal0", "s30f_marker_pedestal1")
_CELL_HALF = (0.023, 0.023)

# Nominal template poses; reset samples the full loose inventory.
_PED0_SUPPLY = (0.46, 0.24)
_PED1_SUPPLY = (0.74, 0.24)
_BRIDGE_SUPPLY = (0.60, -0.28)
_TOP_SUPPLY = (0.60, 0.27)

# Clear doorway between the pedestals, in 1 mm steps; the bridge must cover both
# pedestal tops (half spacing <= bridge_hx - ped_hx).
_DOORWAY_GAPS = tuple(mm / 1000 for mm in range(30, 81))
_ROW_YAW_MAX = 0.5

_XY_TOL = 0.008  # pedestal centre tolerance at its cell
_TOP_CENTER_TOL = 0.015  # legacy longitudinal cap-centering tolerance
_SUPPORT_GAP = 0.010
_SUPPORT_PEN = 0.006
_SUPPORT_XY_MARGIN = 0.006
_REFERENCE_SETTLE_SECONDS = 2.0
_MAX_DRIFT_M = 0.003
_PIECE_PALETTE = castle.PIECE_PALETTE

_PED_TOP_Z = TABLE_TOP_Z + 2 * _PED_HALF[2]
_BRIDGE_Z = _PED_TOP_Z + _BRIDGE_HALF[2]
_BRIDGE_TOP_Z = _BRIDGE_Z + _BRIDGE_HALF[2]
_TOP_Z = _BRIDGE_TOP_Z + _TOP_HALF[2]


def half_spacings(geometry: dict) -> list[float]:
    """Pedestal centre offsets from the build centre that the compiled bridge spans."""

    ped, bridge = geometry["ped_half"], geometry["bridge_half"]
    limit = bridge[0] - ped[0]
    return [round(ped[0] + gap / 2, 4) for gap in _DOORWAY_GAPS if ped[0] + gap / 2 <= limit + 1e-9]


def scene_geometries() -> list[dict]:
    """Every compiled pedestal-height / bridge-length pair with at least two spacings."""

    out = []
    for height, length in product(PEDESTAL_HEIGHTS, BRIDGE_LENGTHS):
        geometry = {
            "ped_half": (_PED_HALF[0], _PED_HALF[1], round(height / 2, 4)),
            "bridge_half": (round(length / 2, 4), _BRIDGE_HALF[1], _BRIDGE_HALF[2]),
        }
        if len(half_spacings(geometry)) >= 2:
            out.append(geometry)
    return out


def scene_geometry(seed: int | None = None) -> dict:
    """The compiled geometry for scene seed ``seed`` (``None``: the registry scene)."""

    return DEFAULT_GEOMETRY if seed is None else _schedule(seed, scene_geometries())


def _scene(geometry: dict = DEFAULT_GEOMETRY) -> SceneDef:
    boxes = (
        Box(_PED0_B, PED0_J, geometry["ped_half"], "", _PED_MASS, _PED0_SUPPLY),
        Box(_PED1_B, PED1_J, geometry["ped_half"], "", _PED_MASS, _PED1_SUPPLY),
        Box(_BRIDGE_B, BRIDGE_J, geometry["bridge_half"], "", _BRIDGE_MASS, _BRIDGE_SUPPLY),
        Box(_TOP_B, TOP_J, _TOP_HALF, "", _TOP_MASS, _TOP_SUPPLY),
    )
    markers = region_marker("pedestal0", (_CX, _CY - 0.04), _CELL_HALF, "white")
    markers += region_marker("pedestal1", (_CX, _CY + 0.04), _CELL_HALF, "white")
    return SceneDef(STEM, f"yam_reasoning_pnp_f_{STEM}", boxes, markers)


SCENE: SceneDef = _scene()


def instance(seed: int, geometry: dict = DEFAULT_GEOMETRY, *, configuration: dict | None = None) -> Instance:
    if configuration is not None:
        from ora.sim.abc.tasks.reasoning_pnp.group_f.support_order_configuration import resolve_configuration

        configuration, geometry = resolve_configuration(configuration)
    ped_half, bridge_half = geometry["ped_half"], geometry["bridge_half"]
    half = (bridge_half[0] + 0.01, max(bridge_half[1], _CELL_HALF[1]) + 0.02)
    if configuration is None:
        top_present = bool(int(seed) % 2)
        d = _schedule(int(seed) // 2, half_spacings(geometry))
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), 81]))
        ped_color, bridge_color, top_color = (str(c) for c in rng.choice(_PIECE_PALETTE, size=3, replace=False))
        center, yaw = castle.sample_row_pose(half, rng, yaw_max=_ROW_YAW_MAX)
    else:
        top_present = configuration["top_present"]
        d = ped_half[0] + configuration["doorway_gap_m"] / 2
        ped_color, bridge_color, top_color = (
            configuration["piece_colors"][role] for role in ("pedestal", "bridge", "top")
        )
        center, yaw = np.asarray(configuration["build_center_m"]), configuration["build_yaw_rad"]
    axis = np.asarray([np.cos(yaw), np.sin(yaw)])
    cells = [[float(v) for v in center - d * axis], [float(v) for v in center + d * axis]]
    cx, cy = (float(v) for v in center)

    ped_z = z_on_table(ped_half[2])
    bridge_z = TABLE_TOP_Z + 2 * ped_half[2] + bridge_half[2]
    top_z = bridge_z + bridge_half[2] + _TOP_HALF[2]
    ref: dict[str, dict[str, list[float]]] = {
        PED0_J: pose(*cells[0], ped_z),
        PED1_J: pose(*cells[1], ped_z),
        BRIDGE_J: pose(cx, cy, bridge_z, yaw=yaw),
    }
    if top_present:
        ref[TOP_J] = pose(cx, cy, top_z, yaw=yaw)
    else:
        ref[TOP_J] = pose(_TOP_SUPPLY[0], _TOP_SUPPLY[1], z_on_table(_TOP_HALF[2]))

    # Stage A: pedestals at their cells, bridge still in supply, top in supply.
    prestage = {PED0_J: pose(*cells[0], ped_z), PED1_J: pose(*cells[1], ped_z)}

    cap = (
        f" Finish by resting the small {top_color} block on the middle of the bridge."
        if top_present
        else f" Leave the small {top_color} block where it is."
    )
    prompt = (
        f"Build the castle in order: first stand the two {ped_color} pedestal blocks on the two white cells and "
        f"let go, then lay the long {bridge_color} bridge across both pedestal tops. Do not hold the bridge "
        "while placing the pedestals: the pedestals must be set and released first." + cap + " Release "
        "everything and keep it standing."
    )
    goal = {
        "kind": "support_order",
        "stability_seconds": 0.0,
        "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
        "stage_seconds": 0.0,
        "max_drift_m": _MAX_DRIFT_M,
        "cells": cells,
        "build_center": [cx, cy],
        "build_yaw": float(yaw),
        "region_half": [float(v) for v in half],
        "top_start_xy": list(_TOP_SUPPLY),
        "top_start_tol_m": 0.02,
        "top_center_tol_m": _TOP_CENTER_TOL,
        "marker_bodies": {name: [*cell, MARKER_Z] for name, cell in zip(_CELL_MARKERS, cells, strict=True)},
        "top_present": top_present,
        "ped_half": list(ped_half),
        "bridge_half": list(bridge_half),
        "top_half": list(_TOP_HALF),
        "pedestal_size_mm": [round(2000 * v, 4) for v in ped_half],
        "bridge_size_mm": [round(2000 * v, 4) for v in bridge_half],
        "piece_colors": {"pedestal": ped_color, "bridge": bridge_color, "top": top_color},
        "material_colors": {
            f"{_PED0_B}_mat": ped_color,
            f"{_PED1_B}_mat": ped_color,
            f"{_BRIDGE_B}_mat": bridge_color,
            f"{_TOP_B}_mat": top_color,
        },
        "xy_tol_m": _XY_TOL,
        "table_top_z": TABLE_TOP_Z,
        "prestage_reference_poses": [
            {j: {"pos": list(p["pos"]), "quat": list(p["quat"])} for j, p in prestage.items()}
        ],
    }
    if configuration is not None:
        goal["configuration"] = configuration
        goal["top_start_xy"] = configuration["supply"][3][:2]
        supply = {
            joint: pose(x, y, TABLE_TOP_Z + height, yaw=angle)
            for joint, (x, y, angle), height in zip(
                (PED0_J, PED1_J, BRIDGE_J, TOP_J),
                configuration["supply"],
                (ped_half[2], ped_half[2], bridge_half[2], _TOP_HALF[2]),
                strict=True,
            )
        }
        if not top_present:
            ref[TOP_J] = supply[TOP_J]
        for joint in (BRIDGE_J, TOP_J):
            goal["prestage_reference_poses"][0][joint] = supply[joint]
    return Instance(NAME, int(seed), prompt, goal, ref)


class Evaluator(ReasoningStateEvaluator):
    placement_tolerance_keys = ("xy_tol_m", "top_center_tol_m")
    max_drift_m = _MAX_DRIFT_M

    def object_joints(self) -> tuple[str, ...]:
        return (PED0_J, PED1_J, BRIDGE_J, TOP_J)

    def reset(self, *, nworld: int = 1) -> None:
        super().reset(nworld=nworld)
        self._stage = StageLatch(nworld)

    def _configure(self, goal: dict[str, Any]) -> None:
        self._cells = np.asarray(goal["cells"], dtype=np.float64)
        self._top_present = bool(goal["top_present"])
        self._top_start_xy = np.asarray(goal["top_start_xy"])
        self._top_start_tol = float(goal["top_start_tol_m"])
        self._top_center_tol = float(goal["top_center_tol_m"])
        self._ped_half = np.asarray(goal["ped_half"], dtype=np.float64)
        self._bridge_half = np.asarray(goal["bridge_half"], dtype=np.float64)
        self._top_half = np.asarray(goal["top_half"], dtype=np.float64)
        self._xy_tol = float(goal["xy_tol_m"])
        self._table_z = float(goal["table_top_z"])
        self._support_penetration = np.full((4, 4), _SUPPORT_PEN)
        self._support_penetration[2, :2] = self._support_penetration[:2, 2] = _SUPPORT_GAP + _SUPPORT_PEN

    def _ped_at_cell(self, p, cell) -> bool:
        xy_ok = float(np.linalg.norm(p[:2] - cell)) <= self._xy_tol
        table_ok = bool(
            rests_on_surface(p, self._ped_half, self._table_z, z_gap_max_m=_SUPPORT_GAP, z_pen_max_m=_SUPPORT_PEN)
        )
        return xy_ok and table_ok

    def _cells_filled(self, ped0, ped1) -> bool:
        """Whether one pedestal stands on each cell, in either assignment."""

        direct = self._ped_at_cell(ped0, self._cells[0]) and self._ped_at_cell(ped1, self._cells[1])
        swapped = self._ped_at_cell(ped0, self._cells[1]) and self._ped_at_cell(ped1, self._cells[0])
        return bool(direct or swapped)

    def _bridge_local(self, bridge, point, yaw) -> np.ndarray:
        c, s = np.cos(yaw), np.sin(yaw)
        return (point[:2] - bridge[:2]) @ np.asarray([[c, -s], [s, c]])

    def _bridge_bears_on(self, bridge, ped, yaw) -> bool:
        # Pedestal fully under the bridge footprint (broad bearing), bridge bottom
        # at the pedestal top. The bridge centre spans the gap, so this is a
        # footprint-overlap test, not a centre-over-footprint rest.
        local = self._bridge_local(bridge, ped, yaw)
        x_ok = abs(local[0]) <= (self._bridge_half[0] - self._ped_half[0]) + _SUPPORT_XY_MARGIN
        y_ok = abs(local[1]) <= (self._bridge_half[1] + self._ped_half[1])
        bridge_bottom = bridge[2] - self._bridge_half[2]
        ped_top = ped[2] + self._ped_half[2]
        z_ok = abs(bridge_bottom - ped_top) <= (_SUPPORT_GAP + _SUPPORT_PEN)
        return bool(x_ok and y_ok and z_ok)

    def _score_with_grasps(self, positions, quats, yaws, grasped):
        released = ~grasped.any(axis=1)
        batch = positions.shape[0]
        goal_now = np.zeros(batch, bool)
        shaping = np.zeros(batch)
        stage_now = np.zeros(batch, bool)
        cells_filled = np.zeros(batch, bool)
        final_ok = np.zeros(batch, bool)
        pedestal_progress = np.zeros(batch)
        direct_error = np.linalg.norm(positions[:, :2, :2] - self._cells[None], axis=-1)
        swapped_error = np.linalg.norm(positions[:, :2, :2] - self._cells[None, ::-1], axis=-1)
        pedestal_xy_error = np.where(
            (direct_error.max(axis=1) <= swapped_error.max(axis=1))[:, None], direct_error, swapped_error
        )
        for b in range(batch):
            ped0, ped1, bridge, top = positions[b, 0], positions[b, 1], positions[b, 2], positions[b, 3]
            eligible = self._placement_nonpenetrating(
                positions[b],
                yaws[b],
                np.stack((self._ped_half, self._ped_half, self._bridge_half, self._top_half)),
                z_pen_max_m=self._support_penetration,
                quats=quats[b],
            )
            available = eligible & ~grasped[b]
            at_cell = (
                np.asarray([[self._ped_at_cell(ped, cell) for cell in self._cells] for ped in (ped0, ped1)])
                & available[:2, None]
            )
            pedestal_progress[b] = (
                max(
                    int(at_cell[0, 0]) + int(at_cell[1, 1]),
                    int(at_cell[0, 1]) + int(at_cell[1, 0]),
                )
                / 2
            )
            cells_filled[b] = self._cells_filled(ped0, ped1)
            bridge_on_table = bool(
                rests_on_surface(
                    bridge, self._bridge_half, self._table_z, z_gap_max_m=_SUPPORT_GAP, z_pen_max_m=_SUPPORT_PEN
                )
            )
            # Stage A: pedestals set and released, bridge not yet lifted onto them.
            stage_now[b] = bool(cells_filled[b] and bridge_on_table and released[b] and eligible.all())

            bridge_ok = self._bridge_bears_on(bridge, ped0, yaws[b, 2]) and self._bridge_bears_on(
                bridge, ped1, yaws[b, 2]
            )
            if self._top_present:
                top_local = self._bridge_local(bridge, top, yaws[b, 2])
                top_center_error = np.linalg.norm(top_local) if self._placement_is_tier else abs(top_local[0])
                top_ok = bool(
                    rests_on(
                        top,
                        self._top_half,
                        bridge,
                        self._bridge_half,
                        yaws[b, 2],
                        z_gap_max_m=_SUPPORT_GAP,
                        z_pen_max_m=_SUPPORT_PEN,
                        xy_margin_m=_SUPPORT_XY_MARGIN,
                    )
                    and top_center_error <= self._top_center_tol
                )
            else:
                top_ok = bool(
                    np.linalg.norm(top[:2] - self._top_start_xy) <= self._top_start_tol
                    and rests_on_surface(
                        top, self._top_half, self._table_z, z_gap_max_m=_SUPPORT_GAP, z_pen_max_m=_SUPPORT_PEN
                    )
                )
            final_ok[b] = bool(cells_filled[b] and bridge_ok and top_ok and available.all())
        reached = self._stage.advance(stage_now)
        for b in range(batch):
            goal_now[b] = bool(final_ok[b] and reached[b] and released[b])
            shaping[b] = self._stage.reached[b] * (0.5 * pedestal_progress[b] + 0.5 * float(final_ok[b]))
            if final_ok[b] and self._stage.reached[b] and released[b]:
                shaping[b] = 1.0
        return (
            goal_now,
            shaping,
            {
                "stage_reached": reached.copy(),
                "stage_satisfied_now": stage_now.copy(),
                "pedestal_xy_error_m": pedestal_xy_error,
                "stage_observed": self._stage.reached.copy(),
                "cells_filled": cells_filled,
                "final_castle_ok": final_ok,
            },
        )


class Randomizer(TaskRandomizer):
    SAMPLED_GOAL_KEYS = (
        "cells",
        "build_yaw",
        "top_present",
        "top_start_xy",
        "top_start_tol_m",
        "top_center_tol_m",
        "ped_half",
        "bridge_half",
        "top_half",
        "pedestal_size_mm",
        "bridge_size_mm",
        "piece_colors",
        "xy_tol_m",
        "stage_seconds",
    )
    STEM = STEM
    GENERATOR = staticmethod(instance)
    LOOSE_JOINTS = (PED0_J, PED1_J, BRIDGE_J, TOP_J)

    @staticmethod
    def scene_xml(seed: int = 0, *, configuration: dict | None = None) -> str:
        """Build the seed's scene variant or an exact explicit geometry."""
        if configuration is not None:
            from ora.sim.abc.tasks.reasoning_pnp.group_f.support_order_configuration import scene_xml

            return scene_xml(configuration)
        return build_scene_xml(_scene(scene_geometry(seed)))

    def randomize(self, model, data, seed=None, request=None):
        if request is not None:
            from ora.sim.abc.tasks.reasoning_pnp.group_f.support_order_configuration import apply_configuration

            if not isinstance(request, dict) or set(request) != {"configuration"}:
                raise ValueError("explicit reset request must contain only configuration")
            return apply_configuration(self, model, data, request["configuration"], seed=seed)
        return super().randomize(model, data, seed=seed)

    def prepare_reset(self, *, request=None, randomize=True, seed=None, keep_arm_state=False) -> None:
        """Reject invalid explicit requests before the bound environment resets physics."""
        if request is None:
            return
        if not isinstance(request, dict) or set(request) != {"configuration"}:
            raise ValueError("explicit reset request must contain only configuration")
        if not randomize:
            raise ValueError("an explicit SupportOrder configuration requires randomize=True")
        from ora.sim.abc.tasks.reasoning_pnp.group_f.support_order_configuration import preflight_configuration

        preflight_configuration(self, request["configuration"], seed=seed, keep_arm_state=keep_arm_state)

    def make_instance(self, model: Any, seed: int) -> Instance:
        ped = castle.compiled_half(model, _PED0_B)
        if castle.compiled_half(model, _PED1_B) != ped:
            raise ValueError("support-order pedestals must share one compiled size")
        if castle.compiled_half(model, _TOP_B) != _TOP_HALF:
            raise ValueError(f"support-order top block must compile to {_TOP_HALF}")
        return instance(seed, {"ped_half": ped, "bridge_half": castle.compiled_half(model, _BRIDGE_B)})

    def destination_regions(self, inst: Instance) -> tuple[Region, ...]:
        goal = inst.goal
        return (Region(tuple(goal["build_center"]), tuple(goal["region_half"]), goal["build_yaw"]),)

    def apply_scene(self, model, data, inst: Instance) -> None:
        super().apply_scene(model, data, inst)
        yaw = inst.goal["build_yaw"]
        for name in _CELL_MARKERS:
            model.body_quat[model.body(name).id] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
        for material, color in inst.goal["material_colors"].items():
            model.mat_rgba[model.material(material).id] = COLORS[color]

    def preserved_joints(self, inst: Instance) -> tuple[str, ...]:
        return () if inst.goal["top_present"] else (TOP_J,)

    def finalize_instance(self, inst: Instance, states: dict) -> None:
        super().finalize_instance(inst, states)
        inst.goal["top_start_xy"] = list(states[TOP_J]["pos"][:2])


ENTRY: dict[str, Any] = {
    "name": NAME,
    "stem": STEM,
    "source_spec_id": "081",
    "source_spec_name": "Plan the Support Order",
    "max_chunks": 20,
    "stability_seconds": 0.0,
    "reference_settle_seconds": _REFERENCE_SETTLE_SECONDS,
    "success_definition": (
        "The completed castle (one of the two interchangeable pedestals standing on each white cell, the bridge "
        "bearing fully on both pedestal tops, and, when the seed includes it, the top block resting on the bridge "
        "within 30 mm of its middle) is reached after a recorded stage where both cells held released pedestals "
        "with the bridge still on the table. Everything released."
    ),
    "reward_definition": (
        "Placement v2 sums 0.3 times native remaining-work progress at radial 30/15/5 mm "
        "pedestal and top-center tolerances. "
        "Each precision tier independently records the released-pedestals-before-bridge stage. "
        "Maximum reward is 0.9; coarse completion preserves support, release and optional-cap rules. "
        "Legacy success uses 8 mm pedestal and 15 mm top-center tolerances and is reported separately; "
        "prerequisite history persists after a disturbance, but its reward tracks only currently valid released "
        "pedestals. Final assembly credit requires every contributing piece and support to be released."
    ),
    "simplifications": (
        "Four fixed pieces form a pedestal-before-bridge structure. Stage observations enforce the "
        "ordering. Two visible cells track sampled pedestal targets. The top-required condition "
        "alternates by seed; when unused, the top must remain at its applied reset position within 20 mm."
    ),
    "seed_params": (
        "pedestal spacing; assembly translation and yaw; top-required condition; piece colours; loose supply XY/yaw."
    ),
    "randomization_protocol": {
        "seeds": list(range(20)),
        "topology": "fixed",
        "object_count": "fixed",
        "supply_bounds": list(Randomizer.SUPPLY_BOUNDS),
        "clearance_m": Randomizer.scatter_clearance_m,
        "min_span_xy": list(Randomizer.scatter_min_span),
        "placement": "full-area footprint rejection, applied to data.qpos",
        "varying_axes": [
            "pedestal spacing (1 mm doorway steps)",
            "assembly translation",
            "assembly yaw (up to 29 degrees)",
            "top-required condition",
            "pedestal, bridge and top colours",
            "loose supply XY/yaw",
            "scene variants: pedestal height, bridge length",
        ],
        "fixed_axes": {
            "construction_depth": (
                "The build footprint stays within x 0.465-0.645 m, inside the measured table-height workspace."
            ),
            "count": "The reasoning puzzle uses a fixed physical inventory; optional roles never remove bodies.",
            "scale": "Within one compiled scene the geometry is fixed; sizes vary only between scene variants.",
        },
    },
}
