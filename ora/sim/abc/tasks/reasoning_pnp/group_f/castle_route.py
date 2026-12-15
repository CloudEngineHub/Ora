"""Tower-route geometry, row sampling and route checks shared by Group F construction tasks.

A route is two welded endpoint towers a clear gap apart, bridged by two
identical beams (one centre over each tower, inner ends meeting over the gap)
and a plate resting on both beams across the joint. This module holds the
compiled geometry options, the gaps each geometry can bridge, the rotated and
translated tower-row sampler, the scoring of one world's route, and the scene
application of a sampled route.

``sample_row_pose``, ``compiled_half`` and ``PIECE_PALETTE`` are also used by
tasks that build other assemblies in a sampled row.
"""

from __future__ import annotations

from functools import cache
from itertools import product
from typing import Any

import numpy as np

from ora.sim.abc.tasks.reasoning_pnp._predicates import rests_on
from ora.sim.abc.tasks.reasoning_pnp.group_a.layout import _schedule
from ora.sim.abc.tasks.reasoning_pnp.group_f.common import (
    COLORS,
    SUPPORT_GAP,
    SUPPORT_PEN,
    TABLE_TOP_Z,
    Box,
    Region,
    region_marker,
    support_connected,
)
from ora.sim.abc.tasks.reasoning_pnp.protocol import polygons_overlap

_CX, _CY = 0.555, 0.00

_THICKNESS = 0.015
_PLATE_WIDTH = 0.050
_TOWER_MASS = 0.5

# Full-size candidates in metres; half-extents are exact at the scene builder's
# 0.1 mm resolution, including the fractional 66.4 mm tower span.
TOWER_SPANS = (0.050, 0.052, 0.054, 0.056, 0.058, 0.060, 0.062, 0.064, 0.0664, 0.070)
TOWER_HEIGHTS = (0.030, 0.032, 0.034, 0.036, 0.038, 0.040, 0.042, 0.044, 0.046, 0.050)
BEAM_LENGTHS = (0.120, 0.124, 0.128, 0.132, 0.136, 0.140, 0.144, 0.148, 0.152, 0.160)
BEAM_WIDTHS = (0.040, 0.041, 0.042, 0.043, 0.044, 0.045, 0.046, 0.047, 0.048, 0.050)
PLATE_LENGTHS = (0.060, 0.062, 0.064, 0.066, 0.068, 0.070, 0.072, 0.074, 0.076, 0.080)
DEFAULT_GEOMETRY = {
    "tower_half": (0.030, 0.030, 0.020),
    "beam_half": (0.070, 0.025, _THICKNESS / 2),
    "plate_half": (0.030, _PLATE_WIDTH / 2, _THICKNESS / 2),
}

# Clear tower gaps, 2 mm apart; each compiled geometry keeps the ones its beams
# can bridge with the beam centres over the towers.
CLEAR_GAPS = tuple(mm / 1000 for mm in range(20, 101, 2))
_JOINT_GAP = 0.002  # reference inner-end gap
_OUTER_MARGIN = 0.003  # beam centre inside the tower's outer edge
_TIP_MARGIN = 0.025  # beam centre inside the tower's inner edge, against tipping under the plate
_ROW_YAW_MAX = 0.6  # radians from the robot's left-right axis
_ROW_BOUNDS = (0.465, 0.645, -0.30, 0.30)  # envelope for the whole route footprint
_ROW_CENTER_OFFSET = (0.02, 0.06)  # largest centre offset from the middle of _ROW_BOUNDS
_REGION_MARGIN = (0.005, 0.010)
PIECE_PALETTE = ("red", "green", "blue", "amber", "purple", "cyan", "orange", "pink", "lime", "navy")
COLOR_NAMES = {"slate": "gray"}

_END_GAP_MAX_M = 0.008
_FLAT_TOL_RAD = np.deg2rad(5.0)


def color_name(color: str) -> str:
    """Prompt word for a palette key."""

    return COLOR_NAMES.get(color, color)


def _mm(value: float) -> float:
    return round(float(value), 4)


@cache
def route_geometries() -> list[dict[str, tuple[float, float, float]]]:
    """Every compiled tower/beam/plate combination that bridges at least two gaps."""

    out = []
    for span, height, length, width, plate in product(
        TOWER_SPANS, TOWER_HEIGHTS, BEAM_LENGTHS, BEAM_WIDTHS, PLATE_LENGTHS
    ):
        geometry = {
            "tower_half": (_mm(span / 2), _mm(span / 2), _mm(height / 2)),
            "beam_half": (_mm(length / 2), _mm(width / 2), _THICKNESS / 2),
            "plate_half": (_mm(plate / 2), _PLATE_WIDTH / 2, _THICKNESS / 2),
        }
        if len(valid_gaps(geometry)) >= 2:
            out.append(geometry)
    return out


def valid_gaps(geometry: dict) -> list[float]:
    """Clear tower gaps whose reference keeps each beam centre safely over its tower.

    With the inner ends ``_JOINT_GAP`` apart, a beam centre sits ``L + J/2`` from the
    route centre. It must stay ``_OUTER_MARGIN`` inside the tower's outer edge and
    ``_TIP_MARGIN`` inside its inner edge, where the plate load would tip it.
    """

    tower, beam = geometry["tower_half"][0], geometry["beam_half"][0]
    center = beam + _JOINT_GAP / 2
    low = 2 * (center - 2 * tower + _OUTER_MARGIN)
    high = 2 * (center - _TIP_MARGIN)
    return [gap for gap in CLEAR_GAPS if low - 1e-9 <= gap <= high + 1e-9]


def scene_geometry(seed: int | None = None) -> dict[str, tuple[float, float, float]]:
    """The compiled geometry for scene seed ``seed`` (``None``: the registry scene)."""

    return DEFAULT_GEOMETRY if seed is None else _schedule(seed, route_geometries())


def tower_boxes(stem: str, geometry: dict) -> list[Box]:
    """Two welded slate towers at nominal positions along world Y."""

    tower = geometry["tower_half"]
    names = (f"s30f_{stem}_towerA", f"s30f_{stem}_towerB")
    offset = tower[1] + 0.01
    return [
        Box(name, None, tower, "slate", _TOWER_MASS, (_CX, _CY + sign * offset)) for name, sign in zip(names, (-1, 1))
    ]


def tower_markers(geometry: dict, *, lift: float = 0.0) -> str:
    """Slate pad decals under the two towers."""

    tower = geometry["tower_half"]
    offset = tower[1] + 0.01
    return "".join(
        region_marker(name, (_CX, _CY + sign * offset), tower[:2], "slate", lift=lift)
        for name, sign in (("padA", -1), ("padB", 1))
    )


def compiled_half(model: Any, body: str) -> tuple[float, float, float]:
    """Half-extents of a compiled box body's collision geom, in whole tenths of a millimetre."""

    return tuple(_mm(v) for v in model.geom_size[model.geom(f"{body}_col").id])


def _rotation(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.asarray([[c, -s], [s, c]])


def route_region_half(geometry: dict, gap: float) -> tuple[float, float]:
    """Half-extents, along and across the row, of the route's destination footprint."""

    tower, beam, plate = geometry["tower_half"], geometry["beam_half"], geometry["plate_half"]
    along = max(2 * beam[0] + _JOINT_GAP / 2, tower[0] + gap / 2 + tower[0]) + _REGION_MARGIN[0]
    across = max(tower[1], beam[1], plate[1]) + _REGION_MARGIN[1]
    return (along, across)


def _row_extents(half: tuple[float, float], delta: float) -> tuple[float, float]:
    """World X and Y half-extents of a row rectangle turned ``delta`` from world Y."""

    along, across = half
    s, c = abs(np.sin(delta)), abs(np.cos(delta))
    return along * s + across * c, along * c + across * s


def sample_row_pose(
    half: tuple[float, float], rng: np.random.Generator, *, yaw_max: float = _ROW_YAW_MAX
) -> tuple[np.ndarray, float]:
    """Draw a row centre and direction that keep a row rectangle inside ``_ROW_BOUNDS``.

    The row direction is ``pi/2 + delta``. ``|delta|`` is drawn up to the largest
    turn (at most ``yaw_max``) that keeps the ``half`` (along, across) rectangle in
    bounds, and the centre is drawn from the slack that turn leaves, so the
    footprint is in bounds by construction.

    Args:
        half: Row rectangle half-extents along and across the row.
        rng: Episode generator.
        yaw_max: Largest turn from world Y, in radians.

    Returns:
        The row centre and the row direction's world yaw.
    """

    xmin, xmax, ymin, ymax = _ROW_BOUNDS
    mid = np.asarray([(xmin + xmax) / 2, (ymin + ymax) / 2])
    room = np.asarray([(xmax - xmin) / 2, (ymax - ymin) / 2])
    turns = [d for d in np.linspace(0.0, yaw_max, 61) if np.all(np.asarray(_row_extents(half, d)) <= room)]
    if not turns:
        raise ValueError(f"row rectangle {half} does not fit {_ROW_BOUNDS}")
    delta = float(rng.uniform(-turns[-1], turns[-1]))
    slack = room - np.asarray(_row_extents(half, delta))
    offset_limit = np.minimum(slack, _ROW_CENTER_OFFSET)
    return mid + rng.uniform(-offset_limit, offset_limit), float(np.pi / 2 + delta)


def route_layout(
    geometry: dict,
    gap: float,
    rng: np.random.Generator,
    region_half: tuple[float, float] | None = None,
    *,
    row_pose: tuple[np.ndarray, float] | None = None,
) -> dict[str, Any]:
    """Sample a rotated, translated tower row and resolve the reference route."""

    tower, beam = geometry["tower_half"], geometry["beam_half"]
    s = tower[0] + gap / 2
    c = beam[0] + _JOINT_GAP / 2
    half = route_region_half(geometry, gap) if region_half is None else tuple(region_half)
    center, yaw = sample_row_pose(half, rng) if row_pose is None else row_pose
    axis = np.asarray([np.cos(yaw), np.sin(yaw)])
    tower_top = TABLE_TOP_Z + 2 * tower[2]
    towers = [[*(center - s * axis), TABLE_TOP_Z + tower[2]], [*(center + s * axis), TABLE_TOP_Z + tower[2]]]
    beams = [center - c * axis, center + c * axis]
    return {
        "center": [float(v) for v in center],
        "yaw": float(yaw),
        "tower_positions": [[float(v) for v in p] for p in towers],
        "beam_xy": [[float(v) for v in p] for p in beams],
        "beam_z": tower_top + beam[2],
        "plate_z": tower_top + 2 * beam[2] + geometry["plate_half"][2],
        "region_half": [float(half[0]), float(half[1])],
    }


def sample_route(seed: int, geometry: dict, salt: int) -> dict[str, Any]:
    """Gap (balanced schedule), colours and row pose for one episode seed."""

    gaps = valid_gaps(geometry)
    if not gaps:
        raise ValueError(f"compiled castle geometry {geometry} bridges no clear gap")
    gap = _schedule(seed, gaps)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), salt]))
    beam_color, plate_color = (str(c) for c in rng.choice(PIECE_PALETTE, size=2, replace=False))
    return {"gap": gap, "beam_color": beam_color, "plate_color": plate_color, "rng": rng}


def _geometry_mm(geometry: dict) -> dict[str, list[float]]:
    return {
        f"{key.removesuffix('_half')}_size_mm": [round(2000 * v, 4) for v in geometry[key]]
        for key in ("tower_half", "beam_half", "plate_half")
    }


def route_status(
    positions: np.ndarray,
    quats: np.ndarray,
    yaws: np.ndarray,
    *,
    piece_halves: np.ndarray,
    tower_positions: np.ndarray,
    tower_yaws: np.ndarray,
    tower_half: np.ndarray,
    table_z: float,
    end_gap_max: float,
    flat_tol: float,
    require_opposing_end_normals: bool = True,
) -> dict[str, bool]:
    """Score one world's two beams and plate (rows 0-2) against two fixed towers.

    Returns:
        ``route_connected`` (one supported, table-rooted assembly), ``beams_on_towers``
        (one beam centre over each tower top), ``inner_ends_meet`` (inner end edges
        within ``end_gap_max`` above the clear gap; opposing normals are required
        when ``require_opposing_end_normals`` is true), ``plate_on_both_beams`` and
        ``pieces_flat`` (every piece's broad face down within ``flat_tol``).
    """

    n_tower = tower_positions.shape[0]
    halves = np.concatenate([piece_halves, np.tile(tower_half, (n_tower, 1))], axis=0)
    all_pos = np.concatenate([positions, tower_positions], axis=0)
    all_yaw = np.concatenate([yaws, tower_yaws], axis=0)
    single, supported = support_connected(all_pos, all_yaw, halves, table_z)
    on_tower = rests_on(
        positions[:2, None, :],
        piece_halves[:2, None, :],
        tower_positions[None],
        tower_half,
        tower_yaws[None],
        z_gap_max_m=SUPPORT_GAP,
        z_pen_max_m=SUPPORT_PEN,
        xy_margin_m=-0.0005,
    )
    beams_on_towers = bool((on_tower[0, 0] and on_tower[1, 1]) or (on_tower[0, 1] and on_tower[1, 0]))
    flat = bool(np.all(np.abs(1.0 - 2.0 * (quats[:, 1] ** 2 + quats[:, 2] ** 2)) >= np.cos(flat_tol)))
    return {
        "route_connected": bool(single and supported),
        "beams_on_towers": beams_on_towers,
        "inner_ends_meet": _inner_ends_meet(
            positions,
            yaws,
            piece_halves,
            tower_positions,
            tower_yaws,
            tower_half,
            end_gap_max,
            require_opposing_end_normals=require_opposing_end_normals,
        ),
        "plate_on_both_beams": _plate_on_both_beams(positions, yaws, piece_halves),
        "pieces_flat": flat,
    }


def _inner_ends_meet(
    positions,
    yaws,
    piece_halves,
    tower_positions,
    tower_yaws,
    tower_half,
    end_gap_max,
    *,
    require_opposing_end_normals=True,
) -> bool:
    """Require inner end-edge proximity above the clear tower gap."""

    axis = tower_positions[1, :2] - tower_positions[0, :2]
    axis = axis / np.linalg.norm(axis)
    order = np.argsort(positions[:2, :2] @ axis)
    centers, faces, normals = [], [], []
    for index, inward in zip(order, (axis, -axis), strict=True):
        along = np.asarray([np.cos(yaws[index]), np.sin(yaws[index])])
        across = np.asarray([-along[1], along[0]])
        end_sign = 1.0 if along @ inward >= 0 else -1.0
        normals.append(end_sign * along)
        center = positions[index, :2] + end_sign * piece_halves[index, 0] * along
        centers.append(center)
        faces.append(center + np.asarray([[-1.0], [1.0]]) * piece_halves[index, 1] * across)
    if require_opposing_end_normals and normals[0] @ normals[1] >= 0:
        return False
    distances = []
    for points, segment in ((faces[0], faces[1]), (faces[1], faces[0])):
        edge = segment[1] - segment[0]
        fraction = np.clip((points - segment[0]) @ edge / (edge @ edge), 0.0, 1.0)
        closest = segment[0] + fraction[:, None] * edge
        distances.extend(np.linalg.norm(points - closest, axis=1))
    joint_center = np.mean(centers, axis=0) @ axis
    extents = [np.abs(_rotation(yaw).T @ axis) @ tower_half[:2] for yaw in tower_yaws]
    gap_start = tower_positions[0, :2] @ axis + extents[0]
    gap_end = tower_positions[1, :2] @ axis - extents[1]
    return bool(min(distances) <= end_gap_max and gap_start <= joint_center <= gap_end)


def _plate_on_both_beams(positions, yaws, piece_halves) -> bool:
    plate = Region(tuple(positions[2, :2]), tuple(piece_halves[2, :2]), float(yaws[2])).vertices()
    plate_bottom = positions[2, 2] - piece_halves[2, 2]
    for index in range(2):
        gap = plate_bottom - positions[index, 2] - piece_halves[index, 2]
        beam = Region(tuple(positions[index, :2]), tuple(piece_halves[index, :2]), float(yaws[index])).vertices()
        if not -SUPPORT_PEN <= gap <= SUPPORT_GAP or not polygons_overlap(plate, beam):
            return False
    return True


def apply_route_scene(model: Any, goal: dict[str, Any]) -> None:
    """Pose the welded towers and decals and recolour the named pieces."""

    for name, pos, yaw in zip(goal["tower_bodies"], goal["tower_positions"], goal["tower_yaws"], strict=True):
        body = model.body(name).id
        model.body_pos[body] = pos
        model.body_quat[body] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
    for name, yaw in goal["marker_yaws"].items():
        model.body_quat[model.body(name).id] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
    for material, color in goal["material_colors"].items():
        model.mat_rgba[model.material(material).id] = COLORS[color]
