"""Color roles, marker poses, footprint predicates, and full-area arithmetic layouts."""

from __future__ import annotations

import re
from collections.abc import Sequence
from itertools import combinations
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

# Shared mechanics and construction palette.
# Generic randomizer applies a fixed free-joint pool, certifies each distinct
# sampled reference, and stamps the prompt and goal into metadata.
from ora.sim.abc.tasks.reasoning_pnp._common import (
    FINGER_JOINTS,
    TABLE_TOP_Z,
    ConstructionRandomizer,
    GroupTask,
    ReasoningStateEvaluator,
    StageLatch,
    SuccessTracker,
    certify_structure,
    free_joint_adr,
    scalar_joint_adr,
)
from ora.sim.abc.tasks.reasoning_pnp.group_a.common import COLORS as CONSTRUCTION_COLORS
from ora.sim.abc.tasks.reasoning_pnp.group_a.layout import (
    Box,
    Instance,
    SceneDef,
    z_on_table,
)

__all__ = [
    "COLORS",
    "FINGER_JOINTS",
    "TABLE_TOP_Z",
    "SuccessTracker",
    "GroupTask",
    "ReasoningStateEvaluator",
    "certify_structure",
    "free_joint_adr",
    "scalar_joint_adr",
    "Box",
    "Instance",
    "SceneDef",
    "ScatterRandomizer",
    "z_on_table",
    "SUPPLY_BOUNDS",
    "finish_instance",
    "sample_center",
    "scene_path",
    "pose",
    "long_axis_yaw",
    "region_marker",
    "lane_marker",
    "line_marker",
    "marker_body",
    "line_marker_body",
    "reposition_marker",
    "fully_inside_rect",
    "fully_outside_rect",
    "on_table",
    "flat_on_table",
    "StageLatch",
]

COLORS = {
    **CONSTRUCTION_COLORS,
    "cyan": (0.1, 0.75, 0.85, 1.0),
    "orange": (0.95, 0.40, 0.08, 1.0),
    "pink": (0.95, 0.35, 0.65, 1.0),
    "white": (0.92, 0.92, 0.92, 1.0),
    "black": (0.08, 0.08, 0.08, 1.0),
}
# Colors the cyclic recoloring in ``finish_instance`` walks.
CYCLE_COLORS = tuple(COLORS)
# Item-only colors, reachable only through an explicit ``palette`` such as ``WIDE_ITEM_PALETTE``.
COLORS.update(
    {
        "yellow": (0.95, 0.85, 0.10, 1.0),
        "brown": (0.45, 0.27, 0.12, 1.0),
        "teal": (0.04, 0.50, 0.47, 1.0),
        "magenta": (0.85, 0.08, 0.80, 1.0),
        "lavender": (0.69, 0.60, 0.90, 1.0),
    }
)
# Target footprints and full-area supplies use the same declared envelope.
SUPPLY_BOUNDS = (0.40, 0.65, -0.42, 0.42)

# Colors for pieces identified by color alone. Slate and white are left out
# because they nearly match the slate, graphite and ivory table styles.
ITEM_PALETTE = (
    "red",
    "blue",
    "cyan",
    "amber",
    "orange",
    "purple",
    "pink",
    "black",
    "lime",
    "navy",
    "brown",
    "teal",
    "magenta",
    "lavender",
)
# Larger palette for tasks that need six look-alike-free item colors.
WIDE_ITEM_PALETTE = (*ITEM_PALETTE, "yellow")
# Color pairs that are hard to tell apart in the camera images.
LOOK_ALIKE_PAIRS = frozenset(
    frozenset(pair)
    for pair in (
        ("amber", "orange"),
        ("blue", "cyan"),
        ("pink", "purple"),
        ("pink", "red"),
        ("slate", "white"),
        ("amber", "yellow"),
        ("brown", "orange"),
        ("purple", "magenta"),
        ("purple", "lavender"),
        ("blue", "navy"),
        ("cyan", "teal"),
    )
)


def looks_alike(first: str, second: str) -> bool:
    """Whether two named colors are hard to tell apart in the camera images."""
    return frozenset((first, second)) in LOOK_ALIKE_PAIRS


def item_color_sets(
    count: int, *, exclude: Sequence[str], palette: Sequence[str] = ITEM_PALETTE
) -> list[tuple[str, ...]]:
    """Every ``count``-color subset of ``palette`` without a look-alike pair.

    Args:
        count: Number of colors per set.
        exclude: Colors already used for something else (for example a marker);
            these and their look-alikes are left out.
        palette: Candidate colors.

    Returns:
        The valid color sets in palette order.
    """
    allowed = [c for c in palette if all(c != e and not looks_alike(c, e) for e in exclude)]
    return [s for s in combinations(allowed, count) if not any(looks_alike(a, b) for a, b in combinations(s, 2))]


def sample_item_colors(
    seed: int,
    roles: Sequence[str],
    *,
    exclude: Sequence[str],
    salt: int,
    palette: Sequence[str] = ITEM_PALETTE,
) -> dict[str, str]:
    """Draw one look-alike-free color per role, independently of every other seeded attribute.

    A color set is drawn uniformly from ``item_color_sets`` and assigned to the
    roles in a random order.

    Args:
        seed: Episode seed.
        roles: Role names to color (the scene's material color names).
        exclude: Colors (and, through ``LOOK_ALIKE_PAIRS``, their look-alikes) no role may take.
        salt: Task-specific stream id.
        palette: Candidate colors.

    Returns:
        Mapping from role to color name.

    Raises:
        ValueError: If no look-alike-free set of the required size exists.
    """
    sets = item_color_sets(len(roles), exclude=exclude, palette=palette)
    if not sets:
        raise ValueError(f"no look-alike-free set of {len(roles)} colors excluding {list(exclude)}")
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(salt)]))
    chosen = sets[int(rng.integers(len(sets)))]
    order = rng.permutation(len(roles))
    return {role: chosen[int(i)] for role, i in zip(roles, order, strict=True)}


def finish_instance(
    inst: Instance,
    scene: SceneDef,
    *,
    regions: Sequence[tuple[tuple[float, float], tuple[float, float]]],
    marker_colors: Sequence[str],
    color_fields: Sequence[str] = (),
    color_assignment: dict[str, str] | None = None,
) -> Instance:
    """Bind sampled color roles, visible marker poses, and the scatter declaration.

    Args:
        inst: Instance whose prompt and goal name the scene's authored colors.
        scene: Scene whose boxes define the authored color classes.
        regions: Destination footprints excluded from supply scatter.
        marker_colors: Region and line colors that no object may take.
        color_fields: Goal fields listing authored colors to remap.
        color_assignment: Optional explicit authored-to-displayed color map. When
            omitted, every class shifts cyclically through the palette by the seed.
    """
    classes = tuple(dict.fromkeys(box.color for box in scene.boxes))
    palette = tuple(dict.fromkeys((*classes, *CYCLE_COLORS)))
    palette = tuple(color for color in palette if color not in marker_colors)
    if any(color not in palette for color in classes):
        raise ValueError("object colors must exclude marker colors")
    if color_assignment is None:
        mapping = {color: palette[(palette.index(color) + inst.seed) % len(palette)] for color in classes}
    else:
        mapping = dict(color_assignment)
        palette = tuple(color for color in COLORS if color not in marker_colors)
        if set(mapping) != set(classes) or any(color not in palette for color in mapping.values()):
            raise ValueError("color assignment must map every class to a non-marker palette color")
        if len(set(mapping.values())) != len(mapping):
            raise ValueError("color assignment must keep classes distinguishable")
    color_pattern = re.compile(r"\b(?:" + "|".join(re.escape(c) for c in classes) + r")\b")
    prompt = color_pattern.sub(lambda match: mapping[match.group()], inst.prompt)
    goal = dict(inst.goal)
    for field in color_fields:
        goal[field] = [mapping[color] for color in goal[field]]
    goal["marker_colors"] = list(marker_colors)
    goal["color_palette"] = list(palette)
    goal["object_colors"] = {box.joint: mapping[box.color] for box in scene.boxes}
    goal["material_colors"] = {f"s30d_{color}": mapped for color, mapped in mapping.items()}
    goal["marker_bodies"] = {
        name: [float(xy[0]), float(xy[1]), TABLE_TOP_Z + 0.001] for name, xy in goal["marker_layout"].items()
    }
    goal["scatter_regions"] = [{"center_xy": list(center), "half_xy": list(half)} for center, half in regions]
    goal["scatter_bounds"] = list(SUPPLY_BOUNDS)
    goal["sampled_attributes"] = {
        key: value
        for key, value in goal.items()
        if key
        not in {"material_colors", "marker_bodies", "prestage_reference_poses", "scatter_regions", "scatter_bounds"}
    }
    return Instance(inst.task_name, inst.seed, prompt, goal, inst.reference_poses)


def sample_center(
    seed: int,
    nominal: tuple[float, float],
    half: tuple[float, float],
    *,
    y_range: tuple[float, float],
    salt: int,
) -> tuple[float, float]:
    """Sample a whole-region pose inside the declared footprint envelope."""
    if seed == 0:
        return nominal
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), salt]))
    return (
        float(rng.uniform(SUPPLY_BOUNDS[0] + half[0], SUPPLY_BOUNDS[1] - half[0])),
        float(rng.uniform(*y_range)),
    )


# Largest tilt away from a quarter turn for a rotated region.
REGION_MAX_TILT_RAD = float(np.deg2rad(20.0))


def compiled_marker_half(model: Any, geom_name: str) -> tuple[float, float]:
    """Half-extents of a compiled marker geom, in whole millimetres expressed in metres."""
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
    if gid < 0:
        raise ValueError(f"marker geom {geom_name!r} missing from scene")
    hx, hy = model.geom_size[gid, :2]
    return (round(float(hx) * 1000) / 1000, round(float(hy) * 1000) / 1000)


def sample_marker_half(
    seed: int, nominal: tuple[float, float], *, x_mm: tuple[int, int], y_mm: tuple[int, int], salt: int
) -> tuple[float, float]:
    """Scene-variant region half-extents in whole millimetres; scene seed 0 keeps ``nominal``.

    Args:
        seed: Scene seed.
        nominal: Registry-scene half-extents.
        x_mm: Inclusive range of the long half-extent in millimetres.
        y_mm: Inclusive range of the short half-extent in millimetres.
        salt: Task-specific stream id.

    Returns:
        Half-extents in metres.
    """
    if seed == 0:
        return nominal
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(salt)]))
    return (int(rng.integers(x_mm[0], x_mm[1] + 1)) / 1000, int(rng.integers(y_mm[0], y_mm[1] + 1)) / 1000)


def rotated_half(half: Sequence[float], yaw: float) -> tuple[float, float]:
    """World-axis half-extents of the bounding box of a rectangle turned by ``yaw``."""
    cosine, sine = abs(float(np.cos(yaw))), abs(float(np.sin(yaw)))
    return (half[0] * cosine + half[1] * sine, half[0] * sine + half[1] * cosine)


def sample_region_pose(
    seed: int,
    nominal: tuple[float, float],
    half: tuple[float, float],
    *,
    y_range: tuple[float, float],
    salt: int,
) -> tuple[tuple[float, float], float]:
    """Sample a region's centre and yaw inside the declared footprint envelope.

    Seed 0 keeps the nominal pose. Other seeds lay the region either along x
    (yaw 0, centre as ``sample_center``) or across it (a quarter turn tilted by
    up to ``REGION_MAX_TILT_RAD``, limited so the turned region still fits the
    envelope's x extent), with equal probability. A crossing region keeps its
    lowest edge at or above the lowest edge an along-x region can take.

    Args:
        seed: Episode seed.
        nominal: Seed-0 centre.
        half: Region half-extents along its own axes; ``half[0]`` is the long side.
        y_range: Centre y range for a region laid along x.
        salt: Task-specific stream id.

    Returns:
        ``((x, y), yaw)``.

    Raises:
        ValueError: If a quarter-turned region does not fit the envelope.
    """
    if seed == 0:
        return nominal, 0.0
    xmin, xmax, _, ymax = SUPPLY_BOUNDS
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), salt]))
    if not bool(rng.integers(2)):
        center = (float(rng.uniform(xmin + half[0], xmax - half[0])), float(rng.uniform(*y_range)))
        return center, 0.0
    room = (xmax - xmin) / 2.0
    tilts = [t for t in np.linspace(0.0, REGION_MAX_TILT_RAD, 41) if rotated_half(half, np.pi / 2 + t)[0] <= room]
    if not tilts:
        raise ValueError(f"region {half} does not fit the envelope across x")
    yaw = float(np.pi / 2 + rng.uniform(-tilts[-1], tilts[-1]))
    bx, by = rotated_half(half, yaw)
    floor = y_range[0] - half[1]
    center = (float(rng.uniform(xmin + bx, xmax - bx)), float(rng.uniform(floor + by, ymax - by)))
    return center, yaw


def region_slots(
    center: Sequence[float], yaw: float, offsets: Sequence[tuple[float, float]]
) -> list[tuple[float, float]]:
    """World XY of slot ``offsets`` given in a region's own frame."""
    cosine, sine = float(np.cos(yaw)), float(np.sin(yaw))
    return [(center[0] + dx * cosine - dy * sine, center[1] + dx * sine + dy * cosine) for dx, dy in offsets]


class ScatterRandomizer(ConstructionRandomizer):
    """Apply sampled clues and scatter every loose object over the feasible area."""

    def supply_bounds(self, inst: Instance) -> tuple[float, float, float, float]:
        return tuple(inst.goal["scatter_bounds"])

    def loose_joints(self, inst: Instance) -> tuple[str, ...]:
        return tuple(inst.goal["object_colors"])

    def destination_regions(self, inst: Instance):
        from ora.sim.abc.tasks.reasoning_pnp.protocol import Region

        return tuple(Region(**region) for region in inst.goal["scatter_regions"])

    def apply_scene(self, model: mujoco.MjModel, data: mujoco.MjData, inst: Instance) -> None:
        super().apply_scene(model, data, inst)
        for material, color in inst.goal["material_colors"].items():
            mid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, material)
            if mid < 0:
                raise ValueError(f"material {material!r} missing from scene")
            model.mat_rgba[mid] = COLORS[color]


class RotatedRegionRandomizer(ScatterRandomizer):
    """Scatter randomizer that also turns welded markers to ``goal["marker_yaws"]``.

    Every reset writes every listed marker's orientation, so a yaw from an
    earlier seed never carries over.
    """

    def apply_scene(self, model: mujoco.MjModel, data: mujoco.MjData, inst: Instance) -> None:
        super().apply_scene(model, data, inst)
        for body_name, yaw in inst.goal["marker_yaws"].items():
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            if bid < 0:
                raise ValueError(f"marker body {body_name!r} missing from scene")
            model.body_quat[bid] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]


_MODELS_DIR = Path(__file__).resolve().parents[1] / "models"

# Shared support/containment tolerances (metres) for every reasoning_pnp_d task.
SUPPORT_GAP = 0.010
SUPPORT_PEN = 0.006
# Boundary-ambiguity band: an object whose footprint is neither fully inside a
# region (margin inside) nor fully outside (margin outside) is "straddling" and
# counts for neither — so boundary-gaming cannot satisfy a membership predicate.
BOUNDARY_BAND = 0.005
# Height of line decals above region decals, so overlapping decals do not flicker.
LINE_LIFT_M = 0.001


def scene_path(stem: str) -> Path:
    """Absolute path to a group scene XML (``yam_reasoning_pnp_d_<stem>_scene.xml``)."""

    return _MODELS_DIR / f"yam_reasoning_pnp_d_{stem}_scene.xml"


def pose(x: float, y: float, z: float, *, yaw: float = 0.0) -> dict[str, list[float]]:
    """Reference pose at ``(x, y, z)`` with the requested planar orientation."""

    return {"pos": [float(x), float(y), float(z)], "quat": [float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))]}


# ---------------------------------------------------------------------------
# Visual marker decals (visual-only; never read by scoring)
# ---------------------------------------------------------------------------


def long_axis_yaw(yaw: np.ndarray) -> np.ndarray:
    """Angle of an undirected bar axis in longitudinal-Y/transverse-X coordinates."""
    relative = np.pi / 2 - yaw
    return 0.5 * np.arctan2(np.sin(2 * relative), np.cos(2 * relative))


def region_marker(name: str, xy: tuple[float, float], half_xy: tuple[float, float], color: str) -> str:
    """A thin rectangular floor decal marking a region (answer/delivery/lane)."""

    return marker_body(name, xy, half_xy, color)


def lane_marker(name: str, xy: tuple[float, float], half_xy: tuple[float, float], color: str) -> str:
    """Alias of ``region_marker`` for lane geometry (semantics differ, shape same)."""

    return region_marker(name, xy, half_xy, color)


def line_marker(name: str, xy: tuple[float, float], *, along: str, length: float, color: str = "slate") -> str:
    """A thin start/end line decal, oriented ``along`` the ``x`` or ``y`` axis."""

    r, g, b, _ = COLORS[color]
    if along == "x":
        hx, hy = length / 2.0, 0.003
    else:
        hx, hy = 0.003, length / 2.0
    return (
        f'    <geom name="s30d_ln_{name}" type="box" '
        f'pos="{xy[0]:.4f} {xy[1]:.4f} {TABLE_TOP_Z + 0.001 + LINE_LIFT_M:.4f}" '
        f'size="{hx:.4f} {hy:.4f} 0.001" contype="0" conaffinity="0" '
        f'rgba="{r:.3f} {g:.3f} {b:.3f} 1.0"/>\n'
    )


# ---------------------------------------------------------------------------
# Repositionable visual markers (welded bodies -> no free joint -> fixed nq)
# ---------------------------------------------------------------------------
#
# Welded visual marker bodies expose per-seed poses without adding free joints.


def marker_body(
    name: str, xy: tuple[float, float], half_xy: tuple[float, float], color: str, *, alpha: float = 1.0
) -> str:
    """A repositionable, opaque rectangular region marker as a welded (jointless) body."""

    r, g, b, _ = COLORS[color]
    return (
        f'    <body name="s30d_mk_{name}" pos="{xy[0]:.4f} {xy[1]:.4f} {TABLE_TOP_Z + 0.001:.4f}">\n'
        f'      <geom name="s30d_mk_{name}_g" type="box" size="{half_xy[0]:.4f} {half_xy[1]:.4f} 0.001" '
        f'contype="0" conaffinity="0" rgba="{r:.3f} {g:.3f} {b:.3f} {alpha:.3f}"/>\n'
        f"    </body>\n"
    )


def line_marker_body(name: str, xy: tuple[float, float], *, along: str, length: float, color: str = "slate") -> str:
    """A repositionable, opaque thin start/end line as a welded (jointless) body.

    The line geom sits ``LINE_LIFT_M`` above its body, so a line drawn across a
    region marker at the same body height renders on top of it without
    depth flicker. The body itself keeps the shared marker height, so per-seed
    ``marker_bodies`` poses apply to lines and regions alike.
    """

    r, g, b, _ = COLORS[color]
    if along == "x":
        hx, hy = length / 2.0, 0.003
    else:
        hx, hy = 0.003, length / 2.0
    return (
        f'    <body name="s30d_ln_{name}" pos="{xy[0]:.4f} {xy[1]:.4f} {TABLE_TOP_Z + 0.001:.4f}">\n'
        f'      <geom name="s30d_ln_{name}_g" type="box" pos="0 0 {LINE_LIFT_M:.4f}" '
        f'size="{hx:.4f} {hy:.4f} 0.001" '
        f'contype="0" conaffinity="0" rgba="{r:.3f} {g:.3f} {b:.3f} 1.000"/>\n'
        f"    </body>\n"
    )


def reposition_marker(model: Any, body_name: str, xy: tuple[float, float]) -> None:
    """Move a welded marker body's world XY (its table-surface z is preserved)."""

    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if bid < 0:
        raise ValueError(f"marker body {body_name!r} missing from scene")
    model.body_pos[bid, 0] = float(xy[0])
    model.body_pos[bid, 1] = float(xy[1])


# ---------------------------------------------------------------------------
# Region membership + support (pure qpos geometry)
# ---------------------------------------------------------------------------


def fully_inside_rect(
    xy: np.ndarray,
    object_half_xy: float | Sequence[float],
    center: np.ndarray,
    half_xy: np.ndarray,
    *,
    band: float | Sequence[float] = BOUNDARY_BAND,
    yaw: np.ndarray | float = 0.0,
) -> np.ndarray:
    """Whether a yaw-rotated object footprint lies wholly inside a rectangle.

    Requires the object's rotated full footprint to be inside
    the region shrunk by ``band`` on every side, so a boundary-straddling object is
    not counted as inside.

    Args:
        xy: Object centre ``(..., 2)`` in world XY.
        object_half_xy: Object footprint half-extents, or one value for a square.
        center: Region centre ``(2,)``.
        half_xy: Region half-extents ``(2,)``.
        band: Boundary slack subtracted from the region, scalar or per axis.
        yaw: Planar object orientation in radians.

    Returns:
        Boolean array over the leading batch dims.
    """

    d = np.abs(np.asarray(xy, dtype=np.float64) - np.asarray(center, dtype=np.float64))
    hx, hy = np.broadcast_to(np.asarray(object_half_xy, dtype=np.float64), (2,))
    cosine, sine = np.abs(np.cos(yaw)), np.abs(np.sin(yaw))
    extent = np.stack((hx * cosine + hy * sine, hx * sine + hy * cosine), axis=-1)
    limit = np.asarray(half_xy, dtype=np.float64) - extent - np.asarray(band)
    return np.all(d <= limit, axis=-1)


def fully_outside_rect(
    xy: np.ndarray,
    object_half_xy: float | Sequence[float],
    center: np.ndarray,
    half_xy: np.ndarray,
    *,
    band: float = BOUNDARY_BAND,
    yaw: np.ndarray | float = 0.0,
) -> np.ndarray:
    """Separate two rectangular footprints using their four edge normals."""

    offset = np.asarray(xy, dtype=np.float64) - np.asarray(center, dtype=np.float64)
    region_half = np.asarray(half_xy, dtype=np.float64) + float(band)
    hx, hy = np.broadcast_to(np.asarray(object_half_xy, dtype=np.float64), (2,))
    cosine, sine = np.cos(yaw), np.sin(yaw)
    extent = np.stack((hx * np.abs(cosine) + hy * np.abs(sine), hx * np.abs(sine) + hy * np.abs(cosine)), axis=-1)
    world_separated = np.any(np.abs(offset) >= region_half + extent, axis=-1)
    local_x = np.abs(offset[..., 0] * cosine + offset[..., 1] * sine)
    local_y = np.abs(-offset[..., 0] * sine + offset[..., 1] * cosine)
    projected_x = region_half[0] * np.abs(cosine) + region_half[1] * np.abs(sine)
    projected_y = region_half[0] * np.abs(sine) + region_half[1] * np.abs(cosine)
    return world_separated | (local_x >= projected_x + hx) | (local_y >= projected_y + hy)


def region_membership(
    xy: np.ndarray,
    object_half_xy: float | Sequence[float],
    center: Sequence[float],
    half_xy: Sequence[float],
    *,
    region_yaw: float,
    yaw: np.ndarray | float,
    band: float = BOUNDARY_BAND,
) -> tuple[np.ndarray, np.ndarray]:
    """Classify object footprints as wholly inside or wholly outside a rotated rectangle.

    Positions and yaws are expressed in the region's own frame before applying
    ``fully_inside_rect`` and ``fully_outside_rect``.

    Args:
        xy: Object centres ``(..., 2)`` in world XY.
        object_half_xy: Object footprint half-extents, or one value for a square.
        center: Region centre ``(2,)`` in world XY.
        half_xy: Region half-extents ``(2,)`` along the region's own axes.
        region_yaw: Region orientation about world z, in radians.
        yaw: Planar object orientations in radians.
        band: Boundary slack, as in ``fully_inside_rect``.

    Returns:
        ``(inside, outside)`` boolean arrays over the leading batch dims.
    """

    cosine, sine = np.cos(region_yaw), np.sin(region_yaw)
    offset = np.asarray(xy, dtype=np.float64) - np.asarray(center, dtype=np.float64)
    local = np.stack(
        (offset[..., 0] * cosine + offset[..., 1] * sine, -offset[..., 0] * sine + offset[..., 1] * cosine), axis=-1
    )
    local_yaw = np.asarray(yaw, dtype=np.float64) - region_yaw
    origin = np.zeros(2)
    inside = fully_inside_rect(local, object_half_xy, origin, half_xy, band=band, yaw=local_yaw)
    outside = fully_outside_rect(local, object_half_xy, origin, half_xy, band=band, yaw=local_yaw)
    return inside, outside


def on_table(z: np.ndarray, half_z: float, table_z: float, *, tol: float = SUPPORT_GAP) -> np.ndarray:
    """Whether a body's bottom face sits on the table (not stacked/floating)."""

    bottom = np.asarray(z, dtype=np.float64) - float(half_z)
    gap = bottom - float(table_z)
    return (gap <= tol) & (gap >= -SUPPORT_PEN)


def flat_on_table(
    z: np.ndarray, quats: np.ndarray, half_z: float, table_z: float, *, max_tilt_rad: float
) -> np.ndarray:
    """Require table support and either broad face parallel to the table."""
    z_axis_vertical = 1.0 - 2.0 * (quats[..., 1] ** 2 + quats[..., 2] ** 2)
    flat = np.abs(z_axis_vertical) >= np.cos(max_tilt_rad)
    return on_table(z, half_z, table_z) & flat
