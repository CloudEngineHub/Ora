"""Counting-task constants, scene paths, and tabletop geometry for group C."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ora.sim.abc.tasks.reasoning_pnp._common import TABLE_TOP_Z

_MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


# Named RGBA colours used across the group's scenes (alpha = 1). Chosen to read
# clearly apart under the software renderer and the deployed cameras.
COLORS: dict[str, tuple[float, float, float, float]] = {
    "red": (0.82, 0.18, 0.18, 1.0),
    "blue": (0.20, 0.42, 0.85, 1.0),
    "yellow": (0.93, 0.80, 0.16, 1.0),
    "purple": (0.60, 0.22, 0.82, 1.0),
    "white": (0.92, 0.92, 0.92, 1.0),
    "pink": (0.95, 0.38, 0.66, 1.0),
    "cyan": (0.16, 0.82, 0.86, 1.0),
    "navy": (0.08, 0.16, 0.36, 1.0),
    "brown": (0.40, 0.22, 0.08, 1.0),
    "black": (0.05, 0.05, 0.06, 1.0),
    "lavender": (0.69, 0.62, 0.95, 1.0),
    "neutral": (0.72, 0.72, 0.74, 1.0),  # identity-free cube
    "distractor": (0.40, 0.40, 0.42, 1.0),  # visible cube that remains untouched
}

COUNTING_COLORS = ("white", "pink", "purple", "cyan", "red", "yellow", "navy", "brown", "black", "lavender")
CUBE_PALETTE = ("red", "blue", "yellow", "purple", "pink", "cyan", "white", "navy", "brown", "black", "lavender")
TEN_FRAME_COLORS = COUNTING_COLORS

# Default physical gates shared by the counting tasks.
CUBE_HALF_M = 0.019  # 38 mm cube -> 19 mm half-extent
REFERENCE_SETTLE_SECONDS = 0.5
MAX_DRIFT_M = 0.004
# Resting-contact tolerances (metres): a face sitting on the table/another face.
Z_GAP_MAX_M = 0.010
Z_PEN_MAX_M = 0.006
UPRIGHT_COS_TOL = 0.966  # cos(15 deg): body +z within 15 deg of world +z


def scene_path(stem: str) -> Path:
    """Absolute path to a group scene XML (``yam_reasoning_pnp_c_<stem>_scene.xml``)."""

    return _MODELS_DIR / f"yam_reasoning_pnp_c_{stem}_scene.xml"


# ---------------------------------------------------------------------------
# Pose-only geometric predicates (batched over a leading axis where noted).
# ---------------------------------------------------------------------------


def footprint_corners(center_xy: np.ndarray, half_xy: tuple[float, float], yaw: float) -> np.ndarray:
    """Return the four XY corners of a yaw-rotated rectangular footprint.

    Args:
        center_xy: ``(2,)`` footprint centre.
        half_xy: ``(hx, hy)`` half-extents in metres.
        yaw: Footprint yaw in radians.

    Returns:
        ``(4, 2)`` corner coordinates.
    """

    hx, hy = half_xy
    local = np.array([[+hx, +hy], [+hx, -hy], [-hx, +hy], [-hx, -hy]], dtype=np.float64)
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return np.asarray(center_xy, dtype=np.float64)[None, :] + local @ rot.T


def footprint_aabb(center_xy: np.ndarray, half_xy: tuple[float, float], yaw: float) -> np.ndarray:
    """Return the axis-aligned bounding box ``[x_lo, y_lo, x_hi, y_hi]`` of a footprint."""

    corners = footprint_corners(center_xy, half_xy, yaw)
    return np.array(
        [corners[:, 0].min(), corners[:, 1].min(), corners[:, 0].max(), corners[:, 1].max()],
        dtype=np.float64,
    )


def footprint_in_rect(
    center_xy: np.ndarray,
    half_xy: tuple[float, float],
    yaw: float,
    rect: tuple[float, float, float, float],
    *,
    clearance_m: float,
) -> bool:
    """Whether a footprint lies **fully** inside an axis-aligned rect with clearance.

    For an axis-aligned rect, every rotated corner lies inside iff the footprint's
    axis-aligned bounding box lies inside, so the AABB test is exact.

    Args:
        center_xy: ``(2,)`` footprint centre.
        half_xy: ``(hx, hy)`` half-extents.
        yaw: Footprint yaw in radians.
        rect: ``(x_lo, x_hi, y_lo, y_hi)`` region bounds.
        clearance_m: Positive margin shrinking the region on every side.

    Returns:
        ``True`` iff the whole footprint is inside the shrunk region.
    """

    x_lo, x_hi, y_lo, y_hi = rect
    ax_lo, ay_lo, ax_hi, ay_hi = footprint_aabb(center_xy, half_xy, yaw)
    return bool(
        ax_lo >= x_lo + clearance_m
        and ax_hi <= x_hi - clearance_m
        and ay_lo >= y_lo + clearance_m
        and ay_hi <= y_hi - clearance_m
    )


def footprint_overlaps_rect(
    center_xy: np.ndarray,
    half_xy: tuple[float, float],
    yaw: float,
    rect: tuple[float, float, float, float],
) -> bool:
    """Whether a rotated footprint intersects an axis-aligned rect at all (touching counts).

    Uses the separating-axis test on the rect's two axes and the footprint's two
    axes, so a rotated footprint whose bounding box merely clips a rect corner is
    not counted as overlapping.
    """

    x_lo, x_hi, y_lo, y_hi = rect
    corners = footprint_corners(center_xy, half_xy, yaw)
    rect_corners = np.array([[x_lo, y_lo], [x_lo, y_hi], [x_hi, y_lo], [x_hi, y_hi]], dtype=np.float64)
    axes = (np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([np.cos(yaw), np.sin(yaw)]))
    axes = (*axes, np.array([-np.sin(yaw), np.cos(yaw)]))
    for axis in axes:
        a, b = corners @ axis, rect_corners @ axis
        if a.max() < b.min() or b.max() < a.min():
            return False
    return True


def on_mark(center_xy: np.ndarray, mark_xy: tuple[float, float], *, tol_m: float) -> bool:
    """Whether a footprint centre is within ``tol_m`` of a placement mark."""

    d = np.asarray(center_xy, dtype=np.float64) - np.asarray(mark_xy, dtype=np.float64)
    return bool(float(np.hypot(d[0], d[1])) <= tol_m)


def is_upright(quat_wxyz: np.ndarray, *, cos_tol: float = UPRIGHT_COS_TOL) -> bool:
    """Whether a body's local +z axis points within ``acos(cos_tol)`` of world +z."""

    w, x, y, z = (float(v) for v in quat_wxyz)
    body_z_world_z = 1.0 - 2.0 * (x * x + y * y)
    return bool(body_z_world_z >= cos_tol)


@dataclass(frozen=True)
class FlatRest:
    """How a box lies when one of its faces is flat on a horizontal surface.

    Attributes:
        vertical_axis: Body axis (0, 1 or 2) that points along world z.
        half_z: Half-extent along the vertical axis, i.e. half the resting height.
        half_xy: Half-extents along the two horizontal body axes, in body-axis order.
        yaw: World yaw of the first horizontal body axis, the footprint's frame.
    """

    vertical_axis: int
    half_z: float
    half_xy: tuple[float, float]
    yaw: float


def flat_rest(
    quat_wxyz: np.ndarray, half_xyz: tuple[float, float, float], *, cos_tol: float = UPRIGHT_COS_TOL
) -> FlatRest | None:
    """Classify a box pose as resting on any of its six faces.

    A box lies flat when some body axis is within ``acos(cos_tol)`` of world
    vertical, whichever face that is. A cube on a side face and a bar on its
    narrow face are both flat placements.

    Args:
        quat_wxyz: Body orientation as a unit ``[w, x, y, z]`` quaternion.
        half_xyz: Box half-extents along the body x, y and z axes.
        cos_tol: Minimum ``|cos|`` between the vertical body axis and world z.

    Returns:
        The resting face description, or ``None`` when no face is flat.
    """

    w, x, y, z = (float(v) for v in quat_wxyz)
    rot = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )
    vertical = int(np.argmax(np.abs(rot[2])))
    if abs(float(rot[2, vertical])) < cos_tol:
        return None
    first, second = (axis for axis in range(3) if axis != vertical)
    yaw = math.atan2(float(rot[1, first]), float(rot[0, first]))
    return FlatRest(vertical, float(half_xyz[vertical]), (float(half_xyz[first]), float(half_xyz[second])), yaw)


def rests_on_table(pos: np.ndarray, half_z: float, *, table_z: float = TABLE_TOP_Z) -> bool:
    """Whether a body's bottom face rests on the table surface."""

    gap = float(pos[2] - half_z - table_z)
    return bool(-Z_PEN_MAX_M <= gap <= Z_GAP_MAX_M)


__all__ = [
    "TABLE_TOP_Z",
    "COLORS",
    "CUBE_HALF_M",
    "REFERENCE_SETTLE_SECONDS",
    "MAX_DRIFT_M",
    "Z_GAP_MAX_M",
    "Z_PEN_MAX_M",
    "UPRIGHT_COS_TOL",
    "scene_path",
    "footprint_corners",
    "footprint_aabb",
    "footprint_in_rect",
    "footprint_overlaps_rect",
    "on_mark",
    "is_upright",
    "FlatRest",
    "flat_rest",
    "rests_on_table",
]
