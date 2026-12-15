"""Shared building blocks for the ``reasoning_pnp_ctrl`` control-task group.

Control tasks isolate the physical manipulation skills used by the reasoning tasks. They use
fixed topology, independent per-axis seeding, prompt/scene/evaluator agreement,
a predeclared reachable+in-frame envelope, and the default-20 diversity gate.

This module reuses the committed ``reasoning_pnp_a`` generic base + scene primitives and
adds: a local 10-colour render-distinct palette (+ green for pads), a reposable
welded region marker body, and rotated-rect region membership (the pad's yaw
varies, so containment must project into the pad's local frame).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ora.sim.abc.tasks.reasoning_pnp._common import (
    FINGER_JOINTS,
    TABLE_TOP_Z,
    GroupTask,
    ReasoningStateEvaluator,
    SuccessTracker,
    certify_structure,
    free_joint_adr,
    scalar_joint_adr,
)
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
    "z_on_table",
    "scene_path",
    "pose",
    "region_marker_body",
    "on_table",
    "fully_inside_rotated_rect",
    "fully_outside_rotated_rect",
]

# Local 10-colour palette (perceptually distinct at the 168x224 bf16 render res),
# plus green reserved for pads. Target palette EXCLUDES green. Gray replaces brown
# (brown<->orange confuse at low res); watch pink/purple in practice.
COLORS: dict[str, tuple[float, float, float, float]] = {
    "green": (0.20, 0.70, 0.32, 1.0),  # pad only (not a target colour)
    "red": (0.80, 0.20, 0.20, 1.0),
    "blue": (0.25, 0.45, 0.85, 1.0),
    "yellow": (0.92, 0.86, 0.15, 1.0),
    "orange": (0.95, 0.50, 0.12, 1.0),
    "purple": (0.55, 0.26, 0.70, 1.0),
    "pink": (0.95, 0.60, 0.78, 1.0),
    "gray": (0.55, 0.55, 0.55, 1.0),
    "cyan": (0.15, 0.72, 0.78, 1.0),
    "white": (0.93, 0.93, 0.93, 1.0),
    "black": (0.07, 0.07, 0.07, 1.0),
}

_MODELS_DIR = Path(__file__).resolve().parents[1] / "models"

SUPPORT_GAP = 0.010
SUPPORT_PEN = 0.006
BOUNDARY_BAND = 0.005


def scene_path(stem: str) -> Path:
    """Absolute path to a group scene XML (``yam_reasoning_pnp_ctrl_<stem>_scene.xml``)."""

    return _MODELS_DIR / f"yam_reasoning_pnp_ctrl_{stem}_scene.xml"


def pose(x: float, y: float, z: float) -> dict[str, list[float]]:
    """Identity-orientation reference pose at ``(x, y, z)``."""

    return {"pos": [float(x), float(y), float(z)], "quat": [1.0, 0.0, 0.0, 0.0]}


def region_marker_body(name: str, xy: tuple[float, float], half_xy: tuple[float, float], color: str) -> str:
    """A welded, visual-only, opaque region decal in a named body (reposable + rotatable per seed).

    No free joint -> no ``qpos`` slot (``nq`` unchanged). The randomizer sets
    ``model.body_pos`` and ``model.body_quat`` per seed, so the decal's pose (incl.
    yaw) tracks the scored region. ``contype``/``conaffinity`` 0 -> no collision.
    The decal is fully opaque so its color reads the same on every tabletop.
    """

    r, g, b, a = COLORS[color]
    return (
        f'    <body name="s30ctrl_mk_{name}_body" pos="{xy[0]:.4f} {xy[1]:.4f} {TABLE_TOP_Z + 0.001:.4f}">\n'
        f'      <geom name="s30ctrl_mk_{name}" type="box" size="{half_xy[0]:.4f} {half_xy[1]:.4f} 0.001" '
        f'contype="0" conaffinity="0" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}"/>\n'
        f"    </body>\n"
    )


def on_table(z, half_z, table_z, *, tol=SUPPORT_GAP):
    """Whether a body's bottom face sits on the table (not stacked/floating)."""

    bottom = np.asarray(z, dtype=np.float64) - float(half_z)
    gap = bottom - float(table_z)
    return (gap <= tol) & (gap >= -SUPPORT_PEN)


def _to_pad_local(xy, center, yaw):
    """Rotate world XY offsets from ``center`` by ``-yaw`` into the pad's local frame."""

    d = np.asarray(xy, dtype=np.float64) - np.asarray(center, dtype=np.float64)
    c, s = np.cos(float(yaw)), np.sin(float(yaw))
    lx = c * d[..., 0] + s * d[..., 1]
    ly = -s * d[..., 0] + c * d[..., 1]
    return lx, ly


def fully_inside_rotated_rect(xy, cube_half_xy, center, half_xy, yaw, *, cube_yaw=0.0, band=BOUNDARY_BAND):
    """Whether every corner of a square clears the rectangle's inner boundary."""

    lx, ly = _to_pad_local(xy, center, yaw)
    relative_yaw = np.asarray(cube_yaw) - float(yaw)
    extent = cube_half_xy * (np.abs(np.cos(relative_yaw)) + np.abs(np.sin(relative_yaw)))
    hx, hy = float(half_xy[0]), float(half_xy[1])
    return (np.abs(lx) <= hx - extent - band) & (np.abs(ly) <= hy - extent - band)


def fully_outside_rotated_rect(xy, cube_half_xy, center, half_xy, yaw, *, cube_yaw=0.0, band=BOUNDARY_BAND):
    """Separate a square from the expanded rectangle on either shape's axes."""

    lx, ly = _to_pad_local(xy, center, yaw)
    relative_yaw = np.asarray(cube_yaw) - float(yaw)
    c, s = np.cos(relative_yaw), np.sin(relative_yaw)
    extent = cube_half_xy * (np.abs(c) + np.abs(s))
    hx, hy = float(half_xy[0]) + band, float(half_xy[1]) + band
    separate_on_pad = (np.abs(lx) >= hx + extent) | (np.abs(ly) >= hy + extent)
    cube_x, cube_y = c * lx + s * ly, -s * lx + c * ly
    pad_x_extent = hx * np.abs(c) + hy * np.abs(s)
    pad_y_extent = hx * np.abs(s) + hy * np.abs(c)
    separate_on_cube = (np.abs(cube_x) >= pad_x_extent + cube_half_xy) | (np.abs(cube_y) >= pad_y_extent + cube_half_xy)
    return separate_on_pad | separate_on_cube
