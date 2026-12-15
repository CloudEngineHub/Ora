"""Reusable, pose-only geometric predicates for reasoning-task evaluators.

Everything here is computed from free-joint ``qpos`` (positions + wxyz
quaternions) and known piece half-extents — no contacts, sites, or velocities —
so the same code scores a single world and a batched (MuJoCo-Warp) world
identically. Planar predicates use resting half-extents and yaw-rotated
footprints. The cube orientation helper maps any resting face to its planar
footprint; full-quaternion physical eligibility is evaluated separately.
"""

from __future__ import annotations

import numpy as np

_CONTACT_ROUNDOFF_M = float(np.finfo(np.float32).eps)


def yaw_from_quat(quat: np.ndarray) -> np.ndarray:
    """Return the yaw (rotation about world +z) of wxyz quaternion(s).

    Args:
        quat: Array of shape ``(..., 4)`` in ``[w, x, y, z]`` order.

    Returns:
        Yaw angle(s) in radians with the leading shape of ``quat``.
    """

    quat = np.asarray(quat, dtype=np.float64)
    w, x, y, z = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def cube_planar_orientations(quats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return footprint yaw and vertical alignment for cubes resting on any face."""
    w, x, y, z = quats.T
    axes = np.stack(
        (
            np.stack((1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)), axis=-1),
            np.stack((2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)), axis=-1),
            np.stack((2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)), axis=-1),
        ),
        axis=1,
    )
    vertical = np.abs(axes[:, :, 2])
    horizontal = axes[np.arange(len(axes)), (np.argmax(vertical, axis=1) == 0).astype(int)]
    return np.arctan2(horizontal[:, 1], horizontal[:, 0]), vertical.max(axis=1)


def point_in_footprint(
    dx: np.ndarray,
    dy: np.ndarray,
    lower_yaw: np.ndarray,
    lower_half_xy: tuple[float, float],
    *,
    margin_m: float,
) -> np.ndarray:
    """Whether an XY offset lies within a yaw-rotated rectangular footprint.

    Args:
        dx: World-frame x offset(s) from the footprint centre.
        dy: World-frame y offset(s) from the footprint centre.
        lower_yaw: Footprint yaw(s) in radians.
        lower_half_xy: Footprint half-extents ``(hx, hy)`` in metres.
        margin_m: Positive slack added to each half-extent.

    Returns:
        Boolean array (broadcast of the inputs).
    """

    cos_y = np.cos(-lower_yaw)
    sin_y = np.sin(-lower_yaw)
    local_x = cos_y * dx - sin_y * dy
    local_y = sin_y * dx + cos_y * dy
    hx, hy = lower_half_xy
    return (np.abs(local_x) <= hx + margin_m) & (np.abs(local_y) <= hy + margin_m)


def rests_on(
    upper_pos: np.ndarray,
    upper_half: np.ndarray,
    lower_pos: np.ndarray,
    lower_half: np.ndarray,
    lower_yaw: np.ndarray,
    *,
    z_gap_max_m: float,
    z_pen_max_m: float,
    xy_margin_m: float,
) -> np.ndarray:
    """Whether ``upper`` rests directly on top of ``lower``.

    A resting relation requires the upper body's centre to sit above the lower
    body's, the upper body's bottom face to be near the lower body's top face
    (within a small gap above or penetration below), and the upper centre to lie
    over the lower footprint.

    Args:
        upper_pos: Upper body position(s), shape ``(..., 3)``.
        upper_half: Upper body half-extents, shape ``(..., 3)`` or ``(3,)``.
        lower_pos: Lower body position(s), shape ``(..., 3)``.
        lower_half: Lower body half-extents, shape ``(..., 3)`` or ``(3,)``.
        lower_yaw: Lower body yaw(s) in radians.
        z_gap_max_m: Largest allowed clearance of the upper bottom above the lower top.
        z_pen_max_m: Largest allowed penetration of the upper bottom below the lower top.
        xy_margin_m: Footprint containment slack passed to
            ``point_in_footprint``.

    Returns:
        Boolean array over the broadcast batch.
    """

    upper_pos = np.asarray(upper_pos, dtype=np.float64)
    lower_pos = np.asarray(lower_pos, dtype=np.float64)
    upper_half = np.asarray(upper_half, dtype=np.float64)
    lower_half = np.asarray(lower_half, dtype=np.float64)

    upper_bottom = upper_pos[..., 2] - upper_half[..., 2]
    lower_top = lower_pos[..., 2] + lower_half[..., 2]
    gap = upper_bottom - lower_top
    z_ok = (gap <= z_gap_max_m) & (gap >= -z_pen_max_m)
    above = upper_pos[..., 2] > lower_pos[..., 2]

    in_footprint = point_in_footprint(
        upper_pos[..., 0] - lower_pos[..., 0],
        upper_pos[..., 1] - lower_pos[..., 1],
        lower_yaw,
        (float(np.max(lower_half[..., 0])), float(np.max(lower_half[..., 1]))),
        margin_m=xy_margin_m,
    )
    return z_ok & above & in_footprint


def rests_on_surface(
    pos: np.ndarray,
    half: np.ndarray,
    surface_z: float,
    *,
    z_gap_max_m: float,
    z_pen_max_m: float,
) -> np.ndarray:
    """Whether a body's bottom face rests on a horizontal surface at ``surface_z``."""

    pos = np.asarray(pos, dtype=np.float64)
    half = np.asarray(half, dtype=np.float64)
    bottom = pos[..., 2] - half[..., 2]
    gap = bottom - surface_z
    return (gap <= z_gap_max_m) & (gap >= -z_pen_max_m)


def connected_components(adjacency: np.ndarray) -> list[list[int]]:
    """Return the connected components of a small undirected graph.

    Args:
        adjacency: Symmetric boolean ``(n, n)`` adjacency matrix (the diagonal is
            ignored).

    Returns:
        A list of components, each a sorted list of node indices.
    """

    n = int(adjacency.shape[0])
    seen = [False] * n
    components: list[list[int]] = []
    for start in range(n):
        if seen[start]:
            continue
        stack = [start]
        seen[start] = True
        component = []
        while stack:
            node = stack.pop()
            component.append(node)
            for other in range(n):
                if other != node and adjacency[node, other] and not seen[other]:
                    seen[other] = True
                    stack.append(other)
        components.append(sorted(component))
    return components


def box_penetration_mask(
    positions: np.ndarray,
    yaws: np.ndarray,
    half: np.ndarray,
    *,
    z_pen_max_m: float | np.ndarray = 0.006,
) -> np.ndarray:
    """Mark yaw-oriented boxes whose solids penetrate another box.

    The separating-axis test uses each box's actual XY half-extents. Touching
    footprints are valid, including metre-scale float32 contact roundoff.
    Vertical overlap up to the native support allowance
    is valid, so a supported upper box does not invalidate its lower box.
    ``half`` is either one shared ``(3,)`` size or one ``(N, 3)`` size per box.
    ``z_pen_max_m`` may supply an ``(N, N)`` native allowance per support pair.
    """
    positions = np.asarray(positions, dtype=np.float64)
    yaws = np.asarray(yaws, dtype=np.float64)
    half = np.broadcast_to(np.asarray(half, dtype=np.float64), positions.shape)
    axes = np.stack(
        (np.stack((np.cos(yaws), np.sin(yaws)), axis=-1), np.stack((-np.sin(yaws), np.cos(yaws)), axis=-1)),
        axis=1,
    )
    support_penetration = np.broadcast_to(z_pen_max_m, (len(positions), len(positions)))
    penetrating = np.zeros(len(positions), dtype=bool)
    for first in range(len(positions)):
        for second in range(first + 1, len(positions)):
            height_overlap = half[first, 2] + half[second, 2] - abs(positions[first, 2] - positions[second, 2])
            if height_overlap <= support_penetration[first, second] + 1e-9:
                continue
            separating_axes = np.concatenate((axes[first], axes[second]))
            first_radius = np.abs(separating_axes @ axes[first].T) @ half[first, :2]
            second_radius = np.abs(separating_axes @ axes[second].T) @ half[second, :2]
            distance = np.abs(separating_axes @ (positions[first, :2] - positions[second, :2]))
            if np.all(first_radius + second_radius - distance > _CONTACT_ROUNDOFF_M):
                penetrating[first] = penetrating[second] = True
    return penetrating
