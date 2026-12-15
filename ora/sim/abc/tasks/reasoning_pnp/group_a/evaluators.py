"""Physical, qpos-only evaluators for the ``reasoning_pnp_a`` task group.

Each evaluator scores success from free-joint object poses and known geometry
(never privileged labels) and requires gripper release for immediate success.
All subclass ``ReasoningStateEvaluator``; the base owns model binding, pose
extraction, release, success history, and reward composition.
"""

from __future__ import annotations

from itertools import product
from typing import Any

import mujoco
import numpy as np

from ora.sim.abc.tasks.reasoning_pnp._common import ReasoningStateEvaluator
from ora.sim.abc.tasks.reasoning_pnp._predicates import (
    box_penetration_mask,
    connected_components,
    cube_planar_orientations,
    point_in_footprint,
    rests_on,
    rests_on_surface,
)
from ora.sim.abc.tasks.reasoning_pnp.group_a import layout
from ora.sim.abc.tasks.reasoning_pnp.placement_reward import footprint_credit, footprint_overhang

_SUPPORT_GAP = 0.010
_SUPPORT_PEN = 0.006
_XY_MARGIN = 0.006


def _zaxis_from_quat(quat: np.ndarray) -> np.ndarray:
    """World-frame body +z axis for wxyz quaternion(s), shape ``(..., 3)``."""

    w, x, y, z = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    zx = 2.0 * (x * z + w * y)
    zy = 2.0 * (y * z - w * x)
    zz = 1.0 - 2.0 * (x * x + y * y)
    return np.stack([zx, zy, zz], axis=-1)


def _projected_half_xy(half: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    """Axis-aligned half-extents of a planar oriented rectangle."""

    c, s = np.abs(np.cos(yaw)), np.abs(np.sin(yaw))
    return np.stack((half[0] * c + half[1] * s, half[0] * s + half[1] * c), axis=-1)


def _footprints_overlap(p0, h0, y0, p1, h1, y1) -> bool:
    """Test oriented rectangles on each rectangle's separating axes."""

    axes0 = np.array([[np.cos(y0), np.sin(y0)], [-np.sin(y0), np.cos(y0)]])
    axes1 = np.array([[np.cos(y1), np.sin(y1)], [-np.sin(y1), np.cos(y1)]])
    for axis in (*axes0, *axes1):
        r0 = float(np.abs(axes0 @ axis) @ h0[:2])
        r1 = float(np.abs(axes1 @ axis) @ h1[:2])
        if abs(float((p0[:2] - p1[:2]) @ axis)) >= r0 + r1:
            return False
    return True


def _supported_component(
    positions: np.ndarray,
    yaws: np.ndarray,
    half: np.ndarray,
    table_z: float,
) -> tuple[bool, bool, float]:
    """Return ``(all_connected_and_rooted, all_supported, top_z)`` for a piece set."""

    n = positions.shape[0]
    on = np.zeros((n, n), dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            on[i, j] = bool(
                rests_on(
                    positions[i],
                    half[i],
                    positions[j],
                    half[j],
                    yaws[j],
                    z_gap_max_m=_SUPPORT_GAP,
                    z_pen_max_m=_SUPPORT_PEN,
                    xy_margin_m=_XY_MARGIN,
                )
            )
    on_table = np.asarray(
        [
            bool(rests_on_surface(positions[i], half[i], table_z, z_gap_max_m=_SUPPORT_GAP, z_pen_max_m=_SUPPORT_PEN))
            for i in range(n)
        ]
    )
    supported = on_table | on.any(axis=1)
    comps = connected_components(on | on.T)
    single = len(comps) == 1
    rooted = bool(on_table.any())
    top_z = float(np.max(positions[:, 2] + half[:, 2]))
    return (single and rooted), bool(supported.all()), top_z


def _cube_site_assignment(positions: np.ndarray, sites: np.ndarray, xy_tol: float) -> np.ndarray:
    """Assign each cube once to its nearest in-range site; exact ties use the first site."""
    distance = np.linalg.norm(sites[None, :, :] - positions[:, None, :2], axis=-1)
    nearest = np.argmin(distance, axis=1)
    return np.where(distance[np.arange(len(positions)), nearest] <= xy_tol, nearest, -1)


def _cross_site_cube_penetration(
    positions: np.ndarray, yaws: np.ndarray, assignment: np.ndarray, half: np.ndarray
) -> np.ndarray:
    """Mark solid overlap among the cubes, including out-of-range occupants.

    The vertical support-penetration allowance applies at touching levels.
    Assignment does not exempt colliding cubes within one site.
    """
    return box_penetration_mask(positions, yaws, half, z_pen_max_m=_SUPPORT_PEN)


def _cube_sites(
    positions: np.ndarray,
    sites: np.ndarray,
    cube_h: float,
    table_z: float,
    *,
    xy_tol: float,
    z_tol: float,
    site_assignment: np.ndarray | None = None,
) -> tuple[list[int], int, bool]:
    """Assign equal cubes to grid sites and validate each as a contiguous stack.

    Returns ``(per_site_count, n_unassigned, all_stacks_valid)``. A cube is
    assigned to the nearest site within ``xy_tol``; a site's cubes are valid only
    if their heights hit ``table_z + cube_h*(k+0.5)`` for ``k = 0..count-1``.
    """

    n_sites = sites.shape[0]
    assigned: list[list[float]] = [[] for _ in range(n_sites)]
    n_unassigned = 0
    for index, p in enumerate(positions):
        if site_assignment is None:
            d = np.linalg.norm(sites - p[:2], axis=1)
            j = int(np.argmin(d))
            in_range = d[j] <= xy_tol
        else:
            j = int(site_assignment[index])
            in_range = j >= 0
        if in_range:
            assigned[j].append(float(p[2]))
        else:
            n_unassigned += 1
    counts = []
    valid = True
    for zs in assigned:
        zs_sorted = sorted(zs)
        counts.append(len(zs_sorted))
        for k, z in enumerate(zs_sorted):
            if abs(z - (table_z + cube_h * (k + 0.5))) > z_tol:
                valid = False
                break
    return counts, n_unassigned, valid


# ===========================================================================
# 003 — equal towers
# ===========================================================================


class EqualTowersEvaluator(ReasoningStateEvaluator):
    footprint_placement_reward = True
    placement_tolerance_keys = ("patch_xy_tol_m",)
    max_drift_m = 0.003

    def object_joints(self) -> tuple[str, ...]:
        return layout.EQT_A_JOINTS + layout.EQT_B_JOINTS

    def _configure(self, goal: dict[str, Any]) -> None:
        self._na = len(goal["group_a_joints"])
        self._half_a = np.asarray(goal["a_half"], dtype=np.float64)
        self._half_b = np.asarray(goal["b_half"], dtype=np.float64)
        self._patch_a = np.asarray(goal["patch_a"], dtype=np.float64)
        self._patch_b = np.asarray(goal["patch_b"], dtype=np.float64)
        self._patch_a_yaw = float(goal["patch_a_yaw"])
        self._patch_b_yaw = float(goal["patch_b_yaw"])
        self._patch_a_half = np.asarray(goal["patch_a_half"], dtype=np.float64)
        self._patch_b_half = np.asarray(goal["patch_b_half"], dtype=np.float64)
        if self._uses_footprint_reward:
            self._patch_a_half = np.array(self.model.geom_size[self.model.geom("eqt_pa_mark").id, :2])
            self._patch_b_half = np.array(self.model.geom_size[self.model.geom("eqt_pb_mark").id, :2])
        self._htol = float(goal["height_tol_m"])
        self._patch_tol = float(goal["patch_xy_tol_m"])
        self._table_z = float(goal["table_top_z"])

    def _group_progress(
        self, pos, quats, yaws, grasped, nonpenetrating, half, patch, patch_yaw, patch_half
    ) -> tuple[int, float]:
        c, s = np.cos(patch_yaw), np.sin(patch_yaw)
        local_xy = (pos[:, :2] - patch) @ np.array([[c, -s], [s, c]])
        extent = _projected_half_xy(half, yaws - patch_yaw)
        # Distance to the valid full-footprint center region in the pad frame.
        overflow = np.maximum(np.abs(local_xy) + extent - patch_half, 0.0)
        in_patch = np.linalg.norm(overflow, axis=1) <= self._patch_tol
        upright = np.abs(_zaxis_from_quat(quats)[:, 2]) >= np.cos(np.deg2rad(5))
        eligible = in_patch & upright & ~grasped & nonpenetrating
        chain_lengths = np.zeros(len(pos), dtype=np.int32)
        for upper in np.argsort(pos[:, 2]):
            if not eligible[upper]:
                continue
            if rests_on_surface(pos[upper], half, self._table_z, z_gap_max_m=_SUPPORT_GAP, z_pen_max_m=_SUPPORT_PEN):
                chain_lengths[upper] = 1
            for lower in np.flatnonzero(chain_lengths):
                if rests_on(
                    pos[upper],
                    half,
                    pos[lower],
                    half,
                    yaws[lower],
                    z_gap_max_m=_SUPPORT_GAP,
                    z_pen_max_m=_SUPPORT_PEN,
                    xy_margin_m=_XY_MARGIN,
                ):
                    chain_lengths[upper] = max(chain_lengths[upper], chain_lengths[lower] + 1)
        tip = int(np.argmax(chain_lengths))
        count = int(chain_lengths[tip])
        height = float(pos[tip, 2] + half[2] - self._table_z) if count else 0.0
        return count, height

    def _footprint_group_progress(self, pos, quats, yaws, grasped, nonpenetrating, half, patch, pad_yaw, pad_half):
        overhang = footprint_overhang(pos, quats, half, patch, pad_half, pad_yaw)
        quality = footprint_credit(overhang)
        eligible = (np.abs(_zaxis_from_quat(quats)[:, 2]) >= np.cos(np.deg2rad(5))) & ~grasped & nonpenetrating
        chains = [()]

        def extend(chain):
            for member in range(len(pos)):
                if not eligible[member] or member in chain:
                    continue
                if chain:
                    lower = chain[-1]
                    supported = rests_on(
                        pos[member],
                        half,
                        pos[lower],
                        half,
                        yaws[lower],
                        z_gap_max_m=_SUPPORT_GAP,
                        z_pen_max_m=_SUPPORT_PEN,
                        xy_margin_m=_XY_MARGIN,
                    )
                else:
                    supported = quality[member] > 0 and rests_on_surface(
                        pos[member], half, self._table_z, z_gap_max_m=_SUPPORT_GAP, z_pen_max_m=_SUPPORT_PEN
                    )
                if supported:
                    candidate = (*chain, member)
                    chains.append(candidate)
                    extend(candidate)

        extend(())
        chain = max(chains, key=lambda path: len(path) * quality[path[0]] if path else 0.0)
        if not chain:
            return 0, 0.0, 0.0, False
        base, tip = chain[0], chain[-1]
        return (
            len(chain),
            float(pos[tip, 2] + half[2] - self._table_z),
            float(quality[base]),
            bool(overhang[base] <= 1e-9),
        )

    def _score_footprint_towers(self, positions, quats, yaws, grasped):
        batch, total = positions.shape[:2]
        counts = np.zeros((batch, 2), dtype=int)
        heights = np.zeros((batch, 2))
        quality = np.zeros((batch, 2))
        contained = np.zeros((batch, 2), dtype=bool)
        halves = np.concatenate((np.tile(self._half_a, (self._na, 1)), np.tile(self._half_b, (total - self._na, 1))))
        for b in range(batch):
            eligible = self._placement_nonpenetrating(positions[b], yaws[b], halves, quats=quats[b])
            groups = (
                (slice(None, self._na), self._half_a, self._patch_a, self._patch_a_yaw, self._patch_a_half),
                (slice(self._na, None), self._half_b, self._patch_b, self._patch_b_yaw, self._patch_b_half),
            )
            for g, (indices, half, patch, yaw, pad_half) in enumerate(groups):
                counts[b, g], heights[b, g], quality[b, g], contained[b, g] = self._footprint_group_progress(
                    positions[b, indices],
                    quats[b, indices],
                    yaws[b, indices],
                    grasped[b, indices],
                    eligible[indices],
                    half,
                    patch,
                    yaw,
                    pad_half,
                )
        height_diff = np.abs(heights[:, 0] - heights[:, 1])
        all_placed = counts.sum(axis=1) == total
        equal_height = height_diff <= self._htol
        goal = all_placed & equal_height & contained.all(axis=1)
        weighted = (counts * quality).sum(axis=1)
        weighted -= np.where(all_placed & ~equal_height, quality.min(axis=1), 0.0)
        return (
            goal,
            weighted / total,
            {"height_diff_m": height_diff, "tower_blocks": counts, "tower_base_placement_credit": quality},
        )

    def _score_with_grasps(self, positions, quats, yaws, grasped):
        if self._uses_footprint_reward:
            return self._score_footprint_towers(positions, quats, yaws, grasped)
        batch = positions.shape[0]
        counts = np.zeros((batch, 2), dtype=np.int32)
        heights = np.zeros((batch, 2))
        half_extents = np.concatenate(
            (np.tile(self._half_a, (self._na, 1)), np.tile(self._half_b, (positions.shape[1] - self._na, 1)))
        )
        for b in range(batch):
            nonpenetrating = self._placement_nonpenetrating(positions[b], yaws[b], half_extents, quats=quats[b])
            for group, (indices, half, patch, patch_yaw, patch_half) in enumerate(
                (
                    (slice(None, self._na), self._half_a, self._patch_a, self._patch_a_yaw, self._patch_a_half),
                    (slice(self._na, None), self._half_b, self._patch_b, self._patch_b_yaw, self._patch_b_half),
                )
            ):
                counts[b, group], heights[b, group] = self._group_progress(
                    positions[b, indices],
                    quats[b, indices],
                    yaws[b, indices],
                    grasped[b, indices],
                    nonpenetrating[indices],
                    half,
                    patch,
                    patch_yaw,
                    patch_half,
                )
        hdiff = np.abs(heights[:, 0] - heights[:, 1])
        total = positions.shape[1]
        steps = counts.sum(axis=1)
        all_placed = steps == total
        goal_now = all_placed & (hdiff <= self._htol)
        # The final placement also has to satisfy the equal-height requirement.
        steps -= all_placed & ~goal_now
        progress = (steps / total).astype(np.float32)
        return (
            goal_now,
            progress,
            {
                "height_diff_m": hdiff.astype(np.float32),
                "tower_a_height_m": heights[:, 0].astype(np.float32),
                "tower_b_height_m": heights[:, 1].astype(np.float32),
                "tower_a_blocks": counts[:, 0],
                "tower_b_blocks": counts[:, 1],
                "progress": progress,
                "training_reward": progress,
                "benchmark_reward": goal_now.astype(np.float32),
                "progress_steps": steps,
                "progress_total": total,
                "progress_reward_version": "equal_towers_progress_v1",
            },
        )


# ===========================================================================
# 004 — clear passage
# ===========================================================================


class ClearPassageEvaluator(ReasoningStateEvaluator):
    footprint_placement_reward = True
    placement_tolerance_keys = ("width_tol_m",)
    max_drift_m = 0.003

    def object_joints(self) -> tuple[str, ...]:
        return layout.PASS_JOINTS

    def _configure(self, goal: dict[str, Any]) -> None:
        indices = {joint: i for i, joint in enumerate(self.object_joints())}
        self._supports = np.array([indices[j] for j in goal["sup_joints"]], dtype=int)
        self._beam = indices[goal["beam_joint"]]
        self._active = np.array([indices[j] for j in goal["active_joints"]], dtype=int)
        self._unused = np.array([indices[j] for j in goal["distractor_joints"]], dtype=int)
        self._half = np.array([goal["object_halves"][joint] for joint in self.object_joints()])
        self._cubes = np.all(self._half == self._half[:, :1], axis=1)
        self._levels = int(goal["pillar_blocks"])
        self._block_heights = np.sort(np.asarray(goal["pillar_block_heights_mm"]) / 1000)
        self._width_tol = float(goal["width_tol_m"])
        self._w = float(goal["target_width_m"])
        self._h = float(goal["target_height_m"])
        self._tol = float(goal["tol_m"])
        self._table_z = float(goal["table_top_z"])
        self._patch_center = np.asarray(goal["patch_center"])
        self._patch_half = np.asarray(goal["patch_half"])
        if self._uses_footprint_reward:
            self._patch_half = np.array(self.model.geom_size[self.model.geom("pass_patch_mark").id, :2])
        self._patch_yaw = float(goal["patch_yaw"])

    def _planar_orientations(self, quats, yaws):
        cube_yaw, cube_vertical = cube_planar_orientations(quats)
        vertical = np.where(self._cubes, cube_vertical, np.abs(_zaxis_from_quat(quats)[:, 2]))
        upright = vertical >= np.cos(np.deg2rad(5))
        return np.where(self._cubes, cube_yaw, yaws), upright

    def _column_valid(self, pos, yaw, members) -> tuple[bool, int]:
        order = members[np.argsort(pos[members, 2])]
        base, top = order[0], order[-1]
        valid = bool(
            np.allclose(np.sort(2 * self._half[order, 2]), self._block_heights, atol=1e-8, rtol=0)
            and abs(pos[base, 2] - self._half[base, 2] - self._table_z) <= self._tol
            and abs(pos[top, 2] + self._half[top, 2] - self._table_z - self._h) <= self._tol
        )
        for lower, upper in zip(order[:-1], order[1:], strict=True):
            valid &= bool(
                rests_on(
                    pos[upper],
                    self._half[upper],
                    pos[lower],
                    self._half[lower],
                    yaw[lower],
                    z_gap_max_m=self._tol,
                    z_pen_max_m=self._tol,
                    xy_margin_m=-0.003,
                )
            )
        return valid, int(top)

    def _supported_progress(self, pos, yaw, eligible, quality=None):
        """Count up to two released table-rooted pillar chains."""
        paths = [()]

        def extend(path):
            if len(path) == self._levels:
                return
            for member in self._supports:
                if not eligible[member] or member in path:
                    continue
                candidate = (*path, int(member))
                heights, counts = np.unique(2 * self._half[list(candidate), 2], return_counts=True)
                if any(
                    count > np.count_nonzero(np.isclose(self._block_heights, height, rtol=0, atol=1e-8))
                    for height, count in zip(heights, counts, strict=True)
                ):
                    continue
                if path:
                    lower = path[-1]
                    supported = rests_on(
                        pos[member],
                        self._half[member],
                        pos[lower],
                        self._half[lower],
                        yaw[lower],
                        z_gap_max_m=self._tol,
                        z_pen_max_m=self._tol,
                        xy_margin_m=-0.003,
                    )
                else:
                    supported = rests_on_surface(
                        pos[member],
                        self._half[member],
                        self._table_z,
                        z_gap_max_m=self._tol,
                        z_pen_max_m=self._tol,
                    )
                if not path and quality is not None:
                    supported = supported and quality[member] > 0
                if supported:
                    paths.append(candidate)
                    extend(candidate)

        extend(())
        if quality is not None:
            return max(
                (
                    (len(first) * quality[first[0]] if first else 0.0)
                    + (len(second) * quality[second[0]] if second else 0.0),
                    int(len(first) == self._levels) + int(len(second) == self._levels),
                )
                for first in paths
                for second in paths
                if not set(first).intersection(second)
            )
        return max(
            (len(first) + len(second), int(len(first) == self._levels) + int(len(second) == self._levels))
            for first in paths
            for second in paths
            if not set(first).intersection(second)
        )

    def _score_with_grasps(self, positions, quats, yaws, grasped):
        released = ~grasped.any(axis=1)
        batch = positions.shape[0]
        goal_now, shaping = np.zeros(batch, bool), np.zeros(batch)
        width, height = np.zeros(batch), np.zeros(batch)
        pillar_count = np.zeros(batch, dtype=int)
        c, s = np.cos(self._patch_yaw), np.sin(self._patch_yaw)
        for b in range(batch):
            pos = positions[b]
            yaw, upright = self._planar_orientations(quats[b], yaws[b])
            vertical = bool(upright.all())
            local = (pos[:, :2] - self._patch_center) @ np.array([[c, -s], [s, c]])
            extents = np.array(
                [_projected_half_xy(half, angle - self._patch_yaw) for half, angle in zip(self._half, yaw, strict=True)]
            )
            ordered = self._supports[np.argsort(local[self._supports, 1])]
            first, second = ordered[: self._levels], ordered[self._levels :]
            first_ok, first_top = self._column_valid(pos, yaw, first)
            second_ok, second_top = self._column_valid(pos, yaw, second)
            pillar_count[b] = int(first_ok) + int(second_ok)
            aligned = np.ptp(local[self._supports, 0]) <= 0.006
            width[b] = np.min(local[second, 1] - extents[second, 1]) - np.max(local[first, 1] + extents[first, 1])
            beam, beam_half = pos[self._beam], self._half[self._beam]
            bottom = beam[2] - beam_half[2]
            height[b] = bottom - self._table_z
            contacts = [
                bool(
                    abs(bottom - pos[top, 2] - self._half[top, 2]) <= self._tol
                    and point_in_footprint(
                        pos[top, 0] - beam[0],
                        pos[top, 1] - beam[1],
                        yaw[self._beam],
                        tuple(beam_half[:2]),
                        margin_m=-0.003,
                    )
                )
                for top in (first_top, second_top)
            ]
            beam_supported = bool(
                all(contacts)
                and local[first_top, 1] <= local[self._beam, 1] <= local[second_top, 1]
                and abs(local[self._beam, 0] - np.mean(local[[first_top, second_top], 0])) <= 0.010
                and abs(np.cos(yaw[self._beam] - self._patch_yaw - np.pi / 2)) >= np.cos(np.deg2rad(5))
            )
            in_patch = bool(np.all(np.abs(local[self._active]) + extents[self._active] <= self._patch_half))
            if self._uses_footprint_reward:
                overhang = footprint_overhang(
                    pos, quats[b], self._half, self._patch_center, self._patch_half, self._patch_yaw
                )
                quality = footprint_credit(overhang)
                first_base = first[np.argmin(pos[first, 2])]
                second_base = second[np.argmin(pos[second, 2])]
                in_patch = bool(np.all(overhang[[first_base, second_base, self._beam]] <= 1e-9))
            unused_clear = all(
                not _footprints_overlap(
                    pos[index],
                    self._half[index],
                    yaw[index],
                    self._patch_center,
                    self._patch_half,
                    self._patch_yaw,
                )
                and abs(pos[index, 2] - self._half[index, 2] - self._table_z) <= self._tol
                for index in self._unused
            )
            width_error = abs(width[b] - self._w)
            w_ok = width_error <= (
                self.placement_coarse_tolerance_m if self._uses_footprint_reward else self._width_tol
            )
            h_ok = abs(height[b] - self._h) <= self._tol
            goal_now[b] = bool(
                first_ok
                and second_ok
                and aligned
                and beam_supported
                and in_patch
                and unused_clear
                and vertical
                and w_ok
                and h_ok
                and released[b]
            )
            support_in_patch = np.all(
                np.abs(local[self._supports]) + extents[self._supports] <= self._patch_half, axis=1
            )
            eligible = self._placement_nonpenetrating(pos, yaw, self._half, z_pen_max_m=self._tol, quats=quats[b])
            physically_valid = bool(eligible.all() and vertical)
            goal_now[b] &= physically_valid
            support_eligible = eligible & upright & ~grasped[b]
            if self._uses_footprint_reward:
                placed, pillar_count[b] = self._supported_progress(pos, yaw, support_eligible, quality)
                assembly = (
                    first_ok
                    and second_ok
                    and aligned
                    and beam_supported
                    and unused_clear
                    and vertical
                    and h_ok
                    and released[b]
                    and physically_valid
                )
                width_quality = np.mean(width_error <= np.asarray([self.placement_coarse_tolerance_m, 0.015, 0.005]))
                beam_quality = min(quality[first_base], quality[second_base], quality[self._beam])
                shaping[b] = (placed + float(assembly) * beam_quality * width_quality) / len(self._active)
            else:
                support_eligible[self._supports] &= support_in_patch
                placed, pillar_count[b] = self._supported_progress(pos, yaw, support_eligible)
                shaping[b] = placed / len(self._active)

        if not self._uses_footprint_reward:
            shaping = np.where(goal_now, 1.0, shaping)
        return (
            goal_now,
            shaping,
            {
                "opening_width_m": width.astype(np.float32),
                "opening_height_m": height.astype(np.float32),
                "valid_pillars": pillar_count,
            },
        )


# ===========================================================================
# 005 — three steps ; 009 — height map  (equal-cube site-count tasks)
# ===========================================================================


class _CubeSiteEvaluator(ReasoningStateEvaluator):
    """Shared scorer: assign equal cubes to sites and match per-site counts."""

    footprint_placement_reward = True
    placement_tolerance_keys = ("xy_tol_m",)

    def _configure(self, goal: dict[str, Any]) -> None:
        self._sites = np.asarray(
            goal["sites"] if "sites" in goal else goal.get("cells", goal.get("columns")), dtype=np.float64
        )
        self._counts = list(goal["counts"] if "counts" in goal else goal["heights"])
        self._cube_h = float(goal["cube_full_h"])
        self._xy_tol = float(goal["xy_tol_m"])
        self._z_tol = float(goal["z_tol_m"])
        self._table_z = float(goal["table_top_z"])

    def _score_footprint_sites(self, positions, quats, yaws, grasped, *, member_columns=None, over_lower_limit=None):
        batch, total = positions.shape[:2]
        goal = np.zeros(batch, dtype=bool)
        progress = np.zeros(batch)
        qualities = np.zeros((batch, total))
        correct = np.zeros(batch, dtype=int)
        half = np.full(3, self._cube_h / 2)
        for b in range(batch):
            pos = positions[b]
            planar_yaw, vertical = cube_planar_orientations(quats[b])
            valid = self._placement_nonpenetrating(pos, planar_yaw, half, quats=quats[b]) & ~grasped[b]
            valid &= vertical >= np.cos(np.deg2rad(5))
            overflow = footprint_overhang(
                pos[:, None, :],
                quats[b, :, None, :],
                half,
                self._sites[None, :, :],
                self._site_half[None, :, :],
                self._site_yaw,
            )
            q = footprint_credit(overflow)
            assignment = np.full(total, -1, dtype=int)
            contained = np.zeros(total, dtype=bool)
            for member in np.argsort(pos[:, 2]):
                if not valid[member]:
                    continue
                if abs(pos[member, 2] - self._table_z - half[2]) <= self._z_tol:
                    candidates = (
                        list(range(len(self._counts))) if member_columns is None else [int(member_columns[member])]
                    )
                    site = min(
                        candidates,
                        key=lambda site: (overflow[member, site], np.linalg.norm(pos[member, :2] - self._sites[site])),
                    )
                    if q[member, site] > 0:
                        assignment[member] = site
                        qualities[b, member] = q[member, site]
                        contained[member] = overflow[member, site] <= 1e-9
                else:
                    for lower in np.argsort(-qualities[b]):
                        site = assignment[lower]
                        if site < 0 or (member_columns is not None and member_columns[member] != site):
                            continue
                        if (
                            over_lower_limit is not None
                            and np.linalg.norm(pos[member, :2] - pos[lower, :2]) > over_lower_limit
                        ):
                            continue
                        if rests_on(
                            pos[member],
                            half,
                            pos[lower],
                            half,
                            planar_yaw[lower],
                            z_gap_max_m=_SUPPORT_GAP,
                            z_pen_max_m=_SUPPORT_PEN,
                            xy_margin_m=_XY_MARGIN,
                        ):
                            assignment[member] = site
                            qualities[b, member] = qualities[b, lower]
                            contained[member] = contained[lower]
                            break
            placed = 0
            weighted = 0.0
            extra = 0
            counts = []
            for site, target in enumerate(self._counts):
                members = np.flatnonzero(assignment == site)
                members = members[np.argsort(pos[members, 2])]
                counts.append(len(members))
                extra += max(len(members) - target, 0)
                good = 0
                for level, member in enumerate(members[:target]):
                    if abs(pos[member, 2] - (self._table_z + self._cube_h * (level + 0.5))) > self._z_tol:
                        break
                    if level and not rests_on(
                        pos[member],
                        half,
                        pos[members[level - 1]],
                        half,
                        planar_yaw[members[level - 1]],
                        z_gap_max_m=_SUPPORT_GAP,
                        z_pen_max_m=_SUPPORT_PEN,
                        xy_margin_m=_XY_MARGIN,
                    ):
                        break
                    good += 1
                    weighted += qualities[b, member]
                placed += good
                correct[b] += int(good == target and len(members) == target and contained[members].all())
            goal[b] = counts == self._counts and placed == total and contained.all() and valid.all()
            progress[b] = max(weighted - extra, 0.0) / sum(self._counts)
        return goal, progress, {"sites_correct": correct, "placement_credit": qualities}

    def _score_with_grasps(self, positions, quats, yaws, grasped):
        if self._uses_footprint_reward:
            return self._score_footprint_sites(positions, quats, yaws, grasped)
        released = ~grasped.any(axis=1)
        batch = positions.shape[0]
        goal_now = np.zeros(batch, bool)
        shaping = np.zeros(batch)
        n_corr = np.zeros(batch, np.int64)
        for b in range(batch):
            assignment = (
                _cube_site_assignment(positions[b], self._sites, self._xy_tol) if self._placement_is_tier else None
            )
            counts, n_un, valid = _cube_sites(
                positions[b],
                self._sites,
                self._cube_h,
                self._table_z,
                xy_tol=self._xy_tol,
                z_tol=self._z_tol,
                site_assignment=assignment,
            )
            correct = sum(int(c == t) for c, t in zip(counts, self._counts))
            n_corr[b] = correct
            eligible = self._physical_nonpenetrating(positions[b], quats[b]) & ~grasped[b]
            all_match = counts == list(self._counts) and n_un == 0 and valid and bool(eligible.all())
            placed = 0
            extra = 0
            cube_half = np.full(3, self._cube_h / 2)
            for site_index, (site, target) in enumerate(zip(self._sites, self._counts, strict=True)):
                if self._placement_is_tier:
                    members = np.flatnonzero(assignment == site_index)
                else:
                    members = np.flatnonzero(np.linalg.norm(positions[b, :, :2] - site, axis=1) <= self._xy_tol)
                members = members[~grasped[b, members]]
                extra += max(len(members) - target, 0)
                members = members[np.argsort(positions[b, members, 2])]
                for level, member in enumerate(members[:target]):
                    expected_z = self._table_z + self._cube_h * (level + 0.5)
                    upright = abs(_zaxis_from_quat(quats[b, member])[2]) >= np.cos(np.deg2rad(5))
                    if abs(positions[b, member, 2] - expected_z) > self._z_tol or not upright or not eligible[member]:
                        break
                    if self._placement_is_tier:
                        if level == 0:
                            supported = rests_on_surface(
                                positions[b, member],
                                cube_half,
                                self._table_z,
                                z_gap_max_m=_SUPPORT_GAP,
                                z_pen_max_m=_SUPPORT_PEN,
                            )
                        else:
                            lower = members[level - 1]
                            supported = rests_on(
                                positions[b, member],
                                cube_half,
                                positions[b, lower],
                                cube_half,
                                yaws[b, lower],
                                z_gap_max_m=_SUPPORT_GAP,
                                z_pen_max_m=_SUPPORT_PEN,
                                xy_margin_m=_XY_MARGIN,
                            )
                        if not supported:
                            break
                    placed += 1
            if self._placement_is_tier:
                all_match = all_match and placed == sum(self._counts)
            goal_now[b] = bool(all_match and released[b])
            shaping[b] = max(placed - extra, 0) / sum(self._counts)
        shaping = np.where(goal_now, 1.0, shaping)
        return goal_now, shaping, {"sites_correct": n_corr}


class ThreeStepsEvaluator(_CubeSiteEvaluator):
    """Score the 1-2-3 staircase on the rotated row of column markers.

    Base footprints are graded against the rotated column markers. Supported
    upper cubes inherit their base's quality. Per-step colours determine column
    membership; each cube is assigned once and must retain physical support.
    """

    max_drift_m = 0.003

    def object_joints(self) -> tuple[str, ...]:
        return layout.STEP_JOINTS

    def _configure(self, goal: dict[str, Any]) -> None:
        super()._configure(goal)
        self._half = np.asarray(goal["cube_half"], dtype=np.float64)
        for joint in self.object_joints():
            body = self.model.body(int(self.model.jnt_bodyid[self.model.joint(joint).id])).name
            if not np.allclose(self.model.geom_size[self.model.geom(f"{body}_col").id], self._half, rtol=0, atol=1e-9):
                raise ValueError(f"three-steps goal cube size differs from the compiled cube {joint}")
        if not np.isclose(self._cube_h, 2 * self._half[2], rtol=0, atol=1e-12):
            raise ValueError("three-steps goal level height differs from the cube size")
        marker_half = float(goal["marker_half"])
        for k in range(len(self._counts)):
            compiled = self.model.geom_size[self.model.geom(f"step_c{k}_mark").id, :2]
            if not np.allclose(compiled, marker_half, rtol=0, atol=1e-9):
                raise ValueError("three-steps goal markers differ from the compiled column markers")
        self._site_half = np.array(
            [self.model.geom_size[self.model.geom(f"step_c{k}_mark").id, :2] for k in range(len(self._counts))]
        )
        self._site_yaw = float(goal["row_yaw"])
        yaw = float(goal["row_yaw"])
        rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        pitch = 2 * self._half[0] + int(goal["gap_mm"]) / 1000
        local = np.array([[0.0, (1 - k) * pitch] for k in range(len(self._counts))])
        if not np.allclose(np.asarray(goal["row_center"]) + local @ rotation.T, self._sites, rtol=0, atol=1e-9):
            raise ValueError("three-steps goal columns do not follow the row pose and pitch")
        index = {joint: i for i, joint in enumerate(self.object_joints())}
        self._members = [sorted(index[joint] for joint in joints) for joints in goal["column_joints"]]
        if [len(members) for members in self._members] != self._counts:
            raise ValueError("three-steps goal column members do not match the column heights")
        self._per_step = {"single": False, "per_step": True}[goal["color_mode"]]
        self._tilt_cos = float(np.cos(goal["tilt_max_rad"]))

    def _score_assignment(self, pos, yaw, flat_objects, nonpenetrating, assignment, released):
        physical_progress = 0
        extra = 0
        columns_ok = []
        for k, (target, members) in enumerate(zip(self._counts, self._members, strict=True)):
            assigned = np.flatnonzero(assignment == k)
            order = assigned[np.argsort(pos[assigned, 2])]
            levels = self._table_z + self._cube_h * (np.arange(len(order)) + 0.5)
            stacked = bool(np.all(np.abs(pos[order, 2] - levels) <= self._z_tol))
            over_lower = bool(np.all(np.linalg.norm(np.diff(pos[order, :2], axis=0), axis=1) <= self._half[0]))
            membership = sorted(assigned.tolist()) == members if self._per_step else len(assigned) == target
            physical_column = bool(nonpenetrating[order].all())
            extra += max(len(assigned) - target, 0)
            for level, member in enumerate(order[:target]):
                if (
                    not flat_objects[member]
                    or not nonpenetrating[member]
                    or abs(pos[member, 2] - levels[level]) > self._z_tol
                ):
                    physical_column = False
                    break
                if level == 0:
                    supported = rests_on_surface(
                        pos[member],
                        self._half,
                        self._table_z,
                        z_gap_max_m=_SUPPORT_GAP,
                        z_pen_max_m=_SUPPORT_PEN,
                    )
                else:
                    lower = order[level - 1]
                    supported = np.linalg.norm(pos[member, :2] - pos[lower, :2]) <= self._half[0] and rests_on(
                        pos[member],
                        self._half,
                        pos[lower],
                        self._half,
                        yaw[lower],
                        z_gap_max_m=_SUPPORT_GAP,
                        z_pen_max_m=_SUPPORT_PEN,
                        xy_margin_m=_XY_MARGIN,
                    )
                if not supported:
                    physical_column = False
                    break
                physical_progress += 1
            columns_ok.append(stacked and over_lower and membership and physical_column)
        goal = bool(all(columns_ok) and np.all(assignment >= 0) and flat_objects.all() and released)
        total = sum(self._counts)
        progress = max(physical_progress - extra, 0) / total
        return goal, 1.0 if goal else progress, int(sum(columns_ok))

    def _score_with_grasps(self, positions, quats, yaws, grasped):
        if self._uses_footprint_reward:
            member_columns = None
            if self._per_step:
                member_columns = np.empty(positions.shape[1], dtype=int)
                for column, members in enumerate(self._members):
                    member_columns[members] = column
            return self._score_footprint_sites(
                positions, quats, yaws, grasped, member_columns=member_columns, over_lower_limit=self._half[0]
            )
        released = ~grasped.any(axis=1)
        batch = positions.shape[0]
        goal_now = np.zeros(batch, bool)
        shaping = np.zeros(batch)
        n_corr = np.zeros(batch, np.int64)
        for b in range(batch):
            pos = positions[b]
            yaw, vertical = cube_planar_orientations(quats[b])
            flat_objects = vertical >= self._tilt_cos
            nonpenetrating = self._placement_nonpenetrating(pos, yaw, self._half, quats=quats[b]) & ~grasped[b]
            in_range = np.linalg.norm(pos[:, None, :2] - self._sites[None], axis=2) <= self._xy_tol
            in_range &= ~grasped[b, :, None]
            if self._per_step:
                membership = np.zeros_like(in_range)
                for column, members in enumerate(self._members):
                    membership[members, column] = True
                in_range &= membership
            # Six cubes and three separated markers bound this search. Every candidate
            # assigns each in-range cube exactly once; column capacity and physical
            # support determine which ambiguous single-colour assignment earns credit.
            candidates = [tuple(np.flatnonzero(row)) or (-1,) for row in in_range]
            scores = (
                self._score_assignment(pos, yaw, flat_objects, nonpenetrating, np.asarray(assignment), released[b])
                for assignment in product(*candidates)
            )
            goal_now[b], shaping[b], n_corr[b] = max(scores)
        return goal_now, shaping, {"sites_correct": n_corr}


class HeightMapEvaluator(_CubeSiteEvaluator):
    """Score stack counts on the coloured cells; progress counts only cubes that are in place."""

    max_drift_m = 0.003

    def object_joints(self) -> tuple[str, ...]:
        return layout.HMAP_JOINTS

    def _configure(self, goal: dict[str, Any]) -> None:
        super()._configure(goal)
        compiled = np.array(
            [self.model.geom_pos[self.model.geom(f"hmap_cell{i}_mark").id, :2] for i in range(len(self._counts))]
        )
        if not np.allclose(compiled, goal["cell_offsets"], rtol=0, atol=1e-9):
            raise ValueError("height-map goal cells differ from the compiled cell decals")
        self._site_half = np.array(
            [self.model.geom_size[self.model.geom(f"hmap_cell{i}_mark").id, :2] for i in range(len(self._counts))]
        )
        self._site_yaw = float(goal["board_yaw"])
        yaw = float(goal["board_yaw"])
        rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        if not np.allclose(np.asarray(goal["board_center"]) + compiled @ rotation.T, self._sites, rtol=0, atol=1e-9):
            raise ValueError("height-map goal cells do not follow the board pose")


# ===========================================================================
# 006 — cantilever
# ===========================================================================


class CantileverEvaluator(ReasoningStateEvaluator):
    """Score supported overhang error at canonical placement precision tiers."""

    placement_tolerance_keys = ("overhang_tol_m",)

    max_drift_m = 0.003

    def object_joints(self) -> tuple[str, ...]:
        return (layout.CANT_BASE_J, layout.CANT_BAR_J)

    def _configure(self, goal: dict[str, Any]) -> None:
        joints = self.object_joints()
        self._halves = np.asarray([goal["object_halves"][j] for j in joints])
        self._shapes = [goal["object_shapes"][j] for j in joints]
        self._masses = np.asarray([goal["object_masses"][j] for j in joints])
        for i, joint in enumerate(joints):
            body = int(self.model.jnt_bodyid[self.model.joint(joint).id])
            geom = self.model.geom(f"{self.model.body(body).name}_col").id
            kind = int(self.model.geom_type[geom])
            shape = {int(mujoco.mjtGeom.mjGEOM_BOX): "box", int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder"}[kind]
            size = self.model.geom_size[geom]
            half = size if shape == "box" else [size[0], size[0], size[1]]
            if (
                self._shapes[i] != shape
                or not np.allclose(self._halves[i], half, rtol=0, atol=1e-9)
                or not np.isclose(self._masses[i], self.model.body_mass[body])
            ):
                raise ValueError(f"Cantilever goal geometry differs from the compiled piece {joint}")
        self._target = float(goal["overhang_target_m"])
        self._tol = float(goal["tol_m"])
        self._overhang_tol = float(goal["overhang_tol_m"])
        self._table_z = float(goal["table_top_z"])
        self._direction = {"-y": -1, "+y": 1}[goal["overhang_edge"]]
        self._balance_margin = float(goal["balance_margin_m"])
        table = self.model.geom("table_plane")
        if int(table.bodyid[0]) != 0 or not np.allclose(table.quat, [1, 0, 0, 0]):
            raise ValueError("Cantilever scoring requires a horizontal world-frame table")
        self._table_xy = table.pos[:2].copy()
        self._table_half = table.size[:2].copy()

    def _over_support(self, point, support, yaw) -> bool:
        """Whether ``point`` lies over the support's footprint, inset by the balance margin."""

        offset = point - support[:2]
        if self._shapes[0] == "cylinder":
            return bool(np.linalg.norm(offset) <= self._halves[0, 0] - self._balance_margin)
        return bool(point_in_footprint(*offset, yaw, self._halves[0, :2], margin_m=-self._balance_margin))

    def _extent(self, index, yaw):
        if self._shapes[index] == "cylinder":
            return self._halves[index, :2]
        return _projected_half_xy(self._halves[index], yaw)

    def _beam_overlaps_support(self, support, beam, yaw) -> bool:
        if self._shapes[0] == "cylinder":
            c, s = np.cos(yaw[1]), np.sin(yaw[1])
            offset = np.array([[c, s], [-s, c]]) @ (support[:2] - beam[:2])
            clearance = np.maximum(np.abs(offset) - self._halves[1, :2], 0.0)
            return bool(np.linalg.norm(clearance) < self._halves[0, 0])
        return _footprints_overlap(support, self._halves[0], yaw[0], beam, self._halves[1], yaw[1])

    def _score_with_grasps(self, positions, quats, yaws, grasped):
        released = ~grasped.any(axis=1)
        return self._score(positions, quats, yaws, released)

    def _score(self, positions, quats, yaws, released):
        batch = positions.shape[0]
        goal_now = np.zeros(batch, bool)
        shaping = np.zeros(batch)
        overhang = np.zeros(batch)
        contact_progress = np.zeros(batch)
        balance_progress = np.zeros(batch)
        overhang_progress = np.zeros(batch)
        release_progress = np.zeros(batch)
        for b in range(batch):
            (support, beam), yaw = positions[b], yaws[b]
            nonpenetrating = bool(self._physical_nonpenetrating(positions[b], quats[b]).all())
            structure_com = np.average(positions[b, :, :2], weights=self._masses, axis=0)
            table_supported = bool(
                np.all(np.abs(support[:2] - self._table_xy) <= self._table_half - self._balance_margin)
                and np.all(np.abs(structure_com - self._table_xy) <= self._table_half - self._balance_margin)
            )
            support_on_table = abs(support[2] - self._halves[0, 2] - self._table_z) <= self._tol and table_supported
            support_balanced = self._over_support(structure_com, support, yaw[0])
            gap = beam[2] - self._halves[1, 2] - support[2] - self._halves[0, 2]
            beam_contact = abs(gap) <= self._tol and self._beam_overlaps_support(support, beam, yaw)
            beam_balanced = self._over_support(beam[:2], support, yaw[0])
            extents = np.array([self._extent(i, angle) for i, angle in enumerate(yaw)])
            oh = self._direction * (beam[1] - support[1]) + extents[1, 1] - extents[0, 1]
            overhang[b] = oh
            oh_ok = abs(oh - self._target) <= self._overhang_tol
            flat = bool(np.all(np.abs(_zaxis_from_quat(quats[b])[:, 2]) >= np.cos(np.deg2rad(5))))
            contact = bool(flat and support_on_table and beam_contact and nonpenetrating)
            balanced = bool(contact and support_balanced and beam_balanced)
            precise = bool(contact and oh_ok)
            goal_now[b] = balanced and precise and released[b]
            contact_progress[b] = 0.25 * float(contact)
            balance_progress[b] = 0.25 * float(balanced)
            overhang_progress[b] = 0.25 * float(precise)
            release_progress[b] = 0.25 * float(goal_now[b])
            shaping[b] = contact_progress[b] + balance_progress[b] + overhang_progress[b] + release_progress[b]

        return (
            goal_now,
            shaping,
            {
                "overhang_m": overhang.astype(np.float32),
                "contact_progress": contact_progress.astype(np.float32),
                "balance_progress": balance_progress.astype(np.float32),
                "overhang_progress": overhang_progress.astype(np.float32),
                "release_progress": release_progress.astype(np.float32),
            },
        )


# ===========================================================================
# 013 — rectangle tiling (coverage-scored)
# ===========================================================================


class RectangleEvaluator(ReasoningStateEvaluator):
    """Score tiling shape and radial translation with native placement tiers.

    The area-weighted footprint centroid defines translation independently of
    the chosen tiling. A tier permits translating the entire arrangement by at
    most its radius; gaps, overlap, orientation and support remain native.
    """

    placement_tolerance_keys = ("placement_tol_m",)
    max_drift_m = 0.003
    _RES = 0.003  # raster resolution (m)

    def object_joints(self) -> tuple[str, ...]:
        return layout.RECT_LONG_J + layout.RECT_SHORT_J

    def _configure(self, goal: dict[str, Any]) -> None:
        self._halves = [np.asarray(h, dtype=np.float64) for h in goal["halves"]]
        for joint, half in zip(self.object_joints(), self._halves, strict=True):
            body = self.model.body(int(self.model.jnt_bodyid[self.model.joint(joint).id])).name
            if not np.allclose(self.model.geom_size[self.model.geom(f"{body}_col").id], half, rtol=0, atol=1e-9):
                raise ValueError(f"rectangle goal geometry differs from the compiled piece {joint}")
        self._center = np.asarray(goal["rect_center"], dtype=np.float64)
        self._translation_tol = float(goal["placement_tol_m"])
        self._areas = np.prod(np.asarray(self._halves)[:, :2], axis=1)
        self._w = float(goal["rect_w"])
        self._h = float(goal["rect_h"])
        outline = self.model.geom_size[self.model.geom("rect_target_e0").id, 0] - layout.RECT_OUTLINE_T
        if not np.isclose(2 * outline, self._w, rtol=0, atol=1e-6):
            raise ValueError("rectangle goal outline differs from the compiled outline")
        self._yaw = float(goal["rect_yaw"])
        self._unc_max = float(goal["uncovered_frac_max"])
        self._exc_max = float(goal["excess_frac_max"])
        self._ovl_max = float(goal["overlap_frac_max"])
        self._tilt_max = float(goal["tilt_max_rad"])
        self._table_z = float(goal["table_top_z"])
        # Sample the outline and a margin ring in the outline's own frame, then place them in the world.
        margin = 0.05
        xs = np.arange(-self._w / 2 - margin, self._w / 2 + margin, self._RES)
        ys = np.arange(-self._h / 2 - margin, self._h / 2 + margin, self._RES)
        gx, gy = np.meshgrid(xs, ys)
        local = np.stack([gx.ravel(), gy.ravel()], axis=1)
        c, s = np.cos(self._yaw), np.sin(self._yaw)
        self._samples = self._center + local @ np.array([[c, s], [-s, c]])
        self._in_rect = (np.abs(local[:, 0]) <= self._w / 2 + 1e-10) & (np.abs(local[:, 1]) <= self._h / 2 + 1e-10)
        self._rect_area = float(self._w * self._h)
        self._cell_area = float(self._RES * self._RES)

    def _coverage(self, pos, yaws) -> tuple[float, float, float]:
        covered = np.zeros(self._samples.shape[0], dtype=bool)
        interior_count = np.zeros(self._samples.shape[0], dtype=np.int32)
        # Touching piece edges cover a sample but do not overlap in area.
        # Sub-picometre centroid roundoff must not turn an edge into a raster
        # row of overlapping solids after a permitted translation.
        edge_epsilon = 1e-10
        for i in range(pos.shape[0]):
            dx = self._samples[:, 0] - pos[i, 0]
            dy = self._samples[:, 1] - pos[i, 1]
            half = (self._halves[i][0], self._halves[i][1])
            covered |= point_in_footprint(dx, dy, yaws[i], half, margin_m=edge_epsilon)
            interior_count += point_in_footprint(dx, dy, yaws[i], half, margin_m=-edge_epsilon).astype(np.int32)
        in_rect = self._in_rect
        uncovered = float(np.mean(~covered[in_rect]))
        overlap_pts = int(np.sum(in_rect & (interior_count >= 2)))
        overlap = overlap_pts * self._cell_area / self._rect_area
        excess_pts = int(np.sum(covered & (~in_rect)))
        excess = excess_pts * self._cell_area / self._rect_area
        return uncovered, excess, overlap

    def _partial_coverage(self, pos, yaws, eligible):
        """Cover the target with released pieces under a bounded rigid translation."""
        if not eligible.any():
            return 1.0, 0.0, 0.0
        c, s = np.cos(self._yaw), np.sin(self._yaw)
        rotation = np.array([[c, -s], [s, c]])
        local = (pos[:, :2] - self._center) @ rotation
        extents = np.array(
            [_projected_half_xy(half, yaw - self._yaw) for half, yaw in zip(self._halves, yaws, strict=True)]
        )
        limits = np.array([self._w, self._h]) / 2
        eligible = eligible & np.all(np.abs(local) <= extents + limits + self._translation_tol, axis=1)
        if not eligible.any():
            return 1.0, 0.0, 0.0
        offsets = [np.zeros(2)]
        if self._translation_tol > 0:
            # Align an eligible footprint edge with an outline edge. These
            # candidates depend only on released pieces and preserve the tier's
            # radial translation bound.
            xs, ys = [0.0], [0.0]
            for i in np.flatnonzero(eligible):
                for axis, candidates in enumerate((xs, ys)):
                    candidates.extend(
                        (
                            local[i, axis] - extents[i, axis] + limits[axis],
                            local[i, axis] + extents[i, axis] - limits[axis],
                        )
                    )
            offsets.extend(
                np.asarray(value)
                for value in product(sorted(set(xs)), sorted(set(ys)))
                if np.linalg.norm(value) <= self._translation_tol
            )
        indices = np.flatnonzero(eligible)
        halves = np.asarray(self._halves)[indices, :2]
        dx = self._samples[None, :, 0] - pos[indices, 0, None]
        dy = self._samples[None, :, 1] - pos[indices, 1, None]
        half_xy = (halves[:, 0, None], halves[:, 1, None])
        best = (1.0, 0.0, 0.0)
        for offset in offsets:
            shift = offset @ rotation.T
            covered = point_in_footprint(dx + shift[0], dy + shift[1], yaws[indices, None], half_xy, margin_m=1e-10)
            interior = point_in_footprint(dx + shift[0], dy + shift[1], yaws[indices, None], half_xy, margin_m=-1e-10)
            # Supplies outside the outline are unplaced work. They cannot
            # subtract coverage already earned by another released piece.
            inside = np.mean(covered[:, self._in_rect], axis=1)
            excess = covered[:, ~self._in_rect].sum(axis=1) * self._cell_area / self._rect_area
            participating = inside > excess
            combined = covered[participating].any(axis=0)
            overlap = interior[participating].sum(axis=0) >= 2
            coverage = (
                float(np.mean(~combined[self._in_rect])),
                float(combined[~self._in_rect].sum() * self._cell_area / self._rect_area),
                float(overlap[self._in_rect].sum() * self._cell_area / self._rect_area),
            )
            if sum(coverage) < sum(best):
                best = coverage
        return best

    def _score_with_grasps(self, positions, quats, yaws, grasped):
        released = ~grasped.any(axis=1)
        batch = positions.shape[0]
        goal_now = np.zeros(batch, bool)
        shaping = np.zeros(batch)
        unc = np.zeros(batch)
        exc = np.zeros(batch)
        ovl = np.zeros(batch)
        translation = np.zeros(batch)
        for b in range(batch):
            zaxis = _zaxis_from_quat(quats[b])
            flat = np.abs(zaxis[:, 2]) >= np.cos(self._tilt_max)
            on_table = np.array(
                [
                    bool(
                        rests_on_surface(
                            positions[b, i],
                            self._halves[i],
                            self._table_z,
                            z_gap_max_m=_SUPPORT_GAP,
                            z_pen_max_m=_SUPPORT_PEN,
                        )
                    )
                    for i in range(positions.shape[1])
                ]
            )
            nonpenetrating = self._placement_nonpenetrating(
                positions[b], yaws[b], np.asarray(self._halves), quats=quats[b]
            )
            eligible = flat & on_table & nonpenetrating & ~grasped[b]
            scored = positions[b].copy()
            offset = np.average(scored[:, :2], weights=self._areas, axis=0) - self._center
            translation[b] = np.linalg.norm(offset)
            if self._translation_tol > 0:
                scored[:, :2] -= offset
            full_coverage = self._coverage(scored, yaws[b])
            u, e, o = full_coverage
            cover_ok = u <= self._unc_max and e <= self._exc_max and o <= self._ovl_max
            radial_ok = self._translation_tol <= 0 or translation[b] <= self._translation_tol
            physical = bool(flat.all() and on_table.all() and nonpenetrating.all())
            goal_now[b] = bool(physical and cover_ok and radial_ok and released[b])
            if eligible.all() and cover_ok:
                # A complete tiling is graded by its exact centroid translation.
                shaping[b] = (1.0 - min(sum(full_coverage), 1.0)) * float(radial_ok)
            else:
                u, e, o = self._partial_coverage(positions[b], yaws[b], eligible)
                shaping[b] = 1.0 - min(u + e + o, 1.0)
            unc[b], exc[b], ovl[b] = u, e, o
        shaping = np.where(goal_now, 1.0, shaping)
        return (
            goal_now,
            shaping,
            {
                "translation_error_m": translation.astype(np.float32),
                "translation_tolerance_m": self._translation_tol,
                "uncovered_frac": unc.astype(np.float32),
                "excess_frac": exc.astype(np.float32),
                "overlap_frac": ovl.astype(np.float32),
            },
        )


# ===========================================================================
# 017-020 — grid transform copy
# ===========================================================================


class GridTransformEvaluator(ReasoningStateEvaluator):
    """Score each released answer footprint against its assigned visible cell boundary."""

    footprint_placement_reward = True
    placement_tolerance_keys = ("place_tol_m",)
    max_drift_m = 0.003

    def object_joints(self) -> tuple[str, ...]:
        return layout.GRID_ANSWER_JOINTS

    def _configure(self, goal: dict[str, Any]) -> None:
        self._targets = np.asarray(goal["targets"], dtype=np.float64)
        self._half = np.asarray(goal["cube_half"], dtype=np.float64)
        for body in layout.GRID_CLUE_BODIES + layout.GRID_ANSWER_BODIES:
            compiled = self.model.geom_size[self.model.geom(f"{body}_col").id]
            if not np.allclose(compiled, self._half, rtol=0, atol=1e-9):
                raise ValueError(f"grid goal cube size differs from the compiled cube {body}")
        if self._uses_footprint_reward:
            marker_names = [name for name in goal["marker_bodies"] if name.startswith("s30a_grid_cell")]
            marker_centers = np.array([goal["marker_bodies"][name][:2] for name in marker_names])
            marker_ids = np.argmin(
                np.linalg.norm(self._targets[:, None, :] - marker_centers[None, :, :], axis=-1), axis=1
            )
            if not np.allclose(marker_centers[marker_ids], self._targets, rtol=0, atol=1e-9):
                raise ValueError("grid targets must match their visible compiled cell markers")
            self._cell_half = np.array(
                [
                    self.model.geom_size[self.model.geom(f"{marker_names[i].removeprefix('s30a_')}_mark").id, :2]
                    for i in marker_ids
                ]
            )
            self._cell_yaw = np.array([float(goal["marker_yaws"].get(marker_names[i], 0.0)) for i in marker_ids])
        self._tol = float(goal["place_tol_m"])
        self._table_z = float(goal["table_top_z"])
        self._clue_boxes = None
        if self._placement_is_tier or self._uses_footprint_reward:
            clue_positions = np.column_stack(
                (
                    np.asarray(goal["clue_cells"], dtype=np.float64),
                    np.full(len(goal["clue_cells"]), self._table_z + self._half[2]),
                )
            )
            self._clue_boxes = (clue_positions, np.zeros(len(clue_positions)), self._half)

    def _score_with_grasps(self, positions, quats, yaws, grasped):
        if self._uses_footprint_reward:
            overhang = footprint_overhang(positions, quats, self._half, self._targets, self._cell_half, self._cell_yaw)
            quality = footprint_credit(overhang)
            for b in range(positions.shape[0]):
                footprint_yaws, vertical = cube_planar_orientations(quats[b])
                eligible = self._placement_nonpenetrating(
                    positions[b], footprint_yaws, self._half, fixed_boxes=self._clue_boxes, quats=quats[b]
                )
                eligible &= ~grasped[b]
                eligible &= rests_on_surface(
                    positions[b], self._half, self._table_z, z_gap_max_m=_SUPPORT_GAP, z_pen_max_m=_SUPPORT_PEN
                )
                eligible &= vertical >= np.cos(np.deg2rad(5))
                quality[b] *= eligible
            placed = (overhang <= 1e-9) & (quality > 0)
            return (
                placed.all(axis=1),
                quality.mean(axis=1),
                {"num_placed": placed.sum(axis=1), "placement_overhang_m": overhang, "placement_credit": quality},
            )
        batch = positions.shape[0]
        goal_now = np.zeros(batch, bool)
        shaping = np.zeros(batch)
        n_placed = np.zeros(batch, np.int64)
        for b in range(batch):
            footprint_yaws, _ = cube_planar_orientations(quats[b])
            eligible = self._placement_nonpenetrating(
                positions[b],
                footprint_yaws,
                self._half,
                fixed_boxes=self._clue_boxes,
                quats=quats[b],
            )
            placed = 0
            for k in range(positions.shape[1]):
                p = positions[b, k]
                xy_ok = bool(np.linalg.norm(p[:2] - self._targets[k]) <= self._tol)
                on_table = bool(
                    rests_on_surface(p, self._half, self._table_z, z_gap_max_m=_SUPPORT_GAP, z_pen_max_m=_SUPPORT_PEN)
                )
                if xy_ok and on_table and eligible[k] and not grasped[b, k]:
                    placed += 1
            n_placed[b] = placed
            goal_now[b] = bool(placed == positions.shape[1])
            shaping[b] = placed / positions.shape[1]
        shaping = np.where(goal_now, 1.0, shaping)
        return goal_now, shaping, {"num_placed": n_placed}


__all__ = [
    "EqualTowersEvaluator",
    "ClearPassageEvaluator",
    "ThreeStepsEvaluator",
    "HeightMapEvaluator",
    "CantileverEvaluator",
    "RectangleEvaluator",
    "GridTransformEvaluator",
]
