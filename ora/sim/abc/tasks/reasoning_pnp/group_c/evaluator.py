"""Physical, exploit-resistant evaluators for the ``reasoning_pnp_c`` group.

Two duck-typed evaluators cover the ten tasks:

* ``CubeRegionEvaluator``
  — the nine counting / grouping tasks (042-050). It reads a per-episode goal from
  ``RandomizationState.metadata["goal"]``, extracts every pool cube's free-joint pose
  from ``qpos``, computes per-cube physical validity (upright + table-supported +
  not stacked), assigns cubes to visible regions or cells by full-footprint geometry,
  and dispatches to a per-``kind`` predicate.
* ``BarLengthEvaluator``
  — the length task (055): bars laid end to end along a lane.

Both score from complete ``qpos`` (object poses and all robot joint positions)
and known geometry, so a single world and a batched world score the same,
and partial placement credit is independent of stability. Success requires
release and the current geometric goal.
"""

from __future__ import annotations

import math
from copy import copy, deepcopy
from typing import Any, Mapping

import mujoco
import numpy as np
from abc_sim.task_eval.base import TaskEvalResult
from abc_sim.task_specs import SimTaskSpec

from ora.sim.abc.tasks.reasoning_pnp._common import (
    ObjectGraspDetector,
    SuccessTracker,
    free_joint_adr,
    initial_object_arrays,
    normalize_task_progress,
)
from ora.sim.abc.tasks.reasoning_pnp._predicates import yaw_from_quat
from ora.sim.abc.tasks.reasoning_pnp.group_c.common import (
    MAX_DRIFT_M,
    flat_rest,
    footprint_aabb,
    footprint_in_rect,
    footprint_overlaps_rect,
    on_mark,
    rests_on_table,
)
from ora.sim.abc.tasks.reasoning_pnp.group_c.scene_build import REGION_BORDER_HALF_M
from ora.sim.abc.tasks.reasoning_pnp.physical_geometry import quaternion_matrix
from ora.sim.abc.tasks.reasoning_pnp.placement_reward import (
    PROFILE_VERSION,
    PlacementRewardMixin,
    footprint_credit,
    footprint_overhang,
    footprint_overlap_areas,
)

DISTRACTOR_DISTURB_TOL_M = MAX_DRIFT_M


class _GroupCEvaluatorBase(PlacementRewardMixin):
    """Shared binding / release / success / reward scaffolding."""

    def __init__(
        self,
        *,
        model: mujoco.MjModel,
        spec: SimTaskSpec,
        control_dt: float = 0.034,
        placement_reward_profile: str = PROFILE_VERSION,
        **options: Any,
    ) -> None:
        self._init_placement_profile(placement_reward_profile, dict(control_dt=control_dt, **options))
        self.spec = spec
        self.control_dt = float(control_dt)
        self.options = dict(options)
        self._goal: dict[str, Any] = {}
        self._initial_progress = 0.0
        self.max_drift_m = MAX_DRIFT_M
        self._object_joints: tuple[str, ...] = ()
        self.model = model
        self.reset(nworld=1)

    # ---- binding ----------------------------------------------------------

    def _bind_objects(self, joints: tuple[str, ...]) -> None:
        self._object_joints = tuple(joints)
        self._grasp_detector = ObjectGraspDetector(self.model, self._object_joints)
        geometry_model = copy(self.model)
        geometry_model.body_pos[:] = self._marker_body_pos
        geometry_model.body_quat[:] = self._marker_body_quat
        self._bind_physical_geometry(geometry_model, self._object_joints)
        self._obj_adr = np.asarray([free_joint_adr(self.model, j) for j in self._object_joints], dtype=np.int32)
        self._joint_index = {j: i for i, j in enumerate(self._object_joints)}

    def reset(self, *, nworld: int = 1) -> None:
        self._nworld = int(nworld)
        self._latch = SuccessTracker(self._nworld)
        self._reset_placement_profile(self._nworld)

    def configure_from_randomization(self, model: mujoco.MjModel, randomization: object) -> None:
        if model is not self.model:
            self.model = model
        metadata = getattr(randomization, "metadata", None)
        if metadata is None and isinstance(randomization, Mapping):
            metadata = randomization.get("metadata")
        goal = metadata.get("goal") if isinstance(metadata, Mapping) else None
        if isinstance(goal, Mapping):
            self._goal = dict(goal)
            self._marker_body_pos = model.body_pos.copy()
            self._marker_body_quat = model.body_quat.copy()
            if "model_state" in metadata:
                for field, target in (
                    ("body_pos", self._marker_body_pos),
                    ("body_quat", self._marker_body_quat),
                ):
                    saved = metadata["model_state"][field]
                    values = np.asarray(saved["values"], dtype=target.dtype)
                    if tuple(saved["shape"]) != target.shape or values.shape != target.shape:
                        raise ValueError(f"saved {field} shape does not match the compiled model")
                    if not np.isfinite(values).all():
                        raise ValueError(f"saved {field} must contain only finite values")
                    target[:] = values
            else:
                for name, xy in metadata.get("marker_positions", {}).items():
                    self._marker_body_pos[model.body(name).id, :2] = xy
            self.max_drift_m = float(goal.get("max_drift_m", self.max_drift_m))
            free = {model.joint(i).name for i in range(model.njnt) if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE}
            if free != set(goal["object_joints"]):
                raise ValueError(
                    f"reasoning_pnp_c: scene free bodies {sorted(free)} differ from the goal's {goal['object_joints']}"
                )
            self._bind_objects(tuple(goal["object_joints"]))
            self._configure(self._goal)
        self._initial_progress = 0.0
        if isinstance(metadata, Mapping) and ("initial_object_poses" in metadata or "model_state" in metadata):
            positions, quats, yaws = initial_object_arrays(metadata, self._object_joints)
            _, self._initial_progress, _ = self._score_world(
                positions, quats, yaws, np.zeros(len(positions), dtype=bool)
            )
            normalize_task_progress(np.array([self._initial_progress]), self._initial_progress)
        self.reset(nworld=self._nworld)
        self._configure_placement_profile(model, metadata)

    def _configure(self, goal: dict[str, Any]) -> None:  # pragma: no cover - optional
        return None

    # ---- per-world physical state -----------------------------------------

    def evaluate_qpos_batch(self, qpos_batch: np.ndarray) -> TaskEvalResult:
        qpos = np.asarray(qpos_batch, dtype=np.float64)
        if qpos.ndim != 2 or qpos.shape[1] != self.model.nq:
            raise ValueError(f"expected qpos batch shape (B, {self.model.nq}), got {qpos.shape}")
        if not self._goal:
            raise ValueError("evaluator not configured: no goal metadata was provided")
        if qpos.shape[0] != self._nworld:
            self.reset(nworld=qpos.shape[0])

        positions = np.stack([qpos[:, a : a + 3] for a in self._obj_adr], axis=1)  # (B, n, 3)
        quats = np.stack([qpos[:, a + 3 : a + 7] for a in self._obj_adr], axis=1)  # (B, n, 4)
        yaws = yaw_from_quat(quats)  # (B, n)
        grasped = self._grasp_detector.grasped(qpos)
        released = ~grasped.any(axis=1)

        batch = qpos.shape[0]
        goal_now = np.zeros((batch,), dtype=bool)
        progress = np.zeros((batch,), dtype=np.float64)
        per_world_metrics: list[dict[str, Any]] = []
        for b in range(batch):
            g, p, m = self._score_world(positions[b], quats[b], yaws[b], grasped[b])
            goal_now[b] = g
            progress[b] = p
            per_world_metrics.append(m)

        success = self._latch.advance(goal_now)
        progress = np.where(goal_now, 1.0, progress)
        reward = normalize_task_progress(progress, self._initial_progress).astype(np.float32)

        metrics: dict[str, Any] = {
            "goal_configured": True,
            "kind": self._goal.get("kind", ""),
            "goal_satisfied_now": goal_now,
            "released": released,
            "num_grasped": grasped.sum(axis=1),
            "progress": reward.copy(),
            "training_reward": reward.copy(),
            "benchmark_reward": success.astype(np.float32),
            "raw_progress": progress.astype(np.float32),
            "initial_progress": np.full(batch, self._initial_progress, dtype=np.float32),
            "progress_reward_version": "reasoning_pnp_remaining_work_v1",
            "hold_steps": self._latch.hold_steps.copy(),
            "stability_steps": int(self._latch.stability_steps),
            "stable_seconds": (self._latch.hold_steps * self.control_dt).astype(np.float32),
            "completed": self._latch.completed.copy(),
            "collapse_events": self._latch.collapse_events.copy(),
            "ever_success": self._latch.ever_success.copy(),
        }
        if per_world_metrics:
            for key in per_world_metrics[0]:
                metrics[key] = np.asarray([m[key] for m in per_world_metrics])
        metrics["sampled_attributes"] = [deepcopy(self._goal.get("sampled_attributes", {})) for _ in range(batch)]
        return self._compose_placement_result(qpos, TaskEvalResult(reward=reward, success=success, metrics=metrics))

    def _score_world(
        self, pos: np.ndarray, quats: np.ndarray, yaws: np.ndarray, grasped: np.ndarray
    ) -> tuple[bool, float, dict[str, Any]]:  # pragma: no cover - abstract
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Cube physical validity helpers (single world).
# ---------------------------------------------------------------------------


def _cube_clear(pos: np.ndarray, flat: np.ndarray, half: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(flat, grounded, clear)`` per cube for one world.

    ``clear`` = resting flat on any face, table-supported, and with no other cube
    stacked on top of it. A floating / stacked / tipped cube is never ``clear``,
    so it is never counted toward a goal.
    """

    n = pos.shape[0]
    upright = np.asarray(flat, dtype=bool)
    grounded = np.asarray([rests_on_table(pos[i], half) for i in range(n)], dtype=bool)
    has_on_top = np.zeros((n,), dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if (
                rests_on_table(pos[j], half, table_z=float(pos[i, 2] + half))
                and math.hypot(pos[j, 0] - pos[i, 0], pos[j, 1] - pos[i, 1]) < 2.0 * half
            ):
                has_on_top[i] = True
                break
    clear = upright & grounded & ~has_on_top
    return upright, grounded, clear


class CubeRegionEvaluator(_GroupCEvaluatorBase):
    """Score the nine cube counting/grouping tasks, dispatching on ``goal["kind"]``."""

    @property
    def placement_tolerance_keys(self) -> tuple[str, ...]:
        if self._goal.get("kind") == "quantity":
            return ("region_placement_tolerance_m",)
        if self._goal.get("kind") == "divide":
            return ("region_tolerance_m",)
        if self._goal.get("kind") == "balance":
            return ("region_tolerance_m",)
        if self._goal.get("kind") == "order":
            return ("region_placement_tol_m",)
        if self._goal.get("kind") == "split":
            return ("split_placement_tol_m",)
        return ("mark_tol_m",) if self._goal.get("kind") in ("ten_frame", "array", "columns", "pairs") else ()

    def _configure(self, goal: dict[str, Any]) -> None:
        self._half = float(goal["cube_half"])
        self._clear_m = float(goal["region_clearance_m"])
        self._mark_tol = float(goal["mark_tol_m"])
        for joint in goal["object_joints"]:
            half = self.model.geom_size[self.model.geom(f"{joint.removesuffix('_joint')}_col").id]
            if not np.allclose(half, self._half, atol=1e-9):
                raise ValueError(f"reasoning_pnp_c: goal cube half {self._half} misdescribes {joint} ({half})")
        if goal["kind"] == "quantity":
            x_lo, x_hi, y_lo, y_hi = goal["result_rect"]
            compiled = (
                float(self.model.geom_size[self.model.geom("q_result_b0").id][0]) - REGION_BORDER_HALF_M,
                float(self.model.geom_size[self.model.geom("q_result_b2").id][1]) - REGION_BORDER_HALF_M,
            )
            if not np.allclose(compiled, ((x_hi - x_lo) / 2, (y_hi - y_lo) / 2), atol=1e-9):
                raise ValueError(f"reasoning_pnp_c: goal result region misdescribes the compiled outline {compiled}")
        if self._uses_footprint_reward:
            self._configure_footprint_geometry()

    @property
    def footprint_placement_reward(self) -> bool:
        return self._goal.get("kind") in {
            "quantity",
            "order",
            "split",
            "balance",
            "divide",
            "ten_frame",
            "array",
            "pairs",
        }

    def _configure_footprint_geometry(self) -> None:
        """Bind scoring to the compiled visible cells or rectangular outlines."""
        kind = self._goal["kind"]
        self._footprint_regions = []
        if kind in ("ten_frame", "array"):
            prefix = "tf_cell" if kind == "ten_frame" else "ar_cell"
            for index, cell in enumerate(self._goal["cells"]):
                gid = self.model.geom(f"{prefix}_{index}").id
                if self.model.geom_type[gid] != mujoco.mjtGeom.mjGEOM_BOX:
                    raise ValueError(f"{prefix}_{index} must be a visible rectangular cell")
                bid = self.model.geom_bodyid[gid]
                if self.model.body_parentid[bid] != 0 or not np.allclose(self.model.geom_pos[gid, :2], 0.0, atol=1e-12):
                    raise ValueError(f"{prefix}_{index} requires a world-parented centered marker")
                if not np.allclose(self.model.geom_quat[gid], (1, 0, 0, 0), atol=1e-12):
                    raise ValueError(f"{prefix}_{index} must encode its rotation on the marker body")
                center = self._marker_body_pos[bid, :2] + self.model.geom_pos[gid, :2]
                if not np.allclose(center, cell, rtol=0, atol=1e-9):
                    raise ValueError(f"{prefix}_{index} position differs from the task goal")
                yaw = float(yaw_from_quat(self._marker_body_quat[bid]))
                self._footprint_regions.append((center.copy(), self.model.geom_size[gid, :2].copy(), yaw))
            return
        names_and_keys = {
            "quantity": [("q_result", "result_rect")],
            "order": [("or_delivery", "delivery_rect")],
            "split": [("s_area_a", "area_a"), ("s_area_b", "area_b")],
            "balance": [("v_area_a", "area_a"), ("v_area_b", "area_b")],
        }
        if kind == "divide":
            named = [(f"dv_group_{i}", rect) for i, rect in enumerate(self._goal["group_rects"])]
            named.append(("dv_remainder", self._goal["remainder_rect"]))
        elif kind == "pairs":
            named = [(f"pr_pair_{i}", rect) for i, rect in enumerate(self._goal["pair_rects"])]
            named.append(("pr_remainder", self._goal["remainder_rect"]))
        else:
            named = [(name, self._goal[key]) for name, key in names_and_keys[kind]]
        for name, rect in named:
            gids = [self.model.geom(f"{name}_b{i}").id for i in range(4)]
            for gid in gids:
                bid = self.model.geom_bodyid[gid]
                if self.model.body_parentid[bid] != 0 or not np.allclose(
                    self._marker_body_quat[bid], (1, 0, 0, 0), atol=1e-12
                ):
                    raise ValueError(f"{name} requires its declared axis-aligned world-parented outline")
                if not np.allclose(self.model.geom_quat[gid], (1, 0, 0, 0), atol=1e-12):
                    raise ValueError(f"{name} border geometry must be axis aligned")
            centers = np.asarray(
                [self._marker_body_pos[self.model.geom_bodyid[gid], :2] + self.model.geom_pos[gid, :2] for gid in gids]
            )
            actual = np.array([centers[2, 0], centers[3, 0], centers[1, 1], centers[0, 1]])
            if not np.allclose(actual, rect, rtol=0, atol=1e-9):
                raise ValueError(f"{name} outline differs from the task goal")
            center = np.array([(actual[0] + actual[1]) / 2, (actual[2] + actual[3]) / 2])
            half = np.array([(actual[1] - actual[0]) / 2, (actual[3] - actual[2]) / 2])
            self._footprint_regions.append((center, half, 0.0))

    def _score_footprint_world(self, pos, quats, yaws, clear, released, eligible, grasped):
        """Score exact task assignments with continuous per-piece boundary quality."""
        kind = self._goal["kind"]
        active = np.asarray(self._active_idx(), dtype=int)
        errors = np.stack(
            [
                footprint_overhang(pos, quats, np.full(3, self._half), center, half, yaw)
                for center, half, yaw in self._footprint_regions
            ],
            axis=1,
        )
        nearest = np.argmin(errors, axis=1)
        # Region occupancy requires positive projected area; boundary-only contact is clear.
        overlaps = footprint_overlap_areas(pos, quats, np.full(3, self._half), self._footprint_regions)
        if kind == "pairs":
            # Each cube belongs to the pad with maximum intersection area.
            # Equal areas use the first pad in the task's declared order.
            nearest = np.argmax(overlaps, axis=1)
        error = errors[np.arange(len(pos)), nearest]
        quality = footprint_credit(error)
        valid = clear & eligible
        assigned = np.where((quality > 0) & valid, nearest, -1)
        if kind == "pairs":
            assigned = np.where((overlaps[np.arange(len(pos)), nearest] > 0) & valid, nearest, -1)
        contained = valid & (error <= 1e-9)
        quality = quality * valid
        metrics = {"footprint_overhang_m": error.copy(), "footprint_credit": quality.copy()}
        if kind == "pairs":
            half_z = self._half * np.abs(quaternion_matrix(quats)[:, 2, :]).sum(axis=1)
            resting = np.asarray([rests_on_table(point, extent) for point, extent in zip(pos, half_z)])
            owners = np.where((overlaps[np.arange(len(pos)), nearest] > 0) & resting & ~grasped, nearest, -1)
            return self._score_footprint_pairs(pos, active, owners, contained, quality, released, metrics, overlaps)
        if kind in ("ten_frame", "array"):
            target = (
                set(range(len(self._footprint_regions))) if kind == "ten_frame" else set(self._goal["target_cells"])
            )
            board = tuple(self._goal["frame_rect" if kind == "ten_frame" else "board_rect"])
            positioned = set()
            weighted = 0.0
            exact = 0
            bad = False
            for cell in range(len(self._footprint_regions)):
                occupants = [i for i in active if assigned[i] == cell]
                if cell in target and len(occupants) == 1:
                    index = occupants[0]
                    positioned.add(index)
                    weighted += quality[index]
                    exact += int(contained[index])
                elif occupants:
                    bad = True
            unused = [i for i in active if i not in positioned]
            board_center = np.array([(board[0] + board[1]) / 2, (board[2] + board[3]) / 2])
            board_half = np.array([(board[1] - board[0]) / 2, (board[3] - board[2]) / 2])
            board_overlap = (
                footprint_overlap_areas(pos, quats, np.full(3, self._half), [(board_center, board_half, 0.0)])[:, 0] > 0
            )
            extra = sum(valid[i] and board_overlap[i] for i in unused)
            unused_ok = all(not board_overlap[i] for i in unused)
            if kind == "ten_frame":
                unused_ok = unused_ok and len(unused) == self._goal["spare_count"] and all(valid[i] for i in unused)
            preserved = self._prefilled_ok(pos)
            goal = bool(released and exact == len(target) and not bad and unused_ok and preserved)
            # Each target cell contributes its own placement credit.
            # Board clutter and spare counts remain completion requirements.
            progress = weighted / len(target) * float(preserved)
            metrics.update(
                filled_cells=exact, weighted_placements=weighted, extra_on_board=extra, spare_outside=unused_ok
            )
            if kind == "array":
                metrics["unused_off_board"] = unused_ok
            return goal, progress, metrics
        counts = np.array([np.count_nonzero(assigned[active] == r) for r in range(len(self._footprint_regions))])
        exact_counts = np.array(
            [np.count_nonzero((nearest[active] == r) & contained[active]) for r in range(len(self._footprint_regions))]
        )
        weights = np.array([quality[active][assigned[active] == r].sum() for r in range(len(self._footprint_regions))])
        all_clear = bool(np.all(valid[active]))
        if kind == "quantity":
            target = int(self._goal["target"])
            wrong = [self._joint_index[j] for j in self._goal["other_joints"]]
            wrong_touching = [i for i in wrong if overlaps[i, 0] > 0]
            straddle = any(error[i] > 1e-9 and overlaps[i, 0] > 0 for i in active)
            goal = bool(released and all_clear and exact_counts[0] == target and not straddle and not wrong_touching)
            penalty = 2 * max(int(counts[0]) - target, 0) + sum(valid[i] for i in wrong_touching)
            progress = max(0.0, (weights[0] - penalty) / target)
            metrics.update(
                count_in_result=int(exact_counts[0]),
                wrong_color_in_result=len(wrong_touching),
                target=target,
                straddle=straddle,
                all_clear=all_clear,
            )
        elif kind == "order":
            order = self._goal["order"]
            colors = self._goal["colors_by_joint"]
            total = sum(order.values())
            weighted = 0.0
            exact_match = True
            for color, target in order.items():
                indices = [i for i in active if colors[self._object_joints[i]] == color and assigned[i] == 0]
                weighted += sum(quality[i] for i in indices) - 2 * max(len(indices) - target, 0)
                exact_count = sum(contained[i] for i in indices)
                metrics[f"delivered_{color}"] = exact_count
                exact_match &= exact_count == target
            straddle = any(error[i] > 1e-9 and overlaps[i, 0] > 0 for i in active)
            nonpenetrating = bool(eligible.all())
            preserved = self._prefilled_ok(pos) and self._distractor_ok(pos)
            goal = bool(released and all_clear and exact_match and not straddle and nonpenetrating and preserved)
            progress = max(0.0, weighted / total) * float(preserved)
            metrics.update(nonpenetrating=nonpenetrating, straddle=straddle)
        elif kind == "split":
            target = int(self._goal["target"])
            straddle = any(error[i] > 1e-9 and np.any(overlaps[i] > 0) for i in active)
            preserved = self._distractor_ok(pos)
            goal = bool(released and all_clear and np.all(exact_counts == target) and not straddle and preserved)
            progress = float(weights.sum() / (2 * target)) if np.all(counts <= target) and preserved else 0.0
            metrics.update(
                count_a=int(exact_counts[0]), count_b=int(exact_counts[1]), straddle=straddle, all_clear=all_clear
            )
        elif kind == "balance":
            values = np.array([self._goal["values"][self._object_joints[i]] for i in active])
            total_value = float(values.sum())
            sums = np.array([values[(nearest[active] == r) & contained[active]].sum() for r in range(2)])
            weighted_values = np.array([(values * quality[active])[assigned[active] == r].sum() for r in range(2)])
            balanced = 2 * min(weighted_values) / total_value
            placed = weights.sum() / len(active)
            goal = bool(released and all_clear and contained[active].all() and sums[0] == sums[1])
            progress = (5 * balanced + 2 * placed) / 7
            metrics.update(
                sum_a=int(sums[0]),
                sum_b=int(sums[1]),
                placed=int(contained[active].sum()),
                balanced_value_fraction=balanced,
                placed_fraction=placed,
                all_clear=all_clear,
            )
        elif kind == "divide":
            group_size = int(self._goal["group_size"])
            groups = int(self._goal["n_groups"])
            remainder = int(self._goal["n_remainder"])
            complete = int(np.count_nonzero(exact_counts[:-1] == group_size))
            complete_quality = weights[:-1][counts[:-1] == group_size].sum()
            remainder_quality = weights[-1] - 2 * max(int(counts[-1]) - remainder, 0)
            preserved = self._distractor_ok(pos)
            goal = bool(
                released
                and all_clear
                and contained[active].all()
                and complete == groups
                and exact_counts[-1] == remainder
                and np.all((exact_counts[:-1] == 0) | (exact_counts[:-1] == group_size))
                and preserved
            )
            progress = max(0.0, (complete_quality + remainder_quality) / len(active)) * float(preserved)
            metrics.update(complete_groups=complete, remainder=int(exact_counts[-1]), count_score=progress)
        else:
            raise ValueError(f"unsupported footprint task kind {kind}")
        return goal, float(progress), metrics

    def _score_footprint_pairs(self, pos, active, assigned, contained, quality, released, metrics, overlaps):
        pair_marks = np.asarray(self._goal["pair_marks"])
        target_pairs = int(self._goal["n_pairs"])
        target_remainder = int(self._goal["n_remainder"])
        pair_credit = []
        pair_overfilled = []
        pair_duplicate_marks = []
        pair_wrong_color = []
        distractors = np.asarray([self._joint_index[j] for j in self._goal["distractor_joints"]], dtype=int)
        complete = 0
        partial = False
        for pair, marks in enumerate(pair_marks):
            occupants = active[assigned[active] == pair]
            # Marks retain the two distinct positions within the selected pad;
            # placement quality comes from the pad boundary, without a radius.
            distances = np.linalg.norm(pos[occupants, None, :2] - marks[None, :, :], axis=-1)
            slots = np.argmin(distances, axis=1)
            overfilled = len(occupants) > 2
            duplicate = len(np.unique(slots)) != len(slots)
            wrong_color = bool(np.any(assigned[distractors] == pair))
            invalid = overfilled or duplicate or wrong_color
            pair_credit.append(0.0 if invalid else float(quality[occupants].sum()) / 2)
            pair_overfilled.append(overfilled)
            pair_duplicate_marks.append(duplicate)
            pair_wrong_color.append(wrong_color)
            complete += int(len(occupants) == 2 and not invalid and contained[occupants].all())
            partial |= len(occupants) == 1
        remainder = active[assigned[active] == len(pair_marks)]
        remainder_wrong_color = bool(np.any(assigned[distractors] == len(pair_marks)))
        remainder_credit = (
            float(quality[remainder[0]])
            if target_remainder == 1 and len(remainder) == 1 and not remainder_wrong_color
            else 0.0
        )
        count_score = (2 * sum(pair_credit) + remainder_credit) / len(active)
        distractors_unchanged = self._distractor_ok(pos)
        goal = bool(
            released
            and complete == target_pairs
            and not partial
            and not any(pair_overfilled)
            and not any(pair_duplicate_marks)
            and not any(pair_wrong_color)
            and not remainder_wrong_color
            and len(remainder) == target_remainder
            and np.all(assigned[active] >= 0)
            and contained[active].all()
            and distractors_unchanged
        )
        metrics.update(
            complete_pairs=complete,
            pair_credit=pair_credit,
            pair_overfilled=pair_overfilled,
            pair_duplicate_marks=pair_duplicate_marks,
            pair_wrong_color=pair_wrong_color,
            remainder=len(remainder),
            remainder_credit=remainder_credit,
            remainder_wrong_color=remainder_wrong_color,
            count_score=count_score,
            distractors_unchanged=distractors_unchanged,
            assigned_pad=assigned.copy(),
            pad_overlap_area_m2=overlaps.copy(),
        )
        return goal, float(count_score), metrics

    def _mark_occupants(self, pos, clear, active, marks):
        """Assign each clear cube to its nearest eligible mark in precision tiers.

        Equidistant marks use their declared order. Multiple cubes choosing one
        mark remain multiple occupants, so existing duplicate-count rules apply.
        """
        if not self._placement_is_tier:
            return [
                [i for i in active if clear[i] and on_mark(pos[i, :2], mark, tol_m=self._mark_tol)] for mark in marks
            ]
        distances = np.linalg.norm(pos[active, None, :2] - np.asarray(marks)[None, :, :], axis=-1)
        nearest = np.argmin(distances, axis=1)
        occupants = [[] for _ in marks]
        for row, index in enumerate(active):
            mark = int(nearest[row])
            if clear[index] and distances[row, mark] <= self._mark_tol:
                occupants[mark].append(index)
        return occupants

    # -- shared geometry -----------------------------------------------------

    def _active_idx(self) -> list[int]:
        return [self._joint_index[j] for j in self._goal["active_joints"]]

    def _distractor_ok(self, pos: np.ndarray) -> bool:
        starts = self._goal.get("distractor_start", {})
        return all(
            np.linalg.norm(pos[self._joint_index[joint]] - starts[joint]) <= DISTRACTOR_DISTURB_TOL_M
            for joint in self._goal.get("distractor_joints", ())
        )

    def _prefilled_ok(self, pos: np.ndarray) -> bool:
        tol = float(self._goal.get("disturb_tol_m", 0.008))
        starts = self._goal.get("prefilled_start", {})
        for j, start in starts.items():
            i = self._joint_index[j]
            xy = pos[i, :2]
            if float(np.hypot(xy[0] - start[0], xy[1] - start[1])) > tol:
                return False
        return True

    def _score_world(self, pos, quats, yaws, grasped):
        released = not bool(grasped.any())
        cube = (self._half, self._half, self._half)
        rests = [flat_rest(quats[i], cube) for i in range(pos.shape[0])]
        # A cube flat on any face has a square footprint aligned with a horizontal body axis.
        yaws = np.asarray([yaws[i] if rest is None else rest.yaw for i, rest in enumerate(rests)])
        _, _, clear = _cube_clear(pos, np.asarray([rest is not None for rest in rests]), self._half)
        kind = self._goal["kind"]
        scorer = getattr(self, f"_k_{kind}")
        eligible = self._placement_nonpenetrating(pos, yaws, np.full(3, self._half), quats=quats)
        if self._uses_footprint_reward:
            return self._score_footprint_world(
                pos, quats, yaws, clear & eligible & ~grasped, released, eligible, grasped
            )
        return scorer(pos, yaws, clear & eligible & ~grasped, released, eligible)

    # -- kinds ---------------------------------------------------------------

    def _k_quantity(self, pos, yaws, clear, released, eligible):
        rect = tuple(self._goal["result_rect"])
        q = int(self._goal["target"])
        active = self._active_idx()
        half_xy = (self._half, self._half)
        count_in = 0
        straddle = False
        misplaced = 0
        all_clear = True
        for i in active:
            if not clear[i] or not eligible[i]:
                all_clear = False
            inside = footprint_in_rect(pos[i, :2], half_xy, yaws[i], rect, clearance_m=self._clear_m)
            if self._placement_is_tier:
                # Distance to full-footprint containment, including native clearance.
                extent = self._half * (abs(math.cos(yaws[i])) + abs(math.sin(yaws[i])))
                lower = np.array([rect[0], rect[2]]) + extent + self._clear_m
                upper = np.array([rect[1], rect[3]]) - extent - self._clear_m
                delta = np.maximum(np.maximum(lower - pos[i, :2], pos[i, :2] - upper), 0.0)
                inside = bool(np.linalg.norm(delta) <= float(self._goal["region_placement_tolerance_m"]) + 1e-12)
            overlaps = footprint_overlaps_rect(pos[i, :2], half_xy, yaws[i], rect)
            if inside and clear[i]:
                count_in += 1
            elif overlaps and not inside:
                straddle = True
                misplaced += int(clear[i])
        # A cube of any other color touching the region is a wrong cube.
        wrong_in = sum(
            footprint_overlaps_rect(pos[self._joint_index[j], :2], half_xy, yaws[self._joint_index[j]], rect)
            for j in self._goal["other_joints"]
        )
        goal_now = released and all_clear and not straddle and count_in == q and wrong_in == 0
        wrong_placed = sum(
            clear[self._joint_index[j]]
            and footprint_overlaps_rect(pos[self._joint_index[j], :2], half_xy, yaws[self._joint_index[j]], rect)
            for j in self._goal["other_joints"]
        )
        count_score = 1.0 - min((abs(count_in - q) + wrong_placed + misplaced) / q, 1.0)
        progress = count_score
        return (
            goal_now,
            progress,
            {
                "count_in_result": count_in,
                "wrong_color_in_result": wrong_in,
                "target": q,
                "straddle": straddle,
                "count_score": count_score,
                "all_clear": all_clear,
            },
        )

    def _split_inside(self, xy, half_xy, yaw, rect):
        if not self._placement_is_tier:
            return footprint_in_rect(xy, half_xy, yaw, rect, clearance_m=self._clear_m)
        # Distance to the set of centres whose rotated footprint has native clearance.
        c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
        extent = np.array([c * half_xy[0] + s * half_xy[1], s * half_xy[0] + c * half_xy[1]])
        lower = np.array([rect[0], rect[2]]) + extent + self._clear_m
        upper = np.array([rect[1], rect[3]]) - extent - self._clear_m
        distance = np.linalg.norm(xy - np.clip(xy, lower, upper))
        return distance <= float(self._goal["split_placement_tol_m"]) + 1e-12

    def _k_split(self, pos, yaws, clear, released, eligible):
        clear = clear & eligible
        a = tuple(self._goal["area_a"])
        b = tuple(self._goal["area_b"])
        n_half = int(self._goal["target"])
        active = self._active_idx()
        half_xy = (self._half, self._half)
        ca = cb = 0
        straddle = False
        all_clear = True
        placed = 0
        for i in active:
            if not clear[i]:
                all_clear = False
            in_a = self._split_inside(pos[i, :2], half_xy, yaws[i], a)
            in_b = self._split_inside(pos[i, :2], half_xy, yaws[i], b)
            ov_a = footprint_overlaps_rect(pos[i, :2], half_xy, yaws[i], a)
            ov_b = footprint_overlaps_rect(pos[i, :2], half_xy, yaws[i], b)
            if in_a and clear[i]:
                ca += 1
                placed += 1
            elif in_b and clear[i]:
                cb += 1
                placed += 1
            elif ov_a or ov_b:
                straddle = True
        n = len(active)
        # With an odd count the one left-over cube stays outside both areas.
        goal_now = (
            released
            and all_clear
            and not straddle
            and ca == n_half
            and cb == n_half
            and placed == 2 * n_half
            and self._distractor_ok(pos)
        )
        progress = (
            (min(ca, n_half) + min(cb, n_half))
            / (2 * n_half)
            * float(ca <= n_half and cb <= n_half and self._distractor_ok(pos))
        )
        return (
            goal_now,
            progress,
            {"count_a": ca, "count_b": cb, "n_active": n, "straddle": straddle, "all_clear": all_clear},
        )

    def _balance_region_distance(self, pos, yaw, rect):
        """Minimum XY translation needed for full-footprint region containment."""
        lo_x, lo_y, hi_x, hi_y = footprint_aabb(pos[:2], (self._half, self._half), yaw)
        x0, x1, y0, y1 = rect
        dx = max(x0 + self._clear_m - lo_x, hi_x - x1 + self._clear_m, 0.0)
        dy = max(y0 + self._clear_m - lo_y, hi_y - y1 + self._clear_m, 0.0)
        return math.hypot(dx, dy)

    def _k_balance(self, pos, yaws, clear, released, eligible):
        a = tuple(self._goal["area_a"])
        b = tuple(self._goal["area_b"])
        values = self._goal["values"]
        active = self._active_idx()
        half_xy = (self._half, self._half)
        sum_a = sum_b = 0
        placed = 0
        straddle = False
        all_clear = True
        for i in active:
            j = self._object_joints[i]
            v = int(values[j])
            if not clear[i] or not eligible[i]:
                all_clear = False
            in_a = footprint_in_rect(pos[i, :2], half_xy, yaws[i], a, clearance_m=self._clear_m)
            in_b = footprint_in_rect(pos[i, :2], half_xy, yaws[i], b, clearance_m=self._clear_m)
            if self._placement_is_tier:
                tolerance = float(self._goal["region_tolerance_m"])
                distance_a = self._balance_region_distance(pos[i], yaws[i], a)
                distance_b = self._balance_region_distance(pos[i], yaws[i], b)
                in_a = distance_a <= tolerance and distance_a <= distance_b
                in_b = distance_b <= tolerance and distance_b < distance_a
            ov_a = footprint_overlaps_rect(pos[i, :2], half_xy, yaws[i], a)
            ov_b = footprint_overlaps_rect(pos[i, :2], half_xy, yaws[i], b)
            if in_a and clear[i]:
                sum_a += v
                placed += 1
            elif in_b and clear[i]:
                sum_b += v
                placed += 1
            elif ov_a or ov_b:
                straddle = True
        n = len(active)
        goal_now = released and all_clear and not straddle and placed == n and sum_a == sum_b
        total_value = sum(int(values[self._object_joints[i]]) for i in active)
        # Matched value grows only when both areas receive inventory value.
        balanced_value_fraction = 2.0 * min(sum_a, sum_b) / total_value
        placed_fraction = placed / n
        progress = (5 * balanced_value_fraction + 2 * placed_fraction) / 7
        return (
            goal_now,
            progress,
            {
                "sum_a": sum_a,
                "sum_b": sum_b,
                "placed": placed,
                "balanced_value_fraction": balanced_value_fraction,
                "placed_fraction": placed_fraction,
                "all_clear": all_clear,
                "straddle": straddle,
            },
        )

    def _k_ten_frame(self, pos, yaws, clear, released, eligible):
        cells = [tuple(c) for c in self._goal["cells"]]
        frame = tuple(self._goal["frame_rect"])
        active = self._active_idx()
        half_xy = (self._half, self._half)
        filled = 0
        bad = False
        on_cells: set[int] = set()
        for occupants in self._mark_occupants(pos, clear, active, cells):
            cnt = len(occupants)
            if cnt == 1:
                filled += int(eligible[occupants[0]])
                on_cells.update(occupants)
            elif cnt > 1:
                bad = True
        unused = [i for i in active if i not in on_cells]
        spare_outside = len(unused) == self._goal["spare_count"] and all(
            clear[i] and eligible[i] and not footprint_overlaps_rect(pos[i, :2], half_xy, yaws[i], frame)
            for i in unused
        )
        goal_now = (
            released
            and all(eligible[i] for i in active)
            and filled == len(cells)
            and not bad
            and spare_outside
            and self._prefilled_ok(pos)
        )
        extra_in_frame = sum(clear[i] and footprint_overlaps_rect(pos[i, :2], half_xy, yaws[i], frame) for i in unused)
        placement_score = filled / len(cells)
        progress = placement_score * float(self._prefilled_ok(pos))
        return (
            goal_now,
            progress,
            {
                "filled_cells": filled,
                "spare_outside": spare_outside,
                "extra_in_frame": extra_in_frame,
                "placement_score": placement_score,
            },
        )

    def _k_array(self, pos, yaws, clear, released, eligible):
        cells = [tuple(c) for c in self._goal["cells"]]
        target_cells = set(int(c) for c in self._goal["target_cells"])
        board = tuple(self._goal["board_rect"])
        active = self._active_idx()
        half_xy = (self._half, self._half)
        filled = 0
        bad = False
        on_cell = [None] * len(active)
        positioned_cubes: set[int] = set()
        for ci, occ in enumerate(self._mark_occupants(pos, clear, active, cells)):
            if ci in target_cells:
                if len(occ) == 1:
                    filled += int(eligible[occ[0]])
                    positioned_cubes.update(occ)
                elif len(occ) != 0:
                    bad = True
            else:
                if len(occ) != 0:
                    bad = True
            for i in occ:
                on_cell[active.index(i)] = ci
        unused = [i for k, i in enumerate(active) if on_cell[k] is None]
        unused_off_board = all(not footprint_overlaps_rect(pos[i, :2], half_xy, yaws[i], board) for i in unused)
        goal_now = released and filled == len(target_cells) and not bad and unused_off_board
        extra_on_board = sum(
            clear[i] and i not in positioned_cubes and footprint_overlaps_rect(pos[i, :2], half_xy, yaws[i], board)
            for i in active
        )
        placement_score = filled / len(target_cells)
        progress = placement_score
        return (
            goal_now,
            progress,
            {
                "filled_target": filled,
                "unused_off_board": unused_off_board,
                "extra_on_board": extra_on_board,
                "placement_score": placement_score,
            },
        )

    def _k_columns(self, pos, yaws, clear, released, eligible):
        red_marks = [tuple(m) for m in self._goal["red_marks"]]
        blue_marks = [tuple(m) for m in self._goal["blue_marks"]]
        result = tuple(self._goal["result_rect"])
        color_by = self._goal["colors_by_joint"]
        active = self._active_idx()
        half_xy = (self._half, self._half)

        reds = [i for i in active if color_by.get(self._object_joints[i]) == "red"]
        blues = [i for i in active if color_by.get(self._object_joints[i]) == "blue"]
        r, b = len(reds), len(blues)
        m = min(r, b)
        majority = "red" if r > b else ("blue" if b > r else "none")
        surplus = abs(r - b)

        wrong_color_on_mark = False
        col_red = [0] * len(red_marks)
        col_blue = [0] * len(blue_marks)
        credited_red = [0] * len(red_marks)
        credited_blue = [0] * len(blue_marks)
        occupants = self._mark_occupants(pos, clear, active, red_marks + blue_marks)
        for ci, indices in enumerate(occupants):
            expected_color = "red" if ci < len(red_marks) else "blue"
            counts = col_red if expected_color == "red" else col_blue
            credited = credited_red if expected_color == "red" else credited_blue
            column = ci if expected_color == "red" else ci - len(red_marks)
            for i in indices:
                if color_by.get(self._object_joints[i]) == expected_color:
                    counts[column] += 1
                    credited[column] += int(eligible[i])
                else:
                    wrong_color_on_mark = True
        on_marks = {i for indices in occupants for i in indices}

        matched = 0
        half_filled = False
        clean = True
        for ci in range(len(red_marks)):
            rr, bb = col_red[ci], col_blue[ci]
            if rr > 1 or bb > 1:
                clean = False
            if rr == 1 and bb == 1:
                matched += int(credited_red[ci] == 1 and credited_blue[ci] == 1)
            elif rr + bb != 0:
                half_filled = True

        # result region: surplus majority cubes fully inside; no minority cube inside.
        in_result = [
            i
            for i in active
            if clear[i] and footprint_in_rect(pos[i, :2], half_xy, yaws[i], result, clearance_m=self._clear_m)
        ]
        result_majority = sum(1 for i in in_result if color_by.get(self._object_joints[i]) == majority)
        result_minority = len(in_result) - result_majority
        credited_majority = sum(
            1 for i in in_result if eligible[i] and color_by.get(self._object_joints[i]) == majority
        )
        straddle_result = any(
            footprint_overlaps_rect(pos[i, :2], half_xy, yaws[i], result)
            and not footprint_in_rect(pos[i, :2], half_xy, yaws[i], result, clearance_m=self._clear_m)
            for i in active
        )

        # every active cube accounted for: on a correct mark, or in result.
        accounted = 0
        for i in active:
            if not clear[i] or not eligible[i]:
                continue
            on_rb = i in on_marks
            in_res = footprint_in_rect(pos[i, :2], half_xy, yaws[i], result, clearance_m=self._clear_m)
            if on_rb or in_res:
                accounted += 1

        all_clear = all(clear[i] for i in active)
        result_ok = (result_majority == surplus) and (result_minority == 0)
        goal_now = (
            released
            and all_clear
            and all(eligible[i] for i in active)
            and not wrong_color_on_mark
            and clean
            and not half_filled
            and matched == m
            and result_ok
            and not straddle_result
            and accounted == len(active)
            and self._distractor_ok(pos)
        )
        count_error = (
            2 * abs(matched - m)
            + max(surplus - credited_majority, 0)
            + max(result_majority - surplus, 0)
            + result_minority
        )
        count_score = 1.0 - min(count_error / len(active), 1.0)
        progress = count_score * float(not wrong_color_on_mark and self._distractor_ok(pos))
        return (
            goal_now,
            progress,
            {
                "matched_columns": matched,
                "surplus": surplus,
                "r": r,
                "b": b,
                "result_majority": result_majority,
                "result_minority": result_minority,
                "count_score": count_score,
            },
        )

    def _k_pairs(self, pos, yaws, clear, released, eligible):
        pair_marks = [[tuple(mk) for mk in pm] for pm in self._goal["pair_marks"]]
        remainder = tuple(self._goal["remainder_rect"])
        n_pairs = int(self._goal["n_pairs"])
        n_rem = int(self._goal["n_remainder"])
        active = self._active_idx()
        half_xy = (self._half, self._half)

        complete = 0
        partial = False
        bad = False
        pair_credit = []
        pair_overfilled = []
        occupants = self._mark_occupants(pos, clear, active, [mark for pair in pair_marks for mark in pair])
        on_marks = {i for indices in occupants for i in indices}
        for pair_index in range(len(pair_marks)):
            pair_occupants = occupants[2 * pair_index : 2 * pair_index + 2]
            occ = [len(indices) for indices in pair_occupants]
            region = tuple(self._goal["pair_rects"][pair_index])
            members = {i for indices in pair_occupants for i in indices}
            members.update(
                i for i in active if clear[i] and footprint_overlaps_rect(pos[i, :2], half_xy, yaws[i], region)
            )
            overfilled = len(members) > 2
            invalid_pair = overfilled or any(c > 1 for c in occ)
            filled = sum(len(indices) == 1 and eligible[indices[0]] for indices in pair_occupants)
            credit = 0.0 if invalid_pair else filled / 2
            pair_credit.append(credit)
            pair_overfilled.append(overfilled)
            bad |= invalid_pair
            if filled == 2:
                complete += int(not invalid_pair)
            elif filled == 1:
                partial = True

        in_remainder = [
            i
            for i in active
            if clear[i] and footprint_in_rect(pos[i, :2], half_xy, yaws[i], remainder, clearance_m=self._clear_m)
        ]
        rem_cnt = len(in_remainder)
        credited_remainder = sum(int(eligible[i]) for i in in_remainder)
        # accounted: each active clear cube on a pair mark or in remainder.
        accounted = 0
        for i in active:
            if not clear[i] or not eligible[i]:
                continue
            on_any = i in on_marks
            in_rem = footprint_in_rect(pos[i, :2], half_xy, yaws[i], remainder, clearance_m=self._clear_m)
            if on_any or in_rem:
                accounted += 1
        all_clear = all(clear[i] for i in active)
        goal_now = (
            released
            and all_clear
            and all(eligible[i] for i in active)
            and not partial
            and not bad
            and complete == n_pairs
            and rem_cnt == n_rem
            and accounted == len(active)
            and self._distractor_ok(pos)
        )
        # Only the requested number of pair regions contributes to progress.
        credited_pairs = sum(sorted(pair_credit, reverse=True)[:n_pairs])
        remainder_credit = int(n_rem == 1 and rem_cnt == 1 and credited_remainder == 1)
        count_score = (2 * credited_pairs + remainder_credit) / len(active)
        progress = count_score
        return (
            goal_now,
            progress,
            {
                "complete_pairs": complete,
                "pair_credit": pair_credit,
                "pair_overfilled": pair_overfilled,
                "remainder": rem_cnt,
                "remainder_credit": remainder_credit,
                "count_score": count_score,
            },
        )

    def _divide_region_assignments(self, pos, yaws, active):
        """Assign each cube once by radial distance to full-footprint containment.

        The target is the entire region's valid centre set at the current yaw,
        including its native clearance. Ties use declared region order.
        """
        regions = np.asarray([*self._goal["group_rects"], self._goal["remainder_rect"]])
        assignments = []
        for i in active:
            extent = self._half * (abs(np.cos(yaws[i])) + abs(np.sin(yaws[i])))
            lower = regions[:, [0, 2]] + extent + self._clear_m
            upper = regions[:, [1, 3]] - extent - self._clear_m
            delta = np.maximum(np.maximum(lower - pos[i, :2], pos[i, :2] - upper), 0.0)
            distance = np.linalg.norm(delta, axis=1)
            distance[np.any(lower > upper, axis=1)] = np.inf
            nearest = int(np.argmin(distance))
            assignments.append(nearest if distance[nearest] <= self._goal["region_tolerance_m"] else -1)
        return np.asarray(assignments)

    def _k_divide(self, pos, yaws, clear, released, eligible):
        if self._placement_is_tier:
            active = self._active_idx()
            assignments = self._divide_region_assignments(pos, yaws, active)
            valid = clear[active] & eligible[active]
            region_count = len(self._goal["group_rects"])
            counts = np.asarray([np.sum(valid & (assignments == r)) for r in range(region_count + 1)])
            g = int(self._goal["group_size"])
            n_groups = int(self._goal["n_groups"])
            n_rem = int(self._goal["n_remainder"])
            complete = int(np.sum(counts[:-1] == g))
            rem_cnt = int(counts[-1])
            valid_scene = bool(np.all(valid) and self._distractor_ok(pos))
            goal_now = bool(
                released
                and valid_scene
                and complete == n_groups
                and rem_cnt == n_rem
                and np.all((counts[:-1] == 0) | (counts[:-1] == g))
                and np.all(assignments >= 0)
            )
            count_error = g * abs(complete - n_groups) + abs(rem_cnt - n_rem)
            count_score = 1.0 - min(count_error / len(active), 1.0)
            return (
                goal_now,
                count_score * float(self._distractor_ok(pos)),
                {
                    "complete_groups": complete,
                    "remainder": rem_cnt,
                    "count_score": count_score,
                },
            )
        group_rects = [tuple(r) for r in self._goal["group_rects"]]
        remainder = tuple(self._goal["remainder_rect"])
        g = int(self._goal["group_size"])
        n_groups = int(self._goal["n_groups"])
        n_rem = int(self._goal["n_remainder"])
        active = self._active_idx()
        half_xy = (self._half, self._half)

        complete = 0
        bad = False
        for rect in group_rects:
            cnt = sum(
                1
                for i in active
                if clear[i] and footprint_in_rect(pos[i, :2], half_xy, yaws[i], rect, clearance_m=self._clear_m)
            )
            straddle = any(
                footprint_overlaps_rect(pos[i, :2], half_xy, yaws[i], rect)
                and not footprint_in_rect(pos[i, :2], half_xy, yaws[i], rect, clearance_m=self._clear_m)
                for i in active
            )
            if straddle:
                bad = True
            if cnt == g:
                complete += 1
            elif cnt != 0:
                bad = True
        rem_cnt = sum(
            1
            for i in active
            if clear[i] and footprint_in_rect(pos[i, :2], half_xy, yaws[i], remainder, clearance_m=self._clear_m)
        )
        accounted = 0
        for i in active:
            if not clear[i]:
                continue
            in_group = any(
                footprint_in_rect(pos[i, :2], half_xy, yaws[i], rect, clearance_m=self._clear_m) for rect in group_rects
            )
            in_rem = footprint_in_rect(pos[i, :2], half_xy, yaws[i], remainder, clearance_m=self._clear_m)
            if in_group or in_rem:
                accounted += 1
        all_clear = all(clear[i] for i in active)
        goal_now = (
            released
            and all_clear
            and not bad
            and complete == n_groups
            and rem_cnt == n_rem
            and accounted == len(active)
            and self._distractor_ok(pos)
        )
        count_error = g * abs(complete - n_groups) + abs(rem_cnt - n_rem)
        count_score = 1.0 - min(count_error / len(active), 1.0)
        progress = count_score * float(self._distractor_ok(pos))
        return goal_now, progress, {"complete_groups": complete, "remainder": rem_cnt, "count_score": count_score}

    def _k_order(self, pos, yaws, clear, released, eligible):
        delivery = tuple(self._goal["delivery_rect"])
        order = {str(k): int(v) for k, v in self._goal["order"].items()}
        color_by = self._goal["colors_by_joint"]
        active = self._active_idx()
        half_xy = (self._half, self._half)

        counts = {c: 0 for c in order}
        straddle = False
        misplaced = 0
        all_clear = True
        for i in active:
            if not clear[i]:
                all_clear = False
            col = color_by.get(self._object_joints[i])
            inside = footprint_in_rect(pos[i, :2], half_xy, yaws[i], delivery, clearance_m=self._clear_m)
            if self._placement_is_tier:
                extent = self._half * (abs(math.cos(yaws[i])) + abs(math.sin(yaws[i])))
                lower = np.array([delivery[0], delivery[2]]) + extent + self._clear_m
                upper = np.array([delivery[1], delivery[3]]) - extent - self._clear_m
                delta = np.maximum(np.maximum(lower - pos[i, :2], pos[i, :2] - upper), 0.0)
                inside = bool(np.linalg.norm(delta) <= float(self._goal["region_placement_tol_m"]) + 1e-12)
            overlaps = footprint_overlaps_rect(pos[i, :2], half_xy, yaws[i], delivery)
            if inside and clear[i] and col in counts:
                counts[col] += 1
            elif overlaps and not inside:
                straddle = True
                misplaced += int(clear[i])
        nonpenetrating = bool(eligible.all())
        counts_ok = all(counts[c] == order[c] for c in order)
        total_target = sum(order.values())
        count_error = sum(abs(counts[c] - order[c]) for c in order) + misplaced
        goal_now = (
            released
            and all_clear
            and not straddle
            and counts_ok
            and nonpenetrating
            and self._prefilled_ok(pos)
            and self._distractor_ok(pos)
        )
        count_score = 1.0 - min(count_error / total_target, 1.0)
        progress = count_score * float(self._prefilled_ok(pos) and self._distractor_ok(pos))
        return (
            goal_now,
            progress,
            {
                **{f"delivered_{c}": counts[c] for c in order},
                "count_score": count_score,
                "nonpenetrating": nonpenetrating,
            },
        )


class BarLengthEvaluator(_GroupCEvaluatorBase):
    """Score bars laid end to end along the lane to a target length (055)."""

    placement_tolerance_keys = ("face_tol_m", "gap_tol_m", "start_lateral_tol_m")

    def _configure(self, goal: dict[str, Any]) -> None:
        self._lengths_mm = {k: int(v) for k, v in goal["bar_lengths_mm"].items()}
        self._half_w = float(goal["bar_half_w"])
        self._half_h = float(goal["bar_half_h"])
        for joint, mm in self._lengths_mm.items():
            half = self.model.geom_size[self.model.geom(f"{joint.removesuffix('_joint')}_col").id]
            if not np.allclose(half, (mm / 2000.0, self._half_w, self._half_h), atol=1e-9):
                raise ValueError(f"reasoning_pnp_c: goal length {mm} mm misdescribes compiled bar {joint} ({half})")
        self._start_y = float(goal["lane_start_y"])
        self._lane_x = float(goal["lane_x"])
        self._lane_half_x = float(goal["lane_half_x"])
        self._target_mm = int(goal["target_mm"])
        self._face_tol = float(goal["face_tol_m"])
        self._gap_tol = float(goal["gap_tol_m"])
        self._yaw_tol = float(goal["yaw_tol_rad"])
        self._lateral_tol = float(goal["start_lateral_tol_m"])

    def _at(self, point: np.ndarray, along_m: float) -> bool:
        """Whether a chain end face sits ``along_m`` down the lane from the start mark.

        Placement tiers use radial XY distance to the target endpoint. The legacy
        profile retains its along-lane tolerance and lateral start-mark allowance.
        """

        if self._placement_is_tier:
            return math.hypot(float(point[0]) - self._lane_x, float(point[1]) - (self._start_y + along_m)) <= (
                self._face_tol + 1e-12
            )
        return (
            abs(float(point[1]) - (self._start_y + along_m)) <= self._face_tol
            and abs(float(point[0]) - self._lane_x) <= self._lateral_tol
        )

    def _score_world(self, pos, quats, yaws, grasped):
        released = not bool(grasped.any())
        active = [self._joint_index[j] for j in self._goal["active_joints"]]
        target_m = self._target_mm / 1000.0
        lane_rect = tuple(self._goal["lane_rect"])

        half = np.asarray([(self._lengths_mm[j] / 2000.0, self._half_w, self._half_h) for j in self._object_joints])
        footprint_yaws = yaws.copy()
        for i in active:
            rest = flat_rest(quats[i], half[i])
            if rest is not None:
                half[i] = (*rest.half_xy, rest.half_z)
                footprint_yaws[i] = rest.yaw
        eligible = self._placement_nonpenetrating(pos, footprint_yaws, half, quats=quats)
        in_lane: list[tuple[np.ndarray, np.ndarray, int]] = []
        aligned_ok = True
        supported_ok = True
        outside_bars = 0
        chain_eligible: set[int] = set()
        for i in active:
            j = self._object_joints[i]
            half_len = (self._lengths_mm[j] / 1000.0) / 2.0
            rest = flat_rest(quats[i], (half_len, self._half_w, self._half_h))
            # Either long face may rest on the table; the long axis must lie horizontal.
            lying = rest is not None and rest.vertical_axis != 0
            yaw = rest.yaw if lying else float(yaws[i])
            half_xy = rest.half_xy if lying else (half_len, self._half_w)
            # Long axis follows the displayed lane along world y.
            axis_off = min(abs(_wrap(yaw - math.pi / 2)), abs(_wrap(yaw + math.pi / 2)))
            supported = (
                lying
                and not grasped[i]
                and bool(eligible[i])
                and rests_on_table(pos[i], rest.half_z, table_z=float(self._goal["table_z"]))
            )
            if not supported:
                supported_ok = False
            if footprint_overlaps_rect(pos[i, :2], half_xy, yaw, lane_rect):
                aligned = axis_off <= self._yaw_tol and footprint_in_rect(
                    pos[i, :2], half_xy, yaw, lane_rect, clearance_m=0.0
                )
                if not aligned:
                    aligned_ok = False
                if supported and aligned:
                    chain_eligible.add(i)
                axis = np.array([math.cos(yaw), math.sin(yaw)])
                if axis[1] < 0:
                    axis = -axis
                near = pos[i, :2] - half_len * axis
                far = pos[i, :2] + half_len * axis
                in_lane.append((near, far, i))
            else:
                outside_bars += 1

        in_lane.sort(key=lambda t: t[0][1])
        chain_ok = False
        selected_mm = 0
        endpoints_aligned = False
        if in_lane:
            first_near = in_lane[0][0]
            start_ok = self._at(first_near, 0.0)
            chain_ok = start_ok and aligned_ok and supported_ok
            prev_far = in_lane[0][1]
            selected_mm = self._lengths_mm[self._object_joints[in_lane[0][2]]]
            for near, far, idx in in_lane[1:]:
                joined = np.linalg.norm(near - prev_far) <= self._gap_tol
                if not joined:
                    chain_ok = False
                prev_far = far
                length_mm = self._lengths_mm[self._object_joints[idx]]
                selected_mm += length_mm
            last_far = in_lane[-1][1]
            end_ok = self._at(last_far, target_m)
            endpoints_aligned = start_ok and end_ok
            if not end_ok:
                chain_ok = False

        goal_now = released and chain_ok and selected_mm == self._target_mm and outside_bars >= 1
        # A bar contributes only while released, aligned, supported and nonpenetrating.
        # Credit ends at the first gap in the remaining chain from the start mark.
        progress_lane = [(near, far, i) for near, far, i in in_lane if i in chain_eligible]
        credited_mm = sum(self._lengths_mm[self._object_joints[i]] for _, _, i in progress_lane)
        connected_mm = 0
        progress_endpoints_aligned = False
        if progress_lane:
            connected = self._at(progress_lane[0][0], 0.0)
            previous_far = progress_lane[0][0]
            for near, far, index in progress_lane:
                connected = connected and np.linalg.norm(near - previous_far) <= self._gap_tol
                if connected:
                    connected_mm += self._lengths_mm[self._object_joints[index]]
                previous_far = far
            progress_endpoints_aligned = self._at(progress_lane[0][0], 0.0) and self._at(progress_lane[-1][1], target_m)
        length_score = 1.0 - min(abs(credited_mm - self._target_mm) / self._target_mm, 1.0)
        connected_fraction = min(connected_mm / self._target_mm, 1.0)
        progress = length_score * connected_fraction * (0.5 + 0.5 * float(progress_endpoints_aligned))
        return (
            goal_now,
            progress,
            {
                "selected_mm": selected_mm,
                "target_mm": self._target_mm,
                "bars_in_lane": len(in_lane),
                "chain_ok": chain_ok,
                "length_score": length_score,
                "connected_mm": connected_mm,
                "connected_fraction": connected_fraction,
                "endpoints_aligned": endpoints_aligned,
                "supported": supported_ok,
                "outside_bars": outside_bars,
            },
        )


def _wrap(a: float) -> float:
    """Wrap an angle to ``[-pi, pi]``."""

    return (a + math.pi) % (2.0 * math.pi) - math.pi


__all__ = ["CubeRegionEvaluator", "BarLengthEvaluator"]
