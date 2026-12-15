"""Evaluator for the ``Stack Mixed Shapes`` task.

Success requires every piece in a single table-rooted support graph, the roof
uppermost, and every piece released. The evaluator reasons from current
geometry and accepts every compliant arrangement immediately.

Scoring uses complete ``qpos`` (object poses and all robot joint positions), so a
single world and a batched (MuJoCo-Warp) world score identically. Success history
is tracked per world across calls and reset per episode.
"""

from __future__ import annotations

from typing import Any, Mapping

import mujoco
import numpy as np
from abc_sim.task_eval.base import TaskEvalResult
from abc_sim.task_specs import SimTaskSpec

from ora.sim.abc.tasks.reasoning_pnp._common import (
    ObjectGraspDetector,
    SuccessTracker,
    free_joint_adr,
)
from ora.sim.abc.tasks.reasoning_pnp._predicates import (
    connected_components,
    rests_on,
    rests_on_surface,
    yaw_from_quat,
)
from ora.sim.abc.tasks.reasoning_pnp.placement_reward import PROFILE_VERSION, PlacementRewardMixin
from ora.sim.abc.tasks.reasoning_pnp.stack_mixed_shapes import generator as sms
from ora.sim.abc.tasks.reasoning_pnp.stack_mixed_shapes.task_instance import PieceSpec

REWARD_VERSION = "stack_mixed_shapes_progress_v1"


def _footprint_distance(offset_xy: np.ndarray, half_xy: np.ndarray, yaw: float) -> float:
    """Return radial XY distance from a point to a yaw-oriented support rectangle."""
    cosine, sine = np.cos(yaw), np.sin(yaw)
    dx, dy = offset_xy
    local = np.asarray([dx * cosine + dy * sine, -dx * sine + dy * cosine])
    return float(np.linalg.norm(np.maximum(np.abs(local) - half_xy, 0.0)))


class StackMixedShapesEvaluator(PlacementRewardMixin):
    """Score a mixed-shape tower from its current geometry and release state."""

    placement_tolerance_keys = ("support_placement_tolerance_m",)

    def __init__(
        self,
        *,
        model: mujoco.MjModel,
        spec: SimTaskSpec,
        control_dt: float = 0.034,
        max_drift_m: float = sms.MAX_DRIFT_M,
        support_z_gap_max_m: float = 0.010,
        support_z_pen_max_m: float = 0.006,
        xy_margin_m: float = 0.006,
        placement_reward_profile: str = PROFILE_VERSION,
    ) -> None:
        self._init_placement_profile(
            placement_reward_profile,
            dict(
                control_dt=control_dt,
                max_drift_m=max_drift_m,
                support_z_gap_max_m=support_z_gap_max_m,
                support_z_pen_max_m=support_z_pen_max_m,
                xy_margin_m=xy_margin_m,
            ),
        )
        self._support_placement_tolerance_m = float(xy_margin_m)
        self.spec = spec
        self.control_dt = float(control_dt)
        self.max_drift_m = float(max_drift_m)
        self.support_z_gap_max_m = float(support_z_gap_max_m)
        self.support_z_pen_max_m = float(support_z_pen_max_m)
        self.xy_margin_m = float(xy_margin_m)
        self._pieces: tuple[PieceSpec, ...] = sms.PIECES
        self._roof_joint = sms.PIECES[3].joint
        self._table_top_z = sms.TABLE_TOP_Z
        self._bind_model(model)
        self.reset(nworld=1)
        self._configure_placement_profile(model, {"goal": sms.build_goal()})

    # ---- binding -------------------------------------------------------

    def _bind_model(self, model: mujoco.MjModel) -> None:
        self.model = model
        self._piece_adr = np.asarray(
            [free_joint_adr(model, piece.joint) for piece in self._pieces],
            dtype=np.int32,
        )
        self._half = np.asarray([piece.half_extents for piece in self._pieces], dtype=np.float64)
        self._roof_index = next(i for i, piece in enumerate(self._pieces) if piece.joint == self._roof_joint)
        self._bind_physical_geometry(model, tuple(p.joint for p in self._pieces))
        self._grasp_detector = ObjectGraspDetector(model, tuple(p.joint for p in self._pieces))
        self._stability_steps = 0

    # ---- episode state -------------------------------------------------

    def reset(self, *, nworld: int = 1) -> None:
        self._nworld = int(nworld)
        self._latch = SuccessTracker(self._nworld)
        self._reset_placement_profile(self._nworld)

    def configure_from_randomization(self, model: mujoco.MjModel, randomization: object) -> None:
        """Adopt per-episode goal parameters (and rebind after a model swap)."""

        if model is not self.model:
            self._bind_model(model)
            self.reset(nworld=self._nworld)

        metadata = getattr(randomization, "metadata", None)
        if metadata is None and isinstance(randomization, Mapping):
            metadata = randomization.get("metadata")
        if not isinstance(metadata, Mapping):
            return

        pieces = metadata.get("pieces")
        if pieces:
            self._pieces = tuple(PieceSpec.from_dict(entry) for entry in pieces)
        goal = metadata.get("goal")
        if isinstance(goal, Mapping):
            self._support_placement_tolerance_m = float(goal.get("support_placement_tolerance_m", self.xy_margin_m))
            self._roof_joint = str(goal.get("roof_joint", self._roof_joint))
            self.max_drift_m = float(goal.get("max_drift_m", self.max_drift_m))
            self._table_top_z = float(goal.get("table_top_z", self._table_top_z))
        self._bind_model(model)
        self.reset(nworld=self._nworld)
        tier_metadata = dict(metadata)
        tier_metadata["goal"] = dict(metadata.get("goal", sms.build_goal()))
        tier_metadata["goal"].setdefault("support_placement_tolerance_m", self.xy_margin_m)
        self._configure_placement_profile(model, tier_metadata)

    # ---- scoring -------------------------------------------------------

    def evaluate_qpos_batch(self, qpos_batch: np.ndarray) -> TaskEvalResult:
        qpos = np.asarray(qpos_batch, dtype=np.float64)
        if qpos.ndim != 2 or qpos.shape[1] != self.model.nq:
            raise ValueError(f"expected qpos batch shape (B, {self.model.nq}), got {qpos.shape}")
        if qpos.shape[0] != self._nworld:
            self.reset(nworld=qpos.shape[0])

        batch = qpos.shape[0]

        # (B, n_pieces, 3/4) poses from each free joint address.
        positions = np.stack([qpos[:, a : a + 3] for a in self._piece_adr], axis=1)
        quats = np.stack([qpos[:, a + 3 : a + 7] for a in self._piece_adr], axis=1)
        yaws = yaw_from_quat(quats)  # (B, n_pieces)

        grasped = self._grasp_detector.grasped(qpos)
        released = ~grasped.any(axis=1)

        goal_now = np.zeros((batch,), dtype=bool)
        supported_frac = np.zeros((batch,), dtype=np.float64)
        component_frac = np.zeros((batch,), dtype=np.float64)
        roof_uppermost = np.zeros((batch,), dtype=bool)
        progress_steps = np.zeros((batch,), dtype=np.int32)
        for b in range(batch):
            metrics_b = self._score_world(positions[b], quats[b], yaws[b], grasped[b])
            goal_now[b] = metrics_b["goal"]
            supported_frac[b] = metrics_b["supported_frac"]
            component_frac[b] = metrics_b["component_frac"]
            roof_uppermost[b] = metrics_b["roof_uppermost"]
            progress_steps[b] = metrics_b["progress_steps"]

        success = self._latch.advance(goal_now)
        progress_total = len(self._pieces) - 1
        reward = (progress_steps / progress_total).astype(np.float32)

        result = TaskEvalResult(
            reward=reward,
            success=success,
            metrics={
                "goal_configured": True,
                "goal_satisfied_now": goal_now,
                "roof_uppermost": roof_uppermost,
                "released": released,
                "num_grasped": grasped.sum(axis=1),
                "supported_fraction": supported_frac,
                "largest_component_fraction": component_frac,
                "initial_progress": np.zeros(batch, dtype=np.float32),
                "physical_support_xy_slack_m": self.xy_margin_m,
                "support_placement_tolerance_m": self._support_placement_tolerance_m,
                "progress": reward,
                "training_reward": reward,
                "benchmark_reward": success.astype(np.float32),
                "progress_steps": progress_steps,
                "progress_total": progress_total,
                "progress_reward_version": REWARD_VERSION,
                "hold_steps": self._latch.hold_steps.copy(),
                "stability_steps": int(self._stability_steps),
                "stable_seconds": (self._latch.hold_steps * self.control_dt).astype(np.float32),
                "completed": self._latch.completed.copy(),
                "collapse_events": self._latch.collapse_events.copy(),
                "ever_success": self._latch.ever_success.copy(),
            },
        )

        return self._compose_placement_result(qpos, result)

    def _score_world(
        self, positions: np.ndarray, quats: np.ndarray, yaws: np.ndarray, grasped: np.ndarray
    ) -> dict[str, Any]:
        """Instantaneous geometric predicate for one world."""

        n = len(self._pieces)
        half = self._half

        on = np.zeros((n, n), dtype=bool)  # on[i, j] = piece i rests on piece j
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
                        z_gap_max_m=self.support_z_gap_max_m,
                        z_pen_max_m=self.support_z_pen_max_m,
                        xy_margin_m=self.xy_margin_m,
                    )
                )
                if self._placement_is_tier:
                    # Placement tiers are independent of the physical support guard.
                    # A tower has no prescribed world-space centre: measure slack
                    # beyond the supporting piece's yaw-oriented footprint.
                    on[i, j] &= bool(
                        _footprint_distance(
                            positions[i, :2] - positions[j, :2],
                            half[j, :2],
                            yaws[j],
                        )
                        <= self._support_placement_tolerance_m + 1e-12
                    )

        on_table = np.asarray(
            [
                bool(
                    rests_on_surface(
                        positions[i],
                        half[i],
                        self._table_top_z,
                        z_gap_max_m=self.support_z_gap_max_m,
                        z_pen_max_m=self.support_z_pen_max_m,
                    )
                )
                for i in range(n)
            ]
        )

        eligible = self._placement_nonpenetrating(
            positions, yaws, half, z_pen_max_m=self.support_z_pen_max_m, quats=quats
        )
        on &= eligible[:, None] & eligible[None, :]
        on_table &= eligible
        supported = on_table | on.any(axis=1)
        adjacency = on | on.T
        components = connected_components(adjacency)
        largest = max((len(c) for c in components), default=0)

        roof = self._roof_index
        roof_top = positions[roof, 2] + half[roof, 2]
        other_tops = np.asarray([positions[i, 2] + half[i, 2] for i in range(n) if i != roof])
        roof_is_highest = bool(np.all(roof_top >= other_tops - 1e-6))
        nothing_on_roof = not bool(on[:, roof].any())
        roof_on_piece = bool(on[roof].any())  # roof supported by a piece, not the table
        roof_uppermost = roof_is_highest and nothing_on_roof and roof_on_piece

        single_tower = largest == n
        table_rooted = bool(on_table.any())
        goal = single_tower and bool(supported.all()) and table_rooted and roof_uppermost and not bool(grasped.any())

        # Trace support through released flat blocks from the table upward.
        available = ~grasped
        available[roof] = False
        rooted = on_table & available
        for _ in range(n - 1):
            rooted |= available & (on & rooted[None, :]).any(axis=1)
        flat_components = connected_components(adjacency[np.ix_(rooted, rooted)])
        assembly_steps = max((len(component) - 1 for component in flat_components), default=0)
        # The roof completes the assembly only when the full goal is satisfied.
        progress_steps = n - 1 if goal else assembly_steps
        return {
            "goal": goal,
            "supported_frac": float(supported.mean()),
            "component_frac": float(largest / n),
            "roof_uppermost": roof_uppermost,
            "progress_steps": progress_steps,
        }


__all__ = ["StackMixedShapesEvaluator"]
