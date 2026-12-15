"""Native task rewards with continuous footprint quality or placement tiers."""

from __future__ import annotations

from copy import deepcopy
from itertools import product
from typing import Any, Sequence

import numpy as np
from abc_sim.task_eval.base import TaskEvalResult
from scipy.spatial import ConvexHull

from ora.sim.abc.tasks.reasoning_pnp.physical_geometry import quaternion_matrix

PROFILE_VERSION = "reasoning_pnp_placement_v2"
FOOTPRINT_PROFILE_VERSION = "reasoning_pnp_footprint_v1"
FOOTPRINT_ZERO_CREDIT_M = 0.030
_PLACEMENT_TIER_WEIGHT = 0.3


def footprint_overhang(
    positions: np.ndarray,
    quats: np.ndarray,
    half_extents: np.ndarray,
    center_xy: np.ndarray,
    pad_half_xy: np.ndarray,
    pad_yaw: float | np.ndarray = 0.0,
) -> np.ndarray:
    """Maximum perpendicular overhang beyond the actual rotated rectangular pad.

    Inputs broadcast over their leading dimensions. Positions are world-frame
    XYZ, quaternions are wxyz, and half-extents describe the object's local box.
    The full box is projected into the pad frame, including roll and pitch.
    A contained footprint has zero overhang; no clearance inset is applied.
    """
    positions = np.asarray(positions, dtype=np.float64)
    quats = np.asarray(quats, dtype=np.float64)
    half_extents = np.asarray(half_extents, dtype=np.float64)
    center_xy = np.asarray(center_xy, dtype=np.float64)
    pad_half_xy = np.asarray(pad_half_xy, dtype=np.float64)
    w, x, y, z = np.moveaxis(quats, -1, 0)
    row_x = np.stack((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)), axis=-1)
    row_y = np.stack((2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)), axis=-1)
    cosine, sine = np.cos(pad_yaw), np.sin(pad_yaw)
    offset = positions[..., :2] - center_xy
    local_center = np.stack(
        (cosine * offset[..., 0] + sine * offset[..., 1], -sine * offset[..., 0] + cosine * offset[..., 1]),
        axis=-1,
    )
    local_rows = np.stack(
        (
            cosine[..., None] * row_x + sine[..., None] * row_y,
            -sine[..., None] * row_x + cosine[..., None] * row_y,
        ),
        axis=-2,
    )
    extent = np.sum(np.abs(local_rows) * half_extents[..., None, :], axis=-1)
    return np.maximum(np.max(np.abs(local_center) + extent - pad_half_xy, axis=-1), 0.0)


def footprint_credit(overhang: np.ndarray) -> np.ndarray:
    """Linear placement credit: one when contained, zero at 30 mm overhang."""
    return np.maximum(0.0, 1.0 - np.asarray(overhang, dtype=np.float64) / FOOTPRINT_ZERO_CREDIT_M)


def footprint_overlap_areas(
    positions: np.ndarray,
    quats: np.ndarray,
    half_extents: np.ndarray,
    regions: Sequence[tuple[np.ndarray, np.ndarray, float]],
) -> np.ndarray:
    """Return exact projected box/pad intersection areas, shaped (objects, pads)."""
    corners = np.asarray(list(product((-1.0, 1.0), repeat=3))) * half_extents
    projected = (corners @ quaternion_matrix(quats).swapaxes(-1, -2))[..., :2]
    projected += np.asarray(positions)[:, None, :2]
    areas = np.zeros((len(positions), len(regions)), dtype=np.float64)
    for index, points in enumerate(projected):
        hull = points[ConvexHull(points).vertices]
        for region, (center, half, yaw) in enumerate(regions):
            cosine, sine = np.cos(yaw), np.sin(yaw)
            polygon = (hull - center) @ np.array([[cosine, -sine], [sine, cosine]])
            if np.any(polygon.min(axis=0) >= half) or np.any(polygon.max(axis=0) <= -half):
                continue
            for axis, sign in ((0, -1), (0, 1), (1, -1), (1, 1)):
                if len(polygon) == 0:
                    break
                clipped = []
                previous = polygon[-1]
                previous_distance = sign * previous[axis] - half[axis]
                for point in polygon:
                    distance = sign * point[axis] - half[axis]
                    if (distance <= 0) != (previous_distance <= 0):
                        fraction = previous_distance / (previous_distance - distance)
                        clipped.append(previous + fraction * (point - previous))
                    if distance <= 0:
                        clipped.append(point)
                    previous, previous_distance = point, distance
                polygon = np.asarray(clipped)
            if len(polygon) >= 3:
                following = np.roll(polygon, -1, axis=0)
                areas[index, region] = 0.5 * abs(
                    np.sum(polygon[:, 0] * following[:, 1] - polygon[:, 1] * following[:, 0])
                )
    return areas


class PlacementRewardMixin:
    """Compose a task's continuous footprint quality or native placement tiers.

    Attributes:
        placement_tolerance_keys: Goal fields controlling radial XY placement.
        placement_coarse_tolerance_m: Practical completion tolerance in metres.
        footprint_placement_reward: Use continuous footprint quality supplied by
            the native task scorer, with full task reward capped at 0.9.
    """

    placement_tolerance_keys: tuple[str, ...] = ()
    placement_coarse_tolerance_m: float = 0.030
    footprint_placement_reward: bool = False

    @property
    def _uses_footprint_reward(self) -> bool:
        return self.footprint_placement_reward and self._placement_profile != "legacy"

    @property
    def max_reward(self) -> float:
        """Full-precision reward for the configured native or tiered profile."""
        if self._uses_footprint_reward or (
            self._placement_profile == PROFILE_VERSION and self.placement_tolerance_keys
        ):
            return 3 * _PLACEMENT_TIER_WEIGHT
        return 1.0

    def _init_placement_profile(self, profile: str, constructor_options: dict[str, Any]) -> None:
        if profile not in (PROFILE_VERSION, FOOTPRINT_PROFILE_VERSION, "legacy"):
            raise ValueError(f"unknown placement reward profile: {profile!r}")
        self._placement_profile = profile
        self._placement_is_tier = False
        self._placement_constructor_options = constructor_options
        self._placement_evaluators: dict[float, Any] = {}

    def _bind_physical_geometry(self, model: Any, joints: Sequence[str]) -> None:
        from ora.sim.abc.tasks.reasoning_pnp.physical_geometry import NativePhysicalGeometry

        self._physical_geometry = NativePhysicalGeometry(model, joints)

    def _physical_nonpenetrating(
        self,
        positions: np.ndarray,
        quats: np.ndarray,
        *,
        joints: Sequence[str] | None = None,
        z_pen_max_m: float | np.ndarray = 0.006,
        xy_pen_max_m: float | np.ndarray = 0.0,
        xy_pen_axis: np.ndarray | None = None,
    ) -> np.ndarray:
        return self._physical_geometry.nonpenetrating(
            positions,
            quats,
            joints=joints,
            z_pen_max_m=z_pen_max_m,
            xy_pen_max_m=xy_pen_max_m,
            xy_pen_axis=xy_pen_axis,
        )

    def _placement_nonpenetrating(
        self,
        positions: np.ndarray,
        yaws: np.ndarray,
        half: np.ndarray,
        *,
        quats: np.ndarray,
        joints: Sequence[str] | None = None,
        xy_pen_max_m: float | np.ndarray = 0.0,
        xy_pen_axis: np.ndarray | None = None,
        fixed_boxes: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
        z_pen_max_m: float | np.ndarray = 0.006,
    ) -> np.ndarray:
        """Return per-object eligibility from compiled collision geometry.

        Full quaternion poses orient the actual movable collision shapes.
        Welded task obstacles and the table are included by the bound geometry.
        Task-layout ``yaws``, ``half`` and ``fixed_boxes`` remain accepted by
        existing scorers; physical collision shapes come from the model.
        """
        count = len(positions)
        native_allowance = np.asarray(z_pen_max_m)
        if native_allowance.ndim == 2:
            native_allowance = native_allowance[:count, :count]
        return self._physical_nonpenetrating(
            positions,
            quats,
            joints=joints,
            z_pen_max_m=native_allowance,
            xy_pen_max_m=xy_pen_max_m,
            xy_pen_axis=xy_pen_axis,
        )

    def _reset_placement_profile(self, nworld: int) -> None:
        for evaluator in self._placement_evaluators.values():
            evaluator.reset(nworld=nworld)

    def _configure_placement_profile(self, model: Any, metadata: dict[str, Any]) -> None:
        self._placement_evaluators = {}
        if self._placement_profile == FOOTPRINT_PROFILE_VERSION and not self.footprint_placement_reward:
            raise ValueError("the configured task does not support footprint placement rewards")
        if self._uses_footprint_reward or self._placement_profile == "legacy" or not self.placement_tolerance_keys:
            return
        thresholds = dict.fromkeys((self.placement_coarse_tolerance_m, 0.015, 0.005))
        for tolerance in thresholds:
            tier_metadata = deepcopy(metadata)
            for key in self.placement_tolerance_keys:
                # Reading first makes a misspelled or missing contract field fail loudly.
                float(tier_metadata["goal"][key])
                tier_metadata["goal"][key] = tolerance
            evaluator = type(self)(
                model=model,
                spec=self.spec,
                placement_reward_profile="legacy",
                **self._placement_constructor_options,
            )
            evaluator._placement_is_tier = True
            evaluator.configure_from_randomization(model, {"metadata": tier_metadata})
            evaluator.reset(nworld=self._nworld)
            self._placement_evaluators[tolerance] = evaluator

    def _compose_placement_result(self, qpos: np.ndarray, legacy: TaskEvalResult) -> TaskEvalResult:
        if self._uses_footprint_reward:
            reward = (0.9 * legacy.reward).astype(np.float32)
            metrics = dict(legacy.metrics)
            metrics.update(
                progress=reward.copy(),
                training_reward=reward.copy(),
                benchmark_reward=legacy.success.astype(np.float32),
                progress_reward_version=FOOTPRINT_PROFILE_VERSION,
                placement_zero_credit_overhang_m=FOOTPRINT_ZERO_CREDIT_M,
                placement_full_credit_overhang_m=0.0,
                placement_distance_metric="maximum_perpendicular_footprint_overhang",
            )
            return TaskEvalResult(reward=reward, success=legacy.success.copy(), metrics=metrics)
        if self._placement_profile == "legacy" or not self.placement_tolerance_keys:
            return legacy
        if not self._placement_evaluators:
            raise RuntimeError("placement profile requires configure_from_randomization or set_goal before evaluation")
        results = {
            tolerance: evaluator.evaluate_qpos_batch(qpos)
            for tolerance, evaluator in self._placement_evaluators.items()
        }
        coarse = results[self.placement_coarse_tolerance_m]
        reward = (
            _PLACEMENT_TIER_WEIGHT * (coarse.reward.astype(np.float64) + results[0.015].reward + results[0.005].reward)
        ).astype(np.float32)
        metrics = dict(coarse.metrics)
        metrics.update(
            progress=reward.copy(),
            training_reward=reward.copy(),
            benchmark_reward=coarse.success.astype(np.float32),
            progress_reward_version=PROFILE_VERSION,
            placement_coarse_tolerance_m=self.placement_coarse_tolerance_m,
            placement_medium_tolerance_m=0.015,
            placement_fine_tolerance_m=0.005,
            legacy_reward=legacy.reward.copy(),
            legacy_success=legacy.success.copy(),
            legacy_initial_progress=legacy.metrics["initial_progress"].copy(),
        )
        for tolerance, result in results.items():
            label = f"precision_{round(tolerance * 1000)}mm"
            metrics[f"{label}_progress"] = result.reward.copy()
            metrics[f"{label}_success"] = result.success.copy()
            metrics[f"{label}_initial_progress"] = result.metrics["initial_progress"].copy()
        return TaskEvalResult(reward=reward, success=coarse.success.copy(), metrics=metrics)
