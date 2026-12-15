"""Shared task records, instantaneous success tracking, and scene randomization."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Callable

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationState, SceneRandomizer
from abc_sim.task_registry import SceneTaskSpec
from abc_sim.task_runtime.base import TaskRuntime
from abc_sim.task_specs import SimTaskSpec

from ora.sim.abc.tasks.reasoning_pnp.placement_reward import PROFILE_VERSION, PlacementRewardMixin
from ora.sim.abc.tasks.reasoning_pnp.protocol import ReasoningSceneRandomizer

TABLE_TOP_Z = 0.75
TABLE_CENTER_XY = (0.60, 0.00)
FINGER_JOINTS = ("left_left_finger", "right_left_finger")


def normalize_task_progress(progress: np.ndarray, initial: float) -> np.ndarray:
    """Score the remaining work relative to the episode's recorded initial state.

    Initial task conditions earn no credit. Undoing work reduces the current
    score, bounded at zero; satisfying the full task earns one. A solved or
    malformed starting score is an invalid episode, not a new reward baseline.
    """
    if not np.isfinite(initial) or not 0.0 <= initial < 1.0:
        raise ValueError(f"initial task progress must be finite and in [0, 1), got {initial}")
    progress = np.asarray(progress, dtype=np.float64)
    if not np.isfinite(progress).all():
        raise ValueError("task progress must be finite")
    return np.clip((progress - initial) / (1.0 - initial), 0.0, 1.0)


def initial_object_arrays(metadata: dict, joints: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read the immutable randomized reset poses in the evaluator's joint order."""
    from ora.sim.abc.tasks.reasoning_pnp._predicates import yaw_from_quat

    poses = metadata["initial_object_poses"]
    positions = np.asarray([poses[joint]["pos"] for joint in joints], dtype=np.float64)
    quats = np.asarray([poses[joint]["quat"] for joint in joints], dtype=np.float64)
    return positions, quats, yaw_from_quat(quats)


@dataclass(frozen=True)
class GroupTask:
    """One task consumed by the reasoning task registry.

    Attributes:
        sim_task_spec: The deployable prompt/evaluator spec.
        scene_task_spec: The low-level scene (MJCF path) spec; ``name`` must equal
            ``sim_task_spec.env_task`` so the randomizer resolves by scene name.
        evaluator_cls: Duck-typed evaluator, built as
            ``evaluator_cls(model=..., spec=..., **spec.evaluator_kwargs())``.
        randomizer: A zero-arg-constructible ``SceneRandomizer`` instance.
        asset_packages: Asset packages the scene needs (base arm pkg assumed).
        manifest: Task specifications and metadata.
        runtime_cls: Optional zero-argument factory for physics-step task behavior.
    """

    sim_task_spec: SimTaskSpec
    scene_task_spec: SceneTaskSpec
    evaluator_cls: type
    randomizer: Any
    asset_packages: tuple[str, ...]
    manifest: dict[str, Any] = field(default_factory=dict)
    runtime_cls: Callable[[], TaskRuntime] | None = None


def free_joint_adr(model: mujoco.MjModel, joint: str) -> int:
    """Return the ``qpos`` address of a free joint, raising loudly if absent."""

    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
    if jid < 0:
        raise ValueError(f"joint {joint!r} not found in model")
    if model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError(f"joint {joint!r} must be a free joint")
    return int(model.jnt_qposadr[jid])


def scalar_joint_adr(model: mujoco.MjModel, joint: str) -> int:
    """Return the ``qpos`` address of a scalar (slide/hinge) joint, raising if absent."""

    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
    if jid < 0:
        raise ValueError(f"joint {joint!r} not found in model")
    return int(model.jnt_qposadr[jid])


class ObjectGraspDetector:
    """Detect friction-supported finger contacts that pinch a task object.

    A geometric grasp requires active contacts from both fingers of one gripper
    on the same object. The segment joining a contact pair must point into both
    inward sliding-friction cones, using MuJoCo's resolved contact parameters
    and configured elliptic or pyramidal cone. This tests instantaneous
    antipodal compression using the sliding-force part of each contact cone.
    Empty grippers, single-finger touches, and fingers touching the same face
    have no effect. Contacts are reconstructed from each complete qpos using
    the bound model, without advancing physics or changing live simulation
    data. No force estimate, opening threshold, or history is used.
    """

    def __init__(self, model: mujoco.MjModel, object_joints: tuple[str, ...]) -> None:
        self.model = model
        self._data = mujoco.MjData(model)
        self._num_objects = len(object_joints)
        body_object = np.full(model.nbody, -1, dtype=np.int32)
        body_finger = np.full(model.nbody, -1, dtype=np.int32)
        for index, joint in enumerate(object_joints):
            body_object[int(model.jnt_bodyid[model.joint(joint).id])] = index
        for index, name in enumerate(
            f"{side}_{finger}_finger" for side in ("left", "right") for finger in ("left", "right")
        ):
            body_finger[int(model.jnt_bodyid[model.joint(name).id])] = index
        # MuJoCo orders parents before children. Include every collision geom
        # beneath an object or finger joint, including fixed fingertip bodies.
        for body in range(1, model.nbody):
            parent = model.body_parentid[body]
            if body_object[body] < 0:
                body_object[body] = body_object[parent]
            if body_finger[body] < 0:
                body_finger[body] = body_finger[parent]
        self._geom_object = body_object[model.geom_bodyid]
        self._geom_finger = body_finger[model.geom_bodyid]

    def _inside_friction_cone(self, components: np.ndarray, friction: np.ndarray) -> np.ndarray:
        """Test contact-frame directions against inward sliding-friction cones."""

        normal = components[..., 0]
        tangent = np.abs(components[..., 1:])
        # Contact-frame rotations introduce roundoff even for aligned frictionless
        # pinches. Scale the allowance by segment length and float precision.
        roundoff = 64 * np.finfo(components.dtype).eps * np.linalg.norm(components, axis=-1)
        axis_bound = normal[..., None] * friction + roundoff[..., None] * (1 + friction)
        inside = (normal > 0) & np.all(tangent <= axis_bound, axis=-1)
        # Homogeneous inequalities also represent zero-friction directions:
        # their tangent components must vanish within the roundoff allowance.
        weighted = tangent * friction[..., ::-1]
        coefficient_product = np.prod(friction, axis=-1)
        capacity = normal * coefficient_product + roundoff * (friction.sum(axis=-1) + coefficient_product)
        if self.model.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL:
            inside &= weighted.sum(axis=-1) <= capacity
        else:
            inside &= np.sum(weighted**2, axis=-1) <= capacity**2
        return inside

    def grasped(self, qpos: np.ndarray) -> np.ndarray:
        """Return a ``(worlds, objects)`` boolean array of friction-supported pinches."""

        result = np.zeros((len(qpos), self._num_objects), dtype=bool)
        for world, pose in enumerate(qpos):
            self._data.qpos[:] = pose
            # Rigid-body collision needs current kinematics and COM positions.
            # Skip dynamics and constraints: scoring must not settle a snapshot.
            mujoco.mj_kinematics(self.model, self._data)
            mujoco.mj_comPos(self.model, self._data)
            mujoco.mj_collision(self.model, self._data)
            contacts = self._data.contact
            active = contacts.dist <= contacts.includemargin
            pairs = contacts.geom[active]
            frames = contacts.frame[active].reshape(-1, 3, 3)
            friction = contacts.friction[active, :2].copy()
            friction[contacts.dim[active] == 1] = 0
            contact_fingers = np.concatenate((self._geom_finger[pairs[:, 0]], self._geom_finger[pairs[:, 1]]))
            contact_objects = np.concatenate((self._geom_object[pairs[:, 1]], self._geom_object[pairs[:, 0]]))
            # MuJoCo normals point geom1 -> geom2. Orient each toward the object.
            contact_frames = np.concatenate((frames, frames))
            contact_frames[len(frames) :, 0] *= -1
            contact_positions = np.concatenate((contacts.pos[active], contacts.pos[active]))
            contact_friction = np.concatenate((friction, friction))
            valid = (contact_fingers >= 0) & (contact_objects >= 0)
            contact_fingers = contact_fingers[valid]
            contact_objects = contact_objects[valid]
            contact_frames = contact_frames[valid]
            contact_positions = contact_positions[valid]
            contact_friction = contact_friction[valid]
            touched = np.zeros((4, self._num_objects), dtype=bool)
            touched[contact_fingers, contact_objects] = True
            for first, second in ((0, 1), (2, 3)):
                for obj in np.flatnonzero(touched[first] & touched[second]):
                    on_object = contact_objects == obj
                    first_contacts = on_object & (contact_fingers == first)
                    second_contacts = on_object & (contact_fingers == second)
                    direction = (
                        contact_positions[second_contacts][None, :, :] - contact_positions[first_contacts][:, None, :]
                    )
                    first_components = np.einsum("ijk,ilk->ijl", direction, contact_frames[first_contacts])
                    second_components = np.einsum("ijk,jlk->ijl", -direction, contact_frames[second_contacts])
                    result[world, obj] |= np.any(
                        self._inside_friction_cone(first_components, contact_friction[first_contacts][:, None, :])
                        & self._inside_friction_cone(second_components, contact_friction[second_contacts][None, :, :])
                    )
        return result


class StageLatch:
    """Per-world record of an intermediate stage observed during this episode."""

    def __init__(self, nworld: int) -> None:
        self.reset(nworld)

    def reset(self, nworld: int) -> None:
        self.reached = np.zeros(int(nworld), dtype=bool)

    def advance(self, stage_now: np.ndarray) -> np.ndarray:
        self.reached |= np.asarray(stage_now, dtype=bool)
        return self.reached.copy()


class SuccessTracker:
    """Track current and historical goal satisfaction independently per world.

    Success follows the current goal immediately. Losing the goal clears current
    completion and records a collapse; restoring it succeeds on the next query.
    Legacy hold metrics stay zero for report and evaluator consumers.
    """

    stability_steps = 0

    def __init__(self, nworld: int) -> None:
        self.reset(nworld)

    def reset(self, nworld: int) -> None:
        n = int(nworld)
        self.nworld = n
        self.hold_steps = np.zeros((n,), dtype=np.int64)
        self.completed = np.zeros((n,), dtype=bool)
        self.collapse_events = np.zeros((n,), dtype=np.int64)
        self.ever_success = np.zeros((n,), dtype=bool)

    def advance(self, goal_now: np.ndarray) -> np.ndarray:
        """Record and return current success without a duration or drift check."""

        self.collapse_events += self.completed & ~goal_now
        self.completed[:] = goal_now
        self.ever_success |= goal_now
        return goal_now.copy()


class ReasoningStateEvaluator(PlacementRewardMixin):
    """Base evaluator: task progress reward and instantaneous success checks.

    Subclasses define the fixed object free-joint names via
    ``object_joints``,
    read their per-episode goal in ``_configure``, and score one batch in
    ``_score`` or ``_score_with_grasps`` for per-object release conditions.
    The base owns model binding, pose extraction, release detection, success
    history, and reward composition.
    """

    #: Success is evaluated immediately.
    stability_seconds: float = 0.0
    #: Tolerance for tasks that require preserving an earlier arrangement.
    max_drift_m: float = 0.003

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
        self._bind_model(model)
        self.reset(nworld=1)

    # ---- subclass surface ---------------------------------------------------

    def object_joints(self) -> tuple[str, ...]:
        """Return the fixed free-joint names scored from ``qpos``."""

        raise NotImplementedError

    def _configure(self, goal: dict[str, Any]) -> None:
        """Adopt a per-episode goal (targets, heights, transform params, ...)."""

    def _score(
        self,
        positions: np.ndarray,
        quats: np.ndarray,
        yaws: np.ndarray,
        released: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Return ``(goal_now (B,), shaping (B,) in [0,1], metrics)`` for a batch.

        Shaping must be independent of stability timers. Ordered tasks award
        progress when earlier arrangements are observed and full reward when
        their final arrangement is reached. ``goal_now`` includes required prior
        stage observations and the current placement and release conditions.
        """

        raise NotImplementedError

    def _score_with_grasps(
        self,
        positions: np.ndarray,
        quats: np.ndarray,
        yaws: np.ndarray,
        grasped: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Score using the ``(worlds, objects)`` grasp mask in object-joint order.

        Tasks may override this hook to preserve progress on released objects
        while another object is held. The default uses per-world release.
        """
        released = ~grasped.any(axis=1)
        goal, progress, metrics = self._score(positions, quats, yaws, released)
        return goal, np.where(released, progress, 0.0), metrics

    # ---- binding / episode state -------------------------------------------

    def _bind_model(self, model: mujoco.MjModel) -> None:
        self.model = model
        self._obj_adr = np.asarray([free_joint_adr(model, j) for j in self.object_joints()], dtype=np.int32)
        self._bind_physical_geometry(model, self.object_joints())
        self._grasp_detector = ObjectGraspDetector(model, self.object_joints())

    def reset(self, *, nworld: int = 1) -> None:
        self._nworld = int(nworld)
        self._latch = SuccessTracker(self._nworld)
        self._reset_placement_profile(self._nworld)

    def configure_from_randomization(self, model: mujoco.MjModel, randomization: object) -> None:
        """Adopt per-episode goal parameters (and rebind after a model swap)."""

        if model is not self.model:
            self._bind_model(model)
        metadata = getattr(randomization, "metadata", None)
        if metadata is None and isinstance(randomization, dict):
            metadata = randomization.get("metadata")
        goal = metadata.get("goal") if isinstance(metadata, dict) else None
        if isinstance(goal, dict):
            self._goal = dict(goal)
            if "max_drift_m" in goal:
                self.max_drift_m = float(goal["max_drift_m"])
            self._configure(self._goal)
        self._bind_physical_geometry(model, self.object_joints())
        nworld = self._nworld
        self.reset(nworld=1)
        # Goal-only configurations have no recorded episode and use absolute
        # task progress. Native randomized episodes always supply reset poses.
        self._initial_progress = 0.0
        if isinstance(metadata, dict) and ("initial_object_poses" in metadata or "model_state" in metadata):
            positions, quats, yaws = initial_object_arrays(metadata, self.object_joints())
            _, progress, _ = self._score_with_grasps(
                positions[None], quats[None], yaws[None], np.zeros((1, len(positions)), dtype=bool)
            )
            self._initial_progress = float(progress[0])
            normalize_task_progress(progress, self._initial_progress)
        self.reset(nworld=nworld)
        self._configure_placement_profile(model, metadata)

    # ---- scoring ------------------------------------------------------------

    def _read_objects(self, qpos: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        from ora.sim.abc.tasks.reasoning_pnp._predicates import yaw_from_quat

        positions = np.stack([qpos[:, a : a + 3] for a in self._obj_adr], axis=1)
        quats = np.stack([qpos[:, a + 3 : a + 7] for a in self._obj_adr], axis=1)
        return positions, quats, yaw_from_quat(quats)

    def evaluate_qpos_batch(self, qpos_batch: np.ndarray):
        from abc_sim.task_eval.base import TaskEvalResult

        qpos = np.asarray(qpos_batch, dtype=np.float64)
        if qpos.ndim != 2 or qpos.shape[1] != self.model.nq:
            raise ValueError(f"expected qpos batch shape (B, {self.model.nq}), got {qpos.shape}")
        if qpos.shape[0] != self._nworld:
            self.reset(nworld=qpos.shape[0])

        positions, quats, yaws = self._read_objects(qpos)
        grasped = self._grasp_detector.grasped(qpos)
        released = ~grasped.any(axis=1)

        goal_now, shaping, metrics = self._score_with_grasps(positions, quats, yaws, grasped)
        goal_now = np.asarray(goal_now, dtype=bool)
        raw_progress = np.asarray(shaping, dtype=np.float64)
        shaping = normalize_task_progress(raw_progress, self._initial_progress)

        success = self._latch.advance(goal_now)
        reward = shaping.astype(np.float32)

        out = {
            "goal_configured": bool(self._goal),
            "goal_satisfied_now": goal_now,
            "released": released,
            "num_grasped": grasped.sum(axis=1),
            "hold_steps": self._latch.hold_steps.copy(),
            "stability_steps": int(self._latch.stability_steps),
            "stable_seconds": (self._latch.hold_steps * self.control_dt).astype(np.float32),
            "completed": self._latch.completed.copy(),
            "collapse_events": self._latch.collapse_events.copy(),
            "ever_success": self._latch.ever_success.copy(),
        }
        out.update(metrics)
        out.update(
            progress=reward.copy(),
            training_reward=reward.copy(),
            benchmark_reward=success.astype(np.float32),
            raw_progress=raw_progress.astype(np.float32),
            initial_progress=np.full(qpos.shape[0], self._initial_progress, dtype=np.float32),
        )
        out.setdefault("progress_reward_version", "reasoning_pnp_remaining_work_v1")
        out["sampled_attributes"] = [deepcopy(self._goal.get("sampled_attributes", {})) for _ in range(qpos.shape[0])]
        return self._compose_placement_result(qpos, TaskEvalResult(reward=reward, success=success, metrics=out))


def certify_structure(
    model: mujoco.MjModel,
    poses: dict[str, dict[str, list[float]]],
    *,
    seconds: float,
    max_drift_m: float,
) -> tuple[bool, float]:
    """Settle a reference structure on a throwaway ``MjData`` and measure drift.

    Proves a feasible reference configuration exists (per each spec's "simulate a
    feasible reference for N seconds") without disturbing live env state. It
    validates the *goal configuration*, not robot reachability.

    Args:
        model: Compiled scene model.
        poses: ``{joint: {"pos": [x,y,z], "quat": [w,x,y,z]}}`` reference poses.
        seconds: Settling duration to simulate.
        max_drift_m: Per-piece drift tolerance for the ``stable`` verdict.

    Returns:
        ``(stable, max_drift_m_observed)``.
    """

    data = mujoco.MjData(model)
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    if key_id >= 0:
        mujoco.mj_resetDataKeyframe(model, data, key_id)
    else:
        mujoco.mj_resetData(model, data)

    adr = {}
    for joint in poses:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
        if jid < 0:
            raise ValueError(f"reference joint {joint!r} missing from model")
        adr[joint] = int(model.jnt_qposadr[jid])

    start_pos = {}
    for joint, pose in poses.items():
        a = adr[joint]
        data.qpos[a : a + 3] = pose["pos"]
        data.qpos[a + 3 : a + 7] = pose["quat"]
        start_pos[joint] = np.array(pose["pos"], dtype=np.float64)
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    steps = max(1, int(round(seconds / float(model.opt.timestep))))
    for _ in range(steps):
        mujoco.mj_step(model, data)

    max_drift = 0.0
    for joint, a in adr.items():
        cur = np.array(data.qpos[a : a + 3], dtype=np.float64)
        max_drift = max(max_drift, float(np.linalg.norm(cur - start_pos[joint])))
    return bool(max_drift <= max_drift_m), max_drift


class ConstructionRandomizer(ReasoningSceneRandomizer):
    """Apply one sampled scene, scatter its loose pool, and certify its reference."""

    STEM: str = ""
    GENERATOR: Callable[[int], Any]
    min_clearance_m = 0.10
    max_tries = 400
    size_perturbations: list = []
    scatter_yaw_range = (-np.pi, np.pi)
    scatter_min_span = (0.10, 0.10)
    scatter_clearance_m = 0.005

    def __init__(self) -> None:
        from ora.sim.abc.tasks.reasoning_pnp.protocol import ReferenceCertificationCache

        super().__init__()
        self._reference_certificates = ReferenceCertificationCache()

    def clone(self) -> "SceneRandomizer":
        return type(self)()

    def _ensure_certified(self, model: Any, inst: Any) -> None:
        self._reference_certificates.check(
            model,
            inst.reference_poses,
            seconds=float(inst.goal["reference_settle_seconds"]),
            max_drift_m=float(inst.goal["max_drift_m"]),
        )

    def supply_bounds(self, inst: Any) -> tuple[float, float, float, float]:
        """Return the explicitly declared loose-object footprint envelope."""
        raise NotImplementedError

    def loose_joints(self, inst: Any) -> tuple[str, ...]:
        """Return the declared loose pool, excluding structured preplacements."""
        return tuple(p.joint_name for p in self.perturbations)

    def destination_regions(self, inst: Any) -> tuple:
        """Return empty destinations excluded from pickup sampling."""
        raise NotImplementedError

    def make_instance(self, model: Any, seed: int) -> Any:
        """Build the episode's task specification for the compiled scene."""
        return type(self).GENERATOR(seed)

    def apply_scene(self, model: Any, data: Any, inst: Any) -> None:
        """Apply the sampled welded marker poses before placing loose objects."""
        self._apply_marker_bodies(model, inst.goal)

    def finalize_instance(self, inst: Any, states: dict) -> None:
        """Update instance references for objects required to remain at reset."""

    @staticmethod
    def _apply_marker_bodies(model: Any, goal: dict) -> None:
        """Translate the task's welded visual marker bodies to the seed's poses."""

        for body_name, pos in goal.get("marker_bodies", {}).items():
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            if bid < 0:
                raise ValueError(f"marker body {body_name!r} missing from scene")
            model.body_pos[bid] = pos

    def randomize(self, model, data, seed=None, request=None) -> RandomizationState:
        from ora.sim.abc.tasks.reasoning_pnp.protocol import scatter_objects

        inst = self.make_instance(model, int(seed) if seed is not None else 0)
        self.apply_scene(model, data, inst)
        joints = self.loose_joints(inst)
        bounds = self.supply_bounds(inst)
        regions = self.destination_regions(inst)
        states = scatter_objects(
            model,
            data,
            seed=int(seed) if seed is not None else 0,
            joints=joints,
            bounds=bounds,
            regions=regions,
            clearance_m=self.scatter_clearance_m,
            min_span_xy=self.scatter_min_span,
            yaw_range=self.scatter_yaw_range,
        )
        self.finalize_instance(inst, states)
        self._ensure_certified(model, inst)
        metadata = inst.to_metadata()
        metadata["sampling"] = {
            "joints": list(joints),
            "bounds": list(bounds),
            "clearance_m": self.scatter_clearance_m,
            "min_span_xy": list(self.scatter_min_span),
            "empty_regions": [
                {"center_xy": list(region.center_xy), "half_xy": list(region.half_xy), "yaw": region.yaw}
                for region in regions
            ],
        }
        mujoco.mj_forward(model, data)
        return self.finalize_state(
            model,
            RandomizationState(seed=int(seed) if seed is not None else 0, object_states=states, metadata=metadata),
        )
