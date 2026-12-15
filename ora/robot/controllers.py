"""YAM end-effector controllers using mink inverse kinematics. The compiled implementation lives in ora.robot.yamctl."""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

class EefPoseController:
    """Decode 14D measured-relative AA or 20D chunk-anchor Rot6D goals.

    Independent arm models share aligned axes. Frame origins are expressed in
    the observation frame. Subclasses supply their joint-space solving policy.
    """

    STATE_DIM = 14
    EEF_AA_ACTION_DIM = 14
    EEF_ROT6D_ACTION_DIM = 20
    EEF_ROT6D_ANCHOR_DIM = 20
    ARM_DOF = 6
    ARM_STATE_SLICES = (slice(0, 6), slice(7, 13))
    EEF_AA_GRIPPER_INDICES = (6, 13)
    EEF_ROT6D_GRIPPER_INDICES = (9, 19)

    def __init__(
        self,
        model,
        arm_joint_names,
        eef_site_names,
        *,
        ik_frame_origins=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        position_cost=2.0,
        orientation_cost=1.0,
        lm_damping=1.0,
    ):
        if len(arm_joint_names) != 12:
            raise ValueError("arm_joint_names must contain 12 names")
        if len(eef_site_names) != 2:
            raise ValueError("eef_site_names must contain one site name per arm")
        self._mujoco, self._mink = self._import_ik_dependencies()
        self.models = self._load_models(model)
        self.arm_joint_names = (tuple(arm_joint_names[:6]), tuple(arm_joint_names[6:]))
        self.eef_site_names = tuple(eef_site_names)
        self._ik_frame_origins = np.asarray(ik_frame_origins, dtype=np.float64).copy()
        if self._ik_frame_origins.shape != (2, 3) or not np.isfinite(self._ik_frame_origins).all():
            raise ValueError("ik_frame_origins must contain two finite XYZ origins")
        configurations, base_qs, qpos_indices, dof_indices, tasks, bounds = [], [], [], [], [], []
        for arm, arm_model in enumerate(self.models):
            qids, vids = self._resolve_arm_joints(arm_model, self.arm_joint_names[arm])
            self._resolve_eef_site(arm_model, self.eef_site_names[arm])
            config = self._mink.Configuration(arm_model)
            configurations.append(config)
            base_qs.append(config.q.copy())
            qpos_indices.append(qids)
            dof_indices.append(vids)
            tasks.append(
                self._mink.FrameTask(
                    frame_name=self.eef_site_names[arm],
                    frame_type="site",
                    position_cost=position_cost,
                    orientation_cost=orientation_cost,
                    lm_damping=lm_damping,
                )
            )
            joint_ids = [
                self._mujoco.mj_name2id(arm_model, self._mujoco.mjtObj.mjOBJ_JOINT, name)
                for name in self.arm_joint_names[arm]
            ]
            limits = arm_model.jnt_range[joint_ids].copy()
            limits[~arm_model.jnt_limited[joint_ids].astype(bool)] = [-np.inf, np.inf]
            bounds.append(limits)
        self._configurations = tuple(configurations)
        self._base_qs = tuple(base_qs)
        self._qpos_indices = tuple(qpos_indices)
        self._dof_indices = tuple(dof_indices)
        self._frame_tasks = tuple(tasks)
        self._joint_bounds = tuple(bounds)

    def _check_measured_limits(self, measured):
        """Solver-specific seed validation hook; finite shape validation is shared."""

    def _track(self, seed, goals, grippers):
        raise NotImplementedError

    @classmethod
    def stationary_arm_mask(
        cls,
        actions: npt.ArrayLike,
        *,
        position_threshold: float = 0.002,
        rotation_threshold: float = np.pi / 180.0,
    ) -> npt.NDArray[np.bool_]:
        """Identify the sole stationary arm in a finite (5, 20) Rot6D chunk.

        Each arm is stationary when every pair of rows has translation distance
        at most ``position_threshold`` meters and SO(3) geodesic angle at most
        ``rotation_threshold`` radians. Thresholds must be finite and positive.
        Gripper columns 9 and 19 do not contribute to either spread.

        A shared anchor adds a constant translation and right-multiplies each
        rotation, preserving both pairwise distances. Classification therefore
        needs no anchor, controller instance, or IK setup and leaves actions intact.

        Returns:
            Boolean mask of shape (2,) in left/right order. Both entries are
            false when both arms are stationary or both arms are moving.
        """
        chunk = np.asarray(actions, dtype=np.float64)
        if chunk.shape != (5, cls.EEF_ROT6D_ACTION_DIM) or not np.isfinite(chunk).all():
            raise ValueError(f"actions must be finite with shape (5, 20), got {chunk.shape}")
        for name, threshold in (
            ("position_threshold", position_threshold),
            ("rotation_threshold", rotation_threshold),
        ):
            if np.ndim(threshold) != 0 or not np.isfinite(threshold) or threshold <= 0.0:
                raise ValueError(f"{name} must be finite and positive")

        pair_i, pair_j = np.triu_indices(5, k=1)
        stationary = np.zeros(2, dtype=np.bool_)
        for arm, offset in enumerate((0, 10)):
            positions = chunk[:, offset : offset + 3]
            position_spread = np.linalg.norm(positions[pair_i] - positions[pair_j], axis=-1).max()
            rotations = np.stack([cls._rot6d_to_matrix(row[offset + 3 : offset + 9], "actions") for row in chunk])
            relative = rotations[pair_i] @ rotations[pair_j].transpose(0, 2, 1)
            skew = np.stack(
                (
                    relative[:, 2, 1] - relative[:, 1, 2],
                    relative[:, 0, 2] - relative[:, 2, 0],
                    relative[:, 1, 0] - relative[:, 0, 1],
                ),
                axis=-1,
            )
            sin_angle = 0.5 * np.linalg.norm(skew, axis=-1)
            cos_angle = 0.5 * (np.trace(relative, axis1=1, axis2=2) - 1.0)
            # atan2 retains small-angle precision and resolves angles near pi.
            rotation_spread = np.arctan2(sin_angle, cos_angle).max()
            stationary[arm] = position_spread <= position_threshold and rotation_spread <= rotation_threshold
        return stationary if np.count_nonzero(stationary) == 1 else np.zeros(2, dtype=np.bool_)

    def compute_joint_targets(
        self,
        measured_state: npt.ArrayLike,
        action: npt.ArrayLike,
        anchor_state: npt.ArrayLike | None = None,
        *,
        seed_state: npt.ArrayLike | None = None,
        previous_seed_state: npt.ArrayLike | None = None,
    ) -> np.ndarray:
        """Decode goals and solve from the supplied joint state.

        14D AA deltas use FK of this state. 20D Rot6D deltas always use the
        immutable observation anchor; the joint state only seeds IK. Gripper
        actions must be in [0, 1]. Optional seed_state changes only the numerical
        seed, never the measured-relative or anchored Cartesian goal.
        previous_seed_state optionally supplies the target before the seed for
        solvers supporting acceleration regularization; it never changes goals.
        Subclasses define convergence/limit behavior.
        """
        measured = self._validate_row(measured_state, "measured_state")
        action_row = self._validate_action_row(action)
        if action_row.shape == (self.EEF_AA_ACTION_DIM,):
            if anchor_state is not None:
                raise ValueError("14D EEF-AA actions do not use an anchor_state")
            anchor = None
            gripper_indices = self.EEF_AA_GRIPPER_INDICES
        else:
            if anchor_state is None:
                raise ValueError("20D EEF Rot6D actions require anchor_state")
            anchor = self._validate_eef_rot6d_row(anchor_state, "anchor_state")
            gripper_indices = self.EEF_ROT6D_GRIPPER_INDICES
        grippers = action_row[list(gripper_indices)]
        if np.any(grippers < 0.0) or np.any(grippers > 1.0):
            raise ValueError("action grippers must use the canonical [0, 1] range")
        self._check_measured_limits(measured)
        goals = []
        for arm_index in range(2):
            if anchor is None:
                action_offset = arm_index * 7
                measured_pose = self._measured_pose(arm_index, measured)
                target_rotation = self._mink.SO3.exp(action_row[action_offset + 3 : action_offset + 6])
                target_rotation = target_rotation @ measured_pose.rotation()
                target_translation = measured_pose.translation() + action_row[action_offset : action_offset + 3]
            else:
                action_offset = arm_index * 10
                delta_rotation = self._rot6d_to_matrix(action_row[action_offset + 3 : action_offset + 9], "action")
                anchor_rotation = self._rot6d_to_matrix(anchor[action_offset + 3 : action_offset + 9], "anchor_state")
                target_rotation = self._mink.SO3.from_matrix(delta_rotation @ anchor_rotation)
                target_translation = (
                    anchor[action_offset : action_offset + 3]
                    + action_row[action_offset : action_offset + 3]
                    - self._ik_frame_origins[arm_index]
                )
            goals.append(
                self._mink.SE3.from_rotation_and_translation(rotation=target_rotation, translation=target_translation)
            )
        seed = measured if seed_state is None else self._validate_row(seed_state, "seed_state")
        if previous_seed_state is None:
            return self._track(seed, goals, grippers)
        previous = self._validate_row(previous_seed_state, "previous_seed_state")
        return self._track(seed, goals, grippers, previous_seed_state=previous)

    def solve(
        self, measured_state: npt.ArrayLike, target_poses: npt.ArrayLike, *, previous_seed_state=None
    ) -> np.ndarray:
        """Solve absolute (2, 4, 4) poses in the configured anchor frame.

        The supplied 14D joint state seeds IK; its gripper values pass through.
        """
        measured = self._validate_row(measured_state, "measured_state")
        poses = self._validate_target_poses(target_poses)
        self._check_measured_limits(measured)
        goals = [
            self._mink.SE3.from_rotation_and_translation(
                rotation=self._mink.SO3.from_matrix(pose[:3, :3]),
                translation=pose[:3, 3] - self._ik_frame_origins[arm_index],
            )
            for arm_index, pose in enumerate(poses)
        ]
        if previous_seed_state is None:
            return self._track(measured, goals, measured[[6, 13]])
        previous = self._validate_row(previous_seed_state, "previous_seed_state")
        return self._track(measured, goals, measured[[6, 13]], previous_seed_state=previous)

    @staticmethod
    def _validate_target_poses(target_poses):
        poses = np.asarray(target_poses, dtype=np.float64)
        if poses.shape != (2, 4, 4) or not np.all(np.isfinite(poses)):
            raise ValueError(f"target_poses must be finite with shape (2, 4, 4), got {poses.shape}")
        if not np.allclose(poses[:, 3], [0.0, 0.0, 0.0, 1.0], rtol=0.0, atol=1e-8):
            raise ValueError("target_poses must have homogeneous bottom rows [0, 0, 0, 1]")
        rotations = poses[:, :3, :3]
        identity = np.eye(3)
        if not np.allclose(np.swapaxes(rotations, 1, 2) @ rotations, identity, rtol=1e-7, atol=1e-7):
            raise ValueError("target_poses rotations must be orthonormal")
        if not np.allclose(np.linalg.det(rotations), 1.0, rtol=1e-7, atol=1e-7):
            raise ValueError("target_poses rotations must have determinant +1")
        return poses

    def _measured_pose(self, arm_index, measured):
        measured_q = self._base_qs[arm_index].copy()
        measured_q[self._qpos_indices[arm_index]] = measured[self.ARM_STATE_SLICES[arm_index]]
        configuration = self._configurations[arm_index]
        configuration.update(q=measured_q)
        return configuration.get_transform_frame_to_world(self.eef_site_names[arm_index], "site")

    def joint_limit_violations(self, measured_state, *, tolerance=0.0):
        """Describe measured joints outside the exact model ranges used by IK."""
        measured = self._validate_row(measured_state, "measured_state")
        violations = []
        for arm, model in enumerate(self.models):
            for index, name in enumerate(self.arm_joint_names[arm]):
                joint_id = self._mujoco.mj_name2id(model, self._mujoco.mjtObj.mjOBJ_JOINT, name)
                if not model.jnt_limited[joint_id]:
                    continue
                lower, upper = model.jnt_range[joint_id]
                q = measured[arm * 7 + index]
                if q < lower - tolerance or q > upper + tolerance:
                    side = "left" if arm == 0 else "right"
                    violations.append(f"{side}/{name}={q:.6f} rad outside [{lower:.6f}, {upper:.6f}]")
        return violations

    @staticmethod
    def _import_ik_dependencies() -> tuple[Any, Any]:
        try:
            import mink
            import mujoco
        except ImportError as error:
            raise ImportError("EEF controllers require the optional 'mujoco' and 'mink' packages.") from error
        return mujoco, mink

    def _load_models(self, model: str | os.PathLike[str] | Any) -> tuple[Any, Any]:
        if isinstance(model, (str, os.PathLike)):
            model_path = os.fspath(model)
            return (
                self._mujoco.MjModel.from_xml_path(model_path),
                self._mujoco.MjModel.from_xml_path(model_path),
            )
        if not hasattr(model, "nq") or not hasattr(model, "nv"):
            raise TypeError("model must be a MuJoCo MjModel or an MJCF XML path")
        return model, model

    def _resolve_arm_joints(self, model: Any, joint_names: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        qpos_indices = []
        dof_indices = []
        valid_joint_types = {
            int(self._mujoco.mjtJoint.mjJNT_HINGE),
            int(self._mujoco.mjtJoint.mjJNT_SLIDE),
        }
        for name in joint_names:
            joint_id = self._mujoco.mj_name2id(model, self._mujoco.mjtObj.mjOBJ_JOINT, name)
            if joint_id == -1:
                raise ValueError(f"Unknown arm joint: {name}")
            if int(model.jnt_type[joint_id]) not in valid_joint_types:
                raise ValueError(f"Arm joint must have exactly one DoF: {name}")
            qpos_indices.append(int(model.jnt_qposadr[joint_id]))
            dof_indices.append(int(model.jnt_dofadr[joint_id]))

        if len(set(qpos_indices)) != self.ARM_DOF:
            raise ValueError("Each arm's joint names must map to six distinct joints")
        return (
            np.asarray(qpos_indices, dtype=np.int32),
            np.asarray(dof_indices, dtype=np.int32),
        )

    def _resolve_eef_site(self, model: Any, name: str) -> None:
        site_id = self._mujoco.mj_name2id(model, self._mujoco.mjtObj.mjOBJ_SITE, name)
        if site_id == -1:
            raise ValueError(f"Unknown end-effector site: {name}")

    @classmethod
    def _validate_row(cls, value: npt.ArrayLike, name: str) -> np.ndarray:
        row = np.asarray(value, dtype=np.float64)
        if row.shape != (cls.STATE_DIM,):
            raise ValueError(f"{name} must have shape (14,), got {row.shape}")
        if not np.all(np.isfinite(row)):
            raise ValueError(f"{name} must contain only finite values")
        return row

    @classmethod
    def _validate_action_row(cls, value: npt.ArrayLike) -> np.ndarray:
        row = np.asarray(value, dtype=np.float64)
        if row.shape not in ((cls.EEF_AA_ACTION_DIM,), (cls.EEF_ROT6D_ACTION_DIM,)):
            raise ValueError(f"action must have shape (14,) or (20,), got {row.shape}")
        if not np.all(np.isfinite(row)):
            raise ValueError("action must contain only finite values")
        return row

    @classmethod
    def _validate_eef_rot6d_row(cls, value: npt.ArrayLike, name: str) -> np.ndarray:
        row = np.asarray(value, dtype=np.float64)
        if row.shape != (cls.EEF_ROT6D_ANCHOR_DIM,):
            raise ValueError(f"{name} must have shape (20,), got {row.shape}")
        if not np.all(np.isfinite(row)):
            raise ValueError(f"{name} must contain only finite values")
        return row

    @staticmethod
    def _rot6d_to_matrix(value: np.ndarray, name: str) -> np.ndarray:
        first = value[:3]
        second = value[3:6]
        first_norm = np.linalg.norm(first)
        if not np.isfinite(first_norm) or first_norm <= np.finfo(np.float64).eps:
            raise ValueError(f"{name} Rot6D first column must have a finite, nonzero norm")
        second_norm = np.linalg.norm(second)
        if not np.isfinite(second_norm) or second_norm <= np.finfo(np.float64).eps:
            raise ValueError(f"{name} Rot6D columns must be linearly independent")
        col0 = first / first_norm
        normal = np.cross(col0, second / second_norm)
        normal_norm = np.linalg.norm(normal)
        if normal_norm <= 8 * np.finfo(np.float64).eps:
            raise ValueError(f"{name} Rot6D columns must be linearly independent")
        col2 = normal / normal_norm
        col1 = np.cross(col2, col0)
        col1 /= np.linalg.norm(col1)
        col2 = np.cross(col0, col1)
        return np.column_stack((col0, col1, col2))

    __call__ = compute_joint_targets


class IKStepRejected(RuntimeError):
    """No valid, improving joint command exists within this row's motion budget."""


class _JointMotionWindow:
    """Absolute joint window shared by every refinement of one command row."""

    def __init__(self, model, qpos_indices, dof_indices, constraint_type):
        self.qpos_indices = qpos_indices
        self.projection = np.eye(model.nv)[dof_indices]
        self.constraint_type = constraint_type
        self.lower = self.upper = None

    def compute_qp_inequalities(self, configuration, dt):
        del dt
        if self.lower is None or self.upper is None:
            raise RuntimeError("motion window must be initialized before IK")
        q = configuration.q[self.qpos_indices]
        return self.constraint_type(
            G=np.vstack((self.projection, -self.projection)),
            h=np.concatenate((self.upper - q, q - self.lower)),
        )


class MinkEefAaController(EefPoseController):
    """Convert dual-arm EEF deltas into absolute joint targets.

    Measured joint state uses
    ``[left_arm_6, left_gripper, right_arm_6, right_gripper]``. Supported
    action rows are either 14D per-step EEF axis-angle deltas or 20D
    chunk-start-relative EEF Rot6D deltas. A 20D action requires the matching
    observation-time absolute EEF Rot6D state as its fixed chunk anchor.

    Each arm owns an independent Mink configuration built from the same
    single-arm MuJoCo model. This matches stations whose arm bases have the same
    orientation and differ only by translation. Cross-arm collision avoidance
    is intentionally outside this controller's scope.

    Mink and MuJoCo are imported only when the controller is constructed.
    """

    def __init__(
        self,
        model: str | os.PathLike[str] | Any,
        arm_joint_names: Sequence[str],
        eef_site_names: Sequence[str],
        *,
        control_dt: float,
        ik_frame_origins: Sequence[Sequence[float]] = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        substeps: int = 8,
        max_joint_velocity: float | Sequence[float] = 6.0,
        max_joint_acceleration: float | Sequence[float] = 60.0,
        measured_joint_limit_tolerance: float = 0.0,
        brake_at_joint_limits: bool = False,
        hold_without_progress: bool = False,
        position_cost: float | Sequence[float] = 2.0,
        orientation_cost: float | Sequence[float] = 1.0,
        posture_cost: float = 1e-4,
        lm_damping: float = 1.0,
        solver_damping: float = 2e-2,
        solver: str = "daqp",
    ) -> None:
        """Initialize two independent single-arm IK controllers.

        Args:
            model: Single-arm MuJoCo model or path to its MJCF XML file. XML
                paths are loaded independently once per arm.
            arm_joint_names: Twelve one-DoF names, six for each arm. Names may
                repeat across arms when both use the same single-arm model.
            eef_site_names: One end-effector site name per arm. Names may repeat.
            control_dt: Duration represented by one action row, in seconds.
            ik_frame_origins: Origins of the two single-arm IK frames expressed
                in the observation anchor frame. Axes must be aligned; the
                origins are subtracted from anchored absolute position goals.
                Per-step axis-angle translation deltas are unaffected.
            substeps: Maximum refinements within one frozen row motion budget.
            max_joint_velocity: Scalar or per-logical-joint velocity limits.
            max_joint_acceleration: Scalar or per-joint command acceleration limits.
            measured_joint_limit_tolerance: Allowed measured overshoot in radians.
                Only the numerical IK seed is projected; command limits and the
                measured FK used to construct action goals are unchanged.
            brake_at_joint_limits: Cap approach velocity so the command can stop
                at a joint limit under the configured acceleration bound.
            hold_without_progress: When no in-bounds step reduces an arm's task
                error, e.g. its goal lies past a joint limit, publish the seed
                projected into the row's motion window instead of rejecting the
                row. The arm then brakes within its bounds toward the measured
                pose, and later rows may resume progress.
            position_cost: Mink FrameTask position cost.
            orientation_cost: Mink FrameTask orientation cost.
            posture_cost: Regularization cost applied to each arm's six joints.
            lm_damping: Per-FrameTask Levenberg-Marquardt damping.
            solver_damping: Global IK solver damping.
            solver: QP solver name passed to Mink.
        """
        self._validate_constructor_args(
            arm_joint_names=arm_joint_names,
            eef_site_names=eef_site_names,
            control_dt=control_dt,
            substeps=substeps,
            posture_cost=posture_cost,
            lm_damping=lm_damping,
            solver_damping=solver_damping,
            solver=solver,
        )
        super().__init__(
            model,
            arm_joint_names,
            eef_site_names,
            ik_frame_origins=ik_frame_origins,
            position_cost=position_cost,
            orientation_cost=orientation_cost,
            lm_damping=lm_damping,
        )
        self.control_dt = float(control_dt)
        self.substeps = substeps
        self.solver = solver
        self.solver_damping = float(solver_damping)
        self._velocity_limits = self._normalize_velocity_limits(max_joint_velocity)
        self._acceleration_limits = self._normalize_motion_limits(max_joint_acceleration, "max_joint_acceleration")
        if not np.isfinite(measured_joint_limit_tolerance) or measured_joint_limit_tolerance < 0:
            raise ValueError("measured_joint_limit_tolerance must be finite and non-negative")
        for name, value in (
            ("brake_at_joint_limits", brake_at_joint_limits),
            ("hold_without_progress", hold_without_progress),
        ):
            if type(value) is not bool:
                raise TypeError(f"{name} must be a boolean")
        self.measured_joint_limit_tolerance = float(measured_joint_limit_tolerance)
        self.brake_at_joint_limits = brake_at_joint_limits
        self.hold_without_progress = hold_without_progress
        self.last_progress = self.last_task_errors = None
        self.reset_motion_history()

        posture_tasks, task_stacks, limit_stacks, motion_windows = [], [], [], []
        for arm, arm_model in enumerate(self.models):
            posture_costs = np.zeros(arm_model.nv, dtype=np.float64)
            posture_costs[self._dof_indices[arm]] = posture_cost
            posture = self._mink.PostureTask(arm_model, cost=posture_costs)
            window = _JointMotionWindow(
                arm_model, self._qpos_indices[arm], self._dof_indices[arm], self._mink.Constraint
            )
            posture_tasks.append(posture)
            task_stacks.append((self._frame_tasks[arm], posture))
            motion_windows.append(window)
            limit_stacks.append((self._mink.ConfigurationLimit(arm_model), window))
        self._posture_tasks = tuple(posture_tasks)
        self._task_stacks = tuple(task_stacks)
        self._limit_stacks = tuple(limit_stacks)
        self._motion_windows = tuple(motion_windows)

    def _check_measured_limits(self, measured):
        violations = self.joint_limit_violations(measured, tolerance=self.measured_joint_limit_tolerance + 1e-9)
        if violations:
            raise IKStepRejected("Measured IK seed is outside joint limits: " + "; ".join(violations))

    def _track(self, measured, goals, grippers):
        """One bounded step of both arms toward ``goals``, publishing history atomically."""
        targets = np.empty(self.STATE_DIM, dtype=np.float64)
        command_reference = measured if self._previous_command is None else self._previous_command
        next_velocity = np.empty(12, dtype=np.float64)
        progress, task_errors = np.empty(2, dtype=bool), np.empty(2, dtype=np.float64)

        for arm_index in range(2):
            measured_q = self._base_qs[arm_index].copy()
            measured_q[self._qpos_indices[arm_index]] = measured[self.ARM_STATE_SLICES[arm_index]]
            self._configurations[arm_index].update(q=measured_q)
            self._posture_tasks[arm_index].set_target(measured_q)
            self._frame_tasks[arm_index].set_target(goals[arm_index])

            joint_slice = slice(arm_index * 6, (arm_index + 1) * 6)
            arm_slice = self.ARM_STATE_SLICES[arm_index]
            max_velocity = self._velocity_limits[joint_slice]
            velocity_change = self._acceleration_limits[joint_slice] * self.control_dt
            previous_velocity = self._previous_velocity[joint_slice]
            reference = command_reference[arm_slice]
            window = self._motion_windows[arm_index]
            window.lower = reference + np.maximum(-max_velocity, previous_velocity - velocity_change) * self.control_dt
            window.upper = reference + np.minimum(max_velocity, previous_velocity + velocity_change) * self.control_dt
            bounds = self._joint_bounds[arm_index]
            if self.brake_at_joint_limits:
                # Preserve enough stopping distance for the configured command
                # acceleration before either joint limit.
                acceleration = self._acceleration_limits[joint_slice]
                upper_brake = self._stopping_velocity(bounds[:, 1] - reference, acceleration)
                lower_brake = self._stopping_velocity(reference - bounds[:, 0], acceleration)
                window.upper = np.minimum(window.upper, reference + upper_brake * self.control_dt)
                window.lower = np.maximum(window.lower, reference - lower_brake * self.control_dt)
            targets[arm_slice], progress[arm_index], task_errors[arm_index] = self._refine_arm(arm_index)
            next_velocity[joint_slice] = (targets[arm_slice] - reference) / self.control_dt

        targets[6] = grippers[0]
        targets[13] = grippers[1]
        # Publish history atomically: an exception on either arm publishes no command.
        self._previous_command = targets.copy()
        self._previous_velocity = next_velocity
        self.last_progress, self.last_task_errors = progress, task_errors
        return targets

    def reset_motion_history(self, *, keep_command: bool = False) -> None:
        """Re-anchor command bounds at the next measured pose, starting from rest.

        Call after a physical hold, gravity compensation, or episode reset. Merely
        receiving a new continuous action chunk must not restart acceleration.
        ``keep_command=True`` restarts velocity at the held last command, without
        re-centering the envelope on a lagging measured pose.
        """
        if not keep_command:
            self._previous_command = None
        self._previous_velocity = np.zeros(12, dtype=np.float64)
        self.last_progress = self.last_task_errors = None

    def _stopping_velocity(self, distance, acceleration):
        """Largest speed toward a limit ``distance`` away that can still stop there.

        Moving one tick at ``v`` and then braking by ``acceleration * control_dt``
        per tick covers at most ``v * dt + v**2 / (2 * acceleration)``.
        """
        dt = self.control_dt
        return acceleration * (np.sqrt(dt**2 + 2.0 * np.maximum(distance, 0.0) / acceleration) - dt)

    def _refine_arm(self, arm_index):
        configuration = self._configurations[arm_index]
        task = self._frame_tasks[arm_index]
        indices = self._qpos_indices[arm_index]
        window = self._motion_windows[arm_index]
        bounds = self._joint_bounds[arm_index]
        initial_error = float(np.linalg.norm(task.compute_error(configuration)))
        # A lagging measurement can lie outside the command window, and small
        # hardware overshoots can lie outside model limits. Start the numerical
        # solve inside their intersection rather than asking a linearized QP to
        # recover from an infeasible seed. Goals still use the original measured
        # FK / chunk anchor, and motion bounds still use the previous command.
        lower = np.maximum(bounds[:, 0], window.lower)
        upper = np.minimum(bounds[:, 1], window.upper)
        if np.any(lower > upper):
            side = ("left", "right")[arm_index]
            raise IKStepRejected(f"{side} IK joint position and command motion bounds do not intersect")
        seed = configuration.q.copy()
        seed[indices] = np.clip(seed[indices], lower, upper)
        configuration.update(seed)
        best_error = float(np.linalg.norm(task.compute_error(configuration)))
        best_q = configuration.q.copy()
        accepted = best_error <= 1e-4 or best_error < initial_error - 1e-9
        for _ in range(self.substeps):
            try:
                velocity = self._mink.solve_ik(
                    configuration,
                    self._task_stacks[arm_index],
                    self.control_dt,
                    self.solver,
                    damping=self.solver_damping,
                    limits=self._limit_stacks[arm_index],
                )
            except self._mink.NoSolutionFound as error:
                if accepted:
                    break
                side = ("left", "right")[arm_index]
                raise IKStepRejected(f"{side} IK solver found no feasible QP solution") from error
            configuration.integrate_inplace(velocity, self.control_dt)
            candidate_q = configuration.q
            candidate = candidate_q[indices]
            error = float(np.linalg.norm(task.compute_error(configuration)))
            feasible = (
                np.all(np.isfinite(candidate_q))
                and np.all(candidate >= bounds[:, 0] - 1e-9)
                and np.all(candidate <= bounds[:, 1] + 1e-9)
                and np.all(candidate >= window.lower - 1e-9)
                and np.all(candidate <= window.upper + 1e-9)
            )
            if not feasible or not np.isfinite(error) or error > best_error + 1e-9:
                break
            improvement = best_error - error
            best_error, best_q = error, candidate_q.copy()
            accepted = error <= 1e-4 or error < initial_error - 1e-9
            if error <= 1e-4 or improvement <= 1e-6:
                break
        configuration.update(best_q)
        if not accepted and not self.hold_without_progress:
            side = ("left", "right")[arm_index]
            raise IKStepRejected(
                f"{side} IK cannot make valid progress within joint position/command velocity/acceleration bounds "
                f"(initial task error={initial_error:.6g}, best={best_error:.6g}); command not published"
            )
        return best_q[indices].copy(), accepted, best_error

    def _normalize_velocity_limits(self, max_joint_velocity: float | Sequence[float]) -> np.ndarray:
        return self._normalize_motion_limits(max_joint_velocity, "max_joint_velocity")

    def _normalize_motion_limits(self, value, name) -> np.ndarray:
        limits = np.asarray(value, dtype=np.float64)
        if limits.ndim == 0:
            limits = np.full(2 * self.ARM_DOF, limits, dtype=np.float64)
        if limits.shape != (2 * self.ARM_DOF,):
            raise ValueError(f"{name} must be a scalar or have shape (12,)")
        if not np.all(np.isfinite(limits)) or np.any(limits <= 0.0):
            raise ValueError(f"{name} values must be finite and positive")
        return limits

    @classmethod
    def _validate_constructor_args(
        cls,
        *,
        arm_joint_names: Sequence[str],
        eef_site_names: Sequence[str],
        control_dt: float,
        substeps: int,
        posture_cost: float,
        lm_damping: float,
        solver_damping: float,
        solver: str,
    ) -> None:
        if len(arm_joint_names) != 2 * cls.ARM_DOF:
            raise ValueError("arm_joint_names must contain 12 names")
        if len(eef_site_names) != 2:
            raise ValueError("eef_site_names must contain one site name per arm")
        if not np.isfinite(control_dt) or control_dt <= 0.0:
            raise ValueError("control_dt must be finite and positive")
        if isinstance(substeps, bool) or not isinstance(substeps, int) or substeps < 1:
            raise ValueError("substeps must be a positive integer")
        for name, value in (
            ("posture_cost", posture_cost),
            ("lm_damping", lm_damping),
            ("solver_damping", solver_damping),
        ):
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if not solver:
            raise ValueError("solver must be non-empty")


class VirtualLeaderEefController(EefPoseController):
    """Mink pose IK with soft regularization against explicit leader history.

    The inherited action decoder preserves the immutable measured EEF anchor.
    The supplied joint seed represents the previous virtual-leader target after
    initialization. Follower lag never defines a per-row motion envelope.
    """

    def __init__(
        self,
        model,
        arm_joint_names,
        eef_site_names,
        *,
        ik_frame_origins=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        position_cost=2.0,
        orientation_cost=1.0,
        continuity_cost=0.001,
        acceleration_cost=0.0,
        max_evaluations=24,
    ):
        """Configure bounded Mink refinement; playback limits live outside IK.

        Unreachable poses and exhausted evaluation budgets return the best finite,
        position-bounded candidate. Invalid actions and numerical errors still raise.
        Callers supply the previous leader target as seed to preserve its branch.
        continuity_cost multiplies the joint-displacement residual (its square is
        the objective weight). Deployment profiles scale it with the policy step
        period to penalize target velocity. This is a soft pose/continuity tradeoff,
        acceleration_cost multiplies the second joint-target difference, using
        explicit previous_seed_state. Missing history means starting from rest.
        Neither term is a hard limit or a filter with hidden command history.
        max_evaluations bounds QP solve/integrate refinements per arm.
        """
        if not np.isfinite(continuity_cost) or continuity_cost < 0:
            raise ValueError("continuity_cost must be finite and nonnegative")
        if not np.isfinite(acceleration_cost) or acceleration_cost < 0:
            raise ValueError("acceleration_cost must be finite and nonnegative")
        if type(max_evaluations) is not int or max_evaluations < 1:
            raise ValueError("max_evaluations must be a positive integer")
        super().__init__(
            model,
            arm_joint_names,
            eef_site_names,
            ik_frame_origins=ik_frame_origins,
            position_cost=position_cost,
            orientation_cost=orientation_cost,
        )
        self.continuity_cost = continuity_cost
        self.acceleration_cost = acceleration_cost
        self.max_evaluations = max_evaluations
        self.last_solve = None
        continuity_tasks, acceleration_tasks, task_stacks, limit_stacks = [], [], [], []
        for arm, arm_model in enumerate(self.models):
            continuity_costs = np.zeros(arm_model.nv)
            continuity_costs[self._dof_indices[arm]] = continuity_cost
            continuity = self._mink.PostureTask(arm_model, cost=continuity_costs)
            acceleration_costs = np.zeros(arm_model.nv)
            acceleration_costs[self._dof_indices[arm]] = acceleration_cost
            acceleration = self._mink.PostureTask(arm_model, cost=acceleration_costs)
            continuity_tasks.append(continuity)
            acceleration_tasks.append(acceleration)
            tasks = (self._frame_tasks[arm], continuity)
            if acceleration_cost:
                tasks = (*tasks, acceleration)
            task_stacks.append(tasks)
            limit_stacks.append((self._mink.ConfigurationLimit(arm_model),))
        self._continuity_tasks = tuple(continuity_tasks)
        self._acceleration_tasks = tuple(acceleration_tasks)
        self._task_stacks = tuple(task_stacks)
        self._limit_stacks = tuple(limit_stacks)
        logging.getLogger(__name__).info(
            "Virtual-leader IK: continuity_cost=%s acceleration_cost=%s",
            self.continuity_cost,
            self.acceleration_cost,
        )

    def reset_motion_history(self, *, keep_command=False):
        """Clear diagnostics for executor resets; this solver owns no command history.

        ``keep_command`` is accepted by the shared legacy executor reset contract.
        Branch continuity belongs to the caller's explicit seed, not hidden state.
        """
        self.last_solve = None

    def _track(self, seed, goals, grippers, *, previous_seed_state=None):
        targets = seed.copy()
        diagnostics = []
        for arm, arm_slice in enumerate(self.ARM_STATE_SLICES):
            config = self._configurations[arm]
            task = self._frame_tasks[arm]
            task.set_target(goals[arm])
            indices = self._qpos_indices[arm]
            bounds = self._joint_bounds[arm]
            q0 = np.clip(seed[arm_slice], bounds[:, 0], bounds[:, 1])
            previous = (
                q0
                if previous_seed_state is None
                else np.clip(previous_seed_state[arm_slice], bounds[:, 0], bounds[:, 1])
            )
            whole = self._base_qs[arm].copy()
            whole[indices] = q0
            config.update(whole)
            self._continuity_tasks[arm].set_target(whole)
            acceleration_target = whole.copy()
            acceleration_target[indices] = 2 * q0 - previous
            self._acceleration_tasks[arm].set_target(acceleration_target)
            tasks = self._task_stacks[arm]
            best_q = config.q.copy()
            best_cost = self._objective(config, tasks)
            converged = False
            for evaluations in range(1, self.max_evaluations + 1):
                velocity = self._mink.solve_ik(
                    config,
                    tasks,
                    dt=1.0,
                    solver="daqp",
                    limits=self._limit_stacks[arm],
                    safety_break=True,
                )
                config.integrate_inplace(velocity, dt=1.0)
                if not np.isfinite(config.q).all():
                    raise ValueError("Nonfinite virtual-leader IK candidate")
                config.check_limits(safety_break=True)
                # Return exact position-bounded targets after QP integration roundoff.
                whole = config.q.copy()
                whole[indices] = np.clip(whole[indices], bounds[:, 0], bounds[:, 1])
                config.update(whole)
                cost = self._objective(config, tasks)
                if cost < best_cost:
                    best_q, best_cost = config.q.copy(), cost
                if np.linalg.norm(velocity[self._dof_indices[arm]]) <= 1e-8:
                    converged = True
                    break
            config.update(best_q)
            targets[arm_slice] = best_q[indices]
            error = task.compute_error(config)
            diagnostics.append(
                dict(
                    pose_error=float(np.linalg.norm(error)),
                    position_error_m=float(
                        np.linalg.norm(
                            config.get_transform_frame_to_world(self.eef_site_names[arm], "site").translation()
                            - goals[arm].translation()
                        )
                    ),
                    orientation_error_rad=float(np.linalg.norm(error[3:])),
                    evaluations=evaluations,
                    converged=converged,
                )
            )
        targets[[6, 13]] = grippers
        self.last_solve = diagnostics
        return targets

    @staticmethod
    def _objective(configuration, tasks):
        residuals = [task.cost * task.compute_error(configuration) for task in tasks]
        if not all(np.isfinite(residual).all() for residual in residuals):
            raise ValueError("Nonfinite virtual-leader IK residual")
        return sum(float(residual @ residual) for residual in residuals)
