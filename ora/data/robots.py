"""Robot embodiment registry and canonical action/state representations.

Defines the contract for how actions, states, and cameras are structured
per robot embodiment. Each RobotCfg is the single source of truth for
a robot and representation pair used by the policy server.

Repo-wide conventions:
- Gripper: 0 = open, 1 = closed.
- Joint angles: radians.
- Positions: meters.
- Dim ordering is per-embodiment, documented in ActionSpec/StateSpec description.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ActionSpace(str, Enum):
    """Canonical action representation types."""

    ABS_JOINT = "abs_joint"
    REL_JOINT = "rel_joint"
    REL_EEF_AXISANGLE = "rel_eef_aa"
    REL_EEF_EULER = "rel_eef_euler"
    REL_EEF_ROT6D = "rel_eef_rot6d"


class StateSpace(str, Enum):
    """Canonical proprioceptive state representation types."""

    ABS_JOINT = "abs_joint"
    ABS_EEF_AXISANGLE = "abs_eef_aa"
    ABS_EEF_EULER = "abs_eef_euler"
    ABS_EEF_ROT6D = "abs_eef_rot6d"


@dataclass
class ActionSpec:
    """Describes the semantic layout of an action vector.

    Attributes:
        space: Canonical action representation type.
        dim: Total dimensionality including gripper(s).
        description: Human-readable dim ordering, e.g.,
            "eef_delta_pos(3) + eef_delta_axis_angle(3) + gripper(1)".
    """

    space: ActionSpace
    dim: int
    description: str


@dataclass
class StateSpec:
    """Describes the semantic layout of a proprioceptive state vector.

    Attributes:
        space: Canonical state representation type.
        dim: Total dimensionality including gripper(s).
        description: Human-readable dim ordering, e.g.,
            "eef_pos(3) + axis_angle(3) + gripper(1)".
    """

    space: StateSpace
    dim: int
    description: str


@dataclass
class CameraSpec:
    """Describes a single camera on the robot.

    Attributes:
        name: Camera identifier, e.g., "agentview", "exterior_1_left".
        resolution: Native (H, W) resolution for this camera.
        description: Human-readable placement, e.g., "third-person overhead".
    """

    name: str
    resolution: tuple[int, int]
    description: str


@dataclass
class RobotCfg:
    """Single source of truth for a robot embodiment's data conventions.

    Born from the registry as ground truth, can be augmented during
    training, serialized alongside the checkpoint, and loaded at
    inference time to ensure train/deploy parity.

    Attributes:
        embodiment_id: Registry key. Encodes both robot and representation,
            for example "xdof_14dof_rel_joint".
        action: Action vector layout and representation type.
        state: Proprioceptive state vector layout and representation type.
        cameras: Per-camera specs. len(cameras) = num_cameras.
    """

    embodiment_id: str
    action: ActionSpec
    state: StateSpec
    cameras: tuple[CameraSpec, ...]

    @property
    def num_cameras(self) -> int:
        return len(self.cameras)

    @property
    def camera_names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.cameras)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

ROBOT_CONFIGS: dict[str, RobotCfg] = {}


def register_robot(config: RobotCfg) -> RobotCfg:
    """Register a RobotCfg in the global registry."""
    if config.embodiment_id in ROBOT_CONFIGS:
        raise ValueError(f"Duplicate robot registration: {config.embodiment_id!r}")
    ROBOT_CONFIGS[config.embodiment_id] = config
    return config


def get_robot_config(embodiment_id: str) -> RobotCfg:
    """Look up a RobotCfg by embodiment_id."""
    if embodiment_id not in ROBOT_CONFIGS:
        raise KeyError(f"Unknown embodiment_id: {embodiment_id!r}. Available: {sorted(ROBOT_CONFIGS.keys())}")
    return ROBOT_CONFIGS[embodiment_id]


# ---------------------------------------------------------------------------
# Built-in robot configs
# ---------------------------------------------------------------------------

# Bimanual YAM station with six joints and one gripper per arm.
XDOF_EMBODIMENT_ID = "xdof_14dof_rel_joint"
XDOF_GRIPPER_DIMS = (6, 13)
XDOF_JOINT_DIMS = tuple(i for i in range(14) if i not in XDOF_GRIPPER_DIMS)

register_robot(
    RobotCfg(
        embodiment_id=XDOF_EMBODIMENT_ID,
        action=ActionSpec(
            space=ActionSpace.REL_JOINT,
            dim=14,
            description="delta joints relative to anchor state (left 6 + right 6), absolute grippers at idx 6 and 13",
        ),
        state=StateSpec(
            space=StateSpace.ABS_JOINT,
            dim=14,
            description="left_joints(6) + left_gripper(1) + right_joints(6) + right_gripper(1)",
        ),
        cameras=(
            CameraSpec("base_0_rgb", (300, 400), "overhead base camera"),
            CameraSpec("left_wrist_0_rgb", (256, 256), "left wrist-mounted"),
            CameraSpec("right_wrist_0_rgb", (256, 256), "right wrist-mounted"),
        ),
    )
)

# --- XDOF bimanual end-effector (OSC) action spaces ---
#
# Same YAM station and cameras as the rel-joint embodiment, but Cartesian
# end-effector control instead of joints. The axis-angle ACTION (14-dim) is a
# per-arm achieved-state, world-frame OSC delta per step:
#   [L_dpos(3), L_drotvec(3), L_gripper, R_dpos(3), R_drotvec(3), R_gripper]
# (translation delta + axis-angle rotation-vector delta ΔR = R_goal @
# R_measured.T; grippers at idx 6 and 13). Axis-angle is compact and singularity-
# free near identity, where per-step deltas live. The Rot6D ACTION (20-dim)
# expresses every desired pose in the five-step chunk relative to the measured
# pose at the observation timestep, with grippers at idx 9 and 19.
#
# STATE (20-dim) is the absolute measured end-effector pose using the continuous
# 6D rotation representation:
#   [L_pos(3), L_rot6d(6), L_gripper, R_pos(3), R_rot6d(6), R_gripper]
# (grippers at idx 9 and 19). Grippers follow the repo-wide canonical 0=open,
# 1=closed convention (the raw high=open dataset gripper is flipped at load,
# matching the rel-joint path and the production bimanual RVQ codebook fit under
# the same convention).
XDOF_EEF_AA_EMBODIMENT_ID = "xdof_14dof_rel_eef_aa"
XDOF_EEF_ROT6D_CHUNK_EMBODIMENT_ID = "xdof_bimanual_chunk_rel_eef_rot6d_measured_anchor"
# Absolute-EE-rot6d state gripper dims (the [pos3, rot6d6, grip1] x2 layout).
XDOF_EEF_ROT6D_STATE_GRIPPER_DIMS = (9, 19)

register_robot(
    RobotCfg(
        embodiment_id=XDOF_EEF_AA_EMBODIMENT_ID,
        action=ActionSpec(
            space=ActionSpace.REL_EEF_AXISANGLE,
            dim=14,
            description=(
                "per-arm delta_pos(3) + delta_axis_angle(3) + gripper(1), left then right; "
                "world-frame achieved-state OSC deltas, grippers at idx 6 and 13"
            ),
        ),
        state=StateSpec(
            space=StateSpace.ABS_EEF_ROT6D,
            dim=20,
            description=(
                "per-arm eef_pos(3) + rot6d(6) + gripper(1), left then right; "
                "absolute measured end-effector pose, grippers at idx 9 and 19"
            ),
        ),
        cameras=(
            CameraSpec("base_0_rgb", (300, 400), "overhead base camera"),
            CameraSpec("left_wrist_0_rgb", (256, 256), "left wrist-mounted"),
            CameraSpec("right_wrist_0_rgb", (256, 256), "right wrist-mounted"),
        ),
    )
)

register_robot(
    RobotCfg(
        embodiment_id=XDOF_EEF_ROT6D_CHUNK_EMBODIMENT_ID,
        action=ActionSpec(
            space=ActionSpace.REL_EEF_ROT6D,
            dim=20,
            description=(
                "per-arm delta_pos(3) + delta_rot6d(6) + gripper(1), left then right; "
                "all five desired poses are world-frame deltas from the measured EEF pose "
                "at the observation-time measured pose, grippers at idx 9 and 19"
            ),
        ),
        state=StateSpec(
            space=StateSpace.ABS_EEF_ROT6D,
            dim=20,
            description=(
                "per-arm eef_pos(3) + rot6d(6) + gripper(1), left then right; "
                "absolute measured end-effector pose, grippers at idx 9 and 19"
            ),
        ),
        cameras=(
            CameraSpec("base_0_rgb", (300, 400), "overhead base camera"),
            CameraSpec("left_wrist_0_rgb", (256, 256), "left wrist-mounted"),
            CameraSpec("right_wrist_0_rgb", (256, 256), "right wrist-mounted"),
        ),
    )
)
