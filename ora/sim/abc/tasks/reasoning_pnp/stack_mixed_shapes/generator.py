"""Generator and solvability witness for the ``Stack Mixed Shapes`` task.

The target is a connected, table-rooted tower holding a 60x50x25 mm
base cuboid, two 40 mm cubes, and a 60x40x25 mm triangular roof prism, with the
sloped roof uppermost and flat supports below it. Every physically stable
compliant arrangement is accepted; the generator only has to prove *one* is
achievable before a reset is served.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ora.sim.abc.tasks.reasoning_pnp.stack_mixed_shapes.task_instance import PieceSpec, ReasoningTaskInstance

TASK_NAME = "stack_mixed_shapes"

# Qualitative instruction — inventory + goal shape, never coordinates.
PROMPT = "stack all the shapes into one tower with the triangular roof on top"

REFERENCE_SETTLE_SECONDS = 5.0
MAX_DRIFT_M = 0.003

TABLE_TOP_Z = 0.75
_REFERENCE_CENTER_XY = (0.55, 0.00)

# Fixed object pool. Half-extents are AABB half-sizes in metres; the z half-extent
# is the resting half-height (planar rotation only).
PIECES: tuple[PieceSpec, ...] = (
    PieceSpec("sms_base", "sms_base_joint", "base", "box", (0.030, 0.025, 0.0125), 0.100),
    PieceSpec("sms_cube_1", "sms_cube_1_joint", "cube", "box", (0.020, 0.020, 0.020), 0.050),
    PieceSpec("sms_cube_2", "sms_cube_2_joint", "cube", "box", (0.020, 0.020, 0.020), 0.050),
    PieceSpec("sms_roof", "sms_roof_joint", "roof", "triangular_prism", (0.030, 0.020, 0.0125), 0.040),
)
_PIECE_BY_ROLE = {"base": PIECES[0], "cubes": (PIECES[1], PIECES[2]), "roof": PIECES[3]}


def build_goal() -> dict[str, Any]:
    """Return the serializable goal spec consumed by the evaluator."""

    return {
        "kind": "stack_mixed_shapes",
        "support_placement_tolerance_m": 0.006,
        "piece_joints": [piece.joint for piece in PIECES],
        "roof_joint": _PIECE_BY_ROLE["roof"].joint,
        "stability_seconds": 0.0,
        "reference_settle_seconds": REFERENCE_SETTLE_SECONDS,
        "max_drift_m": MAX_DRIFT_M,
        "table_top_z": TABLE_TOP_Z,
    }


def reference_stack_poses() -> dict[str, dict[str, list[float]]]:
    """A fixed witness tower: base -> cube -> cube -> roof.

    Returns absolute free-joint poses keyed by joint name.
    """

    cx, cy = _REFERENCE_CENTER_XY
    identity = [1.0, 0.0, 0.0, 0.0]
    base, cube_1, cube_2, roof = PIECES

    z = TABLE_TOP_Z + base.half_extents[2]  # base centre
    poses = {base.joint: {"pos": [cx, cy, z], "quat": list(identity)}}

    top = z + base.half_extents[2]
    z = top + cube_1.half_extents[2]
    poses[cube_1.joint] = {"pos": [cx, cy, z], "quat": list(identity)}

    top = z + cube_1.half_extents[2]
    z = top + cube_2.half_extents[2]
    poses[cube_2.joint] = {"pos": [cx, cy, z], "quat": list(identity)}

    top = z + cube_2.half_extents[2]
    z = top + roof.half_extents[2]
    poses[roof.joint] = {"pos": [cx, cy, z], "quat": list(identity)}
    return poses


def build_instance(seed: int) -> ReasoningTaskInstance:
    """Build the (deterministic) symbolic instance for a seed.

    The inventory, goal, and witness are fixed for this task; the seed drives
    only the physical scatter, which is applied by the randomizer. Keeping the
    instance seed-stamped makes replay and audit unambiguous.
    """

    return ReasoningTaskInstance(
        task_name=TASK_NAME,
        seed=int(seed),
        pieces=PIECES,
        goal=build_goal(),
        prompt=PROMPT,
        reference_poses=reference_stack_poses(),
    )


@dataclass(frozen=True)
class CertificationResult:
    """Outcome of simulating the reference stack.

    Attributes:
        stable: Whether every piece stayed within ``max_drift_m`` and the roof
            remained uppermost for the full window.
        max_drift_m: Largest per-piece centre displacement observed.
        roof_uppermost: Whether the roof's top face stayed the highest.
        seconds: Simulated duration.
    """

    stable: bool
    max_drift_m: float
    roof_uppermost: bool
    seconds: float


def certify_reference_stack(
    model: Any,
    *,
    seconds: float = REFERENCE_SETTLE_SECONDS,
    max_drift_m: float = MAX_DRIFT_M,
) -> CertificationResult:
    """Simulate the witness tower on a throwaway ``MjData`` and measure stability.

    The check uses a separate physics state and measures whether the goal configuration
    settles stably.

    Args:
        model: A compiled ``mujoco.MjModel`` of the stack-mixed-shapes scene.
        seconds: Settling duration to simulate.
        max_drift_m: Per-piece drift tolerance for the ``stable`` verdict.

    Returns:
        A ``CertificationResult``.
    """

    import mujoco

    data = mujoco.MjData(model)
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    if key_id >= 0:
        mujoco.mj_resetDataKeyframe(model, data, key_id)
    else:
        mujoco.mj_resetData(model, data)

    adr = {}
    for piece in PIECES:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, piece.joint)
        if jid < 0:
            raise ValueError(f"joint {piece.joint!r} missing from stack-mixed-shapes model")
        adr[piece.joint] = int(model.jnt_qposadr[jid])

    poses = reference_stack_poses()
    for joint, pose in poses.items():
        start = adr[joint]
        data.qpos[start : start + 3] = pose["pos"]
        data.qpos[start + 3 : start + 7] = pose["quat"]
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    start_pos = {joint: np.array(poses[joint]["pos"], dtype=np.float64) for joint in adr}
    steps = max(1, int(round(seconds / float(model.opt.timestep))))
    for _ in range(steps):
        mujoco.mj_step(model, data)

    max_drift = 0.0
    tops = {}
    for piece in PIECES:
        start = adr[piece.joint]
        cur = np.array(data.qpos[start : start + 3], dtype=np.float64)
        max_drift = max(max_drift, float(np.linalg.norm(cur - start_pos[piece.joint])))
        tops[piece.role if piece.role != "cube" else piece.joint] = cur[2] + piece.half_extents[2]

    roof_top = tops["roof"]
    others = [v for k, v in tops.items() if k != "roof"]
    roof_uppermost = all(roof_top >= other - 1e-6 for other in others)
    return CertificationResult(
        stable=bool(max_drift <= max_drift_m and roof_uppermost),
        max_drift_m=float(max_drift),
        roof_uppermost=bool(roof_uppermost),
        seconds=float(steps * model.opt.timestep),
    )


__all__ = [
    "TASK_NAME",
    "PROMPT",
    "PIECES",
    "REFERENCE_SETTLE_SECONDS",
    "MAX_DRIFT_M",
    "CertificationResult",
    "build_goal",
    "build_instance",
    "reference_stack_poses",
    "certify_reference_stack",
]
