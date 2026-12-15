"""Serializable task-instance and goal representation for reasoning tasks.

The instance is produced by a per-task generator, carried through the scene
randomizer as ``RandomizationState.metadata`` (the existing, already-serialized
channel), and reconstructed by the evaluator. It deliberately holds only plain
Python values so it round-trips through JSON/msgpack unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class PieceSpec:
    """One rigid manipulation object in a reasoning task's fixed object pool.

    Attributes:
        name: MuJoCo body name.
        joint: Free-joint name whose ``qpos`` address carries the pose.
        role: Semantic role within the task (e.g. ``"base"``, ``"cube"``, ``"roof"``).
        shape: Geometric family (e.g. ``"box"``, ``"triangular_prism"``).
        half_extents: Axis-aligned bounding-box half-sizes in metres. The ``z``
            half-extent is invariant under the planar (yaw-only) rotations these
            tasks allow, so it doubles as the resting half-height.
        mass: Body mass in kilograms.
    """

    name: str
    joint: str
    role: str
    shape: str
    half_extents: tuple[float, float, float]
    mass: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "joint": self.joint,
            "role": self.role,
            "shape": self.shape,
            "half_extents": [float(v) for v in self.half_extents],
            "mass": float(self.mass),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PieceSpec":
        half = data["half_extents"]
        return cls(
            name=str(data["name"]),
            joint=str(data["joint"]),
            role=str(data["role"]),
            shape=str(data["shape"]),
            half_extents=(float(half[0]), float(half[1]), float(half[2])),
            mass=float(data["mass"]),
        )


@dataclass(frozen=True)
class ReasoningTaskInstance:
    """A fully-specified, seeded reasoning-task instance.

    Attributes:
        task_name: Canonical task name (matches the ``SimTaskSpec``).
        seed: Generator seed; recorded for audit/replay.
        pieces: The object pool, in declaration order.
        goal: A tagged, serializable goal specification consumed by the evaluator.
            Its ``"kind"`` selects the scoring rule.
        prompt: The qualitative instruction shown to the policy (no coordinates).
        reference_poses: A solvability witness — one physically stable goal
            configuration ``{joint: {"pos": [x, y, z], "quat": [w, x, y, z]}}``.
            It certifies the task is achievable; it is **not** the accepted answer.
    """

    task_name: str
    seed: int
    pieces: tuple[PieceSpec, ...]
    goal: dict[str, Any]
    prompt: str
    reference_poses: dict[str, dict[str, list[float]]] = field(default_factory=dict)

    def to_metadata(self) -> dict[str, Any]:
        """Flatten into the ``RandomizationState.metadata`` payload."""

        return {
            "prompt": self.prompt,
            "task_name": self.task_name,
            "pieces": [piece.to_dict() for piece in self.pieces],
            "goal": dict(self.goal),
            "reference_poses": {
                joint: {"pos": list(pose["pos"]), "quat": list(pose["quat"])}
                for joint, pose in self.reference_poses.items()
            },
        }
