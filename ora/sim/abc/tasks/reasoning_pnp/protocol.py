"""Geometry and full-area sampling for deterministic reasoning task instances."""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
from itertools import product
from typing import Sequence

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationSamplingError, RandomizationState, SceneRandomizer

_MODEL_STATE_FIELDS = ("body_pos", "body_quat", "mat_rgba")


class ReasoningSceneRandomizer(SceneRandomizer):
    """Capture and restore the fixed-topology scene values sampled per episode.

    ``RandomizationState.metadata["model_state"]`` stores every supported
    per-episode model array as JSON values with its shape. Object free-joint
    poses remain in the native ``object_states`` field. These reasoning scenes
    use named free joints for the complete task-object pool and anchored robot
    joints. Saved states must include that entire pool, with finite position
    vectors and unit wxyz quaternions. Restoration validates every object and
    model field before changing the scene. Recorded ``initial_object_poses``
    must match the reset objects. Model arrays must be finite, and welded-body
    orientations must also be unit wxyz quaternions.
    """

    model_state_fields = _MODEL_STATE_FIELDS

    @staticmethod
    def _validate_object_poses(model: mujoco.MjModel, poses: dict, field_name: str) -> None:
        if not isinstance(poses, dict):
            raise ValueError(f"{field_name} must be a mapping of named object poses")
        expected = {
            model.joint(int(index)).name for index in np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
        }
        actual = set(poses)
        if actual != expected:
            raise ValueError(
                f"{field_name} must contain the complete reasoning task-object pool: "
                f"missing={sorted(expected - actual)}, unknown={sorted(actual - expected)}"
            )
        for name, pose in poses.items():
            if not isinstance(pose, dict) or set(pose) != {"pos", "quat"}:
                raise ValueError(f"object state {name!r} must contain exactly pos and quat")
            values = {}
            for field, size in (("pos", 3), ("quat", 4)):
                value = np.asarray(pose[field], dtype=np.float64)
                if value.shape != (size,) or not np.isfinite(value).all():
                    raise ValueError(f"{name!r}.{field} must be a finite vector of shape ({size},)")
                values[field] = value
            if not np.isclose(np.linalg.norm(values["quat"]), 1.0, rtol=1e-5, atol=1e-8):
                raise ValueError(f"{name!r}.quat must be a unit wxyz quaternion")

    @staticmethod
    def _validate_model_values(values: dict[str, np.ndarray]) -> None:
        for name, value in values.items():
            if not np.isfinite(value).all():
                raise ValueError(f"model_state.{name} must contain only finite values")
        if not np.allclose(np.linalg.norm(values["body_quat"], axis=1), 1.0, rtol=1e-5, atol=1e-8):
            raise ValueError("model_state.body_quat must contain unit wxyz quaternions")

    def finalize_state(self, model: mujoco.MjModel, state: RandomizationState) -> RandomizationState:
        """Attach owned, serializable model values after scene randomization."""
        if state.scale_states:
            raise ValueError("reasoning scene states require fixed topology without scale randomization")
        self._validate_object_poses(model, state.object_states, "object_states")
        values = {name: getattr(model, name) for name in self.model_state_fields}
        self._validate_model_values(values)
        state.metadata["model_state"] = {
            name: {"shape": list(value.shape), "values": value.tolist()} for name, value in values.items()
        }
        state.metadata["initial_object_poses"] = deepcopy(state.object_states)
        return state

    def _validate_scene(self, model: mujoco.MjModel, state: RandomizationState) -> None:
        """Validate the entire recorded scene before native replay changes physics."""
        if state.scale_states:
            raise ValueError("reasoning scene states require fixed topology without scale randomization")
        self._validate_object_poses(model, state.object_states, "object_states")
        if "initial_object_poses" not in state.metadata:
            raise ValueError("A reasoning replay requires recorded initial_object_poses; regenerate the episode.")
        initial = state.metadata["initial_object_poses"]
        self._validate_object_poses(model, initial, "initial_object_poses")
        for name, pose in state.object_states.items():
            for field in ("pos", "quat"):
                if not np.array_equal(initial[name][field], pose[field]):
                    raise ValueError("initial_object_poses must match the recorded reset object_states")
        saved = state.metadata["model_state"]
        required = set(self.model_state_fields)
        if set(saved) not in (required, required | {"mat_texid"}):
            raise ValueError(f"model_state must contain exactly {self.model_state_fields}, got {tuple(saved)}")
        if "mat_texid" in saved:
            ids = np.asarray(saved["mat_texid"]["values"])
            if (
                not np.isfinite(ids).all()
                or not np.equal(ids, np.floor(ids)).all()
                or np.any((ids < -1) | (ids >= model.ntex))
            ):
                raise ValueError("model_state.mat_texid must contain valid integer texture IDs")
        restored = {}
        for name in saved:
            target = getattr(model, name)
            shape = tuple(saved[name]["shape"])
            if shape != target.shape:
                raise ValueError(f"saved {name} shape {shape} does not match compiled model shape {target.shape}")
            restored[name] = np.asarray(saved[name]["values"], dtype=target.dtype).reshape(shape)
        self._validate_model_values(restored)
        prompt = state.metadata["prompt"]
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("A reasoning replay requires its nonempty recorded prompt.")

    def _restore_scene(
        self, model: mujoco.MjModel, data: mujoco.MjData, state: RandomizationState
    ) -> RandomizationState:
        """Restore validated model arrays and free-object poses for native finalization."""
        for name in state.metadata["model_state"]:
            target = getattr(model, name)
            target[:] = np.asarray(state.metadata["model_state"][name]["values"], dtype=target.dtype).reshape(
                target.shape
            )
        return super()._restore_scene(model, data, state)


@dataclass(frozen=True)
class Region:
    """Rectangular destination excluded from loose-object pickup sampling.

    Attributes:
        center_xy: World-frame center in metres.
        half_xy: Rectangle half-widths in its local frame.
        yaw: Rotation about world Z, in radians.
    """

    center_xy: tuple[float, float]
    half_xy: tuple[float, float]
    yaw: float = 0.0

    def vertices(self) -> np.ndarray:
        """Return the four world-frame footprint corners in boundary order."""
        corners = np.asarray([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * self.half_xy
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return corners @ np.asarray([[c, s], [-s, c]]) + self.center_xy


@dataclass(frozen=True)
class Footprint:
    """Projected bounds of one collision geom.

    Attributes:
        vertices: Convex polygon bounding the geometry in world XY.
        z_bounds: Minimum and maximum world height.
        geom_id: MuJoCo geometry index.
    """

    vertices: np.ndarray
    z_bounds: tuple[float, float]
    geom_id: int


def _hull(points: np.ndarray) -> np.ndarray:
    ordered = sorted(set(map(tuple, points)))

    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    lower: list = []
    upper: list = []
    for point in ordered:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    for point in reversed(ordered):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)


def polygons_overlap(first: np.ndarray, second: np.ndarray, *, clearance_m: float = 0.0) -> bool:
    """Test convex XY polygons with a separating-axis clearance requirement."""
    for polygon in (first, second):
        edges = np.roll(polygon, -1, axis=0) - polygon
        normals = np.stack((-edges[:, 1], edges[:, 0]), axis=1)
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        a = first @ normals.T
        b = second @ normals.T
        separated = (a.max(axis=0) + clearance_m <= b.min(axis=0)) | (b.max(axis=0) + clearance_m <= a.min(axis=0))
        if np.any(separated):
            return False
    return True


_CORNERS = np.asarray(list(product((-1.0, 1.0), repeat=3)))


def _geom_footprint(model: mujoco.MjModel, data: mujoco.MjData, geom_id: int) -> Footprint:
    aabb = model.geom_aabb[geom_id]
    local = aabb[:3] + _CORNERS * aabb[3:]
    world = local @ data.geom_xmat[geom_id].reshape(3, 3).T + data.geom_xpos[geom_id]
    return Footprint(
        vertices=_hull(world[:, :2]),
        z_bounds=(float(world[:, 2].min()), float(world[:, 2].max())),
        geom_id=geom_id,
    )


def _joint_root(model: mujoco.MjModel, joint: str) -> tuple[int, int]:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
    if jid < 0 or model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError(f"scatter object {joint!r} must name a free joint")
    return int(model.body_rootid[model.jnt_bodyid[jid]]), int(model.jnt_qposadr[jid])


def _collision_geoms(model: mujoco.MjModel) -> np.ndarray:
    return np.flatnonzero(
        ((model.geom_contype != 0) | (model.geom_conaffinity != 0)) & (model.geom_type != mujoco.mjtGeom.mjGEOM_PLANE)
    )


def object_footprints(
    model: mujoco.MjModel, data: mujoco.MjData, joints: Sequence[str]
) -> dict[str, tuple[Footprint, ...]]:
    """Read collision-geometry footprints from the applied, forwarded scene."""
    geoms = _collision_geoms(model)
    roots = model.body_rootid[model.geom_bodyid]
    result = {}
    for joint in joints:
        root, _ = _joint_root(model, joint)
        selected = geoms[roots[geoms] == root]
        if not len(selected):
            raise ValueError(f"scatter object {joint!r} has no collision geometry")
        result[joint] = tuple(_geom_footprint(model, data, int(g)) for g in selected)
    return result


def _footprints_collide(first: Footprint, second: Footprint, clearance_m: float) -> bool:
    # Table support is a shared height boundary, not penetrating volume.
    vertical_overlap = min(first.z_bounds[1], second.z_bounds[1]) - max(first.z_bounds[0], second.z_bounds[0])
    return vertical_overlap > 1e-8 and polygons_overlap(first.vertices, second.vertices, clearance_m=clearance_m)


def scatter_objects(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    seed: int,
    joints: Sequence[str],
    bounds: tuple[float, float, float, float],
    regions: Sequence[Region] = (),
    clearance_m: float = 0.005,
    min_span_xy: tuple[float, float] = (0.10, 0.10),
    max_layout_attempts: int = 100,
    max_object_attempts: int = 300,
    yaw_range: tuple[float, float] = (-np.pi, np.pi),
) -> dict[str, dict[str, list[float]]]:
    """Sample, validate, and apply a complete loose-object layout.

    Bounds constrain whole collision footprints. Destinations and collidable
    fixtures are excluded before accepting a layout. Structured objects not
    listed in ``joints`` retain their applied poses. A failed object placement
    or insufficient two-dimensional spread causes a new whole-layout draw.
    Exhausting the declared budget raises ``RandomizationSamplingError``.
    """
    if not joints:
        return {}
    if len(set(joints)) != len(joints):
        raise ValueError("scatter joints must be unique")
    xmin, xmax, ymin, ymax = bounds
    if not (xmin < xmax and ymin < ymax and clearance_m >= 0):
        raise ValueError(f"invalid scatter bounds or clearance: {bounds}, {clearance_m}")
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 83741]))
    roots_and_addresses = {joint: _joint_root(model, joint) for joint in joints}
    roots = {root for root, _ in roots_and_addresses.values()}
    geom_roots = model.body_rootid[model.geom_bodyid]
    collision_geoms = _collision_geoms(model)
    object_geoms = {
        joint: collision_geoms[geom_roots[collision_geoms] == root] for joint, (root, _) in roots_and_addresses.items()
    }
    if any(not len(geoms) for geoms in object_geoms.values()):
        raise ValueError("every scatter object must have collision geometry")
    original = data.qpos.copy()
    original_velocity = data.qvel.copy()
    mujoco.mj_forward(model, data)
    available_diagonal = np.hypot(xmax - xmin, ymax - ymin)
    for joint, geoms in object_geoms.items():
        vertices = np.concatenate([_geom_footprint(model, data, int(g)).vertices for g in geoms])
        diameter = np.linalg.norm(vertices[:, None] - vertices[None], axis=-1).max()
        if diameter > available_diagonal:
            raise RandomizationSamplingError(f"{joint}: object footprint cannot fit inside declared bounds {bounds}")
    if len(joints) > 1 and np.any(np.asarray(min_span_xy) > [xmax - xmin, ymax - ymin]):
        raise RandomizationSamplingError(f"requested spread {min_span_xy} exceeds declared bounds {bounds}")
    data.qvel[:] = 0
    obstacles = tuple(_geom_footprint(model, data, int(g)) for g in collision_geoms if int(geom_roots[g]) not in roots)
    region_polygons = tuple(region.vertices() for region in regions)

    for _ in range(max_layout_attempts):
        data.qpos[:] = original
        states: dict[str, dict[str, list[float]]] = {}
        placed: list[Footprint] = []
        for joint in rng.permutation(list(joints)):
            _, adr = roots_and_addresses[joint]
            for _ in range(max_object_attempts):
                data.qpos[adr : adr + 2] = [rng.uniform(xmin, xmax), rng.uniform(ymin, ymax)]
                yaw = rng.uniform(*yaw_range)
                data.qpos[adr + 3 : adr + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
                mujoco.mj_kinematics(model, data)
                footprints = tuple(_geom_footprint(model, data, int(g)) for g in object_geoms[joint])
                inside = all(
                    np.all(
                        (fp.vertices[:, 0] >= xmin)
                        & (fp.vertices[:, 0] <= xmax)
                        & (fp.vertices[:, 1] >= ymin)
                        & (fp.vertices[:, 1] <= ymax)
                    )
                    for fp in footprints
                )
                if not inside:
                    continue
                if any(
                    polygons_overlap(fp.vertices, region, clearance_m=clearance_m)
                    for fp in footprints
                    for region in region_polygons
                ):
                    continue
                if any(
                    _footprints_collide(fp, obstacle, clearance_m)
                    for fp in footprints
                    for obstacle in (*obstacles, *placed)
                ):
                    continue
                states[str(joint)] = {
                    "pos": data.qpos[adr : adr + 3].tolist(),
                    "quat": data.qpos[adr + 3 : adr + 7].tolist(),
                }
                placed.extend(footprints)
                break
            else:
                break
        if len(states) != len(joints):
            continue
        xy = np.asarray([states[joint]["pos"][:2] for joint in joints])
        if len(joints) > 1 and np.any(np.ptp(xy, axis=0) < min_span_xy):
            continue
        mujoco.mj_forward(model, data)
        return states
    data.qpos[:] = original
    data.qvel[:] = original_velocity
    mujoco.mj_forward(model, data)
    raise RandomizationSamplingError(
        f"seed {seed}: no feasible full-area layout for {len(joints)} objects in {bounds} "
        f"after {max_layout_attempts} complete draws"
    )


class ReferenceCertificationCache:
    """Bounded cache of certificates for matching scene/reference geometry."""

    def __init__(self) -> None:
        self._model: mujoco.MjModel | None = None
        self._certificates: OrderedDict[bytes, float] = OrderedDict()

    def check(
        self,
        model: mujoco.MjModel,
        poses: dict[str, dict[str, list[float]]],
        *,
        seconds: float,
        max_drift_m: float,
    ) -> float:
        """Certify the reference against this model, returning measured drift."""
        from ora.sim.abc.tasks.reasoning_pnp._common import certify_structure

        if model is not self._model:
            self._model = model
            self._certificates.clear()
        digest = hashlib.sha256()
        for name in (
            "body_pos",
            "body_quat",
            "body_mass",
            "body_inertia",
            "body_ipos",
            "body_iquat",
            "geom_pos",
            "geom_quat",
            "geom_size",
            "geom_friction",
            "geom_condim",
            "geom_contype",
            "geom_conaffinity",
            "geom_solref",
            "geom_solimp",
            "geom_margin",
            "geom_gap",
            "jnt_pos",
            "jnt_axis",
            "jnt_range",
            "jnt_solref",
            "jnt_solimp",
            "dof_damping",
            "dof_frictionloss",
            "dof_armature",
            "eq_data",
            "eq_active0",
            "eq_solref",
            "eq_solimp",
            "qpos0",
            "key_qpos",
            "key_ctrl",
        ):
            digest.update(np.ascontiguousarray(getattr(model, name)).tobytes())
        for name in sorted(name for name in dir(model.opt) if not name.startswith("_")):
            digest.update(np.ascontiguousarray(getattr(model.opt, name)).tobytes())
        digest.update(
            json.dumps(
                [poses, seconds, max_drift_m],
                sort_keys=True,
                default=lambda value: value.tolist(),
            ).encode()
        )
        key = digest.digest()
        if key in self._certificates:
            self._certificates.move_to_end(key)
            return self._certificates[key]
        if not poses:
            raise ValueError("reference certification requires at least one object pose")
        stable, drift = certify_structure(model, poses, seconds=seconds, max_drift_m=max_drift_m)
        if not stable:
            raise RuntimeError(f"sampled reference failed certification: drift={drift * 1000:.2f} mm")
        self._certificates[key] = drift
        if len(self._certificates) > 128:
            self._certificates.popitem(last=False)
        return drift
