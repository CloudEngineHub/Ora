"""Compiled collision geometry for quaternion-aware, pose-only physical checks."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, replace
from itertools import product
from typing import Sequence

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

_ROUNDOFF_M = float(np.finfo(np.float32).eps)
_CORNERS = np.asarray(list(product((-1.0, 1.0), repeat=3)))


def quaternion_matrix(quats: np.ndarray) -> np.ndarray:
    """Convert unit wxyz quaternions to body-to-world rotation matrices."""
    quats = np.asarray(quats, dtype=np.float64)
    if quats.shape[-1] != 4 or not np.isfinite(quats).all():
        raise ValueError("orientations must contain finite wxyz quaternions")
    if not np.allclose(np.linalg.norm(quats, axis=-1), 1.0, atol=1e-5, rtol=0):
        raise ValueError("orientations must be unit quaternions")
    w, x, y, z = np.moveaxis(quats, -1, 0)
    return np.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ),
        axis=-1,
    ).reshape((*quats.shape[:-1], 3, 3))


def _unique_axes(axes: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(axes, axis=-1)
    axes = axes[norms > 1e-12] / norms[norms > 1e-12, None]
    pivot = np.argmax(np.abs(axes), axis=1)
    axes *= np.where(axes[np.arange(len(axes)), pivot] < 0, -1, 1)[:, None]
    _, indices = np.unique(np.round(axes, 10), axis=0, return_index=True)
    return axes[np.sort(indices)]


@dataclass(frozen=True)
class _Part:
    geom: int
    owner: int
    vertices: np.ndarray
    normals: np.ndarray
    edges: np.ndarray
    triangles: np.ndarray
    center: np.ndarray
    rotation: np.ndarray
    radius: float
    cylinder_half_length: float
    contype: int
    conaffinity: int


@dataclass(frozen=True)
class _WorldPart:
    part: _Part
    vertices: np.ndarray
    normals: np.ndarray
    edges: np.ndarray
    triangles: np.ndarray
    center: np.ndarray
    rotation: np.ndarray
    lower: np.ndarray
    upper: np.ndarray


def _make_part(model, data, geom: int, owner: int, body: int | None) -> _Part:
    kind = int(model.geom_type[geom])
    rotation = data.geom_xmat[geom].reshape(3, 3).copy()
    center = data.geom_xpos[geom].copy()
    if body is not None:
        root_rotation = data.xmat[body].reshape(3, 3)
        rotation = root_rotation.T @ rotation
        center = root_rotation.T @ (center - data.xpos[body])
    radius = cylinder_half_length = 0.0
    if kind in (mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CYLINDER):
        radius = float(model.geom_size[geom, 0])
        if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
            cylinder_half_length = float(model.geom_size[geom, 1])
        vertices = np.empty((0, 3))
        normals = edges = np.empty((0, 3))
        triangles = np.empty((0, 3, 3))
    else:
        if kind == mujoco.mjtGeom.mjGEOM_BOX:
            local = _CORNERS * model.geom_size[geom]
        elif kind == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = int(model.geom_dataid[geom])
            start, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
            local = model.mesh_vert[start : start + count].astype(np.float64)
        else:
            raise ValueError(f"unsupported native collision geometry {model.geom(geom).name!r}: type {kind}")
        vertices = local @ rotation.T + center
        hull = ConvexHull(vertices)
        triangles = vertices[hull.simplices]
        normals = _unique_axes(hull.equations[:, :3])
        edges = _unique_axes(
            np.concatenate(
                (
                    triangles[:, 1] - triangles[:, 0],
                    triangles[:, 2] - triangles[:, 1],
                    triangles[:, 0] - triangles[:, 2],
                )
            )
        )
        vertices = vertices[hull.vertices]
    return _Part(
        geom,
        owner,
        vertices,
        normals,
        edges,
        triangles,
        center,
        rotation,
        radius,
        cylinder_half_length,
        int(model.geom_contype[geom]),
        int(model.geom_conaffinity[geom]),
    )


def _at_pose(part: _Part, position: np.ndarray, rotation: np.ndarray) -> _WorldPart:
    center = rotation @ part.center + position
    geom_rotation = rotation @ part.rotation
    vertices = part.vertices @ rotation.T + position
    if part.cylinder_half_length:
        extent = part.radius * np.linalg.norm(geom_rotation[:, :2], axis=1) + part.cylinder_half_length * np.abs(
            geom_rotation[:, 2]
        )
        lower, upper = center - extent, center + extent
    elif part.radius:
        lower, upper = center - part.radius, center + part.radius
    else:
        lower, upper = vertices.min(axis=0), vertices.max(axis=0)
    return _WorldPart(
        part,
        vertices,
        part.normals @ rotation.T,
        part.edges @ rotation.T,
        part.triangles @ rotation.T + position,
        center,
        geom_rotation,
        lower,
        upper,
    )


def _sphere_poly_distance(center: np.ndarray, poly: _WorldPart) -> float:
    """Exact point-to-convex-polyhedron distance from its triangular boundary."""
    a, b, c = np.moveaxis(poly.triangles, 1, 0)
    normal = np.cross(b - a, c - a)
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    # Orient every face away from the interior; hull triangulation winding is arbitrary.
    interior = poly.vertices.mean(axis=0)
    normal *= np.where(np.einsum("ij,ij->i", normal, a - interior) < 0, -1, 1)[:, None]
    signed = np.einsum("ij,ij->i", normal, center - a)
    if np.all(signed <= 0):
        return 0.0
    projected = center - signed[:, None] * normal
    v0, v1, v2 = b - a, c - a, projected - a
    d00, d01, d11 = (np.einsum("ij,ij->i", u, v) for u, v in ((v0, v0), (v0, v1), (v1, v1)))
    d20, d21 = np.einsum("ij,ij->i", v2, v0), np.einsum("ij,ij->i", v2, v1)
    denominator = d00 * d11 - d01 * d01
    u = (d11 * d20 - d01 * d21) / denominator
    v = (d00 * d21 - d01 * d20) / denominator
    on_face = (u >= 0) & (v >= 0) & (u + v <= 1)
    face_distance = np.where(on_face, np.abs(signed), np.inf)
    starts = np.concatenate((a, b, c))
    ends = np.concatenate((b, c, a))
    edges = ends - starts
    parameter = np.einsum("ij,ij->i", center - starts, edges) / np.einsum("ij,ij->i", edges, edges)
    nearest = starts + np.clip(parameter, 0, 1)[:, None] * edges
    return float(min(face_distance.min(), np.linalg.norm(nearest - center, axis=1).min()))


def _intersects(first: _WorldPart, second: _WorldPart, penetration_m: float, xy_pen_max_m: float) -> bool:
    overlap = np.minimum(first.upper - second.lower, second.upper - first.lower)
    lateral_tolerance = xy_pen_max_m + _ROUNDOFF_M
    if overlap[2] <= penetration_m + 1e-9 or np.any(overlap[:2] <= lateral_tolerance):
        return False
    if first.part.radius and second.part.radius:
        return np.linalg.norm(first.center - second.center) < first.part.radius + second.part.radius - lateral_tolerance
    if first.part.radius or second.part.radius:
        sphere, poly = (first, second) if first.part.radius else (second, first)
        return _sphere_poly_distance(sphere.center, poly) < sphere.part.radius - lateral_tolerance
    axes = _unique_axes(
        np.concatenate(
            (first.normals, second.normals, np.cross(first.edges[:, None], second.edges[None]).reshape(-1, 3))
        )
    )
    a, b = first.vertices @ axes.T, second.vertices @ axes.T
    depth = np.minimum(a.max(axis=0) - b.min(axis=0), b.max(axis=0) - a.min(axis=0))
    return bool(np.all(depth > lateral_tolerance))


def _interior_clearance(part: _WorldPart, point: np.ndarray) -> float:
    """Signed clearance of a point from a convex solid's boundary."""
    offset = point - part.center
    if part.part.cylinder_half_length:
        local = part.rotation.T @ offset
        return float(min(part.part.radius - np.linalg.norm(local[:2]), part.part.cylinder_half_length - abs(local[2])))
    if part.part.radius:
        return float(part.part.radius - np.linalg.norm(offset))
    projected = part.vertices @ part.normals.T
    point_projected = point @ part.normals.T
    return float(np.minimum(projected.max(axis=0) - point_projected, point_projected - projected.min(axis=0)).min())


def _translated(part: _WorldPart, offset: np.ndarray) -> _WorldPart:
    return replace(
        part,
        vertices=part.vertices + offset,
        triangles=part.triangles + offset,
        center=part.center + offset,
        lower=part.lower + offset,
        upper=part.upper + offset,
    )


class NativePhysicalGeometry:
    """Cache collidable parts in free-body frames and score exact quaternion poses.

    Only supplied objects participate in each call. Static table/task collision
    geometry remains an obstacle. Articulated robot geometry stays with the
    native grasp/contact controller. The result is per object; task scorers own
    which eligible objects contribute to their progress or success.
    """

    def __init__(self, model: mujoco.MjModel, joints: Sequence[str]) -> None:
        self.joints = tuple(joints)
        if len(set(self.joints)) != len(self.joints):
            raise ValueError("physical geometry requires distinct free joints")
        self._indices = {name: i for i, name in enumerate(self.joints)}
        bodies = []
        for name in self.joints:
            joint = model.joint(name)
            if model.jnt_type[joint.id] != mujoco.mjtJoint.mjJNT_FREE:
                raise ValueError(f"physical geometry joint {name!r} is not free")
            bodies.append(int(model.jnt_bodyid[joint.id]))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        self._parts: list[list[_Part]] = [[] for _ in bodies]
        self._fixed: list[_WorldPart] = []
        self._planes: list[tuple[int, np.ndarray, np.ndarray]] = []
        self._geom_body = model.geom_bodyid.copy()
        self._geom_contype = model.geom_contype.copy()
        self._geom_conaffinity = model.geom_conaffinity.copy()
        self._explicit_pairs = {
            tuple(sorted((int(a), int(b)))) for a, b in zip(model.pair_geom1, model.pair_geom2, strict=True)
        }
        self._excluded_bodies = {
            (int(signature) >> 16, int(signature) & 0xFFFF) for signature in model.exclude_signature
        }
        forced_geoms = {geom for pair in self._explicit_pairs for geom in pair}
        articulated_roots = {
            int(model.body_rootid[model.jnt_bodyid[joint]])
            for joint in range(model.njnt)
            if model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE
        }
        roots = {body: i for i, body in enumerate(bodies)}
        for geom in range(model.ngeom):
            if not (model.geom_contype[geom] or model.geom_conaffinity[geom] or geom in forced_geoms):
                continue
            root = int(model.body_weldid[model.geom_bodyid[geom]])
            if root in roots:
                owner = roots[root]
                self._parts[owner].append(_make_part(model, data, geom, owner, root))
            elif root == 0 and int(model.body_rootid[model.geom_bodyid[geom]]) not in articulated_roots:
                if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_PLANE:
                    self._planes.append(
                        (
                            geom,
                            data.geom_xpos[geom].copy(),
                            data.geom_xmat[geom].reshape(3, 3)[:, 2].copy(),
                        )
                    )
                else:
                    part = _make_part(model, data, geom, -1, None)
                    self._fixed.append(_at_pose(part, np.zeros(3), np.eye(3)))
        if any(not parts for parts in self._parts):
            raise ValueError("every bound free object must have native collision geometry")
        all_parts = [part for parts in self._parts for part in parts] + [part.part for part in self._fixed]
        if any(part.cylinder_half_length for part in all_parts):
            # Snapshot compiled dimensions and meshes once per bind; pair queries only update geom poses.
            self._native_model = copy(model)
            self._native_data = mujoco.MjData(self._native_model)

    def nonpenetrating(
        self,
        positions: np.ndarray,
        quats: np.ndarray,
        *,
        joints: Sequence[str] | None = None,
        z_pen_max_m: float | np.ndarray = 0.006,
        xy_pen_max_m: float | np.ndarray = 0.0,
        xy_pen_axis: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return per-object validity with the native vertical penetration allowance.

        Shapes are ``(N,3)/(N,4)`` or ``(B,N,3)/(B,N,4)``. A subset or permutation
        must name its joints explicitly. Pair allowances may be an ``(N,N)``
        matrix; its diagonal gives each object's static-surface allowance.
        ``xy_pen_max_m`` must be an explicit symmetric pair matrix when nonzero.
        Its diagonal applies to static obstacles. Positive entries require a
        unit world-XY ``xy_pen_axis`` and permit separation along that axis only.
        """
        positions = np.asarray(positions, dtype=np.float64)
        quats = np.asarray(quats, dtype=np.float64)
        names = self.joints if joints is None else tuple(joints)
        if positions.ndim not in (2, 3) or positions.shape[-2:] != (len(names), 3):
            raise ValueError("positions must match the explicit joint order as (N,3) or (B,N,3)")
        if quats.shape != (*positions.shape[:-1], 4) or not np.isfinite(positions).all():
            raise ValueError("positions/orientations have invalid shapes or nonfinite values")
        if len(set(names)) != len(names) or any(name not in self._indices for name in names):
            raise ValueError("physical subset must contain distinct bound joint names")
        rotations = quaternion_matrix(quats)
        single = positions.ndim == 2
        if single:
            positions, rotations = positions[None], rotations[None]
        n = len(names)
        allowances = np.broadcast_to(np.asarray(z_pen_max_m, dtype=np.float64), (n, n))
        if not np.isfinite(allowances).all() or np.any(allowances < 0) or not np.array_equal(allowances, allowances.T):
            raise ValueError("penetration allowances must be finite, nonnegative and symmetric")
        xy_allowances = np.asarray(xy_pen_max_m, dtype=np.float64)
        if xy_allowances.ndim == 0 and xy_allowances != 0:
            raise ValueError("nonzero lateral allowances require an explicit pair matrix")
        if xy_allowances.ndim != 0 and xy_allowances.shape != (n, n):
            raise ValueError("lateral allowances must match the explicit joint order as (N,N)")
        xy_allowances = np.broadcast_to(xy_allowances, (n, n))
        if (
            not np.isfinite(xy_allowances).all()
            or np.any(xy_allowances < 0)
            or not np.array_equal(xy_allowances, xy_allowances.T)
        ):
            raise ValueError("lateral penetration allowances must be finite, nonnegative and symmetric")
        axis = None if xy_pen_axis is None else np.asarray(xy_pen_axis, dtype=np.float64)
        if axis is not None and (
            axis.shape != (2,)
            or not np.isfinite(axis).all()
            or not np.isclose(np.linalg.norm(axis), 1, atol=1e-8, rtol=0)
        ):
            raise ValueError("lateral penetration axis must be a finite unit world-XY vector")
        if np.any(xy_allowances > 0) and axis is None:
            raise ValueError("nonzero lateral allowances require an explicit unit world-XY axis")
        valid = np.ones(positions.shape[:-1], dtype=bool)
        for world in range(len(positions)):
            parts = [
                [_at_pose(p, positions[world, i], rotations[world, i]) for p in self._parts[self._indices[name]]]
                for i, name in enumerate(names)
            ]
            for i, object_parts in enumerate(parts):
                for part in object_parts:
                    for geom, point, normal in self._planes:
                        if not self._geoms_collide(part.part.geom, geom):
                            continue
                        if part.part.cylinder_half_length:
                            radial_extent = part.part.radius * np.linalg.norm(part.rotation[:, :2].T @ normal)
                            axial_extent = part.part.cylinder_half_length * abs(part.rotation[:, 2] @ normal)
                            distance = float((part.center - point) @ normal) - radial_extent - axial_extent
                        elif part.part.radius:
                            distance = float((part.center - point) @ normal) - part.part.radius
                        else:
                            distance = float(((part.vertices - point) @ normal).min())
                        plane_allowance = allowances[i, i] * abs(normal[2])
                        if xy_allowances[i, i] > 0:
                            plane_allowance = max(plane_allowance, xy_allowances[i, i] * abs(normal[:2] @ axis))
                        if distance < -plane_allowance - 1e-9:
                            valid[world, i] = False
                    for fixed in self._fixed:
                        if self._can_collide(part, fixed) and self._pair_intersects(
                            part, fixed, float(allowances[i, i]), float(xy_allowances[i, i]), axis
                        ):
                            valid[world, i] = False
                for j in range(i + 1, n):
                    if any(
                        self._can_collide(a, b)
                        and self._pair_intersects(a, b, float(allowances[i, j]), float(xy_allowances[i, j]), axis)
                        for a in object_parts
                        for b in parts[j]
                    ):
                        valid[world, i] = valid[world, j] = False
        return valid[0] if single else valid

    def _pair_intersects(
        self,
        first: _WorldPart,
        second: _WorldPart,
        penetration_m: float,
        xy_pen_max_m: float,
        xy_pen_axis: np.ndarray | None,
    ) -> bool:
        overlap = np.minimum(first.upper - second.lower, second.upper - first.lower)
        if overlap[2] <= penetration_m + 1e-9 or np.any(overlap[:2] <= _ROUNDOFF_M):
            return False
        if not self._solids_overlap(first, second):
            return False
        offsets = []
        if penetration_m > 0:
            offsets.append(np.array([0.0, 0.0, penetration_m]))
        if xy_pen_max_m > 0:
            offsets.append(np.array([*xy_pen_axis, 0.0]) * xy_pen_max_m)
        for offset in offsets:
            if not self._solids_overlap(first, _translated(second, offset)) or not self._solids_overlap(
                first, _translated(second, -offset)
            ):
                return False
        return True

    def _solids_overlap(self, first: _WorldPart, second: _WorldPart) -> bool:
        if not (first.part.cylinder_half_length or second.part.cylinder_half_length):
            return _intersects(first, second, 0.0, 0.0)
        overlap = np.minimum(first.upper - second.lower, second.upper - first.lower)
        if overlap[2] <= 1e-9 or np.any(overlap[:2] <= _ROUNDOFF_M):
            return False
        # An interior point with this clearance certifies overlap beyond the allowance.
        # This also handles coincident centers where native CCD can return zero distance.
        for containing, contained in ((first, second), (second, first)):
            interior = contained.center if contained.part.radius else contained.vertices.mean(axis=0)
            if _interior_clearance(containing, interior) > _ROUNDOFF_M:
                return True
        for part in (first, second):
            self._native_data.geom_xpos[part.part.geom] = part.center
            self._native_data.geom_xmat[part.part.geom] = part.rotation.ravel()
        distance = mujoco.mj_geomDistance(
            self._native_model, self._native_data, first.part.geom, second.part.geom, 0.0, None
        )
        return bool(distance < -_ROUNDOFF_M)

    def _geoms_collide(self, first: int, second: int) -> bool:
        pair = tuple(sorted((first, second)))
        if pair in self._explicit_pairs:
            return True
        bodies = tuple(sorted((int(self._geom_body[first]), int(self._geom_body[second]))))
        if bodies in self._excluded_bodies:
            return False
        return bool(
            (self._geom_contype[first] & self._geom_conaffinity[second])
            or (self._geom_contype[second] & self._geom_conaffinity[first])
        )

    def _can_collide(self, first: _WorldPart, second: _WorldPart) -> bool:
        return self._geoms_collide(first.part.geom, second.part.geom)
