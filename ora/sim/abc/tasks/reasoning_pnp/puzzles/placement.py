"""Shared geometric and contact evidence for puzzle placements."""

from dataclasses import dataclass

import mujoco
import numpy as np

from .rules import PuzzleCfg

_GEOMETRY_EPS = 1e-9
_UPWARD_NORMAL_MIN = 0.5


@dataclass(frozen=True)
class ContactFacts:
    """Instantaneous physical contact evidence in logical token order."""

    board_supported: np.ndarray
    table_supported: np.ndarray
    touched: np.ndarray
    stacked: np.ndarray
    penetrating: np.ndarray
    object_contact: np.ndarray
    loads: np.ndarray
    object_pairs: tuple[tuple[int, int], ...]

    @property
    def supported(self) -> np.ndarray:
        return self.board_supported | self.table_supported


class PuzzlePlacement:
    """Assess current geometry and contacts without changing episode state."""

    def __init__(self, model: mujoco.MjModel, cfg: PuzzleCfg):
        self.model, self.cfg = model, cfg
        self.rules = cfg.rules
        self.bodies = np.array([model.body(f"puzzle_token_{i}").id for i in range(self.rules.count)])
        self.cells = np.array(self.rules.targets)
        self.sites = np.array([model.site(f"puzzle_cell_{cell}").id for cell in self.cells])
        self.joints = tuple(f"puzzle_token_{i}_joint" for i in range(self.rules.count))
        self._site_for_cell = dict(zip(self.cells, self.sites, strict=True))
        self._board_geom = model.geom("puzzle_board_geom").id
        self._table_geom = model.geom("table_plane").id
        token_roots = {int(model.body_rootid[body]): token for token, body in enumerate(self.bodies)}
        geom_roots = model.body_rootid[model.geom_bodyid]
        self._token_for_geom = np.array([token_roots.get(int(root), -1) for root in geom_roots])
        robot_roots = [model.body_rootid[model.body(f"{side}_arm").id] for side in ("left", "right")]
        self._robot_geom = np.isin(geom_roots, robot_roots)
        collidable = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
        self._token_geoms = tuple(
            np.flatnonzero((self._token_for_geom == token) & collidable) for token in range(self.rules.count)
        )
        self._covered_geoms = (
            {cell: model.geom(f"covered_{cell}_geom").id for cell in self.cells if cell < 3}
            if self.rules.covers
            else {}
        )
        if self.rules.covers:
            for geoms in self._token_geoms:
                if np.any(model.geom_type[geoms] != mujoco.mjtGeom.mjGEOM_BOX):
                    raise ValueError("Puzzle lid enclosure requires box collision geometry")
            if any(model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_BOX for geom in self._covered_geoms.values()):
                raise ValueError("Covered puzzle objects must have box collision geometry")

    def contact_facts(self, data: mujoco.MjData, *, measure_force: bool = False) -> ContactFacts:
        """Gather support, release, collision and optional force evidence once."""
        board, table, touched, stacked, penetrating, object_contact = (
            np.zeros(self.rules.count, dtype=bool) for _ in range(6)
        )
        loads = np.zeros(self.rules.count)
        force = np.zeros(6)
        object_pairs = set()
        for index, contact in enumerate(data.contact):
            if contact.dist > 0:
                continue
            first, second = (int(geom) for geom in contact.geom)
            owners = (int(self._token_for_geom[first]), int(self._token_for_geom[second]))
            if owners == (-1, -1) or (owners[0] >= 0 and owners[0] == owners[1]):
                continue
            if owners[0] >= 0 and owners[1] >= 0:
                object_pairs.add(tuple(sorted(owners)))
            if measure_force:
                mujoco.mj_contactForce(self.model, data, index, force)
                load = float(np.linalg.norm(force[:3]))
            vertical = abs(contact.frame[2]) > _UPWARD_NORMAL_MIN
            for side, token in enumerate(owners):
                if token < 0:
                    continue
                other = (first, second)[1 - side]
                upward = contact.frame[2] * (1 if side == 1 else -1) > _UPWARD_NORMAL_MIN
                board[token] |= other == self._board_geom and upward
                table[token] |= other == self._table_geom and upward
                touched[token] |= self._robot_geom[other]
                object_contact[token] |= owners[1 - side] >= 0
                stacked[token] |= owners[1 - side] >= 0 and vertical
                penetrating[token] |= contact.dist < -self.cfg.max_penetration - _GEOMETRY_EPS
                if measure_force:
                    loads[token] += load
        return ContactFacts(
            board, table, touched, stacked, penetrating, object_contact, loads, tuple(sorted(object_pairs))
        )

    def _lid_cavity(self, data: mujoco.MjData, token: int) -> tuple[np.ndarray, np.ndarray]:
        body = self.bodies[token]
        rotation = data.xmat[body].reshape(3, 3)
        geoms = self._token_geoms[token]
        positions = (data.geom_xpos[geoms] - data.xpos[body]) @ rotation
        rotations = np.einsum("ij,njk->nik", rotation.T, data.geom_xmat[geoms].reshape(-1, 3, 3))
        extents = np.einsum("nij,nj->ni", np.abs(rotations), self.model.geom_size[geoms])
        lower, upper = positions - extents, positions + extents
        roof = int(np.argmax(positions[:, 2]))
        cavity_lower = np.array([0.0, 0.0, np.min(lower[:, 2])])
        cavity_upper = np.array([0.0, 0.0, lower[roof, 2]])
        for axis in (0, 1):
            negative, positive = upper[:, axis] < 0, lower[:, axis] > 0
            if not np.any(negative) or not np.any(positive):
                raise ValueError("Puzzle lid collision geometry must enclose both horizontal axes")
            cavity_lower[axis] = np.max(upper[negative, axis])
            cavity_upper[axis] = np.min(lower[positive, axis])
        return cavity_lower, cavity_upper

    def _encloses_hidden_object(self, data: mujoco.MjData, token: int, cell: int) -> bool:
        body, geom = self.bodies[token], self._covered_geoms[cell]
        rotation = data.xmat[body].reshape(3, 3)
        position = rotation.T @ (data.geom_xpos[geom] - data.xpos[body])
        relative_rotation = rotation.T @ data.geom_xmat[geom].reshape(3, 3)
        extent = np.abs(relative_rotation) @ self.model.geom_size[geom]
        lower, upper = self._lid_cavity(data, token)
        return bool(
            np.all(position - extent >= lower - _GEOMETRY_EPS) and np.all(position + extent <= upper + _GEOMETRY_EPS)
        )

    def contained(self, data: mujoco.MjData, token: int, cell: int) -> bool:
        """Check target association and pose, including hidden-object enclosure."""
        position = data.xpos[self.bodies[token]]
        center = data.site_xpos[self._site_for_cell[cell]]
        rotation = data.xmat[self.bodies[token]].reshape(3, 3)
        pose_valid = (
            np.linalg.norm(position[:2] - center[:2]) <= self.cfg.position_tolerance + _GEOMETRY_EPS
            and abs(position[2] - center[2]) <= self.cfg.height_tolerance + _GEOMETRY_EPS
            and rotation[2, 2] > 0.97
        )
        if not pose_valid:
            return False
        return not (self.rules.covers and cell < 3) or self._encloses_hidden_object(data, token, cell)

    def stationary(self, data: mujoco.MjData, token: int) -> bool:
        velocity = data.joint(self.joints[token]).qvel
        return bool(np.linalg.norm(velocity[:3]) < 0.025 and np.linalg.norm(velocity[3:]) < 0.2)

    def placement_cells(self, data: mujoco.MjData, facts: ContactFacts | None = None) -> np.ndarray:
        """Return unique, board-supported and released target cells before dwell."""
        facts = self.contact_facts(data) if facts is None else facts
        contained = np.array(
            [[self.contained(data, token, int(cell)) for cell in self.cells] for token in range(self.rules.count)]
        )
        unique = contained.sum(axis=0) == 1
        cells = np.full(self.rules.count, -1, dtype=int)
        eligible = facts.board_supported & ~facts.touched & ~facts.stacked & ~facts.penetrating
        for token in range(self.rules.count):
            matches = np.flatnonzero(contained[token] & unique)
            if eligible[token] and self.stationary(data, token) and len(matches) == 1:
                cells[token] = self.cells[matches[0]]
        return cells
