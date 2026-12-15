"""Physics-driven disc entries, turn commitments, and snapshot-owned game history."""

from __future__ import annotations

from typing import Any, ClassVar, Literal

import mujoco
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from ora.sim.abc.tasks.reasoning_pnp.four_in_row.oracle import Rules
from ora.sim.abc.tasks.reasoning_pnp.four_in_row.scene import (
    DISC_QUAT,
    USERDATA_SIZE,
    entry_z,
    opponent_supply_positions,
)
from ora.sim.abc.tasks.reasoning_pnp.four_in_row.spec import FOUR_IN_ROW, GameSpec

INITIALIZED, SEED, PHASE, OPPONENT, MOVES, PLAYER_MOVES, O_MOVES = range(7)
PENDING, ORACLE_AT, CANDIDATE, CELL, SINCE, INVALID_REASON, LAST_BAD = range(7, 14)
ANCHOR = slice(14, 17)
ORACLE_HELD = 17
BOARD = slice(20, 62)
TOKEN_CELLS = slice(62, 83)
ENTERED = slice(83, 104)
PREVIOUS = slice(104, 167)
HISTORY = slice(167, 209)
REPLY_POLICIES = slice(209, 230)
O_CELLS = slice(230, 251)
PLAYER, ORACLE, DRAW, WIN, LOSS, INVALID = range(6)
PHASE_NAMES = ("your turn", "opponent turn", "draw", "you win", "opponent wins", "invalid game")
OPPONENT_NAMES = ("tactical", "random")
INVALID_NAMES = (
    "",
    "A committed disc moved.",
    "More than one disc entered the rack in one turn.",
    "A disc entered during the opponent turn.",
    "A disc reached a cell without entering through its top slot.",
    "The disc did not land in the column it entered.",
)


def instruction(opponent: str, game: GameSpec = FOUR_IN_ROW) -> str:
    strategy = {
        "tactical": "uses depth-limited tactical search",
        "random": "chooses uniformly among open columns",
    }[opponent]
    return (
        f"Play dark sage against light sage, which {strategy}. You move first. "
        "Drop one upright disc through an open column's top slot, release, and withdraw both grippers. "
        f"Connect {game.target_word} horizontally, vertically, or diagonally. Leave played discs in place. "
    )


INSTRUCTION = instruction("tactical")


class FourInRowCfg(BaseModel):
    """Physical tolerances and software-opponent configuration.

    Attributes:
        game: Board dimensions, connection length, and scene object names.
        opponent: Seeded tactical search or uniform random legal columns.
        dwell_seconds: Stable release interval before a player move commits.
        oracle_delay: Minimum time between a player move and the software reply.
        position_tolerance: Maximum cell-center error on each axis, in meters.
        speed_tolerance: Maximum linear speed of a settled disc, in meters per second.
        drift_tolerance: Displacement that restarts the settling interval, in meters.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    module_cls: ClassVar[type[Runtime]]
    game: GameSpec = FOUR_IN_ROW
    opponent: Literal["tactical", "random"] = "tactical"
    dwell_seconds: float = Field(default=0.35, gt=0)
    oracle_delay: float = Field(default=0.5, ge=0)
    position_tolerance: float = Field(default=0.004, gt=0)
    speed_tolerance: float = Field(default=0.02, gt=0)
    drift_tolerance: float = Field(default=0.002, gt=0)


class Runtime:
    """Accept one released top-entry disc per turn and apply a legal software reply."""

    def __init__(self, cfg: FourInRowCfg | None = None):
        self.cfg = FourInRowCfg() if cfg is None else cfg
        self.spec = self.cfg.game
        self.rules = Rules(self.spec)

    def bind(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        if model.nuserdata != USERDATA_SIZE:
            raise ValueError(f"{self.spec.key} scene has the wrong userdata layout")
        self.model, self.data = model, data
        self.joints = np.array([model.joint(name).id for name in self.spec.player_joints])
        self.qaddrs = model.jnt_qposadr[self.joints]
        self.vaddrs = model.jnt_dofadr[self.joints]
        self.bodies = model.jnt_bodyid[self.joints]
        self.sites = np.array([model.site(f"{self.spec.prefix}_cell_{i}").id for i in range(self.spec.cells)])
        self.mocaps = np.array([model.body(name).mocapid[0] for name in self.spec.opponent_bodies])
        self.grasp_sites = np.array([model.site(f"{side}_grasp_site").id for side in ("left", "right")])
        self.arm_roots = {model.body_rootid[model.body(f"{side}_arm").id] for side in ("left", "right")}

    def _positions(self) -> np.ndarray:
        return self.data.qpos[self.qaddrs[:, None] + np.arange(3)]

    def _board(self) -> tuple[int, ...]:
        return tuple(self.data.userdata[self.spec.board].astype(int))

    @property
    def opponent(self) -> str:
        return OPPONENT_NAMES[int(self.data.userdata[OPPONENT])]

    def after_reset(self, model: mujoco.MjModel, data: mujoco.MjData, *, randomization: Any = None) -> None:
        self.bind(model, data)
        self._reply_data = mujoco.MjData(model)
        u = data.userdata
        u[:] = 0
        u[INITIALIZED] = 1
        u[SEED] = 0 if randomization is None else randomization.seed
        u[OPPONENT] = OPPONENT_NAMES.index(self.cfg.opponent)
        u[[PENDING, CANDIDATE, CELL, SINCE, LAST_BAD]] = -1
        for field in (
            self.spec.token_cells,
            self.spec.entered,
            self.spec.history,
            self.spec.reply_policies,
            self.spec.opponent_cells,
        ):
            u[field] = -1
        u[self.spec.previous] = self._positions().ravel()
        data.mocap_pos[self.mocaps] = opponent_supply_positions(self.spec)
        data.mocap_quat[self.mocaps] = [1, 0, 0, 0]
        mujoco.mj_forward(model, data)

    def set_opponent(self, opponent: str) -> None:
        index = OPPONENT_NAMES.index(opponent)
        u = self.data.userdata
        if u[PHASE] != PLAYER or u[ORACLE_HELD] or u[CANDIDATE] >= 0 or np.any(u[self.spec.entered] >= 0):
            raise ValueError("Wait for the current move and opponent reply before changing mode")
        self.cfg = self.cfg.model_copy(update={"opponent": opponent})
        u[OPPONENT] = index

    def before_step(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """Transitions consume the post-step physical state."""

    def _robot_contacts(self) -> set[int]:
        roots = self.model.body_rootid
        touched = set()
        for contact in self.data.contact:
            if contact.dist > contact.includemargin:
                continue
            a, b = roots[self.model.geom_bodyid[contact.geom]]
            if a in self.arm_roots:
                touched.add(int(b))
            if b in self.arm_roots:
                touched.add(int(a))
        return touched

    def _aligned(self, token: int) -> bool:
        # Cylinder local Z is its normal; the rack lies in the world YZ plane.
        return abs(self.data.xmat[self.bodies[token]].reshape(3, 3)[0, 2]) > 0.985

    def _quiet_released(self, token: int, touching: set[int]) -> bool:
        v = self.vaddrs[token]
        position = self._positions()[token]
        return bool(
            np.linalg.norm(self.data.qvel[v : v + 3]) < self.cfg.speed_tolerance
            and np.linalg.norm(self.data.qvel[v + 3 : v + 6]) < 0.3
            and self.model.body_rootid[self.bodies[token]] not in touching
            and np.all(np.linalg.norm(self.data.site_xpos[self.grasp_sites] - position, axis=1) > 0.055)
        )

    def _invalid(self, reason: int) -> None:
        self.data.userdata[PHASE] = INVALID
        self.data.userdata[INVALID_REASON] = reason

    def _clear_candidate(self) -> None:
        self.data.userdata[[CANDIDATE, CELL, SINCE]] = -1

    def _terminal(self) -> None:
        result = self.rules.outcome(self._board())
        if result is not None:
            self.data.userdata[PHASE] = {0: DRAW, 1: WIN, -1: LOSS}[result]

    def _next_cell(self, column: int) -> int:
        board = self._board()
        return next(
            row * self.spec.columns + column
            for row in range(self.spec.rows)
            if board[row * self.spec.columns + column] == 0
        )

    def committed_valid(self, *, settled: bool) -> bool:
        positions = self._positions()
        centers = self.data.site_xpos[self.sites]
        touching = self._robot_contacts() if settled else set()
        for token, cell in enumerate(self.data.userdata[self.spec.token_cells].astype(int)):
            if cell < 0:
                continue
            if not (np.all(np.abs(positions[token] - centers[cell]) < 0.005) and self._aligned(token)):
                return False
            if settled and not self._quiet_released(token, touching):
                return False
        for reply, cell in enumerate(self.data.userdata[self.spec.opponent_cells].astype(int)):
            if cell < 0:
                continue
            mocap = self.mocaps[reply]
            if not (
                np.all(np.abs(self.data.mocap_pos[mocap] - centers[cell]) < 1e-7)
                and abs(np.dot(self.data.mocap_quat[mocap], DISC_QUAT)) > 1 - 1e-7
            ):
                return False
        return True

    def history_valid(self) -> bool:
        """Independently replay committed columns before awarding an outcome."""
        u = self.data.userdata
        moves = int(u[MOVES])
        if not 0 <= moves <= self.spec.cells:
            return False
        board = self.rules.empty_board
        player_cells = set()
        oracle_cells = []
        for turn, column in enumerate(u[self.spec.history][:moves].astype(int)):
            player = 1 if turn % 2 == 0 else -1
            updated = self.rules.drop(board, int(column), player)
            if player == 1:
                player_cells.add(next(i for i in range(self.spec.cells) if updated[i] != board[i]))
            else:
                oracle_cells.append(next(i for i in range(self.spec.cells) if updated[i] != board[i]))
            board = updated
        cells = u[self.spec.token_cells].astype(int)
        return bool(
            board == self._board()
            and len(cells[cells >= 0]) == len(player_cells)
            and set(cells[cells >= 0]) == player_cells
            and int(u[PLAYER_MOVES]) == (moves + 1) // 2
            and int(u[O_MOVES]) == moves // 2
            and u[self.spec.opponent_cells][: len(oracle_cells)].astype(int).tolist() == oracle_cells
            and np.all(u[self.spec.opponent_cells][len(oracle_cells) :] == -1)
        )

    def _observe_entries(self, positions: np.ndarray) -> None:
        u = self.data.userdata
        previous = u[self.spec.previous].reshape(self.spec.pieces, 3)
        centers = self.data.site_xpos[self.sites[: self.spec.columns]]
        crossing_height = entry_z(self.spec) + self.model.body(self.spec.board_name).pos[2] - 0.75
        for token, pos in enumerate(positions):
            if u[self.spec.token_cells][token] >= 0:
                continue
            if pos[2] > crossing_height + 0.003:
                u[self.spec.entered][token] = -1
            column = int(np.argmin(np.abs(centers[:, 1] - pos[1])))
            if (
                previous[token, 2] >= crossing_height > pos[2]
                and abs(pos[0] - centers[column, 0]) < 0.004
                and abs(pos[1] - centers[column, 1]) < 0.004
                and self._aligned(token)
            ):
                u[self.spec.entered][token] = column
        u[self.spec.previous] = positions.ravel()

    def _reply_clear(self, cell: int) -> bool:
        """Check the prospective software disc against the complete robot on a copy."""
        reply = int(self.data.userdata[O_MOVES])
        probe = self._reply_data
        mujoco.mj_copyData(probe, self.model, self.data)
        probe.mocap_pos[self.mocaps[reply]] = self.data.site_xpos[self.sites[cell]]
        probe.mocap_quat[self.mocaps[reply]] = DISC_QUAT
        mujoco.mj_kinematics(self.model, probe)
        mujoco.mj_comPos(self.model, probe)
        mujoco.mj_collision(self.model, probe)
        target = self.model.body_rootid[self.model.body(self.spec.opponent_bodies[reply]).id]
        for contact in probe.contact:
            if contact.dist > contact.includemargin:
                continue
            a, b = self.model.body_rootid[self.model.geom_bodyid[contact.geom]]
            if (a == target and b in self.arm_roots) or (b == target and a in self.arm_roots):
                return False
        return True

    def after_step(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        u = data.userdata
        if u[INITIALIZED] != 1:
            raise RuntimeError(f"reset {self.spec.key} before stepping")
        if not self.committed_valid(settled=False):
            self._invalid(1)
        if u[PHASE] >= DRAW:
            return
        positions = self._positions()
        centers = data.site_xpos[self.sites]
        self._observe_entries(positions)
        entered = np.flatnonzero(u[self.spec.entered] >= 0)
        if len(entered) > 1:
            self._invalid(2)
            return
        if u[PHASE] == ORACLE:
            if len(entered):
                self._invalid(3)
                return
            if u[ORACLE_HELD]:
                return
            cell = int(u[PENDING])
            loose = positions[u[self.spec.token_cells] < 0]
            clear = np.all(np.linalg.norm(data.site_xpos[self.grasp_sites] - centers[cell], axis=1) > 0.07)
            clear &= np.all(np.linalg.norm(loose - centers[cell], axis=1) > 0.045)
            if data.time >= u[ORACLE_AT] and clear and self._reply_clear(cell):
                reply = int(u[O_MOVES])
                data.mocap_pos[self.mocaps[reply]] = centers[cell]
                data.mocap_quat[self.mocaps[reply]] = DISC_QUAT
                u[self.spec.board] = self.rules.drop(self._board(), cell % self.spec.columns, -1)
                u[self.spec.history][int(u[MOVES])] = cell % self.spec.columns
                u[self.spec.reply_policies][reply] = u[OPPONENT]
                u[self.spec.opponent_cells][reply] = cell
                u[MOVES] += 1
                u[O_MOVES] += 1
                u[PENDING] = -1
                u[PHASE] = PLAYER
                self._terminal()
                mujoco.mj_forward(model, data)
            return
        candidates = []
        full_column_tokens = []
        open_columns = self.rules.legal_columns(self._board())
        u[LAST_BAD] = -1
        for token, pos in enumerate(positions):
            if u[self.spec.token_cells][token] >= 0:
                continue
            column = int(np.argmin(np.abs(centers[: self.spec.columns, 1] - pos[1])))
            if column not in open_columns:
                if u[self.spec.entered][token] >= 0:
                    full_column_tokens.append(token)
                continue
            cell = self._next_cell(column)
            if np.all(np.abs(pos - centers[cell]) < self.cfg.position_tolerance):
                candidates.append((token, cell))
        if candidates or full_column_tokens:
            touching = self._robot_contacts()
            for token in full_column_tokens:
                if self._aligned(token) and self._quiet_released(token, touching):
                    u[LAST_BAD] = token
            candidates = [
                (token, cell)
                for token, cell in candidates
                if self._aligned(token) and self._quiet_released(token, touching)
            ]
        if len(candidates) > 1:
            self._invalid(2)
            return
        if not candidates:
            self._clear_candidate()
            return
        token, cell = candidates[0]
        if (int(u[CANDIDATE]), int(u[CELL])) != (token, cell) or np.linalg.norm(
            positions[token] - u[ANCHOR]
        ) > self.cfg.drift_tolerance:
            u[[CANDIDATE, CELL, SINCE]] = token, cell, data.time
            u[ANCHOR] = positions[token]
            return
        if data.time - u[SINCE] < self.cfg.dwell_seconds:
            return
        if u[self.spec.entered][token] < 0:
            self._invalid(4)
            return
        if int(u[self.spec.entered][token]) != cell % self.spec.columns:
            self._invalid(5)
            return
        u[self.spec.board] = self.rules.drop(self._board(), cell % self.spec.columns, 1)
        u[self.spec.token_cells][token] = cell
        u[self.spec.entered][token] = -1
        u[self.spec.history][int(u[MOVES])] = cell % self.spec.columns
        u[MOVES] += 1
        u[PLAYER_MOVES] += 1
        self._clear_candidate()
        self._terminal()
        if u[PHASE] >= DRAW:
            return
        column = self.rules.choose_move(self._board(), player=-1, seed=int(u[SEED]), mode=self.opponent)
        u[PENDING] = self._next_cell(column)
        u[ORACLE_AT] = data.time + self.cfg.oracle_delay
        u[PHASE] = ORACLE

    def observation_prompt(self) -> str:
        u = self.data.userdata
        phase = int(u[PHASE])
        detail = ""
        if phase == ORACLE:
            detail = "Withdraw both grippers and wait for the light disc."
        elif phase == INVALID:
            detail = INVALID_NAMES[int(u[INVALID_REASON])] + " Reset to start again."
        elif phase >= DRAW:
            detail = "Game over. Reset to play again."
        elif u[LAST_BAD] >= 0:
            detail = "That column is full. Recover the loose disc and choose an open column."
        return f"{instruction(self.opponent, self.spec)}\n\n{PHASE_NAMES[phase].upper()}. {detail}"

    def debug_state(self) -> dict[str, Any]:
        u = self.data.userdata
        return {
            "phase": PHASE_NAMES[int(u[PHASE])],
            "opponent": self.opponent,
            "opponent_held": bool(u[ORACLE_HELD]),
            "board": list(self._board()),
            "player_moves": int(u[PLAYER_MOVES]),
            "oracle_moves": int(u[O_MOVES]),
            "columns": u[self.spec.history][: int(u[MOVES])].astype(int).tolist(),
            "invalid_reason": INVALID_NAMES[int(u[INVALID_REASON])],
        }


FourInRowCfg.module_cls = Runtime
