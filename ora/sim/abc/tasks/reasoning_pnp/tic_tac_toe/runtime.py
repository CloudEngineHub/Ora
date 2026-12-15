"""Physics-step turn handling and an exact oracle, with state owned by MjData."""

from __future__ import annotations

from typing import Any, ClassVar, Literal

import mujoco
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from ora.sim.abc.tasks.reasoning_pnp.tic_tac_toe.oracle import optimal_moves, outcome, value
from ora.sim.abc.tasks.reasoning_pnp.tic_tac_toe.scene import FLAT_BOARD, PLAYER_JOINTS, USERDATA_SIZE, BoardSpec

# MjData.userdata travels with integration snapshots, independently for every world.
INITIALIZED, SEED, PHASE, PENDING, ORACLE_AT, CANDIDATE, CELL, SINCE, ILLEGAL, LAST_BAD, LAST_CELL = range(11)
X_MOVES, O_MOVES = 11, 12
ORACLE_HELD = 13  # Oracle pause flag stored in integration snapshots.
ANCHOR = slice(14, 17)
OPPONENT = 17
LAST_PLAYER_VALUE = 18
PROGRESS_STATE_VERSION = 19
OPPONENT_NAMES = ("optimal", "random")
BOARD = slice(20, 29)
TOKEN_CELLS = slice(29, 34)
REPLY_POLICIES = slice(34, 38)
PLAYER, ORACLE, DRAW, WIN, LOSS, INVALID = range(6)
PHASE_NAMES = ("your turn", "oracle turn", "draw", "you win", "oracle wins", "invalid game")


def instruction(opponent: str, player_color: str = "blue", oracle_color: str = "orange") -> str:
    strategy = {"optimal": "plays optimally", "random": "chooses uniformly among empty cells"}[opponent]
    return (
        f"Tic-tac-toe: you are {player_color} X and move first. "
        f"Pick a {player_color} block and place it upright in an empty cell. "
        "Release it and keep it still for 0.35 seconds. "
        f"{oracle_color.capitalize()} O appears automatically "
        f"and {strategy}. Leave committed pieces in place. A draw or player win is success. "
        "Rewards: win 1, draw 0.5, loss or invalid game 0."
    )


INSTRUCTION = instruction("optimal")


class TicTacToeCfg(BaseModel):
    """Timing and physical tolerances for the native game."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    module_cls: ClassVar[type[Runtime]]
    opponent: Literal["optimal", "random"] = "optimal"
    player_color: str = "blue"
    oracle_color: str = "orange"
    dwell_seconds: float = Field(default=0.35, gt=0)
    oracle_delay: float = Field(default=0.5, ge=0)
    height_tolerance: float = Field(default=0.004, gt=0)
    speed_tolerance: float = Field(default=0.025, gt=0)
    drift_tolerance: float = Field(default=0.003, gt=0)


class Runtime:
    """Commit released physical moves, then materialize one token using the selected opponent."""

    board: ClassVar[BoardSpec] = FLAT_BOARD

    def __init__(self, cfg: TicTacToeCfg | None = None):
        self.cfg = TicTacToeCfg() if cfg is None else cfg

    def bind(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        if model.nuserdata != USERDATA_SIZE:
            raise ValueError("tic-tac-toe scene has the wrong userdata layout")
        self.model, self.data = model, data
        self.joints = [model.joint(name).id for name in PLAYER_JOINTS]
        self.qaddrs = np.array([model.jnt_qposadr[j] for j in self.joints])
        self.vaddrs = np.array([model.jnt_dofadr[j] for j in self.joints])
        self.bodies = np.array([model.jnt_bodyid[j] for j in self.joints])
        self.mocaps = np.array([model.body(f"ttt_o_{i}").mocapid[0] for i in range(4)])
        self.sites = np.array([model.site(f"ttt_cell_{i}").id for i in range(9)])
        self.grasp_sites = [model.site(f"{side}_grasp_site").id for side in ("left", "right")]
        self.arm_roots = [model.body(f"{side}_arm").id for side in ("left", "right")]
        self.board_body = model.body("ttt_board").id

    def after_reset(self, model: mujoco.MjModel, data: mujoco.MjData, *, randomization: Any = None) -> None:
        self.bind(model, data)
        u = data.userdata
        u[:] = 0
        u[INITIALIZED] = 1
        u[PROGRESS_STATE_VERSION] = 1
        u[OPPONENT] = OPPONENT_NAMES.index(self.cfg.opponent)
        u[SEED] = 0 if randomization is None else randomization.seed
        u[[PENDING, CANDIDATE, CELL, SINCE, LAST_BAD, LAST_CELL]] = -1
        u[TOKEN_CELLS] = -1
        u[REPLY_POLICIES] = -1
        data.mocap_pos[self.mocaps] = [[-2, i * 0.08, -2] for i in range(4)]
        data.mocap_quat[self.mocaps] = [1, 0, 0, 0]
        mujoco.mj_forward(model, data)

    @property
    def opponent(self) -> str:
        return OPPONENT_NAMES[int(self.data.userdata[OPPONENT])]

    def set_opponent(self, opponent: str) -> None:
        """Select the next opponent policy and retain the preference across resets."""
        index = OPPONENT_NAMES.index(opponent)
        if self.data.userdata[PHASE] == ORACLE or self.data.userdata[ORACLE_HELD]:
            raise ValueError("Wait until the current move and opponent reply finish")
        self.cfg = self.cfg.model_copy(update={"opponent": opponent})
        self.data.userdata[OPPONENT] = index

    def opponent_history(self) -> tuple[str, ...]:
        """Return immutable provenance for the oracle replies already played."""
        return tuple(
            OPPONENT_NAMES[int(index)]
            for index in self.data.userdata[REPLY_POLICIES][: int(self.data.userdata[O_MOVES])]
        )

    def progress_physical_valid(self, data: mujoco.MjData) -> bool:
        """Verify committed X blocks are upright, contained, settled, and released."""
        board_rotation = data.xmat[self.board_body].reshape(3, 3)
        for token, cell in enumerate(data.userdata[TOKEN_CELLS].astype(int)):
            if cell < 0:
                continue
            position = data.xpos[self.bodies[token]]
            rotation = board_rotation.T @ data.xmat[self.bodies[token]].reshape(3, 3)
            extent = np.abs(rotation[:2]) @ np.full(3, self.board.token_half)
            offset = (position - data.site_xpos[self.sites[cell]]) @ board_rotation
            velocity = data.joint(PLAYER_JOINTS[token]).qvel
            if not (
                np.all(np.abs(offset[:2]) + extent < self.board.cell_half)
                and abs(position[2] - self.board.token_z) < self.cfg.height_tolerance
                and rotation[2, 2] > 0.97
                and np.linalg.norm(velocity[:3]) < self.cfg.speed_tolerance
                and np.linalg.norm(velocity[3:]) < 0.2
                and not self._touching_robot(data, token)
            ):
                return False
        return True

    def choose_reply(self) -> int:
        """Choose a seeded legal reply using the policy stored with game state."""
        board = self._board()
        choices = optimal_moves(board, -1) if self.opponent == "optimal" else np.flatnonzero(np.array(board) == 0)
        code = sum((mark + 1) * 3**i for i, mark in enumerate(board))
        rng = np.random.default_rng(np.random.SeedSequence([int(self.data.userdata[SEED]), code]))
        return int(rng.choice(choices))

    def before_step(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """The oracle acts only after physics has updated contacts and velocities."""

    def _board(self) -> tuple[int, ...]:
        return tuple(int(x) for x in self.data.userdata[BOARD])

    def _touching_robot(self, data: mujoco.MjData, token: int) -> bool:
        root = self.model.body_rootid
        target = root[self.bodies[token]]
        arms = {root[b] for b in self.arm_roots}
        for contact in data.contact:
            if contact.dist > 0:
                continue
            a, b = (root[self.model.geom_bodyid[g]] for g in contact.geom)
            if (a == target and b in arms) or (b == target and a in arms):
                return True
        return False

    def _terminal(self) -> None:
        result = outcome(self._board())
        if result is not None:
            self.data.userdata[PHASE] = {0: DRAW, 1: WIN, -1: LOSS}[result]

    def _clear_candidate(self) -> None:
        self.data.userdata[[CANDIDATE, CELL, SINCE]] = -1

    def after_step(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        u = data.userdata
        if u[INITIALIZED] != 1:
            raise RuntimeError("reset tic-tac-toe before stepping")
        if u[PROGRESS_STATE_VERSION] != 1:
            raise RuntimeError("Reset tic-tac-toe: this snapshot predates progress reward state")
        # Cell containment is measured in the board frame so a moved or rotated board scores the same way.
        centers = data.site_xpos[self.sites]
        board_rotation = data.xmat[self.board_body].reshape(3, 3)
        positions = np.array([data.qpos[q : q + 3] for q in self.qaddrs])
        committed = u[TOKEN_CELLS].astype(int)
        for token, cell in enumerate(committed):
            if cell >= 0:
                rotation = board_rotation.T @ data.xmat[self.bodies[token]].reshape(3, 3)
                extent = np.abs(rotation[:2]) @ np.full(3, self.board.token_half)
                offset = (positions[token] - centers[cell]) @ board_rotation
                contained = np.all(np.abs(offset[:2]) + extent < self.board.cell_half)
                supported = abs(positions[token, 2] - self.board.token_z) < self.cfg.height_tolerance
                if not (contained and supported and rotation[2, 2] > 0.97):
                    u[PHASE] = INVALID
        if u[PHASE] >= DRAW:
            return
        if u[PHASE] == ORACLE:
            cell = int(u[PENDING])
            for token, pos in enumerate(positions):
                if (
                    committed[token] < 0
                    and np.min(np.linalg.norm(centers[:, :2] - pos[:2], axis=1)) < self.board.occupied_radius
                    and abs(pos[2] - self.board.token_z) < 0.01
                ):
                    u[PHASE] = INVALID
                    u[ILLEGAL] += 1
                    return
            # Wait for a clear destination so the oracle cannot spawn inside a hand or loose block.
            clear = all(np.linalg.norm(data.site_xpos[s] - centers[cell]) > 0.09 for s in self.grasp_sites)
            clear &= all(
                np.linalg.norm(p - centers[cell]) > self.board.reply_clearance for p in positions[committed < 0]
            )
            if data.time >= u[ORACLE_AT] and clear and not u[ORACLE_HELD]:
                index = int(u[O_MOVES])
                data.mocap_pos[self.mocaps[index]] = centers[cell]
                data.mocap_quat[self.mocaps[index]] = data.xquat[self.board_body]
                u[20 + cell] = -1
                u[34 + index] = u[OPPONENT]
                u[O_MOVES] += 1
                u[PENDING] = -1
                u[PHASE] = PLAYER
                self._terminal()
                mujoco.mj_forward(model, data)
            return

        candidates = []
        bad = []
        for token, pos in enumerate(positions):
            if committed[token] >= 0:
                continue
            cell = int(np.argmin(np.linalg.norm(centers[:, :2] - pos[:2], axis=1)))
            rotation = board_rotation.T @ data.xmat[self.bodies[token]].reshape(3, 3)
            extent = np.abs(rotation[:2]) @ np.full(3, self.board.token_half)
            offset = (pos - centers[cell]) @ board_rotation
            xy_ok = bool(np.all(np.abs(offset[:2]) + extent < self.board.cell_half))
            v = self.vaddrs[token]
            quiet = np.linalg.norm(data.qvel[v : v + 3]) < self.cfg.speed_tolerance
            quiet &= np.linalg.norm(data.qvel[v + 3 : v + 6]) < 0.2
            released = not self._touching_robot(data, token)
            upright = rotation[2, 2] > 0.97
            if xy_ok and quiet and released and upright:
                if u[20 + cell] and self.board.token_z - 0.005 < pos[2] < self.board.token_z + 0.10:
                    bad.append((token, cell))
                elif abs(pos[2] - self.board.token_z) < self.cfg.height_tolerance:
                    candidates.append((token, cell))
        if bad or len(candidates) > 1:
            signature = (bad or candidates)[0]
            if tuple(u[[LAST_BAD, LAST_CELL]].astype(int)) != signature:
                u[ILLEGAL] += 1
            u[[LAST_BAD, LAST_CELL]] = signature
            self._clear_candidate()
            return
        u[[LAST_BAD, LAST_CELL]] = -1
        if not candidates:
            self._clear_candidate()
            return
        token, cell = candidates[0]
        if (int(u[CANDIDATE]), int(u[CELL])) != (token, cell) or np.linalg.norm(
            positions[token] - u[ANCHOR]
        ) > self.cfg.drift_tolerance:
            u[[CANDIDATE, CELL, SINCE]] = [token, cell, data.time]
            u[ANCHOR] = positions[token]
            return
        if data.time - u[SINCE] < self.cfg.dwell_seconds:
            return
        u[20 + cell] = 1
        u[29 + token] = cell
        u[X_MOVES] += 1
        u[LAST_PLAYER_VALUE] = -value(self._board(), -1)
        self._clear_candidate()
        self._terminal()
        if u[PHASE] >= DRAW:
            return
        u[PENDING] = self.choose_reply()
        u[PHASE] = ORACLE
        u[ORACLE_AT] = data.time + self.cfg.oracle_delay

    def instruction(self) -> str:
        """Describe the task for the opponent policy currently stored with the game."""
        return instruction(self.opponent, self.cfg.player_color, self.cfg.oracle_color)

    def observation_prompt(self) -> str:
        u = self.data.userdata
        phase = PHASE_NAMES[int(u[PHASE])]
        detail = "Move the extra block back to the supply area." if u[LAST_BAD] >= 0 else ""
        if u[PHASE] == ORACLE:
            detail = "Withdraw the gripper and keep the board clear for O."
        if u[PHASE] == INVALID:
            detail = "A committed piece moved or a piece was played during O's turn. Reset the scene to start again."
        if u[PHASE] in (DRAW, WIN, LOSS):
            detail = "Game over. Reset scene to play again."
        return f"{self.instruction()}\n\n{phase.upper()}. {detail}"

    def debug_state(self) -> dict[str, Any]:
        u = self.data.userdata
        return {
            "opponent": self.opponent,
            "phase": PHASE_NAMES[int(u[PHASE])],
            "board": list(self._board()),
            "player_moves": int(u[X_MOVES]),
            "oracle_moves": int(u[O_MOVES]),
            "illegal_moves": int(u[ILLEGAL]),
        }


TicTacToeCfg.module_cls = Runtime
