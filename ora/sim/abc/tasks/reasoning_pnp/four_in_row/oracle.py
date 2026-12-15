"""Gravity-based connection games and a bounded, deterministic software opponent."""

from __future__ import annotations

import random
from numbers import Integral
from typing import Literal

from ora.sim.abc.tasks.reasoning_pnp.four_in_row.spec import FOUR_IN_ROW, GameSpec

ROWS = FOUR_IN_ROW.rows
COLUMNS = FOUR_IN_ROW.columns
Board = tuple[int, ...]
EMPTY_BOARD: Board = (0,) * FOUR_IN_ROW.cells
SEARCH_DEPTH = 4
_WIN_SCORE = 100_000


class Rules:
    """Validated gravity game rules and a four-ply software opponent."""

    def __init__(self, game: GameSpec = FOUR_IN_ROW):
        self.game = game
        self.empty_board: Board = (0,) * game.cells
        self._lines = tuple(
            tuple((row + i * dr) * game.columns + col + i * dc for i in range(game.connect))
            for row in range(game.rows)
            for col in range(game.columns)
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1))
            if 0 <= row + (game.connect - 1) * dr < game.rows and 0 <= col + (game.connect - 1) * dc < game.columns
        )
        self._order = tuple(
            sorted(range(game.columns), key=lambda column: (abs(2 * column - game.columns + 1), column))
        )
        self._centers = tuple(column for column in range(game.columns) if abs(2 * column - game.columns + 1) <= 1)
        self._weights = (0,) + tuple(6 ** (count - 1) for count in range(1, game.connect))

    def _winners(self, board: Board) -> set[int]:
        return {
            board[line[0]]
            for line in self._lines
            if board[line[0]] and all(board[index] == board[line[0]] for index in line[1:])
        }

    def _validate(self, board: Board) -> None:
        game = self.game
        if len(board) != game.cells or any(
            not isinstance(mark, Integral) or isinstance(mark, bool) or mark not in (-1, 0, 1) for mark in board
        ):
            raise ValueError(f"board must contain {game.cells} integer marks from {{-1, 0, 1}}")
        for column in range(game.columns):
            seen_empty = False
            for row in range(game.rows):
                mark = board[row * game.columns + column]
                if not mark:
                    seen_empty = True
                elif seen_empty:
                    raise ValueError("board violates gravity: a disc has an empty cell below it")
        player_count, opponent_count = board.count(1), board.count(-1)
        if player_count not in (opponent_count, opponent_count + 1):
            raise ValueError("board counts violate alternating turns with player 1 moving first")
        winners = self._winners(board)
        if len(winners) > 1:
            raise ValueError("both players cannot win in a legal game")
        if winners:
            winner = next(iter(winners))
            expected = 1 if player_count > opponent_count else -1
            if winner != expected:
                raise ValueError("winning player must have made the last move")
            # A legal winning position has a topmost last disc whose removal
            # removes every win, detecting play continued after an earlier win.
            for column in range(game.columns):
                occupied = [
                    row * game.columns + column for row in range(game.rows) if board[row * game.columns + column]
                ]
                if occupied and board[occupied[-1]] == winner:
                    index = occupied[-1]
                    before = board[:index] + (0,) + board[index + 1 :]
                    if not self._winners(before):
                        return
            raise ValueError("board contains moves played after the game had already ended")

    def _outcome(self, board: Board) -> int | None:
        for line in self._lines:
            mark = board[line[0]]
            if mark and all(board[index] == mark for index in line[1:]):
                return mark
        return None if 0 in board else 0

    def outcome(self, board: Board) -> int | None:
        """Return the winner, zero for a draw, or ``None`` for an ongoing game.

        Rows are stored bottom-first. Validation checks shape, gravity,
        alternating counts, and terminal consistency; it does not enumerate
        every reachable history. The physical runtime validates its move log.
        """
        self._validate(board)
        return self._outcome(board)

    def legal_columns(self, board: Board) -> tuple[int, ...]:
        """Return non-full columns in ascending order, or no moves after termination."""
        self._validate(board)
        if self._outcome(board) is not None:
            return ()
        return tuple(
            column
            for column in range(self.game.columns)
            if not board[(self.game.rows - 1) * self.game.columns + column]
        )

    def _drop(self, board: Board, column: int, player: int) -> Board:
        index = next(
            row * self.game.columns + column
            for row in range(self.game.rows)
            if not board[row * self.game.columns + column]
        )
        return board[:index] + (player,) + board[index + 1 :]

    @staticmethod
    def _validate_turn(board: Board, player: int) -> None:
        if not isinstance(player, Integral) or isinstance(player, bool) or player not in (-1, 1):
            raise ValueError("player must be integer 1 or -1")
        expected = 1 if board.count(1) == board.count(-1) else -1
        if player != expected:
            raise ValueError("player does not have the current turn")

    def drop(self, board: Board, column: int, player: int) -> Board:
        """Drop a disc into the lowest empty cell and return a new immutable board."""
        self._validate(board)
        self._validate_turn(board, player)
        if not isinstance(column, Integral) or isinstance(column, bool) or not 0 <= column < self.game.columns:
            raise ValueError(f"column must be an integer from 0 through {self.game.columns - 1}")
        if self._outcome(board) is not None:
            raise ValueError("cannot play after the game ends")
        if board[(self.game.rows - 1) * self.game.columns + column]:
            raise ValueError("cannot drop into a full column")
        return self._drop(board, int(column), int(player))

    def _heuristic(self, board: Board, player: int) -> int:
        score = 3 * sum(
            board[row * self.game.columns + column] * player
            for row in range(self.game.rows)
            for column in self._centers
        )
        for line in self._lines:
            marks = tuple(board[index] * player for index in line)
            own, other = marks.count(1), marks.count(-1)
            if not other:
                score += self._weights[own]
            elif not own:
                score -= self._weights[other]
        return score

    def _search(self, board: Board, player: int, depth: int, alpha: int, beta: int) -> int:
        result = self._outcome(board)
        if result is not None:
            return result * player * (_WIN_SCORE + depth)
        if depth == 0:
            return self._heuristic(board, player)
        best = -2 * _WIN_SCORE
        for column in self._order:
            if board[(self.game.rows - 1) * self.game.columns + column]:
                continue
            score = -self._search(self._drop(board, column, player), -player, depth - 1, -beta, -alpha)
            best = max(best, score)
            alpha = max(alpha, best)
            if alpha >= beta:
                break
        return best

    def choose_move(
        self, board: Board, player: int = -1, seed: int = 0, mode: Literal["tactical", "random"] = "tactical"
    ) -> int:
        """Choose a legal column with deterministic seed-and-board tie breaking.

        ``tactical`` searches four plies with alpha-beta pruning, takes immediate
        wins, and blocks avoidable immediate losses. Leaf positions use a
        positional heuristic, so this policy makes no claim of optimal play.
        ``random`` samples uniformly over legal columns. Neither policy plays
        after a terminal state.
        """
        choices = self.legal_columns(board)
        self._validate_turn(board, player)
        if not choices:
            raise ValueError("opponent requires a nonterminal board with a legal move")
        if mode not in ("tactical", "random"):
            raise ValueError(f"unknown opponent mode {mode!r}")
        if not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        rng = random.Random(f"{int(seed)}:{','.join(map(str, board))}")
        if mode == "tactical":
            scores = {
                column: -self._search(
                    self._drop(board, column, player), -player, SEARCH_DEPTH - 1, -2 * _WIN_SCORE, 2 * _WIN_SCORE
                )
                for column in choices
            }
            best = max(scores.values())
            choices = tuple(column for column in choices if scores[column] == best)
        return rng.choice(choices)


_RULES = Rules()


def outcome(board: Board) -> int | None:
    """Return the four-in-a-row winner, zero for a draw, or ``None`` while playing."""
    return _RULES.outcome(board)


def legal_columns(board: Board) -> tuple[int, ...]:
    """Return legal four-in-a-row columns in ascending order."""
    return _RULES.legal_columns(board)


def drop(board: Board, column: int, player: int) -> Board:
    """Drop a four-in-a-row disc and return a new immutable board."""
    return _RULES.drop(board, column, player)


def choose_move(board: Board, player: int = -1, seed: int = 0, mode: Literal["tactical", "random"] = "tactical") -> int:
    """Choose a seeded legal four-in-a-row move with the bounded software policy."""
    return _RULES.choose_move(board, player, seed, mode)
