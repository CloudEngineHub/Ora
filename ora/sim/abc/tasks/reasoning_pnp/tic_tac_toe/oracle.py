"""Exact tic-tac-toe game rules and optimal moves."""

from functools import cache

Board = tuple[int, ...]
LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6))


def outcome(board: Board) -> int | None:
    """Return winning mark (+1 X, -1 O), zero for draw, or None while playing."""
    for a, b, c in LINES:
        if board[a] and board[a] == board[b] == board[c]:
            return board[a]
    return None if 0 in board else 0


def play(board: Board, cell: int, player: int) -> Board:
    """Place a mark in an empty cell of an ongoing game."""
    if player not in (-1, 1) or not 0 <= cell < 9 or board[cell] or outcome(board) is not None:
        raise ValueError("move requires an empty cell, a valid player, and an ongoing game")
    return board[:cell] + (player,) + board[cell + 1 :]


@cache
def value(board: Board, player: int) -> int:
    """Return the best achievable result from the current player's perspective."""
    result = outcome(board)
    if result is not None:
        return result * player
    return max(-value(play(board, cell, player), -player) for cell, mark in enumerate(board) if not mark)


@cache
def reachable_boards() -> frozenset[Board]:
    """All legal positions, stopping expansion immediately when a game ends."""
    visited: set[Board] = set()

    def visit(board: Board, player: int) -> None:
        if board in visited:
            return
        visited.add(board)
        if outcome(board) is None:
            for cell, mark in enumerate(board):
                if not mark:
                    visit(play(board, cell, player), -player)

    visit((0,) * 9, 1)
    return frozenset(visited)


def optimal_moves(board: Board, player: int) -> tuple[int, ...]:
    """Return every optimal legal move, rejecting unreachable or wrong-turn states."""
    if board not in reachable_boards() or outcome(board) is not None:
        raise ValueError("oracle requires a reachable nonterminal board")
    expected = 1 if board.count(1) == board.count(-1) else -1
    if player != expected:
        raise ValueError("oracle player does not have the current turn")
    best = value(board, player)
    return tuple(
        cell for cell, mark in enumerate(board) if not mark and -value(play(board, cell, player), -player) == best
    )
