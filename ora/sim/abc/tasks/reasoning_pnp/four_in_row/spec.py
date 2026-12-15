"""Immutable dimensions, object names, and state views for wooden connection games."""

from dataclasses import dataclass


@dataclass(frozen=True)
class GameSpec:
    """Describe one gravity-fed game and its fixed-capacity snapshot layout."""

    key: str
    prefix: str
    rows: int
    columns: int
    connect: int
    supply_rows: int
    supply_columns: int
    opponent_stacks: int

    def __post_init__(self):
        if self.connect not in (3, 4) or self.connect > min(self.rows, self.columns):
            raise ValueError("connection length must be three or four and fit both board dimensions")
        if self.cells > 42 or self.cells % 2:
            raise ValueError("connection games require an even board of at most 42 cells")
        if (
            min(self.supply_rows, self.supply_columns, self.opponent_stacks) < 1
            or self.supply_rows * self.supply_columns != self.pieces
            or self.pieces % self.opponent_stacks
        ):
            raise ValueError("supply slots and opponent stacks must cover the complete disc pool")

    @property
    def cells(self) -> int:
        return self.rows * self.columns

    @property
    def pieces(self) -> int:
        return self.cells // 2

    @property
    def task_name(self) -> str:
        return f"reasoning_pnp_{self.key}"

    @property
    def title(self) -> str:
        return f"Connect {self.target_word.title()}"

    @property
    def target_word(self) -> str:
        return {3: "three", 4: "four"}[self.connect]

    @property
    def board_name(self) -> str:
        return f"{self.prefix}_board"

    @property
    def player_bodies(self) -> tuple[str, ...]:
        return tuple(f"{self.prefix}_player_{i}" for i in range(self.pieces))

    @property
    def player_joints(self) -> tuple[str, ...]:
        return tuple(f"{body}_joint" for body in self.player_bodies)

    @property
    def opponent_bodies(self) -> tuple[str, ...]:
        return tuple(f"{self.prefix}_opponent_{i}" for i in range(self.pieces))

    @property
    def board(self) -> slice:
        return slice(20, 20 + self.cells)

    @property
    def token_cells(self) -> slice:
        return slice(62, 62 + self.pieces)

    @property
    def entered(self) -> slice:
        return slice(83, 83 + self.pieces)

    @property
    def previous(self) -> slice:
        return slice(104, 104 + 3 * self.pieces)

    @property
    def history(self) -> slice:
        return slice(167, 167 + self.cells)

    @property
    def reply_policies(self) -> slice:
        return slice(209, 209 + self.pieces)

    @property
    def opponent_cells(self) -> slice:
        return slice(230, 230 + self.pieces)


FOUR_IN_ROW = GameSpec("four_in_row", "four", 6, 7, 4, 3, 7, 3)
CONNECT_THREE = GameSpec("connect_three", "three", 4, 4, 3, 2, 4, 2)
