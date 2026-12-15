"""Native 4×4 Connect Three runtime using the shared disc-entry contract."""

from __future__ import annotations

from typing import ClassVar

from ora.sim.abc.tasks.reasoning_pnp.four_in_row.runtime import (
    FourInRowCfg,
    instruction,
)
from ora.sim.abc.tasks.reasoning_pnp.four_in_row.runtime import (
    Runtime as ConnectionRuntime,
)
from ora.sim.abc.tasks.reasoning_pnp.four_in_row.spec import CONNECT_THREE, GameSpec

INSTRUCTION = instruction("tactical", CONNECT_THREE)


class ConnectThreeCfg(FourInRowCfg):
    """Configure the smaller board and its shared physical move requirements."""

    module_cls: ClassVar[type[Runtime]]
    game: GameSpec = CONNECT_THREE


class Runtime(ConnectionRuntime):
    """Play Connect Three with eight physical and eight software-controlled discs."""

    def __init__(self, cfg: ConnectThreeCfg | None = None):
        super().__init__(ConnectThreeCfg() if cfg is None else cfg)


ConnectThreeCfg.module_cls = Runtime
