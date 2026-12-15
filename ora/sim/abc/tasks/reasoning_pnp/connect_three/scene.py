"""Four-by-four wooden Connect Three rack with sage discs and shared materials."""

from __future__ import annotations

import numpy as np

from ora.sim.abc.tasks.reasoning_pnp.four_in_row import scene as common
from ora.sim.abc.tasks.reasoning_pnp.four_in_row.spec import CONNECT_THREE

GAME = CONNECT_THREE
NAME = GAME.task_name
XML_PATH = common.XML_PATH.with_name(f"yam_{NAME}_scene.xml")
ROWS, COLS = GAME.rows, GAME.columns
BOARD_CENTER = common.BOARD_CENTER
TABLE_Z = common.TABLE_Z
TRAY_TOP = common.TRAY_TOP
DISC_RADIUS = common.DISC_RADIUS
DISC_HALF_THICKNESS = common.DISC_HALF_THICKNESS
DISC_MASS = common.DISC_MASS
DISC_INERTIA = common.DISC_INERTIA
DISC_COLLISION_SIDES = common.DISC_COLLISION_SIDES
DISC_QUAT = common.DISC_QUAT
COLUMN_PITCH = common.COLUMN_PITCH
ROW_PITCH = common.ROW_PITCH
CELL_BASE_Z = common.CELL_BASE_Z
HOLE_RADIUS = common.HOLE_RADIUS
PANEL_RAIL_HALF_HEIGHT = common.PANEL_RAIL_HALF_HEIGHT
CHANNEL_HALF_DEPTH = common.CHANNEL_HALF_DEPTH
PANEL_HALF_THICKNESS = common.PANEL_HALF_THICKNESS
PANEL_X = common.PANEL_X
PLAYER_JOINTS = GAME.player_joints
OPPONENT_BODIES = GAME.opponent_bodies
USERDATA_SIZE = common.USERDATA_SIZE
PLAYER_RGBA = common.PLAYER_RGBA
OPPONENT_RGBA = common.OPPONENT_RGBA
SUPPLY_POSITIONS = common.supply_positions(GAME)
OPPONENT_SUPPLY_POSITIONS = common.opponent_supply_positions(GAME)
RACK_TOP = common.rack_top(GAME)
ENTRY_Z = common.entry_z(GAME)
DROP_Z = ENTRY_Z + 0.012


def cell_positions(center: tuple[float, float] = BOARD_CENTER) -> np.ndarray:
    """Return the sixteen bottom-to-top row-major cell centers."""
    return common.cell_positions(center, game=GAME)


def drop_positions(center: tuple[float, float] = BOARD_CENTER) -> np.ndarray:
    """Return the four disc release centers above the open columns."""
    return common.drop_positions(center, game=GAME)


def supply_positions() -> np.ndarray:
    """Return the eight upright dark sage supply slots."""
    return common.supply_positions(GAME)


def opponent_supply_positions() -> np.ndarray:
    """Return two top-to-bottom stacks of four pale sage discs."""
    return common.opponent_supply_positions(GAME)


def rack_top() -> float:
    """Return the top edge of the four-row rack."""
    return common.rack_top(GAME)


def entry_z() -> float:
    """Return the disc-center height that clears the four-row rack."""
    return common.entry_z(GAME)


def build_scene_xml() -> str:
    """Generate the complete YAM scene for the four-by-four game."""
    return common.build_scene_xml(GAME)


if __name__ == "__main__":
    XML_PATH.write_text(build_scene_xml())
    print(XML_PATH)
