"""Parametric wooden connection-game racks, trays, and sage playing discs."""

from __future__ import annotations

from math import atan2, cos, pi, sin, sqrt
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from ora.sim.abc.tasks.reasoning_pnp.four_in_row.spec import FOUR_IN_ROW, GameSpec

NAME = FOUR_IN_ROW.task_name
XML_PATH = Path(__file__).resolve().parents[1] / "models" / "yam_reasoning_pnp_four_in_row_scene.xml"
ROWS, COLS = FOUR_IN_ROW.rows, FOUR_IN_ROW.columns
BOARD_CENTER = (0.58, 0.0)
TABLE_Z = 0.75
TRAY_TOP = 0.758
DISC_RADIUS = 0.017
DISC_HALF_THICKNESS = 0.005
DISC_MASS = 0.018
DISC_INERTIA = (
    DISC_MASS * (3 * DISC_RADIUS**2 + (2 * DISC_HALF_THICKNESS) ** 2) / 12,
    DISC_MASS * (3 * DISC_RADIUS**2 + (2 * DISC_HALF_THICKNESS) ** 2) / 12,
    DISC_MASS * DISC_RADIUS**2 / 2,
)
DISC_COLLISION_SIDES = 64
DISC_QUAT = (sqrt(0.5), 0.0, sqrt(0.5), 0.0)
COLUMN_PITCH = 0.038
ROW_PITCH = 2 * DISC_RADIUS
CELL_BASE_Z = 0.764 + DISC_RADIUS
HOLE_RADIUS = 0.014
PANEL_RAIL_HALF_HEIGHT = ROW_PITCH / 2 - HOLE_RADIUS - 0.0002
CHANNEL_HALF_DEPTH = 0.006
PANEL_HALF_THICKNESS = 0.002
PANEL_X = CHANNEL_HALF_DEPTH + PANEL_HALF_THICKNESS
PLAYER_JOINTS = FOUR_IN_ROW.player_joints
OPPONENT_BODIES = FOUR_IN_ROW.opponent_bodies
USERDATA_SIZE = 256
PLAYER_RGBA = (0.32, 0.39, 0.22, 1.0)
OPPONENT_RGBA = (0.69, 0.73, 0.55, 1.0)


def supply_positions(game: GameSpec = FOUR_IN_ROW) -> np.ndarray:
    """Return the centered upright supply slots for one side's complete disc pool."""
    return np.array(
        [
            (0.355 + 0.055 * row, ((game.supply_columns - 1) / 2 - col) * 0.044, 0.754 + DISC_RADIUS)
            for row in range(game.supply_rows)
            for col in range(game.supply_columns)
        ]
    )


def opponent_supply_positions(game: GameSpec = FOUR_IN_ROW) -> np.ndarray:
    """Return flat opponent stacks ordered from top to bottom within each stack."""
    stack_height = game.pieces // game.opponent_stacks
    return np.array(
        [
            (0.64 + 0.05 * stack, 0.22, TABLE_Z + DISC_HALF_THICKNESS + 0.0102 * (stack_height - 1 - index))
            for stack in range(game.opponent_stacks)
            for index in range(stack_height)
        ]
    )


def rack_top(game: GameSpec = FOUR_IN_ROW) -> float:
    """Return the top edge of the rack's retaining panels."""
    return CELL_BASE_Z + (game.rows - 0.5) * ROW_PITCH + PANEL_RAIL_HALF_HEIGHT


def entry_z(game: GameSpec = FOUR_IN_ROW) -> float:
    """Return the disc-center height that fully clears the rack's top edge."""
    return rack_top(game) + DISC_RADIUS


SUPPLY_POSITIONS = supply_positions()
OPPONENT_SUPPLY_POSITIONS = opponent_supply_positions()
RACK_TOP = rack_top()
ENTRY_Z = entry_z()
DROP_Z = ENTRY_Z + 0.012


def cell_positions(center: tuple[float, float] = BOARD_CENTER, *, game: GameSpec = FOUR_IN_ROW) -> np.ndarray:
    """Return bottom-to-top row-major centers; column zero is at positive Y."""
    return np.array(
        [
            (center[0], center[1] + ((game.columns - 1) / 2 - col) * COLUMN_PITCH, CELL_BASE_Z + row * ROW_PITCH)
            for row in range(game.rows)
            for col in range(game.columns)
        ]
    )


def drop_positions(center: tuple[float, float] = BOARD_CENTER, *, game: GameSpec = FOUR_IN_ROW) -> np.ndarray:
    """Return upright disc release centers above each open column."""
    positions = cell_positions(center, game=game)[: game.columns].copy()
    positions[:, 2] = entry_z(game) + 0.012
    return positions


def _numbers(values) -> str:
    return " ".join(f"{value:.9g}" for value in values)


def _perforated_tile() -> tuple[np.ndarray, np.ndarray]:
    """Triangulate a rectangular panel tile with a real through-hole."""
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    angles = sorted(
        {index * 2 * pi / 64 for index in range(64)}
        | {atan2(z * ROW_PITCH, y * COLUMN_PITCH) % (2 * pi) for y in (-1, 1) for z in (-1, 1)}
    )
    segments = len(angles)
    for side in (-PANEL_HALF_THICKNESS, PANEL_HALF_THICKNESS):
        for angle in angles:
            cy, sz = cos(angle), sin(angle)
            distance = min(
                COLUMN_PITCH / (2 * abs(cy)) if abs(cy) > 1e-12 else float("inf"),
                ROW_PITCH / (2 * abs(sz)) if abs(sz) > 1e-12 else float("inf"),
            )
            vertices.extend(((side, HOLE_RADIUS * cy, HOLE_RADIUS * sz), (side, distance * cy, distance * sz)))
    for i in range(segments):
        a, b = 2 * i, 2 * ((i + 1) % segments)
        c, d = a + 2 * segments, b + 2 * segments
        faces.extend(
            [
                (a, b, a + 1),
                (a + 1, b, b + 1),
                (c, c + 1, d),
                (c + 1, d + 1, d),
                (a, c, b),
                (b, c, d),
                (a + 1, b + 1, c + 1),
                (b + 1, d + 1, c + 1),
            ]
        )
    return np.array(vertices), np.array(faces)


def _box(name: str, pos, size, material: str, *, collision: bool = True, visible: bool = True) -> str:
    flags = "" if collision else ' contype="0" conaffinity="0" mass="0"'
    appearance = f'material="{material}"' if visible else 'rgba="0 0 0 0" group="3"'
    return (
        f'      <geom name="{name}" type="box" pos="{_numbers(pos)}" size="{_numbers(size)}" '
        f'{appearance} friction="0.5 0.002 0.0001"{flags}/>'
    )


def _rack(game: GameSpec = FOUR_IN_ROW) -> str:
    prefix = game.prefix
    center_z = CELL_BASE_Z - TABLE_Z + (game.rows - 1) / 2 * ROW_PITCH
    half_y = game.columns * COLUMN_PITCH / 2
    half_z = game.rows * ROW_PITCH / 2
    pieces = [
        f'    <body name="{game.board_name}" pos="{_numbers((*BOARD_CENTER, TABLE_Z))}">',
        _box(f"{prefix}_tray_floor", (0, 0, 0.004), (0.069, half_y + 0.020, 0.004), f"{prefix}_natural"),
        _box(f"{prefix}_tray_front", (-0.066, 0, 0.015), (0.003, half_y + 0.020, 0.011), f"{prefix}_natural"),
        _box(f"{prefix}_tray_back", (0.066, 0, 0.015), (0.003, half_y + 0.020, 0.011), f"{prefix}_natural"),
        _box(f"{prefix}_tray_left", (0, half_y + 0.017, 0.015), (0.063, 0.003, 0.011), f"{prefix}_natural"),
        _box(f"{prefix}_tray_right", (0, -half_y - 0.017, 0.015), (0.063, 0.003, 0.011), f"{prefix}_natural"),
        _box(f"{prefix}_bottom_support", (0, 0, 0.011), (0.010, half_y + 0.005, 0.003), f"{prefix}_camel"),
    ]
    # Collision rails lie outside every circular opening and retain each upright disc.
    for side in (-1, 1):
        x = side * PANEL_X
        for boundary in range(game.columns + 1):
            y = (game.columns / 2 - boundary) * COLUMN_PITCH
            pieces.append(
                _box(
                    f"{prefix}_panel_{side}_vertical_{boundary}",
                    (x, y, center_z),
                    (PANEL_HALF_THICKNESS, COLUMN_PITCH / 2 - HOLE_RADIUS - 0.0002, half_z),
                    f"{prefix}_camel",
                    visible=False,
                )
            )
        for boundary in range(game.rows + 1):
            z = CELL_BASE_Z - TABLE_Z + (boundary - 0.5) * ROW_PITCH
            pieces.append(
                _box(
                    f"{prefix}_panel_{side}_horizontal_{boundary}",
                    (x, 0, z),
                    (PANEL_HALF_THICKNESS, half_y, PANEL_RAIL_HALF_HEIGHT),
                    f"{prefix}_camel",
                    visible=False,
                )
            )
        for row in range(game.rows):
            for col in range(game.columns):
                pos = (x, ((game.columns - 1) / 2 - col) * COLUMN_PITCH, CELL_BASE_Z - TABLE_Z + row * ROW_PITCH)
                pieces.append(
                    f'      <geom name="{prefix}_panel_{side}_{row}_{col}" '
                    f'type="mesh" mesh="{prefix}_perforated_tile" '
                    f'pos="{_numbers(pos)}" material="{prefix}_camel" contype="0" conaffinity="0" mass="0"/>'
                )
    for boundary in range(game.columns + 1):
        y = (game.columns / 2 - boundary) * COLUMN_PITCH
        pieces.append(
            _box(
                f"{prefix}_channel_divider_{boundary}",
                (0, y, center_z),
                (CHANNEL_HALF_DEPTH, 0.001, half_z),
                f"{prefix}_camel",
            )
        )
    for side in (-1, 1):
        pieces.append(
            _box(
                f"{prefix}_frame_side_{side}",
                (0, side * (half_y + 0.004), center_z),
                (0.012, 0.004, half_z + 0.002),
                f"{prefix}_camel",
            )
        )
    for i, position in enumerate(cell_positions(game=game)):
        local = position - np.array((*BOARD_CENTER, TABLE_Z))
        pieces.append(f'      <site name="{prefix}_cell_{i}" pos="{_numbers(local)}" size="0.001" rgba="0 0 0 0"/>')
    for i, position in enumerate(drop_positions(game=game)):
        local = position - np.array((*BOARD_CENTER, TABLE_Z))
        pieces.append(f'      <site name="{prefix}_drop_{i}" pos="{_numbers(local)}" size="0.003" rgba="0 0 0 0"/>')
    pieces.append("    </body>")
    return "\n".join(pieces)


def _supply(game: GameSpec = FOUR_IN_ROW) -> str:
    prefix = game.prefix
    pieces = [f'    <body name="{prefix}_supply" pos="0 0 0">']
    for i, (x, y, _) in enumerate(supply_positions(game)):
        pieces.append(_box(f"{prefix}_supply_base_{i}", (x, y, 0.752), (0.014, 0.019, 0.002), f"{prefix}_natural"))
        for side in (-1, 1):
            pieces.append(
                _box(
                    f"{prefix}_supply_cradle_{i}_{side}",
                    (x + side * 0.008, y, 0.758),
                    (0.002, 0.019, 0.004),
                    f"{prefix}_natural",
                )
            )
            pieces.append(
                _box(
                    f"{prefix}_supply_stop_{i}_{side}",
                    (x, y + side * 0.0185, 0.758),
                    (0.006, 0.0005, 0.004),
                    f"{prefix}_natural",
                )
            )
    pieces.append("    </body>")
    return "\n".join(pieces)


def _disc(name: str, position, *, player: bool, game: GameSpec = FOUR_IN_ROW) -> str:
    quaternion = DISC_QUAT if player else (1, 0, 0, 0)
    attributes = f'pos="{_numbers(position)}" quat="{_numbers(quaternion)}"'
    if not player:
        attributes += ' mocap="true"'
    material = f"{game.prefix}_dark_sage" if player else f"{game.prefix}_pale_sage"
    lines = [
        f'    <body name="{name}" {attributes}>',
        f'      <inertial pos="0 0 0" mass="{DISC_MASS}" diaginertia="{_numbers(DISC_INERTIA)}"/>',
    ]
    if player:
        lines.append(f'      <freejoint name="{name}_joint"/>')
    lines.extend(
        [
            f'      <geom name="{name}_visual" type="cylinder" size="{DISC_RADIUS} {DISC_HALF_THICKNESS}" '
            f'material="{material}" contype="0" conaffinity="0" mass="0"/>',
            f'      <geom name="{name}_geom" type="mesh" mesh="{game.prefix}_disc_collision" '
            'rgba="0 0 0 0" group="3" mass="0" friction="0.6 0.002 0.0001" condim="4" '
            'solref="0.008 1" solimp="0.95 0.99 0.001"/>',
            "    </body>",
        ]
    )
    return "\n".join(lines)


def build_scene_xml(game: GameSpec = FOUR_IN_ROW) -> str:
    """Generate a complete YAM scene with open gravity channels and perforated faces."""
    prefix = game.prefix
    template = (XML_PATH.parent / "yam_stack_mixed_shapes_scene.xml").read_text()
    preamble = template[: template.index("    <!-- ==================== STACK MIXED SHAPES PIECES")]
    arms = template[template.index("    <!-- ==================== LEFT ARM") : template.index("  <keyframe>")]
    preamble = preamble.replace('model="yam_stack_mixed_shapes"', f'model="{game.task_name}"')
    preamble = preamble.replace(
        'texturedir="../../../../../external/abc-rigor/abc_sim/models/assets"',
        'texturedir="textures/four_in_row"',
    )
    preamble = preamble.replace("  <option", f'  <size nuserdata="{USERDATA_SIZE}"/>\n  <option', 1)
    vertices, faces = _perforated_tile()
    # Zero-margin convex mesh contacts use MuJoCo's native multiple-contact manifold.
    disc_vertices = np.array(
        [
            (DISC_RADIUS * cos(angle), DISC_RADIUS * sin(angle), z)
            for z in (-DISC_HALF_THICKNESS, DISC_HALF_THICKNESS)
            for angle in (np.arange(DISC_COLLISION_SIDES) + 0.5) * 2 * pi / DISC_COLLISION_SIDES
        ]
    )
    assets = (
        f'    <texture name="{prefix}_woodgrain" type="2d" file="woodgrain.png"/>\n'
        f'    <material name="{prefix}_natural" texture="{prefix}_woodgrain" rgba="0.85 0.70 0.47 1" '
        'texuniform="true" texrepeat="4 1" specular="0.12" shininess="0.1"/>\n'
        f'    <material name="{prefix}_camel" texture="{prefix}_woodgrain" rgba="0.73 0.43 0.23 1" '
        'texuniform="true" texrepeat="4 1" specular="0.12" shininess="0.1"/>\n'
        f'    <material name="{prefix}_dark_sage" rgba="{_numbers(PLAYER_RGBA)}" specular="0.1" shininess="0.05"/>\n'
        f'    <material name="{prefix}_pale_sage" rgba="{_numbers(OPPONENT_RGBA)}" specular="0.1" shininess="0.05"/>\n'
        f'    <mesh name="{prefix}_perforated_tile" vertex="{_numbers(vertices.ravel())}" '
        f'face="{_numbers(faces.ravel())}"/>\n'
        f'    <mesh name="{prefix}_disc_collision" vertex="{_numbers(disc_vertices.ravel())}"/>\n'
    )
    preamble = preamble.replace("  </asset>", assets + "  </asset>")
    preamble = preamble.replace(
        "  <worldbody>",
        f'  <worldbody>\n    <light name="{prefix}_board_fill" pos="0.25 0 1.25" dir="0.6 0 -0.5" '
        'directional="true" diffuse="0.45 0.45 0.45" specular="0.02 0.02 0.02"/>',
    )
    positions = supply_positions(game)
    objects = [_rack(game), _supply(game)]
    objects.extend(
        _disc(name, position, player=True, game=game)
        for name, position in zip(game.player_bodies, positions, strict=True)
    )
    objects.extend(
        _disc(name, position, player=False, game=game)
        for name, position in zip(game.opponent_bodies, opponent_supply_positions(game), strict=True)
    )
    object_q = " ".join(_numbers((*position, *DISC_QUAT)) for position in positions)
    home = ElementTree.fromstring(template).find("keyframe/key")
    arm_q = " ".join(home.attrib["qpos"].split()[-16:])
    ctrl = " ".join(home.attrib["ctrl"].split())
    return (
        preamble
        + "\n".join(objects)
        + "\n"
        + arms
        + f'  <keyframe><key name="home" qpos="{object_q} {arm_q}" ctrl="{ctrl}"/></keyframe>\n</mujoco>\n'
    )


if __name__ == "__main__":
    XML_PATH.write_text(build_scene_xml())
    print(XML_PATH)
