"""Procedural CAD for a tabletop board, graspable X blocks, and oracle O tokens."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

NAME = "reasoning_pnp_tic_tac_toe"
XML_PATH = Path(__file__).resolve().parents[1] / "models" / "yam_reasoning_pnp_tic_tac_toe_scene.xml"
BOARD_CENTER = (0.53, 0.0)
CELL_SPACING = 0.075
BOARD_TOP = 0.758
TOKEN_HALF = 0.018
TOKEN_Z = BOARD_TOP + TOKEN_HALF
PLAYER_JOINTS = tuple(f"ttt_x_{i}_joint" for i in range(5))
SUPPLY = ((0.44, -0.23), (0.53, -0.23), (0.62, -0.23), (0.475, 0.23), (0.585, 0.23))
USERDATA_SIZE = 40


@dataclass(frozen=True)
class BoardSpec:
    """Lengths, in metres, that tie the game rules to one board and its blocks.

    Attributes:
        token_half: Half the edge length of a playable block.
        token_z: World height of the centre of a block resting in a cell.
        cell_half: Largest footprint half-extent, measured from a cell centre, that still lies inside the cell.
        occupied_radius: Distance from a cell centre within which a loose block occupies that cell.
        reply_clearance: Distance loose blocks must keep from the reply cell before the oracle moves.
    """

    token_half: float
    token_z: float
    cell_half: float
    occupied_radius: float
    reply_clearance: float


FLAT_BOARD = BoardSpec(
    token_half=TOKEN_HALF, token_z=TOKEN_Z, cell_half=0.0355, occupied_radius=0.035, reply_clearance=0.065
)


def cell_positions(center: tuple[float, float] = BOARD_CENTER) -> np.ndarray:
    """Cell centers in top-camera row-major order (+X up, +Y left)."""
    return np.array(
        [
            [center[0] + (1 - row) * CELL_SPACING, center[1] + (1 - col) * CELL_SPACING, TOKEN_Z]
            for row in range(3)
            for col in range(3)
        ]
    )


def build_scene_xml() -> str:
    """Build native MJCF geometry while preserving the calibrated YAM scene shell."""
    template = (XML_PATH.parent / "yam_stack_mixed_shapes_scene.xml").read_text()
    preamble = template[: template.index("    <!-- ==================== STACK MIXED SHAPES PIECES")]
    arms = template[template.index("    <!-- ==================== LEFT ARM") : template.index("  <keyframe>")]
    preamble = preamble.replace('model="yam_stack_mixed_shapes"', f'model="{NAME}"')
    preamble = preamble.replace("  <option", f'  <size nuserdata="{USERDATA_SIZE}"/>\n  <option', 1)
    objects = [
        f'    <body name="ttt_board" pos="{BOARD_CENTER[0]} {BOARD_CENTER[1]} 0.754">',
        '      <geom name="ttt_board_geom" type="box" size="0.119 0.119 0.004" '
        'rgba="0.13 0.19 0.24 1" friction="1 0.005 0.0001"/>',
    ]
    for offset in (-CELL_SPACING / 2, CELL_SPACING / 2):
        objects += [
            f'      <geom type="box" pos="{offset} 0 0.0041" size="0.001 0.112 0.0001" '
            'rgba="0.72 0.79 0.82 1" contype="0" conaffinity="0"/>',
            f'      <geom type="box" pos="0 {offset} 0.0041" size="0.112 0.001 0.0001" '
            'rgba="0.72 0.79 0.82 1" contype="0" conaffinity="0"/>',
        ]
    for i, pos in enumerate(cell_positions()):
        x, y = pos[:2] - BOARD_CENTER
        objects.append(f'      <site name="ttt_cell_{i}" pos="{x} {y} 0.022" size="0.002" rgba="0 0 0 0"/>')
    objects.append("    </body>")
    for i, (x, y) in enumerate(SUPPLY):
        objects += [
            f'    <body name="ttt_x_{i}" pos="{x} {y} 0.768">',
            f'      <freejoint name="{PLAYER_JOINTS[i]}"/>',
            f'      <geom name="ttt_x_{i}_geom" type="box" size="0.018 0.018 0.018" mass="0.05" '
            'rgba="0.08 0.48 0.9 1" friction="1 0.005 0.0001" condim="4"/>',
        ]
        for yaw in (-0.7853981634, 0.7853981634):
            objects.append(
                f'      <geom type="box" pos="0 0 0.0182" euler="0 0 {yaw}" '
                'size="0.018 0.0025 0.0002" rgba="0.95 0.98 1 1" contype="0" conaffinity="0" mass="0"/>'
            )
        objects.append("    </body>")
    for i in range(4):
        objects += [
            f'    <body name="ttt_o_{i}" mocap="true" pos="-2 {i * 0.08} -2">',
            f'      <geom name="ttt_o_{i}_geom" type="cylinder" size="0.023 0.018" rgba="0.97 0.48 0.12 1"/>',
        ]
        # A segmented white ring is visual-only; the cylinder supplies collision geometry.
        for segment in range(20):
            angle = segment * 2 * np.pi / 20
            x, y = 0.014 * np.cos(angle), 0.014 * np.sin(angle)
            objects.append(
                f'      <geom type="capsule" pos="{x:.7f} {y:.7f} 0.0183" '
                f'euler="0 1.5707963268 {angle + np.pi / 2:.7f}" size="0.0018 0.0024" '
                'rgba="1 0.97 0.9 1" contype="0" conaffinity="0"/>'
            )
        objects.append("    </body>")
    object_q = " ".join(f"{x} {y} 0.768 1 0 0 0" for x, y in SUPPLY)
    arm_q = "0 1.047 1.047 0 0 0 0 0 0 1.047 1.047 0 0 0 0 0"
    ctrl = "0 1.047 1.047 0 0 0 0 1.047 1.047 0 0 0 0"
    return (
        preamble
        + "\n".join(objects)
        + "\n"
        + arms
        + (f'  <keyframe><key name="home" qpos="{object_q} {arm_q}" ctrl="{ctrl}"/></keyframe>\n</mujoco>\n')
    )


if __name__ == "__main__":
    XML_PATH.write_text(build_scene_xml())
    print(XML_PATH)
