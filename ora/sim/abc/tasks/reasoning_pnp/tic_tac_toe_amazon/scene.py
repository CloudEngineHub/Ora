"""Parametric replica of a retail wooden tic-tac-toe set: a nine-cell tray and marked cubes.

Every dimension below is in metres and describes the physical set. The tray and
block meshes, their texture coordinates, and the scene MJCF are generated from
these constants; ``textures.py`` produces the images the texture coordinates
index.
"""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from ora.sim.abc.tasks.reasoning_pnp.tic_tac_toe.scene import PLAYER_JOINTS, USERDATA_SIZE, BoardSpec

NAME = "reasoning_pnp_tic_tac_toe_amazon"
MODELS = Path(__file__).resolve().parents[1] / "models"
XML_PATH = MODELS / "yam_reasoning_pnp_tic_tac_toe_amazon_scene.xml"
TEXTURE_DIR = MODELS / "textures" / "tic_tac_toe_amazon"

TABLE_Z = 0.75
BOARD_CENTER = (0.53, 0.0)

# Tray: a square frame with a solid floor and a cross-lapped divider grid.
TRAY_SIDE = 0.140
TRAY_HEIGHT = 0.024
RIM_WIDTH = 0.010
CELL_SIZE = 0.035
DIVIDER_WIDTH = 0.0075
FLOOR_THICKNESS = 0.006
CELL_DEPTH = TRAY_HEIGHT - FLOOR_THICKNESS
CELL_PITCH = CELL_SIZE + DIVIDER_WIDTH

# Blocks: cubes with every edge eased.
BLOCK_SIZE = 0.0335
BLOCK_CHAMFER = 0.0015
BLOCK_MASS = 0.023
BLOCK_HALF = BLOCK_SIZE / 2

# Wood on wood, wood on the laminate table.
FRICTION = "0.5 0.005 0.0001"

SEATED_Z = FLOOR_THICKNESS + BLOCK_HALF
TOKEN_Z = TABLE_Z + SEATED_Z
REST_Z = TABLE_Z + BLOCK_HALF
SUPPLY = ((0.42, -0.21), (0.53, -0.23), (0.64, -0.21), (0.475, 0.22), (0.585, 0.22))
TRAY_GEOMS = (
    "ttt_board_geom",
    *(f"ttt_tray_rim_{i}" for i in range(4)),
    *(f"ttt_tray_divider_{i}" for i in range(4)),
)

# The marks on the nine physical blocks, in the order their textures are stored.
PLAYER_TILES = tuple(range(5))
ORACLE_TILES = tuple(range(5, 9))
ATLAS_COLUMNS, ATLAS_ROWS = 6, 3
CLEAN_TILE_OFFSET = 9
TILE_INSET = 0.01

BOARD = BoardSpec(
    token_half=BLOCK_HALF,
    token_z=TOKEN_Z,
    # A seated block cannot leave its cell sideways; the slack absorbs the lean of a settling block.
    cell_half=CELL_SIZE / 2 + 0.002,
    occupied_radius=CELL_SIZE / 2,
    reply_clearance=0.045,
)

assert abs(2 * RIM_WIDTH + 3 * CELL_SIZE + 2 * DIVIDER_WIDTH - TRAY_SIDE) < 1e-9


def cell_offsets() -> np.ndarray:
    """Cell centres in the tray frame, in top-camera row-major order (+X up, +Y left)."""
    return np.array([[(1 - row) * CELL_PITCH, (1 - col) * CELL_PITCH] for row in range(3) for col in range(3)])


def _numbers(values) -> str:
    return " ".join(f"{value:.6g}" for value in np.asarray(values, dtype=float).ravel())


class _Mesh:
    """Collect flat polygons with per-corner texture coordinates."""

    def __init__(self):
        self.vertices: list[np.ndarray] = []
        self.texcoords: list[np.ndarray] = []
        self.faces: list[tuple[int, int, int]] = []

    def polygon(self, corners, texcoords, normal) -> None:
        """Add one convex polygon, wound so its geometric normal follows ``normal``."""
        corners = np.asarray(corners, dtype=float)
        texcoords = np.asarray(texcoords, dtype=float)
        if np.dot(np.cross(corners[1] - corners[0], corners[2] - corners[0]), normal) < 0:
            corners, texcoords = corners[::-1], texcoords[::-1]
        start = len(self.vertices)
        self.vertices.extend(corners)
        self.texcoords.extend(texcoords)
        self.faces.extend((start, start + i, start + i + 1) for i in range(1, len(corners) - 1))

    def xml(self, name: str) -> str:
        return (
            f'    <mesh name="{name}" vertex="{_numbers(self.vertices)}" '
            f'texcoord="{_numbers(self.texcoords)}" face="{_numbers(self.faces)}"/>'
        )


def _top_view(points, half: float) -> np.ndarray:
    """Texture coordinates of a top-down picture whose right is -Y and whose bottom is -X."""
    points = np.asarray(points, dtype=float)
    return np.column_stack([(half - points[:, 1]) / (2 * half), (half - points[:, 0]) / (2 * half)])


def tray_mesh() -> _Mesh:
    """Build the visible tray surfaces, all textured from one top-down picture.

    Upward faces use the picture directly. A vertical face reuses the strip of
    the rim or divider it belongs to, mirrored about their shared top edge.
    """
    mesh = _Mesh()
    half, inner = TRAY_SIDE / 2, TRAY_SIDE / 2 - RIM_WIDTH
    top, floor = TRAY_HEIGHT, FLOOR_THICKNESS
    edges = [-inner + i * CELL_PITCH for i in range(3)]
    cells = [(edge, edge + CELL_SIZE) for edge in edges]

    def flat(x0, x1, y0, y1, z, normal=(0, 0, 1)):
        corners = [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]
        mesh.polygon(corners, _top_view(corners, half), normal)

    def wall(start, end, away, z0, width, normal):
        """Add a vertical face along ``start``-``end`` whose owner extends ``width`` toward ``away``."""
        start, end, away = (np.array(v, dtype=float) for v in (start, end, away))
        upper = [(*start, top), (*end, top)]
        lower = [(*end, z0), (*start, z0)]
        folded = [(*(end + width * away), 0), (*(start + width * away), 0)]
        mesh.polygon(upper + lower, _top_view(upper + folded, half), normal)

    # Rim and divider tops. The dividers along X are continuous; those along Y are lapped between them.
    flat(inner, half, -half, half, top)
    flat(-half, -inner, -half, half, top)
    flat(-inner, inner, inner, half, top)
    flat(-inner, inner, -half, -inner, top)
    for _, end in cells[:2]:
        flat(-inner, inner, end, end + DIVIDER_WIDTH, top)
        for y0, y1 in cells:
            flat(end, end + DIVIDER_WIDTH, y0, y1, top)
    for x0, x1 in cells:
        for y0, y1 in cells:
            flat(x0, x1, y0, y1, floor)
            for low, high, axis in ((x0, x1, 0), (y0, y1, 1)):
                for bound, sign in ((low, -1), (high, 1)):
                    width = RIM_WIDTH if abs(bound) > inner - 1e-9 else DIVIDER_WIDTH
                    away = np.eye(2)[axis] * sign
                    span = (y0, y1) if axis == 0 else (x0, x1)
                    ends = [np.where(np.arange(2) == axis, bound, value) for value in span]
                    wall(ends[0], ends[1], away, floor, width, (*(-away), 0))
    for axis in (0, 1):
        for sign in (-1, 1):
            away = -np.eye(2)[axis] * sign
            ends = [np.where(np.arange(2) == axis, sign * half, value) for value in (-half, half)]
            wall(ends[0], ends[1], away, 0.0, RIM_WIDTH, (*(-away), 0))
    flat(-half, half, -half, half, 0.0, normal=(0, 0, -1))
    return mesh


def block_vertices() -> np.ndarray:
    """Return the 24 corners of a cube whose twelve edges are chamfered."""
    a, b = BLOCK_HALF, BLOCK_HALF - BLOCK_CHAMFER
    corners = []
    for axis in range(3):
        for sign in (-1, 1):
            for u in (-b, b):
                for v in (-b, b):
                    point = np.empty(3)
                    point[axis], point[(axis + 1) % 3], point[(axis + 2) % 3] = sign * a, u, v
                    corners.append(point)
    return np.array(corners)


def _tile(index: int, uv: np.ndarray) -> np.ndarray:
    """Place tile-local coordinates in the atlas, inset so filtering cannot reach a neighbouring tile."""
    column, row = index % ATLAS_COLUMNS, index // ATLAS_COLUMNS
    uv = TILE_INSET + (1 - 2 * TILE_INSET) * uv
    return np.column_stack([(column + uv[:, 0]) / ATLAS_COLUMNS, (row + uv[:, 1]) / ATLAS_ROWS])


def block_mesh(top_tile: int, wood_tiles: tuple[int, int, int, int, int]) -> _Mesh:
    """Build one chamfered cube that shows ``top_tile`` on +Z and plain wood elsewhere.

    Args:
        top_tile: Atlas tile carrying this block's painted top face.
        wood_tiles: Atlas tiles for the bottom, +X, -X, +Y and -Y faces.
    """
    a, b = BLOCK_HALF, BLOCK_HALF - BLOCK_CHAMFER
    bottom, plus_x, minus_x, plus_y, minus_y = wood_tiles

    def projector(axis: int, sign: int):
        """Texture a point from the face that looks along ``sign`` times ``axis``, seen from outside."""
        tile = {(2, 1): top_tile, (2, -1): bottom, (0, 1): plus_x, (0, -1): minus_x, (1, 1): plus_y, (1, -1): minus_y}[
            (axis, sign)
        ]

        def uv(points):
            p = np.asarray(points, dtype=float)
            if axis == 2:
                right, down = -sign * p[:, 1], -p[:, 0]
            elif axis == 0:
                right, down = sign * p[:, 1], -p[:, 2]
            else:
                right, down = -sign * p[:, 0], -p[:, 2]
            return _tile(tile, np.column_stack([(a + right) / (2 * a), (a + down) / (2 * a)]))

        return uv

    mesh = _Mesh()
    signs = (-1, 1)
    for axis in range(3):
        j, k = (axis + 1) % 3, (axis + 2) % 3
        for sign in signs:
            corners = np.zeros((4, 3))
            corners[:, axis] = sign * a
            corners[:, j], corners[:, k] = (-b, b, b, -b), (-b, -b, b, b)
            mesh.polygon(corners, projector(axis, sign)(corners), np.eye(3)[axis] * sign)
    # Edge chamfers take the picture of the horizontal face they border, or of the X face for vertical edges.
    for axis in range(3):
        j, k = (axis + 1) % 3, (axis + 2) % 3
        for sj in signs:
            for sk in signs:
                corners = np.zeros((4, 3))
                corners[:, axis] = (-b, b, b, -b)
                corners[:, j], corners[:, k] = (sj * a, sj * a, sj * b, sj * b), (sk * b, sk * b, sk * a, sk * a)
                normal = np.zeros(3)
                normal[j], normal[k] = sj, sk
                owner = (2, sk if k == 2 else sj) if 2 in (j, k) else (0, sj if j == 0 else sk)
                mesh.polygon(corners, projector(*owner)(corners), normal)
    for sx in signs:
        for sy in signs:
            for sz in signs:
                corners = np.array([(sx * a, sy * b, sz * b), (sx * b, sy * a, sz * b), (sx * b, sy * b, sz * a)])
                mesh.polygon(corners, projector(2, sz)(corners), (sx, sy, sz))
    return mesh


def _block(name: str, pos, mesh: str, *, joint: str | None) -> list[str]:
    """One block body: a convex collision hull and a textured visual of the same shape."""
    mocap = "" if joint else ' mocap="true"'
    lines = [f'    <body name="{name}"{mocap} pos="{_numbers(pos)}">']
    if joint:
        lines.append(f'      <freejoint name="{joint}"/>')
    lines += [
        f'      <geom name="{name}_geom" type="mesh" mesh="ttt_amazon_block_hull" mass="{BLOCK_MASS}" '
        f'friction="{FRICTION}" condim="4" group="3" rgba="0 0 0 0"/>',
        f'      <geom name="{name}_visual" type="mesh" mesh="{mesh}" material="ttt_amazon_blocks" '
        'contype="0" conaffinity="0" density="0" group="2"/>',
        "    </body>",
    ]
    return lines


def _tray() -> list[str]:
    half, inner = TRAY_SIDE / 2, TRAY_SIDE / 2 - RIM_WIDTH
    wall_z, wall_half = FLOOR_THICKNESS + CELL_DEPTH / 2, CELL_DEPTH / 2
    rim, divider = half - RIM_WIDTH / 2, (CELL_SIZE + DIVIDER_WIDTH) / 2
    solid = f'friction="{FRICTION}" group="3" rgba="0 0 0 0"'
    boxes = [
        ("ttt_board_geom", (0, 0, FLOOR_THICKNESS / 2), (half, half, FLOOR_THICKNESS / 2)),
        ("ttt_tray_rim_0", (rim, 0, wall_z), (RIM_WIDTH / 2, half, wall_half)),
        ("ttt_tray_rim_1", (-rim, 0, wall_z), (RIM_WIDTH / 2, half, wall_half)),
        ("ttt_tray_rim_2", (0, rim, wall_z), (inner, RIM_WIDTH / 2, wall_half)),
        ("ttt_tray_rim_3", (0, -rim, wall_z), (inner, RIM_WIDTH / 2, wall_half)),
        ("ttt_tray_divider_0", (0, divider, wall_z), (inner, DIVIDER_WIDTH / 2, wall_half)),
        ("ttt_tray_divider_1", (0, -divider, wall_z), (inner, DIVIDER_WIDTH / 2, wall_half)),
        ("ttt_tray_divider_2", (divider, 0, wall_z), (DIVIDER_WIDTH / 2, inner, wall_half)),
        ("ttt_tray_divider_3", (-divider, 0, wall_z), (DIVIDER_WIDTH / 2, inner, wall_half)),
    ]
    lines = [f'    <body name="ttt_board" pos="{BOARD_CENTER[0]} {BOARD_CENTER[1]} {TABLE_Z}">']
    lines += [
        f'      <geom name="{name}" type="box" pos="{_numbers(pos)}" size="{_numbers(size)}" {solid}/>'
        for name, pos, size in boxes
    ]
    lines.append(
        '      <geom name="ttt_tray_visual" type="mesh" mesh="ttt_amazon_tray" material="ttt_amazon_tray" '
        'contype="0" conaffinity="0" density="0" group="2"/>'
    )
    lines += [
        f'      <site name="ttt_cell_{i}" pos="{_numbers((x, y, SEATED_Z))}" size="0.002" rgba="0 0 0 0"/>'
        for i, (x, y) in enumerate(cell_offsets())
    ]
    lines.append("    </body>")
    return lines


def wood_tiles(index: int) -> tuple[int, int, int, int, int]:
    """Plain-wood tiles for one block: its own grain underneath and four other blocks' grain around."""
    return tuple(CLEAN_TILE_OFFSET + (index + step) % 9 for step in (0, 2, 4, 6, 8))


def build_scene_xml() -> str:
    """Generate the complete YAM scene around the tray, five X blocks, and four O blocks."""
    template = (MODELS / "yam_stack_mixed_shapes_scene.xml").read_text()
    preamble = template[: template.index("    <!-- ==================== STACK MIXED SHAPES PIECES")]
    arms = template[template.index("    <!-- ==================== LEFT ARM") : template.index("  <keyframe>")]
    preamble = preamble.replace('model="yam_stack_mixed_shapes"', f'model="{NAME}"')
    preamble = preamble.replace(
        'texturedir="../../../../../external/abc-rigor/abc_sim/models/assets"',
        'texturedir="textures/tic_tac_toe_amazon"',
    )
    preamble = preamble.replace("  <option", f'  <size nuserdata="{USERDATA_SIZE}"/>\n  <option', 1)
    tiles = (*PLAYER_TILES, *ORACLE_TILES)
    names = [f"ttt_x_{i}" for i in range(5)] + [f"ttt_o_{i}" for i in range(4)]
    assets = [
        '    <texture name="ttt_amazon_tray" type="2d" file="tray.png"/>',
        '    <texture name="ttt_amazon_blocks" type="2d" file="blocks.png"/>',
        '    <material name="ttt_amazon_tray" texture="ttt_amazon_tray" specular="0.06" shininess="0.05"/>',
        '    <material name="ttt_amazon_blocks" texture="ttt_amazon_blocks" specular="0.06" shininess="0.05"/>',
        tray_mesh().xml("ttt_amazon_tray"),
        f'    <mesh name="ttt_amazon_block_hull" vertex="{_numbers(block_vertices())}"/>',
        *(block_mesh(tile, wood_tiles(tile)).xml(f"{name}_mesh") for name, tile in zip(names, tiles, strict=True)),
    ]
    preamble = preamble.replace("  </asset>", "\n".join(assets) + "\n  </asset>")
    objects = _tray()
    for i, (x, y) in enumerate(SUPPLY):
        objects += _block(names[i], (x, y, REST_Z), f"{names[i]}_mesh", joint=PLAYER_JOINTS[i])
    for i in range(4):
        objects += _block(names[5 + i], (-2, i * 0.08, -2), f"{names[5 + i]}_mesh", joint=None)
    home = ElementTree.fromstring(template).find("keyframe/key")
    object_q = " ".join(f"{x} {y} {REST_Z} 1 0 0 0" for x, y in SUPPLY)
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
