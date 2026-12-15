"""Procedural pads, image-textured blocks, symbols, and opaque lids."""

from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from mujoco import mjtTextureRole

from .number_visuals import STYLES, WOOD_BODY_RGB, texture_name
from .rules import RGBA, PuzzleCfg, episode_for

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
USERDATA_SIZE = 432
CENTER = (0.53, 0.0)
TOKEN_Z = 0.776
CATEGORY_PICTURES = ("apple", "pear", "cup", "bowl", "hammer", "wrench")
EQUALS = 14
# The equation reads left to right in the top camera: operand, operator, operand, equals, result.
# Nominal row position in the board frame and pad spacing; each reset samples its own placement.
EQUATION_ROW_X = 0.08
EQUATION_PITCH = 0.085
EQUATION_PIECE_Z = 0.022
EQUATION_HIDDEN_Z = -2.0
# Half-widths of the eight loose blocks and the five fixed row blocks. Every block is 36 mm tall,
# so pad, release, and grasp heights are the same for all of them.
EQUATION_TOKEN_HALF = (0.015, 0.0195, 0.018, 0.0165, 0.021, 0.016, 0.02, 0.018)
EQUATION_PIECE_HALF = (0.0165, 0.0195, 0.018, 0.021, 0.015)
# One entry per plank across the table depth: where its two boards meet along the table width.
PLANK_ENDS_Y = (-0.25, 0.15, -0.05, 0.35, -0.4, 0.05, 0.25)
PLANK_RGBA = (".38 .19 .11 1", ".32 .16 .09 1", ".35 .18 .1 1", ".3 .15 .08 1", ".4 .21 .12 1")


def xml_path(cfg: PuzzleCfg) -> Path:
    return MODEL_DIR / f"yam_{cfg.name}_scene.xml"


def number_style(seed: int) -> str:
    return STYLES[int(np.random.default_rng([seed, 11]).integers(len(STYLES)))]


def show_symbol(model, prefix: str, value: int, style: str) -> None:
    material = model.material(f"{prefix}_glyph_material").id
    model.mat_texid[material, mjtTextureRole.mjTEXROLE_RGB] = model.texture(texture_name(style, value)).id


def number_body_rgb(style: str, rng: np.random.Generator) -> np.ndarray:
    if style == "spelling_cube":
        return np.asarray(WOOD_BODY_RGB) / 255
    return rng.uniform(0.15, 0.85, 3)


def _apply_equation_visuals(model, episode, seed: int) -> None:
    """Sample the pad row's placement and every block's look; the missing symbol's pad stays empty."""
    a, op, b, result, missing = episode.params
    rng = np.random.default_rng([seed, 9])
    row = model.body("equation_row")
    row.pos[:2] = rng.uniform((EQUATION_ROW_X - 0.01, -0.03), (EQUATION_ROW_X + 0.03, 0.03))
    yaw = np.deg2rad(rng.uniform(-6, 6))
    row.quat[:] = (np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
    pitch = rng.uniform(0.08, 0.092)
    slot_y = [(2 - slot) * pitch for slot in range(5)]
    for slot, y in enumerate(slot_y):
        model.body(f"equation_slot_{slot}").pos[1] = y
    model.body("puzzle_answer").pos[1] = slot_y[missing]
    style = number_style(seed)
    blocks = [(f"token_{i}", value) for i, value in enumerate(episode.values)]
    # Shuffle which fixed block stands on which pad, so a symbol's block size varies between episodes.
    for slot, piece in enumerate(rng.permutation(5)):
        height = EQUATION_HIDDEN_Z if slot == missing else EQUATION_PIECE_Z
        model.body(f"equation_piece_{piece}").pos[:] = (0, slot_y[slot], height)
        blocks.append((f"equation_{piece}", 15 if slot == missing else (a, op, b, EQUALS, result)[slot]))
    for prefix, value in blocks:
        # The spelling preset keeps natural wood sides; other styles sample independent colors.
        rgb = np.asarray(WOOD_BODY_RGB) / 255 if style == "spelling_cube" else rng.uniform(0, 1, 3)
        model.mat_rgba[model.material(f"{prefix}_material").id] = (*rgb, 1)
        show_symbol(model, prefix, value, style)


def apply_episode_visuals(model, cfg: PuzzleCfg, seed: int) -> None:
    """Initialize every logical token's visible identity, including canonical resets."""
    rules, episode = cfg.rules, episode_for(cfg.rule_index, seed)
    if rules.slug == "equation_completion":
        _apply_equation_visuals(model, episode, seed)
        return
    rng = np.random.default_rng([seed, 12])
    style = number_style(seed)
    for i, value in enumerate(episode.values):
        rgba = (
            (0.15, 0.22, 0.28, 1)
            if rules.glyphs and style == "seven_segment"
            else (*number_body_rgb(style, rng), 1)
            if rules.glyphs
            else (0.8, 0.8, 0.8, 1)
            if rules.semantic_objects
            else ((0.12, 0.12, 0.12, 1) if value == 8 else RGBA[value])
        )
        model.mat_rgba[model.material(f"token_{i}_material").id] = rgba
        if rules.glyphs:
            show_symbol(model, f"token_{i}", value, style)
    if rules.covers:
        for i, color in enumerate(episode.params):
            model.mat_rgba[model.material(f"covered_{i}_material").id] = RGBA[color]
    if rules.glyphs:
        clues = [15] * 7
        if rules.slug == "match_discarded_set":
            clues[3] = episode.params[0]
        for i, value in enumerate(clues):
            show_symbol(model, f"clue_{i}", value, style)


def positions(cfg):
    if cfg.rules.slug == "maximize_number":
        return [(0.0, 0.135 - i * 0.09) for i in range(4)]
    if len(cfg.rules.targets) <= 3:
        return [(0.0, 0.10 - i * 0.10) for i in range(len(cfg.rules.targets))]
    return [(0.085 - (i // 3) * 0.085, 0.085 - (i % 3) * 0.085) for i in cfg.rules.targets]


def _geom(parent, **kwargs):
    return ET.SubElement(parent, "geom", {k: str(v) for k, v in kwargs.items()})


def _number_assets(asset) -> None:
    for style in STYLES:
        for value in range(16):
            name = texture_name(style, value)
            ET.SubElement(asset, "texture", name=name, type="2d", file=f"{name}.png")


def _symbol(asset, body, prefix: str, z: float, half: float = 0.018) -> None:
    # U follows -Y, V follows +X: the numeral's top points along the aligned block's +X axis.
    mesh = f"{prefix}_face_mesh"
    ET.SubElement(
        asset,
        "mesh",
        name=mesh,
        inertia="shell",
        vertex=f"{-half} {half} 0 {-half} {-half} 0 {half} {-half} 0 {half} {half} 0",
        face="0 1 2 0 2 3",
        texcoord="0 0 1 0 1 1 0 1",
    )
    material = f"{prefix}_glyph_material"
    ET.SubElement(
        asset,
        "material",
        name=material,
        texture=texture_name(STYLES[0], 15),
        rgba="1 1 1 1",
        specular="0",
        shininess="0",
    )
    _geom(
        body,
        name=f"{prefix}_face",
        type="mesh",
        mesh=mesh,
        material=material,
        pos=f"0 0 {z}",
        contype=0,
        conaffinity=0,
        mass=0,
    )


def _picture_assets(asset):
    ET.SubElement(
        asset,
        "mesh",
        name="category_picture_mesh",
        inertia="shell",
        vertex="-.018 -.018 0 .018 -.018 0 .018 .018 0 -.018 .018 0",
        face="0 1 2 0 2 3",
        texcoord="0 0 1 0 1 1 0 1",
    )
    for name in CATEGORY_PICTURES:
        ET.SubElement(asset, "texture", name=f"category_{name}_texture", type="2d", file=f"{name}.png")
        ET.SubElement(
            asset,
            "material",
            name=f"category_{name}_material",
            texture=f"category_{name}_texture",
            rgba="1 1 1 1",
            specular="0",
            shininess="0",
        )


def _equation_block(asset, body, prefix: str, half: float, **geom) -> None:
    """Add a 36 mm tall block with a massless, noncolliding printed face."""
    ET.SubElement(asset, "material", name=f"{prefix}_material", rgba=".8 .8 .8 1")
    _geom(body, type="box", size=f"{half} {half} .018", material=f"{prefix}_material", **geom)
    _symbol(asset, body, prefix, 0.01801, half)


def _wood_tabletop(table) -> None:
    """Cover the tabletop with staggered planks whose seams show a darker underlay."""
    underlay = table.find("geom")
    underlay.set("pos", "0.6 0 0.7448")
    underlay.set("rgba", ".17 .08 .05 1")
    width = 0.595 / len(PLANK_ENDS_Y)
    for i, end in enumerate(PLANK_ENDS_Y):
        x = round(0.3025 + (i + 0.5) * width, 5)
        for j, (start, stop) in enumerate(((-0.65, end), (end, 0.65))):
            _geom(
                table,
                type="box",
                size=f"{round(width / 2 - 0.0006, 5)} {round((stop - start) / 2 - 0.0006, 5)} .0001",
                pos=f"{x} {round((start + stop) / 2, 5)} .7499",
                rgba=PLANK_RGBA[(2 * i + j) % len(PLANK_RGBA)],
                group=2,
                contype=0,
                conaffinity=0,
            )


def _equation_row(root, asset, board) -> None:
    """Build a wood tabletop and a movable row of round pads with one fixed block per pad."""
    _wood_tabletop(root.find("worldbody/body[@name='play_table']"))
    ET.SubElement(asset, "material", name="equation_pad_material", rgba=".87 .74 .53 1", specular=".1", shininess=".1")
    ET.SubElement(asset, "material", name="equation_rim_material", rgba=".68 .52 .33 1", specular=".1", shininess=".1")
    row = ET.SubElement(board, "body", name="equation_row", pos=f"{EQUATION_ROW_X} 0 0")
    slot_y = [round((2 - slot) * EQUATION_PITCH, 6) for slot in range(5)]
    for slot, y in enumerate(slot_y):
        pad = ET.SubElement(row, "body", name=f"equation_slot_{slot}", pos=f"0 {y} 0")
        for radius, half_height, material in ((".037", ".0038", "rim"), (".033", ".004", "pad")):
            _geom(
                pad,
                type="cylinder",
                size=f"{radius} {half_height}",
                material=f"equation_{material}_material",
                contype=0,
                conaffinity=0,
                mass=0,
            )
    for piece, half in enumerate(EQUATION_PIECE_HALF):
        height = EQUATION_HIDDEN_Z if piece == 0 else EQUATION_PIECE_Z
        body = ET.SubElement(row, "body", name=f"equation_piece_{piece}", pos=f"0 {slot_y[piece]} {height}")
        _equation_block(asset, body, f"equation_{piece}", half)
    # The answer site moves to whichever pad the episode leaves empty.
    answer = ET.SubElement(row, "body", name="puzzle_answer", pos=f"0 {slot_y[0]} 0")
    # The answer pad supplies the existing puzzle support contact and follows the missing symbol.
    _geom(answer, name="puzzle_board_geom", type="box", size=".026 .026 .004", rgba="0 0 0 0", group=3)
    ET.SubElement(answer, "site", name="puzzle_cell_0", pos="0 0 .022", size=".002", rgba="0 0 0 0")


def _pad_board(cfg: PuzzleCfg, board) -> None:
    _geom(board, name="puzzle_board_geom", type="box", size=".135 .17 .004", rgba=".13 .19 .24 1")
    for i, (x, y) in enumerate(positions(cfg)):
        ET.SubElement(board, "site", name=f"puzzle_cell_{i}", pos=f"{x} {y} .022", size=".002", rgba="0 0 0 0")
        _geom(
            board,
            name=f"pad_{i}",
            type="box",
            size=".036 .036 .0001",
            pos=f"{x} {y} .0041",
            rgba=".25 .35 .42 1",
            contype=0,
            conaffinity=0,
            mass=0,
        )
        # Pips remain visible beside the object and establish pad numbering in camera images.
        for pip in range(i + 1):
            _geom(
                board,
                type="sphere",
                size=".0015",
                pos=f"{x - 0.032} {y - 0.026 + pip * 0.006} .005",
                rgba="1 .95 .7 1",
                contype=0,
                conaffinity=0,
                mass=0,
            )


def build_scene_xml(cfg: PuzzleCfg) -> str:
    root = ET.fromstring((MODEL_DIR / "yam_reasoning_pnp_tic_tac_toe_scene.xml").read_text())
    root.set("model", cfg.name)
    root.find("size").set("nuserdata", str(USERDATA_SIZE))
    custom = root.find("custom")
    if custom is None:
        custom = ET.SubElement(root, "custom")
    ET.SubElement(custom, "numeric", name=cfg.numeric_name, data=" ".join(map(str, cfg.numeric_values())))
    world, asset = root.find("worldbody"), root.find("asset")
    for body in list(world.findall("body")):
        if body.get("name", "").startswith("ttt_"):
            world.remove(body)
    rules = cfg.rules
    if rules.semantic_objects:
        root.find("compiler").set("texturedir", "textures/category_sort")
        _picture_assets(asset)
    if rules.glyphs:
        root.find("compiler").set("texturedir", "textures/number_blocks")
        _number_assets(asset)
    equation = rules.slug == "equation_completion"
    board = ET.SubElement(world, "body", name="puzzle_board", pos=".53 0 .754")
    if equation:
        _equation_row(root, asset, board)
        supply = [(0.45, 0.28 - 0.08 * i) for i in range(rules.count)]
    else:
        _pad_board(cfg, board)
        supply = [(0.43 + (i % 3) * 0.10, 0.25 if i < 3 else -0.25) for i in range(rules.count)]
    for i, (x, y) in enumerate(supply):
        body = ET.SubElement(world, "body", name=f"puzzle_token_{i}", pos=f"{x} {y} .768")
        ET.SubElement(body, "freejoint", name=f"puzzle_token_{i}_joint")
        if equation:
            _equation_block(
                asset, body, f"token_{i}", EQUATION_TOKEN_HALF[i], mass=".05", friction="1 .005 .0001", condim=4
            )
            continue
        ET.SubElement(asset, "material", name=f"token_{i}_material", rgba=".8 .8 .8 1")
        if rules.covers:
            _geom(body, type="box", size=".033 .033 .003", pos="0 0 .015", mass=".03", material=f"token_{i}_material")
            for axis in range(2):
                for sign in (-1, 1):
                    pos, size = [0.0, 0.0, -0.003], [0.033, 0.033, 0.015]
                    pos[axis], size[axis] = sign * 0.030, 0.003
                    _geom(
                        body,
                        type="box",
                        size=" ".join(map(str, size)),
                        pos=" ".join(map(str, pos)),
                        mass=".005",
                        material=f"token_{i}_material",
                        friction="1 .005 .0001",
                        condim=4,
                    )
        else:
            _geom(
                body,
                type="box",
                size=".018 .018 .018",
                mass=".05",
                material=f"token_{i}_material",
                friction="1 .005 .0001",
                condim=4,
            )
        if rules.glyphs:
            _symbol(asset, body, f"token_{i}", 0.01801)
        if rules.semantic_objects:
            _geom(
                body,
                name=f"token_{i}_picture",
                type="mesh",
                mesh="category_picture_mesh",
                material=f"category_{CATEGORY_PICTURES[i]}_material",
                pos="0 0 .01801",
                contype=0,
                conaffinity=0,
                mass=0,
            )
    if rules.covers:
        for i, (x, y) in enumerate(positions(cfg)[:3]):
            ET.SubElement(asset, "material", name=f"covered_{i}_material", rgba="1 0 0 1")
            body = ET.SubElement(board, "body", name=f"covered_{i}", pos=f"{x} {y} .012")
            _geom(body, name=f"covered_{i}_geom", type="box", size=".010 .010 .008", material=f"covered_{i}_material")
    # Visual demonstration cues have no collision geometry and are stored in mocap state.
    for i, rgba in enumerate(RGBA):
        body = ET.SubElement(world, "body", name=f"cue_{i}", mocap="true", pos=f"-2 {i * 0.1} -2")
        _geom(body, type="box", size=".022 .022 .022", rgba=" ".join(map(str, rgba)), contype=0, conaffinity=0)
    if rules.glyphs and not equation:
        for i in range(7):
            body = ET.SubElement(world, "body", name=f"equation_clue_{i}", pos=f".72 {0.135 - i * 0.045} .756")
            _geom(body, type="box", size=".018 .018 .002", rgba=".12 .17 .2 1", contype=0, conaffinity=0)
            _symbol(asset, body, f"clue_{i}", 0.0024)
    root.remove(root.find("keyframe"))
    keyframe = ET.SubElement(root, "keyframe")
    object_q = " ".join(f"{x} {y} .768 1 0 0 0" for x, y in supply)
    arms = "0 1.047 1.047 0 0 0 0 0 0 1.047 1.047 0 0 0 0 0"
    ET.SubElement(
        keyframe, "key", name="home", qpos=f"{object_q} {arms}", ctrl="0 1.047 1.047 0 0 0 0 1.047 1.047 0 0 0 0"
    )
    ET.indent(root)
    return ET.tostring(root, encoding="unicode") + "\n"


if __name__ == "__main__":
    from .rules import RULES

    for index in range(len(RULES)):
        cfg = PuzzleCfg(rule_index=index)
        xml_path(cfg).write_text(build_scene_xml(cfg))
