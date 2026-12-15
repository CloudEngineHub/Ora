"""Build scene variants from the shared bimanual YAM model.

Task layouts replace the object pool, visual markers and home keyframe.
The template supplies the robot joints, cameras, table and controls.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from ora.sim.abc.tasks.reasoning_pnp._common import TABLE_TOP_Z

_SMS_SCENE = Path(__file__).resolve().parents[1] / "models" / "yam_stack_mixed_shapes_scene.xml"

_PIECES_ANCHOR = "<!-- ==================== STACK MIXED SHAPES PIECES"
_LEFT_ARM_ANCHOR = "<!-- ==================== LEFT ARM"
_WORLDBODY_CLOSE = "</worldbody>"
_EQUALITY_OPEN = "<equality>"
_ACTUATOR_CLOSE = "</actuator>"

# Arm home joints: 6 joints + 2 fingers per arm (fingers closed at home).
_ARM_HOME_QPOS = "0 1.047 1.047 0 0 0 0 0  0 1.047 1.047 0 0 0 0 0"
_ARM_HOME_CTRL = "0 1.047 1.047 0 0 0 0  0 1.047 1.047 0 0 0 0"

# Half-thickness of the four border bars that draw a region outline.
REGION_BORDER_HALF_M = 0.004

# Marker plane sits a hair above the table so it reads on the top camera without
# contacting the cubes (visual group 2, no collision).
_MARKER_Z = TABLE_TOP_Z + 0.001


@dataclass(frozen=True)
class CubeSpec:
    """A free-jointed cube in the object pool."""

    name: str
    half: float
    mass: float
    rgba: tuple[float, float, float, float]
    home_xy: tuple[float, float]


@dataclass(frozen=True)
class BarSpec:
    """A free-jointed rectangular bar (box) in the object pool."""

    name: str
    half: tuple[float, float, float]
    mass: float
    rgba: tuple[float, float, float, float]
    home_xy: tuple[float, float]
    home_yaw: float = 0.0


@dataclass(frozen=True)
class RegionSpec:
    """A static open rectangular region drawn as a border outline."""

    name: str
    rect: tuple[float, float, float, float]  # x_lo, x_hi, y_lo, y_hi
    rgba: tuple[float, float, float, float]


@dataclass(frozen=True)
class MarkSpec:
    """A static placement mark drawn as a disc or rectangular cell."""

    name: str
    xy: tuple[float, float]
    radius: float
    rgba: tuple[float, float, float, float]
    half_xy: tuple[float, float] | None = None


def _rgba(rgba: tuple[float, float, float, float]) -> str:
    return " ".join(f"{v:.4f}" for v in rgba)


def _load_skeleton() -> tuple[str, str, str]:
    """Return ``(head, arms, tail)`` fragments of the shared YAM skeleton."""

    text = _SMS_SCENE.read_text()
    i_pieces = text.index(_PIECES_ANCHOR)
    i_left = text.index(_LEFT_ARM_ANCHOR)
    i_wb_close = text.index(_WORLDBODY_CLOSE, i_left)
    i_eq = text.index(_EQUALITY_OPEN)
    i_act_close = text.index(_ACTUATOR_CLOSE) + len(_ACTUATOR_CLOSE)

    head = text[:i_pieces]  # through the end of the worldbody prefix (table etc.)
    arms = text[i_left : i_wb_close + len(_WORLDBODY_CLOSE)]  # both arms + </worldbody>
    tail = text[i_eq:i_act_close]  # <equality>..</equality> + <actuator>..</actuator>
    return head, arms, tail


TEXTURE_PATTERNS = (
    ("checker", 'builtin="checker" rgb1="1 1 1" rgb2="0.55 0.55 0.55"'),
    ("speckled", 'builtin="flat" rgb1="1 1 1" mark="random" random="0.18" markrgb="0.55 0.55 0.55"'),
    ("crosshatch", 'builtin="flat" rgb1="1 1 1" mark="cross" markrgb="0.55 0.55 0.55"'),
    ("gradient", 'builtin="gradient" rgb1="1 1 1" rgb2="0.55 0.55 0.55"'),
    ("flat", 'builtin="flat" rgb1="1 1 1"'),
    ("bordered", 'builtin="flat" rgb1="1 1 1" mark="edge" markrgb="0.55 0.55 0.55"'),
    ("checker_cross", 'builtin="checker" rgb1="1 1 1" rgb2="0.7 0.7 0.7" mark="cross" markrgb="0.4 0.4 0.4"'),
    (
        "checker_speckled",
        'builtin="checker" rgb1="1 1 1" rgb2="0.7 0.7 0.7" mark="random" random="0.18" markrgb="0.4 0.4 0.4"',
    ),
    ("gradient_grid", 'builtin="gradient" rgb1="1 1 1" rgb2="0.7 0.7 0.7" mark="cross" markrgb="0.4 0.4 0.4"'),
    (
        "gradient_speckled",
        'builtin="gradient" rgb1="1 1 1" rgb2="0.7 0.7 0.7" mark="random" random="0.18" markrgb="0.4 0.4 0.4"',
    ),
)

TEXTURE_NAMES = tuple(name for name, _ in TEXTURE_PATTERNS)


def render_texture_assets(prefix: str, half: tuple[float, float, float]) -> str:
    """Emit color-preserving luminance textures and a visual-only UV cube."""
    out = "".join(
        f'    <texture name="{prefix}_{name}" type="2d" width="16" height="16" {attrs}/>\n'
        for name, attrs in TEXTURE_PATTERNS
    )
    # Separate vertices per face preserve UV seams. Each quad is outward-facing.
    quads = (
        ((1, -1, -1), (1, 1, -1), (1, 1, 1), (1, -1, 1)),
        ((-1, 1, -1), (-1, -1, -1), (-1, -1, 1), (-1, 1, 1)),
        ((1, 1, -1), (-1, 1, -1), (-1, 1, 1), (1, 1, 1)),
        ((-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1)),
        ((-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)),
        ((-1, 1, -1), (1, 1, -1), (1, -1, -1), (-1, -1, -1)),
    )
    vertices = " ".join(
        f"{value * half[axis]:.8f}" for quad in quads for vertex in quad for axis, value in enumerate(vertex)
    )
    faces = " ".join(str(4 * face + index) for face in range(6) for index in (0, 1, 2, 0, 2, 3))
    uv = " ".join(["0 0 4 0 4 4 0 4"] * 6)
    out += f'    <mesh name="{prefix}_textured_cube" vertex="{vertices}" face="{faces}" texcoord="{uv}"/>\n'
    return out


def render_cube_material(stem: str, idx: int, rgba: tuple[float, float, float, float]) -> str:
    texture = ' texture="s30c_balance_flat" texuniform="false"' if stem == "balance" else ""
    return f'    <material name="{_cube_mat(stem, idx)}" rgba="{_rgba(rgba)}"{texture}/>'


def _cube_mat(stem: str, idx: int) -> str:
    return f"s30c_{stem}_m{idx}"


def render_cube_body(stem: str, idx: int, cube: CubeSpec) -> str:
    h = cube.half
    x, y = cube.home_xy
    z = TABLE_TOP_Z + h + 0.002
    mat = _cube_mat(stem, idx)
    visual = (
        'type="mesh" mesh="s30c_balance_textured_cube"'
        if stem == "balance"
        else f'type="box" size="{h:.4f} {h:.4f} {h:.4f}"'
    )
    return (
        f'    <body name="{cube.name}" pos="{x:.4f} {y:.4f} {z:.4f}">\n'
        f'      <freejoint name="{cube.name}_joint"/>\n'
        f'      <geom name="{cube.name}_vis" {visual} '
        f'class="sms_block" material="{mat}"/>\n'
        f'      <geom name="{cube.name}_col" type="box" size="{h:.4f} {h:.4f} {h:.4f}" '
        f'class="sms_block_col" mass="{cube.mass:.4f}"/>\n'
        f"    </body>"
    )


def render_bar_body(stem: str, idx: int, bar: BarSpec) -> str:
    hx, hy, hz = bar.half
    x, y = bar.home_xy
    z = TABLE_TOP_Z + hz + 0.002
    cy = math.cos(bar.home_yaw / 2.0)
    sz = math.sin(bar.home_yaw / 2.0)
    mat = _cube_mat(stem, idx)
    return (
        f'    <body name="{bar.name}" pos="{x:.4f} {y:.4f} {z:.4f}" quat="{cy:.6f} 0 0 {sz:.6f}">\n'
        f'      <freejoint name="{bar.name}_joint"/>\n'
        f'      <geom name="{bar.name}_vis" type="box" size="{hx:.4f} {hy:.4f} {hz:.4f}" '
        f'class="sms_block" material="{mat}"/>\n'
        f'      <geom name="{bar.name}_col" type="box" size="{hx:.4f} {hy:.4f} {hz:.4f}" '
        f'class="sms_block_col" mass="{bar.mass:.4f}"/>\n'
        f"    </body>"
    )


def render_region_outline(region: RegionSpec) -> str:
    """Four thin visual border bars tracing an open rectangular region."""

    x_lo, x_hi, y_lo, y_hi = region.rect
    cx, cy = (x_lo + x_hi) / 2.0, (y_lo + y_hi) / 2.0
    hx, hy = (x_hi - x_lo) / 2.0, (y_hi - y_lo) / 2.0
    t = REGION_BORDER_HALF_M
    rgba = _rgba(region.rgba)
    common = f'type="box" contype="0" conaffinity="0" group="2" material="s30c_region_mat" rgba="{rgba}"'
    bars = [
        (cx, y_hi, hx + t, t),
        (cx, y_lo, hx + t, t),
        (x_lo, cy, t, hy + t),
        (x_hi, cy, t, hy + t),
    ]
    out = []
    for k, (bx, by, bhx, bhy) in enumerate(bars):
        out.append(
            f'    <body name="{region.name}_b{k}" pos="{bx:.4f} {by:.4f} {_MARKER_Z:.4f}">\n'
            f'      <geom name="{region.name}_b{k}" '
            f'size="{bhx:.4f} {bhy:.4f} 0.0008" {common}/>\n'
            f"    </body>"
        )
    return "\n".join(out)


def render_mark(mark: MarkSpec) -> str:
    x, y = mark.xy
    shape = (
        f'type="cylinder" size="{mark.radius:.4f} 0.0008"'
        if mark.half_xy is None
        else f'type="box" size="{mark.half_xy[0]:.4f} {mark.half_xy[1]:.4f} 0.0008"'
    )
    return (
        f'    <body name="{mark.name}" pos="{x:.4f} {y:.4f} {_MARKER_Z:.4f}">\n'
        f'      <geom name="{mark.name}" {shape} contype="0" conaffinity="0" group="2" '
        f'material="s30c_mark_mat" rgba="{_rgba(mark.rgba)}"/>\n'
        f"    </body>"
    )


def build_scene_xml(
    *,
    stem: str,
    model_name: str,
    cube_materials: list[str],
    object_bodies: list[str],
    region_xml: list[str],
    object_home_qpos: list[str],
) -> str:
    """Assemble a complete MJCF scene string for a group task.

    Args:
        stem: Scene stem (``yam_reasoning_pnp_c_<stem>_scene.xml``).
        model_name: MuJoCo model name.
        cube_materials: Per-object ``<material>`` lines (recoloured at reset).
        object_bodies: Free-jointed object ``<body>`` blocks (declaration order
            must match ``object_home_qpos``).
        region_xml: Static region/mark visual ``<geom>`` lines.
        object_home_qpos: Per-object ``"x y z w x y z"`` home qpos strings, in the
            same order as ``object_bodies``.

    Returns:
        The full scene XML.
    """

    head, arms, tail = _load_skeleton()

    extra_materials = (
        '    <material name="s30c_region_mat" rgba="0.15 0.15 0.18 1"/>\n'
        '    <material name="s30c_mark_mat" rgba="0.55 0.55 0.60 1"/>\n' + "\n".join(cube_materials) + "\n"
    )
    head = head.replace("</asset>", extra_materials + "  </asset>", 1)
    head = head.replace('<mujoco model="yam_stack_mixed_shapes">', f'<mujoco model="{model_name}">', 1)

    objects_block = "\n".join([*region_xml, *object_bodies])

    obj_qpos = "\n            ".join(object_home_qpos)
    keyframe = (
        "  <keyframe>\n"
        f'    <key name="home"\n'
        f'      qpos="{obj_qpos}\n'
        f'            {_ARM_HOME_QPOS}"\n'
        f'      ctrl="{_ARM_HOME_CTRL}"/>\n'
        "  </keyframe>\n"
    )

    return (
        head
        + "    <!-- ==================== REASONING_PNP_C OBJECTS + REGIONS ==================== -->\n"
        + objects_block
        + "\n\n"
        + "    "
        + arms
        + "\n\n"
        + "  "
        + tail
        + "\n\n"
        + keyframe
        + "</mujoco>\n"
    )
