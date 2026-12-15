"""Build scene variants from the shared bimanual YAM model.

Task layouts replace the object pool, visual markers and home keyframe.
The template supplies the robot joints, cameras, table and controls.
"""

from __future__ import annotations

from pathlib import Path

from ora.sim.abc.tasks.reasoning_pnp.group_a import layout
from ora.sim.abc.tasks.reasoning_pnp.group_a.common import COLORS

_MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
_TEMPLATE = _MODELS_DIR / "yam_stack_mixed_shapes_scene.xml"

_OBJ_ANCHOR = "    <!-- ==================== STACK MIXED SHAPES PIECES"
_ARM_ANCHOR = "    <!-- ==================== LEFT ARM"
_KEYFRAME_ANCHOR = "  <keyframe>"
_MODEL_LINE = '<mujoco model="yam_stack_mixed_shapes">'
_MAT_ANCHOR = '    <material name="sms_roof_mat" rgba="0.80 0.30 0.30 1"/>'

_ARM_Q = "0 1.047 1.047 0 0 0 0 0  0 1.047 1.047 0 0 0 0 0"
_ARM_CTRL = "0 1.047 1.047 0 0 0 0  0 1.047 1.047 0 0 0 0"


def _template_parts() -> tuple[str, str]:
    text = _TEMPLATE.read_text()
    i_obj = text.index(_OBJ_ANCHOR)
    i_arm = text.index(_ARM_ANCHOR)
    i_kf = text.index(_KEYFRAME_ANCHOR)
    preamble = text[:i_obj]
    arms = text[i_arm:i_kf]  # left arm .. </worldbody> .. </actuator> (keyframe dropped)
    return preamble, arms


def _material_for(box: layout.Box) -> str:
    return f"s30a_{box.color}" if box.color else f"{box.name}_mat"


def _rotate_texture_assets(scene: layout.SceneDef) -> str:
    """Procedural luminance patterns and a UV-mapped visual cube; collision stays a box."""
    if scene.stem != "rotate":
        return ""
    patterns = (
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
    out = "".join(
        f'    <texture name="s30a_rotate_{name}" type="2d" width="16" height="16" {attrs}/>\n'
        for name, attrs in patterns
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
    half = scene.boxes[0].half
    vertices = " ".join(
        f"{value * half[axis]:.8f}" for quad in quads for vertex in quad for axis, value in enumerate(vertex)
    )
    faces = " ".join(str(4 * face + index) for face in range(6) for index in (0, 1, 2, 0, 2, 3))
    uv = " ".join(["0 0 4 0 4 4 0 4"] * 6)
    out += f'    <mesh name="s30a_rotate_textured_cube" vertex="{vertices}" face="{faces}" texcoord="{uv}"/>\n'
    return out


def _materials_block(scene: layout.SceneDef) -> str:
    out = _rotate_texture_assets(scene)
    out += f'    <material name="s30a_marker" rgba="0.55 0.58 0.62 {scene.marker_opacity:g}"/>\n'
    shared = sorted({b.color for b in scene.boxes if b.color})
    for color in shared:
        r, g, b, a = COLORS[color]
        out += f'    <material name="s30a_{color}" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}"/>\n'
    for box in scene.boxes:
        if not box.color:
            r, g, b, a = COLORS["slate"]
            texture = ' texture="s30a_rotate_checker" texuniform="false"' if scene.stem == "rotate" else ""
            out += f'    <material name="{box.name}_mat" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}"{texture}/>\n'
    for name in scene.materials:
        r, g, b, a = COLORS["slate"]
        out += f'    <material name="{name}" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}"/>\n'
    return out


def _object_body(box: layout.Box, *, textured: bool = False) -> str:
    hx, hy, hz = box.half
    x, y = box.nominal
    z = layout.z_on_table(hz)
    mat = _material_for(box)
    precision = 8
    size = f"{hx:.8f} {hy:.8f} {hz:.8f}" if box.shape == "box" else f"{hx:.8f} {hz:.8f}"
    lines = [f'    <body name="{box.name}" pos="{x:.4f} {y:.4f} {z:.{precision}f}">']
    if box.joint is not None:
        lines.append(f'      <freejoint name="{box.joint}"/>')
    visual_shape = 'type="mesh" mesh="s30a_rotate_textured_cube"' if textured else f'type="{box.shape}" size="{size}"'
    lines.append(f'      <geom name="{box.name}_vis" {visual_shape} class="sms_block" material="{mat}"/>')
    lines.append(
        f'      <geom name="{box.name}_col" type="{box.shape}" size="{size}" '
        f'class="sms_block_col" mass="{box.mass:.4f}"/>'
    )
    lines.append("    </body>")
    return "\n".join(lines) + "\n"


def _objects_block(scene: layout.SceneDef) -> str:
    out = f"    <!-- ==================== REASONING_PNP_A: {scene.stem} ==================== -->\n"
    for box in scene.boxes:
        out += _object_body(box, textured=scene.stem == "rotate")
    if scene.markers:
        out += "    <!-- markers (visual-only) -->\n" + scene.markers
    return out


def _keyframe_block(scene: layout.SceneDef) -> str:
    obj_q = []
    for box in scene.boxes:
        if box.joint is None:
            continue  # welded body: no qpos slot
        x, y = box.nominal
        z = layout.z_on_table(box.half[2])
        precision = 8
        obj_q.append(f"{x:.4f} {y:.4f} {z:.{precision}f} 1 0 0 0")
    qpos = "  ".join(obj_q + [_ARM_Q])
    return (
        "  <keyframe>\n"
        f'    <key name="home"\n'
        f'      qpos="{qpos}"\n'
        f'      ctrl="{_ARM_CTRL}"/>\n'
        "  </keyframe>\n"
        "</mujoco>\n"
    )


def build_scene_xml(scene: layout.SceneDef) -> str:
    preamble, arms = _template_parts()
    preamble = preamble.replace(_MODEL_LINE, f'<mujoco model="{scene.model_name}">')
    preamble = preamble.replace(_MAT_ANCHOR, _MAT_ANCHOR + "\n" + _materials_block(scene))
    return preamble + _objects_block(scene) + "\n" + arms + _keyframe_block(scene)
