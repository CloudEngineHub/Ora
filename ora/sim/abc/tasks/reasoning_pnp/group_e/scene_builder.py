"""Build scene variants from the shared bimanual YAM model.

Task layouts replace the object pool, visual markers and home keyframe.
The template supplies the robot joints, cameras, table and controls.
"""

from __future__ import annotations

from pathlib import Path

from ora.sim.abc.tasks.reasoning_pnp.group_e.common import COLORS, SceneDef, z_on_table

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
    return text[:i_obj], text[i_arm:i_kf]


def _material_for(box) -> str:
    return f"s30e_{box.color}" if box.color else f"{box.name}_mat"


def _materials_block(scene: SceneDef) -> str:
    out = ""
    for color in sorted({b.color for b in scene.boxes if b.color}):
        r, g, b, a = COLORS[color]
        out += f'    <material name="s30e_{color}" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}"/>\n'
    for box in scene.boxes:
        if not box.color:
            r, g, b, a = COLORS["slate"]
            out += f'    <material name="{box.name}_mat" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}"/>\n'
    # Extra decal materials, recolored per seed through ``mat_rgba``.
    for name in scene.materials:
        r, g, b, a = COLORS["slate"]
        out += f'    <material name="{name}" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}"/>\n'
    return out


def _object_body(box) -> str:
    hx, hy, hz = box.half
    x, y = box.nominal
    z = z_on_table(hz)
    mat = _material_for(box)
    lines = [f'    <body name="{box.name}" pos="{x:.4f} {y:.4f} {z:.4f}">']
    if box.joint is not None:
        lines.append(f'      <freejoint name="{box.joint}"/>')
    lines.append(
        f'      <geom name="{box.name}_vis" type="box" size="{hx:.4f} {hy:.4f} {hz:.4f}" '
        f'class="sms_block" material="{mat}"/>'
    )
    lines.append(
        f'      <geom name="{box.name}_col" type="box" size="{hx:.4f} {hy:.4f} {hz:.4f}" '
        f'class="sms_block_col" mass="{box.mass:.4f}"/>'
    )
    lines.append("    </body>")
    return "\n".join(lines) + "\n"


def _objects_block(scene: SceneDef) -> str:
    out = f"    <!-- ==================== REASONING_PNP_E: {scene.stem} ==================== -->\n"
    for box in scene.boxes:
        out += _object_body(box)
    if scene.markers:
        out += "    <!-- markers (visual-only) -->\n" + scene.markers
    return out


def _keyframe_block(scene: SceneDef) -> str:
    obj_q = []
    for box in scene.boxes:
        if box.joint is None:
            continue
        x, y = box.nominal
        z = z_on_table(box.half[2])
        obj_q.append(f"{x:.4f} {y:.4f} {z:.4f} 1 0 0 0")
    qpos = "  ".join(obj_q + [_ARM_Q])
    return (
        "  <keyframe>\n"
        f'    <key name="home"\n'
        f'      qpos="{qpos}"\n'
        f'      ctrl="{_ARM_CTRL}"/>\n'
        "  </keyframe>\n"
        "</mujoco>\n"
    )


def build_scene_xml(scene: SceneDef) -> str:
    preamble, arms = _template_parts()
    preamble = preamble.replace(_MODEL_LINE, f'<mujoco model="{scene.model_name}">')
    preamble = preamble.replace(_MAT_ANCHOR, _MAT_ANCHOR + "\n" + _materials_block(scene))
    return preamble + _objects_block(scene) + "\n" + arms + _keyframe_block(scene)
