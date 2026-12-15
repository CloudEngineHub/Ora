"""Assemble native sorting-task MJCF from block, region and slot specifications.

Movable blocks precede both arms in the keyframe to match the model's joint order.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

from ora.sim.abc.tasks.reasoning_pnp.group_b import common as C
from ora.sim.abc.tasks.reasoning_pnp.group_b.scene_template import TABLE_TOP_Z, build_scene

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


def assemble_scene(
    *,
    model_name: str,
    pieces: Sequence[C.BlockSpec],
    home_xy: Mapping[str, tuple[float, float]],
    materials: Mapping[str, tuple[float, float, float, float]],
    regions: Sequence[C.RegionSpec] = (),
    row_slots: Sequence[C.RowSlotSpec] = (),
) -> str:
    """Build the full MJCF string for one group-B task.

    Args:
        model_name: ``<mujoco model>`` name.
        pieces: Movable blocks (declaration order fixes the ``qpos`` layout).
        home_xy: ``joint -> (x, y)`` resting pickup start for each block; the
            resting ``z`` is derived from the block's half-height.
        materials: ``name -> rgba`` for every material referenced by pieces,
            regions, and row slots.
        regions: Flat sorting-region markers (optional).
        row_slots: Ordered row destination markers (optional).

    Returns:
        A complete MJCF document string.
    """

    mesh_assets = "\n".join(x for x in (C.mesh_asset_xml(p) for p in pieces) if x)
    extra_assets = C.material_asset_xml(materials)
    if mesh_assets:
        extra_assets = extra_assets + "\n" + mesh_assets

    object_fragments: list[str] = []
    for region in regions:
        object_fragments.append(C.region_marker_xml(region))
    for slot in row_slots:
        object_fragments.append(C.row_slot_xml(slot))

    qpos_parts: list[str] = []
    for piece in pieces:
        if piece.joint not in home_xy:
            raise ValueError(f"home_xy missing pose for {piece.joint!r}")
        x, y = home_xy[piece.joint]
        z = TABLE_TOP_Z + piece.half_extents[2]
        object_fragments.append(C.block_body_xml(piece, (x, y, z)))
        qpos_parts.append(f"{x:.6g} {y:.6g} {z:.6g} 1 0 0 0")

    return build_scene(
        model_name=model_name,
        extra_assets=extra_assets,
        objects_xml="\n".join(object_fragments),
        object_home_qpos=" ".join(qpos_parts),
    )
