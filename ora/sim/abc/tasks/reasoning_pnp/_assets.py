"""Single source of truth for the reasoning-scene asset paths.

Every reasoning_pnp / stack scene XML lives in ``ora/sim/abc/tasks/reasoning_pnp/models/``
and references the shared YAM arm + piece meshes that ship inside the pinned
``abc_sim`` submodule under ``abc_sim/models/assets/``. MuJoCo resolves a scene's
``meshdir``/``texturedir`` relative to the XML file, so the path is the fixed
repo-relative hop from ``models/`` up to the submodule's asset directory.

Scene builders that emit their own ``<compiler>`` line (e.g. ``reasoning_pnp_b``) take
the directory and the full tag from here; builders that splice the canonical
``yam_stack_mixed_shapes_scene.xml`` template inherit the same value from it. Keep
this constant equal to the ``meshdir`` baked into the committed scenes.
"""

from __future__ import annotations

# From ``ora/sim/abc/tasks/reasoning_pnp/models/<scene>.xml`` up to
# ``ora/`` (models -> reasoning_pnp -> tasks -> abc -> sim) then into the submodule.
ASSET_DIR = "../../../../../external/abc-rigor/abc_sim/models/assets"


def compiler_tag(angle: str = "radian") -> str:
    """Return the ``<compiler>`` MJCF line pointing mesh/texture dirs at the assets."""

    return f'  <compiler angle="{angle}" meshdir="{ASSET_DIR}" texturedir="{ASSET_DIR}"/>'


__all__ = ["ASSET_DIR", "compiler_tag"]
