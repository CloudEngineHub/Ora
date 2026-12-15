"""Construction palette and scene paths for group A."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

_MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


# Named RGBA colours used across the group's scenes (alpha = 1).
COLORS: dict[str, tuple[float, float, float, float]] = {
    "red": (0.80, 0.20, 0.20, 1.0),
    "green": (0.20, 0.70, 0.32, 1.0),
    "blue": (0.25, 0.45, 0.85, 1.0),
    "amber": (0.90, 0.66, 0.15, 1.0),
    "purple": (0.55, 0.26, 0.70, 1.0),
    "slate": (0.55, 0.58, 0.62, 1.0),
    "cyan": (0.10, 0.80, 0.85, 1.0),
    "orange": (0.95, 0.40, 0.10, 1.0),
    "pink": (0.95, 0.45, 0.70, 1.0),
    "lime": (0.65, 0.85, 0.18, 1.0),
    "navy": (0.12, 0.20, 0.50, 1.0),
}


def scene_path(stem: str) -> Path:
    """Absolute path to a group scene XML (``yam_reasoning_pnp_a_<stem>_scene.xml``)."""

    return _MODELS_DIR / f"yam_reasoning_pnp_a_{stem}_scene.xml"


# Convenience type for seed → serialisable-instance generators.
InstanceGenerator = Callable[[int], "Any"]
