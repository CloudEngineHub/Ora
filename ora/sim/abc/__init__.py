"""ABC simulator integration for bimanual YAM evaluation and replay."""

import os

if "DISPLAY" not in os.environ:
    os.environ.setdefault("MUJOCO_GL", "egl")
