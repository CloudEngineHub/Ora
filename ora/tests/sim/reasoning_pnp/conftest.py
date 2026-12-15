"""Mark tests that require the i2rt_yam meshes and a native MuJoCo scene."""

from __future__ import annotations

from pathlib import Path

import pytest

_TEST_ROOT = Path(__file__).parent


def pytest_collection_modifyitems(items):
    for item in items:
        if _TEST_ROOT in item.path.parents:
            item.add_marker(pytest.mark.reasoning_pnp)
