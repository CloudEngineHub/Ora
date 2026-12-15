"""Exact configuration contract for the native Measure a Line task."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from ora.sim.abc.tasks.reasoning_pnp.group_d.common import ITEM_PALETTE, SUPPLY_BOUNDS
from ora.sim.abc.tasks.reasoning_pnp.protocol import Region, polygons_overlap


@dataclass(frozen=True)
class Configuration:
    """Resolved scene parameters; positions are metres and supply yaw is degrees.

    Attributes:
        unit_mm: Shared bar length from the task's native millimetre pool.
        units: Requested chain length, one of 3, 4, 5 bars.
        direction: Measuring direction, +1 or -1 along world Y.
        lane_x: Lane centre X in [0.46, 0.60].
        start_y: Start line Y; the complete five-unit lane fits [-0.24, 0.26].
        color: One of the task's native item colors.
        supply: Six exact (x, y, yaw_degrees) reset poses in bar-joint order.
    """

    unit_mm: int
    units: int
    direction: int
    lane_x: float
    start_y: float
    color: str
    supply: tuple[tuple[float, float, float], ...]

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> Configuration:
        """Validate every parameter and geometric dependency without modifying a scene."""
        keys = {"unit_mm", "units", "direction", "lane_x", "start_y", "color", "supply"}
        if not isinstance(value, dict) or set(value) != keys:
            raise ValueError(f"configuration must contain exactly {sorted(keys)}")
        from .task_052_measure_line import _UNIT_CHOICES_MM

        for key, choices in (("unit_mm", _UNIT_CHOICES_MM), ("units", (3, 4, 5)), ("direction", (-1, 1))):
            if type(value[key]) is not int or value[key] not in choices:
                raise ValueError(f"{key} must be one of {choices}")
        if not isinstance(value["color"], str) or value["color"] not in ITEM_PALETTE:
            raise ValueError(f"color must be one of {ITEM_PALETTE}")
        for key in ("lane_x", "start_y"):
            if isinstance(value[key], bool) or not isinstance(value[key], (int, float)):
                raise ValueError(f"{key} must be a finite number")
        try:
            supply = np.asarray(value["supply"], dtype=np.float64)
            lane_x, start_y = float(value["lane_x"]), float(value["start_y"])
        except (ValueError, TypeError) as exc:
            raise ValueError("supply must contain six numeric [x, y, yaw_degrees] poses") from exc
        if supply.shape != (6, 3) or not np.isfinite(supply).all() or not np.isfinite([lane_x, start_y]).all():
            raise ValueError("configuration must have six finite supply poses and finite lane coordinates")
        if not 0.46 <= lane_x <= 0.60:
            raise ValueError("lane_x must be within [0.46, 0.60] metres")
        lane_length = 5 * value["unit_mm"] / 1000
        low = start_y if value["direction"] == 1 else start_y - lane_length
        if low < -0.24 - 1e-12 or low + lane_length > 0.26 + 1e-12:
            raise ValueError("start_y and direction must keep the full five-unit lane within [-0.24, 0.26] metres")
        if np.any(np.abs(supply[:, 2]) > 180):
            raise ValueError("each supply yaw must be within [-180, 180] degrees")
        if np.any(np.ptp(supply[:, :2], axis=0) < 0.10 - 1e-12):
            raise ValueError("supply centres must span at least 0.10 metres in both X and Y")
        half = (value["unit_mm"] / 2000, 0.015)
        lane = Region((lane_x, low + lane_length / 2), (0.030, lane_length / 2)).vertices()
        xmin, xmax, ymin, ymax = SUPPLY_BOUNDS
        footprints = []
        for i, (x, y, yaw) in enumerate(supply):
            vertices = Region((x, y), half, np.deg2rad(yaw)).vertices()
            if np.any(vertices < [xmin - 1e-12, ymin - 1e-12]) or np.any(vertices > [xmax + 1e-12, ymax + 1e-12]):
                raise ValueError(f"supply bar {i + 1} footprint must fit X [0.40, 0.65], Y [-0.42, 0.42] metres")
            if polygons_overlap(vertices, lane, clearance_m=0.005):
                raise ValueError(f"supply bar {i + 1} must clear the full lane by at least 5 mm")
            for j, other in enumerate(footprints):
                if polygons_overlap(vertices, other, clearance_m=0.005):
                    raise ValueError(f"supply bars {j + 1} and {i + 1} must have at least 5 mm footprint clearance")
            footprints.append(vertices)
        return cls(
            value["unit_mm"],
            value["units"],
            value["direction"],
            lane_x,
            start_y,
            value["color"],
            tuple(tuple(float(v) for v in row) for row in supply),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible copy of the exact resolved configuration."""
        result = asdict(self)
        result["supply"] = [list(row) for row in self.supply]
        return result
