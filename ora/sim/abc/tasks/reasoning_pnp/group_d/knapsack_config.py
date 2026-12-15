"""Deterministic, validated Knapsack diversification independent of seed sampling."""

from __future__ import annotations

from itertools import combinations
from typing import Annotated, Any, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ora.sim.abc.tasks.reasoning_pnp.group_d.common import (
    REGION_MAX_TILT_RAD,
    SUPPLY_BOUNDS,
    WIDE_ITEM_PALETTE,
    looks_alike,
    rotated_half,
)


class ItemConfiguration(BaseModel):
    """One item's disclosed attributes, prompt rank and exact initial planar pose."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    weight: Annotated[int, Field(strict=True, ge=1, le=5)]
    score: Annotated[int, Field(strict=True, ge=1, le=9)]
    color: str
    prompt_rank: Annotated[int, Field(strict=True, ge=1, le=6)]
    supply_x: Annotated[float, Field(ge=0.40, le=0.65)]
    supply_y: Annotated[float, Field(ge=-0.42, le=0.42)]
    supply_yaw_deg: Annotated[float, Field(ge=-180, le=180)]


class KnapsackConfiguration(BaseModel):
    """Complete explicit configuration; invalid dependencies raise instead of resampling."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    items: Annotated[tuple[ItemConfiguration, ...], Field(min_length=6, max_length=6)]
    capacity: Annotated[int, Field(strict=True, ge=5, le=9)]
    region_half_x_mm: Annotated[int, Field(strict=True, ge=105, le=125)]
    region_half_y_mm: Annotated[int, Field(strict=True, ge=62, le=90)]
    region_center_x: float
    region_center_y: float
    region_yaw_deg: float

    @property
    def region_half(self) -> tuple[float, float]:
        return self.region_half_x_mm / 1000, self.region_half_y_mm / 1000

    @model_validator(mode="after")
    def valid_combination(self) -> Self:
        from ora.sim.abc.tasks.reasoning_pnp.group_d.task_061_knapsack import _optimum_and_subsets

        colors = [item.color for item in self.items]
        if any(color not in WIDE_ITEM_PALETTE for color in colors):
            raise ValueError(f"Item colors must come from {WIDE_ITEM_PALETTE}")
        if len(set(colors)) != 6 or any(looks_alike(a, b) for a, b in combinations(colors, 2)):
            raise ValueError("Six item colors must be distinct and contain no look-alike pair")
        if sorted(item.prompt_rank for item in self.items) != list(range(1, 7)):
            raise ValueError("Prompt ranks must be a permutation of 1 through 6")
        _, subsets = _optimum_and_subsets(
            tuple(item.weight for item in self.items), tuple(item.score for item in self.items), self.capacity
        )
        if not subsets[0] or len(subsets[0]) > 4:
            raise ValueError(
                "The first enumerated optimal subset must contain 1–4 items, as in the native problem pool"
            )
        bounds = region_bounds(self.region_half, self.region_yaw_deg)
        if not bounds["x"][0] - 1e-12 <= self.region_center_x <= bounds["x"][1] + 1e-12:
            raise ValueError(f"Region centre x must be within {bounds['x']} m for this size and yaw")
        if not bounds["y"][0] - 1e-12 <= self.region_center_y <= bounds["y"][1] + 1e-12:
            raise ValueError(f"Region centre y must be within {bounds['y']} m for this size and yaw")
        return self


def region_bounds(half: tuple[float, float], yaw_deg: float) -> dict[str, Any]:
    """Exact pose domain used by the native along-x/tilted-quarter-turn sampler."""
    xmin, xmax, _, ymax = SUPPLY_BOUNDS
    tilts = [
        t
        for t in np.linspace(0.0, REGION_MAX_TILT_RAD, 41)
        if rotated_half(half, np.pi / 2 + t)[0] <= (xmax - xmin) / 2
    ]
    max_tilt_deg = float(np.rad2deg(tilts[-1]))
    if yaw_deg == 0:
        bx = half[0]
        y_bounds = (0.14, 0.21)
    else:
        if not 90 - max_tilt_deg - 1e-12 <= yaw_deg <= 90 + max_tilt_deg + 1e-12:
            raise ValueError(f"Region yaw must be 0 or within {90 - max_tilt_deg:g}–{90 + max_tilt_deg:g} degrees")
        bx, by = rotated_half(half, np.deg2rad(yaw_deg))
        y_bounds = (0.14 - half[1] + by, ymax - by)
    return {"x": (xmin + bx, xmax - bx), "y": y_bounds, "quarter_turn_deg": (90 - max_tilt_deg, 90 + max_tilt_deg)}


def configuration_catalogue() -> dict[str, Any]:
    """Return complete finite option sets and the native default for clients."""
    from ora.sim.abc.tasks.reasoning_pnp.group_d import task_061_knapsack as task

    inst = task.instance(0)
    config = {
        "capacity": task._CAPACITY,
        "region_half_x_mm": 120,
        "region_half_y_mm": 90,
        "region_center_x": task._REGION_CENTER[0],
        "region_center_y": task._REGION_CENTER[1],
        "region_yaw_deg": 0,
        "items": [
            {
                "weight": task._WEIGHTS[k],
                "score": task._SCORES[k],
                "color": inst.goal["object_colors"][joint],
                "prompt_rank": k + 1,
                "supply_x": task._SUPPLY_XY[k][0],
                "supply_y": task._SUPPLY_XY[k][1],
                "supply_yaw_deg": 0,
            }
            for k, joint in enumerate(task.CUBE_JOINTS)
        ],
    }
    return {
        "default": KnapsackConfiguration.model_validate(config).model_dump(mode="json"),
        "colors": list(WIDE_ITEM_PALETTE),
        "weights": list(range(1, 6)),
        "scores": list(range(1, 10)),
        "capacities": list(range(5, 10)),
        "prompt_ranks": list(range(1, 7)),
        "region_half_x_mm": list(range(105, 126)),
        "region_half_y_mm": list(range(62, 91)),
        "problems": [{"weights": list(w), "scores": list(s), "capacity": c} for w, s, c in task._PROBLEMS],
        "schema": KnapsackConfiguration.model_json_schema(),
    }
