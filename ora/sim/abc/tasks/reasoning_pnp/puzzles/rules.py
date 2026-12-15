"""Seeded symbolic instances and independent move rules for nine tabletop adaptations."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from typing import Any, ClassVar

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

COLORS = ("red", "green", "blue", "yellow", "purple", "orange")
RGBA = (
    (0.85, 0.12, 0.12, 1),
    (0.12, 0.7, 0.25, 1),
    (0.1, 0.4, 0.9, 1),
    (0.95, 0.8, 0.1, 1),
    (0.65, 0.2, 0.85, 1),
    (0.95, 0.4, 0.08, 1),
)
OPS = {10: "+", 11: "-", 12: "×", 13: "÷"}


def arithmetic(a: int, op: int, b: int) -> int | None:
    if op == 10:
        return a + b
    if op == 11:
        return a - b if a >= b else None
    if op == 12:
        return a * b
    if op == 13:
        return a // b if b != 0 and a % b == 0 else None
    raise ValueError(f"Unknown operator {op}")


@dataclass(frozen=True)
class Episode:
    values: tuple[int, ...]
    goals: tuple[int, ...]
    params: tuple[int, ...]
    prompt: str


class Rules:
    slug: ClassVar[str]
    title: ClassVar[str]
    count: ClassVar[int]
    targets: ClassVar[tuple[int, ...]]
    glyphs = False
    covers = False
    preview = False
    semantic_objects = False
    placement_scoring = False
    ordered_events = False

    def sample(self, seed: int) -> Episode:
        raise NotImplementedError

    def accepts(self, episode: Episode, history: tuple[tuple[int, int], ...], token: int, target: int) -> bool:
        raise NotImplementedError

    def complete(self, episode: Episode, history: tuple[tuple[int, int], ...]) -> bool:
        return len(history) == len(episode.goals)

    def available(self, history: tuple[tuple[int, int], ...]) -> tuple[int, ...]:
        used = {token for token, _ in history}
        return tuple(i for i in range(self.count) if i not in used)

    def valid_history(self, episode: Episode, history: tuple[tuple[int, int], ...]) -> bool:
        """Independently validate event order, object availability, and pad occupancy."""
        if len(history) > len(episode.goals):
            return False
        occupied = {}
        for index, (token, target) in enumerate(history):
            prefix = history[:index]
            if (
                token not in self.available(prefix)
                or target not in self.targets
                or target in occupied.values()
                or not self.accepts(episode, prefix, token, target)
            ):
                return False
            occupied[token] = target
        return True

    def supply_tokens(self, episode: Episode) -> tuple[int, ...]:
        """Objects that must remain in supply throughout scoring."""
        return ()

    def counted_tokens(self, episode: Episode) -> tuple[int, ...]:
        """Return objects included in physical count confirmations."""
        return ()

    def confirmation_zone(self, episode: Episode, target: int) -> tuple[int, ...]:
        """Return the zone whose physical inventory this placement confirms."""
        return ()


class MaximizeNumber(Rules):
    slug, title, count, targets = "maximize_number", "Arrange the Largest Number", 4, (0, 1, 2, 3)
    glyphs = True
    placement_scoring = True

    def sample(self, seed):
        values = tuple(int(v) for v in np.random.default_rng(seed).integers(0, 10, self.count))
        return Episode(
            values,
            tuple(sorted(values, reverse=True)),
            (),
            "Use all four digit blocks to make the largest four-digit number. "
            "Slots read 1 to 4. Place in any order and release each block.",
        )

    def accepts(self, episode, history, token, target):
        return target in self.targets

    def complete(self, episode, history):
        return (
            len(history) == self.count
            and self.valid_history(episode, history)
            and all(episode.values[token] == episode.goals[target] for token, target in history)
        )


class EquationCompletion(Rules):
    slug, title, count, targets = "equation_completion", "Complete the Equation", 8, (0,)
    glyphs = True
    placement_scoring = True

    def sample(self, seed):
        rng = np.random.default_rng(seed)
        valid = [
            (a, op, b)
            for a in range(1, 10)
            for op in OPS
            for b in range(1, 10)
            if (result := arithmetic(a, op, b)) is not None and result < 10
        ]
        a, op, b = valid[int(rng.integers(len(valid)))]
        result = arithmetic(a, op, b)
        operator_missing = bool(seed % 2)
        if operator_missing:
            digits = rng.choice(10, size=4, replace=False)
        else:
            digits = [a, *rng.choice([v for v in range(10) if v != a], size=3, replace=False)]
        values = tuple(int(v) for v in rng.permutation([*OPS, *digits]))
        return Episode(
            values,
            (0,),
            (a, op, b, result, int(operator_missing)),
            "Complete the equation shown on the table. Choose a number or operator block that makes the equation "
            "correct, then place and release it on the empty pad. Move only the chosen block and handle it gently.",
        )

    def accepts(self, episode, history, token, target):
        a, op, b, result, missing = episode.params
        value = episode.values[token]
        if missing:
            return value in OPS and arithmetic(a, value, b) == result
        return value < 10 and arithmetic(value, op, b) == result


class OrderedPlacement(Rules):
    slug, title, count, targets = "language_ordered_placement", "Arrange Colors by Language", 3, (0, 1, 2)

    def sample(self, seed):
        rng = np.random.default_rng(seed)
        values = tuple(int(v) for v in rng.choice(6, 3, replace=False))
        goals = tuple(int(v) for v in rng.permutation(values))
        return Episode(
            values,
            goals,
            (),
            f"Fill slots 1, 2, 3 with {', '.join(COLORS[v] for v in goals)}, respectively. "
            "Place in any order. Release all blocks.",
        )

    def accepts(self, episode, history, token, target):
        return episode.values[token] == episode.goals[target]


class CategorySort(Rules):
    slug, title, count, targets = "language_category_sort", "Sort Objects by Category", 6, tuple(range(6))
    semantic_objects = True
    categories = ("fruit (apple and pear)", "tableware (cup and bowl)", "tools (hammer and wrench)")

    def sample(self, seed):
        rng = np.random.default_rng(seed)
        values = tuple(range(6))
        mapping = tuple(int(v) for v in rng.permutation(3))
        goals = tuple(category for category in mapping for _ in range(2))
        prompt = "; ".join(
            f"zone {i + 1} (pads {2 * i + 1}–{2 * i + 2}): {self.categories[c]}" for i, c in enumerate(mapping)
        )
        return Episode(
            values,
            goals,
            (),
            f"Sort the six picture blocks by the objects shown on their top faces: {prompt}. "
            "Each zone has two pads. Use either pad, leave no objects out, and release all blocks.",
        )

    def accepts(self, episode, history, token, target):
        return episode.values[token] // 2 == episode.goals[target]


class CountAndPlace(Rules):
    slug, title, count, targets = "count_and_place", "Count and Confirm", 6, (0, 1, 2, 3, 4, 5, 6, 7)

    def sample(self, seed):
        first = 1 + seed % 3
        return Episode(
            (2, 2, 2, 2, 8, 8),
            (0,) * 6,
            (first,),
            f"Place exactly {first} blue blocks in zone A (pads 1–3), then a black confirmation block "
            f"on CONFIRM A (pad 7). Next place exactly {4 - first} blue blocks in zone B (pads 4–6), "
            "then the other black block on CONFIRM B (pad 8). Release each block. "
            "Keep confirmed blocks on their recorded pads; you may regrasp them to refine placement.",
        )

    def accepts(self, episode, history, token, target):
        first = episode.params[0]
        stage = len(history)
        if stage < first:
            return token < 4 and target in (0, 1, 2)
        if stage == first:
            return token >= 4 and target == 6
        if stage < 5:
            return token < 4 and target in (3, 4, 5)
        return token >= 4 and target == 7

    def counted_tokens(self, episode):
        return tuple(range(4))

    def confirmation_zone(self, episode, target):
        return (0, 1, 2) if target == 6 else (3, 4, 5) if target == 7 else ()


class MatchDiscardedSet(Rules):
    slug, title, count, targets = "match_discarded_set", "Match the Query Set", 6, (0, 1, 2)
    glyphs = True

    def sample(self, seed):
        rng = np.random.default_rng(seed)
        query = int(rng.integers(1, 10))
        others = rng.choice([v for v in range(10) if v != query], 3, replace=False)
        values = tuple(int(v) for v in rng.permutation([query] * 3 + list(others)))
        return Episode(
            values,
            (query,) * 3,
            (query,),
            f"The query tile shows {query}. Collect its three matching tiles on the three pads. "
            "Leave every distractor in the supply. Release all matching tiles.",
        )

    def accepts(self, episode, history, token, target):
        return episode.values[token] == episode.params[0]

    def supply_tokens(self, episode):
        return tuple(i for i, value in enumerate(episode.values) if value != episode.params[0])


class PairTransfer(Rules):
    slug, title, count, targets = "language_pair_transfer", "Transfer by Language", 3, (0, 1, 2)
    ordered_events = True

    def sample(self, seed):
        rng = np.random.default_rng(seed)
        values = tuple(int(v) for v in rng.choice(6, 3, replace=False))
        order = tuple(int(v) for v in rng.permutation(3))
        destinations = tuple(int(v) for v in rng.permutation(3))
        goals = tuple(values[i] for i in order)
        prompt = "; then ".join(
            f"move {COLORS[value]} to pad {dest + 1}" for value, dest in zip(goals, destinations, strict=True)
        )
        return Episode(
            values,
            goals,
            destinations,
            f"In this order, {prompt}. Release each token before the next transfer. "
            "This is a token-transfer task; release each token at its destination.",
        )

    def accepts(self, episode, history, token, target):
        index = len(history)
        return episode.values[token] == episode.goals[index] and target == episode.params[index]


class ObserveThenPlace(Rules):
    slug, title, count, targets = "observe_then_place", "Observe Then Place", 5, (0, 1, 2, 3, 4)
    preview = True
    ordered_events = True

    def sample(self, seed):
        rng = np.random.default_rng(seed)
        values = tuple(int(v) for v in rng.choice(6, self.count, replace=False))
        sequence = tuple(int(v) for v in rng.permutation(values))
        return Episode(
            values,
            sequence,
            (),
            "Watch the five color cues presented one at a time above the board. "
            "When the demonstration ends, place the matching blocks into any empty collection pads "
            "in the demonstrated temporal order. The final pad arrangement does not encode the order. "
            "Release each block.",
        )

    def accepts(self, episode, history, token, target):
        return episode.values[token] == episode.goals[len(history)]


class CoverRecall(Rules):
    slug, title, count, targets = "occluded_color_recall", "Cover and Recall Colors", 3, (0, 1, 2, 3, 4, 5)
    covers = True
    ordered_events = True

    def sample(self, seed):
        colors = tuple(int(v) for v in np.random.default_rng(seed).permutation(3))
        return Episode(
            (8, 8, 8),
            (0,) * 6,
            colors,
            "Remember the red, green, and blue blocks at pads 1–3. Cover them with the opaque lids "
            "in pad order 1, 2, 3. Then uncover red, green, blue in that order, placing each lid "
            "onto any empty parking pad (4–6). Do not move the underlying blocks. "
            "Release every lid at its destination.",
        )

    def available(self, history):
        if len(history) < 3:
            return super().available(history)
        revealed = {token for token, _ in history[3:]}
        return tuple(i for i in range(3) if i not in revealed)

    def accepts(self, episode, history, token, target):
        if len(history) < 3:
            return target == len(history)
        covered_cell = dict(history[:3])[token]
        return target in (3, 4, 5) and episode.params[covered_cell] == len(history) - 3


RULES = (
    EquationCompletion,
    MaximizeNumber,
    CountAndPlace,
    CoverRecall,
    ObserveThenPlace,
    MatchDiscardedSet,
    OrderedPlacement,
    CategorySort,
    PairTransfer,
)


class PuzzleCfg(BaseModel):
    """Validated task identity and physical move thresholds."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    module_cls: ClassVar[type]
    numeric_name: ClassVar[str] = "puzzle_configuration"
    schema_version: ClassVar[int] = 3
    rule_index: int = Field(ge=0, lt=9)
    dwell_seconds: float = Field(default=0.35, gt=0)
    position_tolerance: float = Field(default=0.030, gt=0, le=0.036)
    medium_tolerance: float = Field(default=0.015, gt=0)
    fine_tolerance: float = Field(default=0.005, gt=0)
    height_tolerance: float = Field(default=0.005, gt=0)
    max_penetration: float = Field(default=0.001, gt=0, lt=0.005)
    wrong_submission_cost: float = Field(default=0.1, ge=0)
    irrelevant_manipulation_cost: float = Field(default=0.02, ge=0)
    gentle_force_n: float = Field(default=15.0, gt=0)

    @model_validator(mode="after")
    def _validate_precision(self):
        if not self.fine_tolerance < self.medium_tolerance < self.position_tolerance:
            raise ValueError("Puzzle precision thresholds must satisfy fine < medium < position tolerance")
        return self

    def numeric_values(self) -> list[float]:
        """Serialize the complete immutable specification into scene metadata."""
        return [float(self.schema_version), *[float(value) for value in self.model_dump().values()]]

    @classmethod
    def from_model(cls, model: Any) -> "PuzzleCfg":
        """Read and validate the specification compiled into a puzzle scene."""
        values = model.numeric(cls.numeric_name).data
        fields = tuple(cls.model_fields)
        if len(values) != len(fields) + 1 or values[0] != cls.schema_version:
            raise ValueError("Puzzle scene has an incompatible configuration schema")
        return cls.model_validate(dict(zip(fields, values[1:], strict=True)))

    @property
    def fingerprint(self) -> int:
        """Configuration identity stored exactly in a native float64 userdata slot."""
        return int.from_bytes(sha256(self.model_dump_json().encode()).digest()[:6], "big")

    @property
    def rules(self) -> Rules:
        return RULES[self.rule_index]()

    @property
    def name(self) -> str:
        return f"reasoning_pnp_{self.rules.slug}"


@lru_cache(maxsize=512)
def episode_for(rule_index: int, seed: int) -> Episode:
    return RULES[rule_index]().sample(seed)
