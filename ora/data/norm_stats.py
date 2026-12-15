"""Read per-embodiment state and action normalization from a policy checkpoint."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


def _state_stats(emb_data: dict, emb_id: str, path: str) -> dict[str, list[float]]:
    if "state" not in emb_data:
        raise ValueError(
            f"Embodiment {emb_id!r} missing 'state' stats (loaded from {path!r}). "
            f"State-less embodiments must ship a 'state' block with zero-length "
            f"arrays; the adapter contract requires the key to be present."
        )
    state = emb_data["state"]
    lengths = {key: len(value) for key, value in state.items() if isinstance(value, list)}
    if len(set(lengths.values())) > 1:
        raise ValueError(f"Embodiment {emb_id!r}: inconsistent state stat lengths: {lengths}")
    return state


@dataclass(frozen=True)
class EmbodimentNormStats:
    """Norm stats for a single embodiment.

    Attributes:
        action: Dict with stat keys (q01/q99 for quantile, mean/std for zscore).
            Values are lists of length = action dim.
        state: Dict with stat keys. Values are lists of length = state dim.
            Required even for state-less embodiments — producers should ship
            zero-length arrays rather than omit the block so downstream
            adapters can trust the contract.
    """

    action: dict[str, list[float]]
    state: dict[str, list[float]]


class NormStatsRegistry:
    """Registry of per-embodiment normalization statistics.

    Loaded from a JSON file or built programmatically. The adapter uses this
    to look up stats per sample by embodiment_id.
    """

    def __init__(self, entries: dict[str, EmbodimentNormStats] | None = None):
        self._entries: dict[str, EmbodimentNormStats] = entries or {}

    @classmethod
    def from_json(cls, path: str) -> NormStatsRegistry:
        """Load registry from a per-embodiment JSON file.

        Validates that all stat arrays have consistent lengths within each
        embodiment (all action stats same length, all state stats same length).
        """
        with open(path) as f:
            raw = json.load(f)
        return cls._from_dict(raw, path)

    @classmethod
    def _from_dict(cls, raw: dict, source: str) -> NormStatsRegistry:
        entries = {}
        for emb_id, emb_data in raw.items():
            if "action" not in emb_data:
                raise ValueError(f"Embodiment {emb_id!r} missing 'action' stats (loaded from {source!r})")
            action_stats = emb_data["action"]
            state_stats = _state_stats(emb_data, emb_id, source)

            # Validate consistent action stat lengths
            action_lens = {k: len(v) for k, v in action_stats.items() if isinstance(v, list)}
            if len(set(action_lens.values())) > 1:
                raise ValueError(f"Embodiment {emb_id!r}: inconsistent action stat lengths: {action_lens}")

            entries[emb_id] = EmbodimentNormStats(
                action=action_stats,
                state=state_stats,
            )

        logger.info(f"Loaded norm stats for {len(entries)} embodiment(s): {list(entries.keys())}")
        return cls(entries)

    def __contains__(self, embodiment_id: str) -> bool:
        return embodiment_id in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, embodiment_id: str) -> EmbodimentNormStats:
        """Look up stats by embodiment ID. Raises KeyError if not found."""
        if embodiment_id not in self._entries:
            raise KeyError(f"No norm stats for embodiment {embodiment_id!r}. Available: {list(self._entries.keys())}")
        return self._entries[embodiment_id]
