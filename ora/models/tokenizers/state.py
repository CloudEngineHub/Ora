"""State tokenizers: normalized proprioceptive state → prompt string.

The default (``BinningStateTokenizer``) reproduces the PI0.5 convention —
discretize each normalized state dim into one of 256 uniform bins over [-1, 1]
and emit the bin indices as a space-joined string. The adapter splices that
string into the prompt text (it never becomes dedicated vocab).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

import numpy as np
from pydantic import ConfigDict, Field

from ora.utils.class_path import ClassPathDispatchMixin, UnsetClsVar


class StateTokenizerCfg(ClassPathDispatchMixin):
    """Base cfg for state tokenizers.

    Concrete subclasses override the ``tokenizer_cls`` ClassVar with the
    ``StateTokenizer`` they construct. Dispatch is ``cfg.tokenizer_cls(cfg)``
    — no registry, matching the model/dataset cfg pattern.
    """

    model_config = ConfigDict(extra="forbid", strict=True, arbitrary_types_allowed=True, validate_assignment=True)

    tokenizer_cls: ClassVar[type] = UnsetClsVar("tokenizer_cls")  # type: ignore[assignment]


class StateTokenizer(ABC):
    """Turn a normalized state vector into a prompt-splice string.

    Construction takes the cfg (so a tokenizer can carry parameters); the
    tokenizer is stateless per-call and picklable across DataLoader workers.
    """

    def __init__(self, cfg: StateTokenizerCfg) -> None:
        self.cfg = cfg

    @abstractmethod
    def encode(self, norm_state: np.ndarray) -> str:
        """Return the prompt-splice string for an already-normalized state.

        Args:
            norm_state: Normalized proprioceptive state, ``(state_dim,)``.
        """
        ...


class BinningStateTokenizerCfg(StateTokenizerCfg):
    """Uniform binning over [-1, 1] with optional fixed-width bin indices.

    Attributes:
        num_bins: Number of uniform bins.
        zero_pad_bin_indices: Pad each decimal bin index to the width of the
            largest index. For 256 bins, indices are rendered as ``000`` through
            ``255``.
    """

    num_bins: int = Field(default=256, gt=0)
    zero_pad_bin_indices: bool = False


class BinningStateTokenizer(StateTokenizer):
    """Discretize each normalized dim into ``num_bins`` bins over [-1, 1].

    Emits the per-dim bin indices as a space-joined string, optionally padded
    to the fixed width configured by ``zero_pad_bin_indices``.
    """

    cfg: BinningStateTokenizerCfg

    def encode(self, norm_state: np.ndarray) -> str:
        n = self.cfg.num_bins
        bins = np.linspace(-1, 1, n + 1)[:-1]
        discretized = np.clip(np.digitize(norm_state, bins) - 1, 0, n - 1)
        if self.cfg.zero_pad_bin_indices:
            width = len(str(n - 1))
            return " ".join(str(int(value)).zfill(width) for value in discretized)
        return " ".join(map(str, discretized))


BinningStateTokenizerCfg.tokenizer_cls = BinningStateTokenizer  # type: ignore[misc]
