"""Pluggable action / state tokenizers for discrete-token action models.

Two small interface families, each dispatched through the project's standard
pydantic-cfg pattern (``cfg.tokenizer_cls(cfg)`` — no registry):

- ``ActionTokenizer`` turns a normalized action chunk into a sequence of
  discrete token IDs (and, once inference lands, back). Default: FAST.
- ``StateTokenizer`` turns a normalized proprioceptive state into a short
  string spliced into the prompt. Default: 256-bin binning.

Both consume *already-normalized* inputs; the adapter owns normalization and
the base-vocabulary offset applied to action IDs.
"""

from ora.models.tokenizers.action import (
    ActionTokenizer,
    ActionTokenizerCfg,
    BimanualRVQChunkActionTokenizer,
    BimanualRVQChunkActionTokenizerCfg,
    FASTActionTokenizer,
    FASTActionTokenizerCfg,
    GenerationSchedule,
    HorizonRVQActionTokenizer,
    HorizonRVQActionTokenizerCfg,
    RVQActionTokenizer,
    RVQActionTokenizerCfg,
)
from ora.models.tokenizers.fsq_action import FSQActionTokenizer, FSQActionTokenizerCfg
from ora.models.tokenizers.state import (
    BinningStateTokenizer,
    BinningStateTokenizerCfg,
    StateTokenizer,
    StateTokenizerCfg,
)

__all__ = [
    "ActionTokenizer",
    "ActionTokenizerCfg",
    "BimanualRVQChunkActionTokenizer",
    "BimanualRVQChunkActionTokenizerCfg",
    "FASTActionTokenizer",
    "FASTActionTokenizerCfg",
    "FSQActionTokenizer",
    "FSQActionTokenizerCfg",
    "RVQActionTokenizer",
    "RVQActionTokenizerCfg",
    "HorizonRVQActionTokenizer",
    "HorizonRVQActionTokenizerCfg",
    "GenerationSchedule",
    "StateTokenizer",
    "StateTokenizerCfg",
    "BinningStateTokenizer",
    "BinningStateTokenizerCfg",
]
