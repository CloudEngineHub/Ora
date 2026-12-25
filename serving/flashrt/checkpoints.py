"""Is a model directory a checkpoint the FlashRT engine serves?

FlashRT reads pre-quantized weights: the FP8 pair (``config.json``: ``ora_precision`` ``fp8``) or the mixed pair
(``nvfp4``). The other engines also take BF16 weights in the same directories of ``.cache/models`` and quantize them
when they load (``CHECKPOINT_URI`` / ``DRAFTER_URI`` installs, the earlier combined repository), so a directory's
name does not say what it holds. ``problem`` says what is wrong with a directory, or ``None``: the launcher asks
before the engine starts, the setup before it reuses a cache.

Standard library only (and ``ora.inference.checkpoint``, which is): the setup runs this file as a script before the
engine's environment exists.

    checkpoints.py <fp8|mixed> policy=<directory> drafter=<directory>   # either or both; exit 1, a line per problem
    checkpoints.py pair policy=<directory>                              # prints fp8 or mixed: the pair it is of
"""

# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STORED = {"fp8": "fp8", "mixed": "nvfp4"}  # --precision -> ora_precision of the pair FlashRT serves it from
# A policy as the release lays it out (scripts/playground_models.py: POLICY_FILES and the files it adds for a policy).
POLICY_FILES = (
    "config.json",
    "model.safetensors",
    "ora_config.json",
    "chat_template.jinja",
    "action_config.json",
    "action_tokenizer.pt",
    "action_tokenizer_stats.json",
    "norm_stats.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
)
DRAFTER_FILES = ("config.json", "model.safetensors", "draft_vocab.safetensors")
# Tensor names only the mixed pair has: its NVFP4 linears (the policy's MLPs, the drafter's packed MLPs).
NVFP4_ONLY = {"policy": ".weight_scale_2", "drafter": ".packed_weight"}
SEPARATE = "Install FlashRT's pair into a directory of its own: MODELS_DIR=<directory> scripts/playground_setup.sh"


def stored_precision(directory: Path) -> str | None:
    """``ora_precision`` of the checkpoint's ``config.json`` (the field the other engines load by)."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from ora.inference.checkpoint import stored_precision as stored

    return stored(directory)


def tensors(path: Path) -> dict[str, dict]:
    """The header of a safetensors file. ``ValueError`` when the file is not one or ends before its last tensor."""
    size = path.stat().st_size
    with path.open("rb") as handle:
        head = handle.read(8)
        if len(head) < 8:
            raise ValueError("is not a safetensors file")
        (length,) = struct.unpack("<Q", head)
        if length > min(size - 8, 1 << 28):
            raise ValueError("is not a safetensors file")
        try:
            header = json.loads(handle.read(length))
        except ValueError as error:
            raise ValueError("is not a safetensors file") from error
    if not isinstance(header, dict):
        raise ValueError("is not a safetensors file")
    header.pop("__metadata__", None)
    try:
        end = max((int(entry["data_offsets"][1]) for entry in header.values()), default=0)
    except (KeyError, IndexError, TypeError, ValueError) as error:
        raise ValueError("is not a safetensors file") from error
    if 8 + length + end > size:
        raise ValueError(f"is incomplete ({size} bytes of {8 + length + end})")
    return header


def _in_header(header: dict[str, dict], kind: str) -> str | None:
    """The pair the tensors of a ``kind`` are: FP8 rows, with NVFP4 linears for the mixed pair; else ``None``."""
    if not any(isinstance(entry, dict) and entry.get("dtype") == "F8_E4M3" for entry in header.values()):
        return None
    return "mixed" if any(name.endswith(NVFP4_ONLY[kind]) for name in header) else "fp8"


def _unscaled(header: dict[str, dict]) -> str | None:
    """The first FP8 weight that is not stored as this repository stores one: ``X.weight`` with a scale per row in
    ``X.row_scale`` (``ora/inference/packed_weights.py``). ``None`` when every FP8 weight is."""
    for name, entry in header.items():
        if name.endswith(".weight") and isinstance(entry, dict) and entry.get("dtype") == "F8_E4M3":
            scale = header.get(name.removesuffix(".weight") + ".row_scale")
            if not isinstance(scale, dict) or scale.get("shape") != (entry.get("shape") or [None])[:1]:
                return name
    return None


def precision_of(directory: Path, kind: str) -> str | None:
    """The ``--precision`` a ``kind`` (``policy`` / ``drafter``) checkpoint is the pair of: ``fp8`` or ``mixed``;
    another stored precision as it is named (``bf16``); ``None`` for weights that are not pre-quantized.

    ``ora_precision`` of ``config.json`` says it, as for the other engines. An export that predates the field is
    read from the header of its weights, which is what the engine itself reads. ``OSError`` / ``ValueError`` when
    the directory cannot be read as a checkpoint."""
    directory = Path(directory)
    stored = stored_precision(directory)
    if isinstance(stored, str) and stored:
        return "mixed" if stored == "nvfp4" else stored
    return _in_header(tensors(directory / "model.safetensors"), kind)


def problem(directory: Path, kind: str, precision: str, hint: str = SEPARATE) -> str | None:
    """What keeps FlashRT from serving ``directory`` as the ``kind`` (``policy`` / ``drafter``) of ``precision``
    (``fp8`` / ``mixed``), in one sentence; ``None`` when nothing does. ``hint`` ends a sentence about weights of
    another precision: what to do about them (the default: for a directory of the models cache)."""
    directory, want = Path(directory), STORED[precision]
    try:
        missing = [
            name
            for name in (POLICY_FILES if kind == "policy" else DRAFTER_FILES)
            if not (directory / name).is_file() or (directory / name).stat().st_size == 0
        ]
        if "ora_config.json" in missing and (directory / "one_model_config.json").is_file():
            return (
                f"{directory} holds a checkpoint of the earlier combined repository (BF16, one_model_config.json); "
                f"FlashRT serves the pre-quantized {want} release and does not quantize when it loads. {hint}"
            )
        if missing:
            return f"{directory} is not a complete {kind} checkpoint: {', '.join(missing)} missing."
        try:
            stored = stored_precision(directory)
        except ValueError:
            return f"{directory}/config.json is not valid JSON."
        except AttributeError:
            return f"{directory}/config.json is not a JSON object."
        try:
            header = tensors(directory / "model.safetensors")
        except ValueError as error:
            return f"{directory}/model.safetensors {error}."
    except OSError as error:
        return f"{directory} cannot be read ({error.strerror or error})."
    inside = _in_header(header, kind)
    held = ("mixed" if stored == "nvfp4" else stored) if isinstance(stored, str) and stored else inside
    if held != precision:
        holds = f"{STORED.get(held, held)} weights" if held else "weights that are not pre-quantized"
        where = "config.json" if isinstance(stored, str) and stored else "model.safetensors"
        return (
            f"{directory} holds {holds} ({where}); FlashRT serves --precision {precision} from the "
            f"pre-quantized {want} pair and does not quantize when it loads. {hint}"
        )
    if inside != precision:
        return f"{directory}/model.safetensors does not hold {want} weights although config.json says so. {hint}"
    if name := _unscaled(header):
        return (
            f"{directory}/model.safetensors holds an FP8 weight without its row scales ({name}): not the "
            f"pre-quantized format of this repository's releases."
        )
    return None


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    pairs = [argument.partition("=") for argument in argv[1:]]
    usable = bool(pairs) and all(kind in NVFP4_ONLY and path for kind, _, path in pairs)
    if argv[:1] == ["pair"] and usable and len(pairs) == 1:
        (kind, _, path) = pairs[0]
        try:
            held = precision_of(Path(path), kind)
        except (OSError, ValueError, AttributeError) as error:
            print(f"{path} cannot be read as a {kind} checkpoint ({error}).", file=sys.stderr)
            return 1
        if held not in STORED:
            holds = f"{held} weights" if held else "weights that are not pre-quantized"
            print(f"{path} holds {holds}; FlashRT serves the pre-quantized fp8 and nvfp4 pairs.", file=sys.stderr)
            return 1
        print(held)
        return 0
    if not usable or argv[0] not in STORED:
        print("\n".join(line.strip() for line in __doc__.strip().splitlines()[-2:]), file=sys.stderr)
        return 2
    problems = [problem(Path(path), kind, argv[0]) for kind, _, path in pairs]
    for line in filter(None, problems):
        print(line, file=sys.stderr)
    return 1 if any(problems) else 0


if __name__ == "__main__":
    raise SystemExit(main())
