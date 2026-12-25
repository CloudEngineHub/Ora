"""Small model directories for the FlashRT script tests.

Each has the files the engine's launcher looks at and a ``model.safetensors`` whose header names what a release's
names: FP8 rows, NVFP4 linears or BF16 weights (one value per tensor).
``ENTRY`` is the parser of the engine's server entry, for the options the launcher forwards to it.

    flashrt_models.py <models directory> <component>...   # what a download of these components leaves there
"""

import importlib.util
import json
import struct
import sys
from pathlib import Path

_PATH = Path(__file__).resolve().parents[3] / "serving" / "flashrt" / "checkpoints.py"
_SPEC = importlib.util.spec_from_file_location("flashrt_checkpoints", _PATH)
checkpoints = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(checkpoints)

COMPONENTS = {  # a component of scripts/playground_models.py -> (kind, ora_precision of its release)
    "policy": ("policy", None),
    "policy-fp8": ("policy", "fp8"),
    "policy-nvfp4": ("policy", "nvfp4"),
    "dflash2": ("drafter", None),
    "dflash2-fp8": ("drafter", "fp8"),
    "dflash2-nvfp4": ("drafter", "nvfp4"),
}
_FIRST = {"policy": "model.language_model.layers.0.self_attn.q_proj", "drafter": "fc"}
_NVFP4 = {
    "policy": {"model.language_model.layers.0.mlp.gate_proj.weight": "U8",
               "model.language_model.layers.0.mlp.gate_proj.weight_scale": "F8_E4M3",
               "model.language_model.layers.0.mlp.gate_proj.weight_scale_2": "F32"},
    "drafter": {"layers.0.mlp.gate_up_proj.packed_weight": "U8"},
}  # fmt: skip


# The parser of the pinned engine entry (FlashRT-Nexus examples/ora_robot/serve.py), as that file builds it.
ENTRY = """
import argparse
from pathlib import Path

EMBODIMENT = "xdof_bimanual_chunk_rel_eef_rot6d_measured_anchor"


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", type=Path, required=True)
    ap.add_argument("--drafter", type=Path, default=None)
    ap.add_argument("--camera", action="append", default=[], help="KEY=HEIGHTxWIDTH, in model order")
    ap.add_argument("--embodiment-id", default=EMBODIMENT)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=23171)
    ap.add_argument("--max-context-tokens", type=int, default=16384)
    ap.add_argument("--max-image-tokens", type=int, default=4096,
                    help="visual tokens of one chat image or video")
    ap.add_argument("--max-text-tokens", type=int, default=2048,
                    help="tokens of one reasoning turn")
    ap.add_argument("--action-temperature", type=float, default=0.05)
    ap.add_argument("--action-top-k", type=int, default=25)
    ap.add_argument("--text-temperature", type=float, default=0.0,
                    help="0: greedy")
    ap.add_argument("--text-top-k", type=int, default=10)
    ap.add_argument("--startup-warmup-turns", type=int, default=3)
    ap.add_argument("--startup-warmup-prompt", default=None)
    ap.add_argument("--no-graphs", action="store_true")
    ap.add_argument("--no-speculate", action="store_true", help="no speculative turn for the re-sent frame")
    ap.add_argument("--serial-jpeg", action="store_true", help="decode the cameras' JPEGs one after another")
    ap.add_argument("--robots", type=int, default=1, help="concurrent episodes; > 1 (or --fleet): stage scheduler")
    ap.add_argument("--fleet", action="store_true", help="the fleet backend also for one robot")
    ap.add_argument("--no-batch", action="store_true", help="fleet: action turns never share their weight passes")
    ap.add_argument("--budget-ms", type=float, default=100.0, help="an action chunk is due this long after its request")
    ap.add_argument("--phase-hold-ms", type=float, default=60.0,
                    help="fleet: how long a turn may wait for company")
    ap.add_argument("--latency-trace", type=Path, default=None,
                    help="per-stage timestamps (JSON lines)")
    return ap
"""


def safetensors(path: Path, tensors: dict[str, str], shapes: dict[str, list[int]] | None = None) -> None:
    """A safetensors file of ``tensors`` (name -> dtype), eight bytes each; ``shapes`` for the ones not ``[1]``."""
    header = {name: {"dtype": dtype, "shape": (shapes or {}).get(name, [1]), "data_offsets": [8 * i, 8 * i + 8]}
              for i, (name, dtype) in enumerate(tensors.items())}  # fmt: skip
    text = json.dumps({"__metadata__": {"format": "pt"}, **header}).encode()
    path.write_bytes(struct.pack("<Q", len(text)) + text + bytes(8 * len(tensors)))


def write(directory: Path, kind: str, stored: str | None) -> Path:
    """A ``kind`` (``policy`` / ``drafter``) checkpoint whose weights are ``stored`` (``fp8`` / ``nvfp4``; ``None``:
    BF16, as a ``CHECKPOINT_URI`` / ``DRAFTER_URI`` export or the BF16 release)."""
    directory.mkdir(parents=True, exist_ok=True)
    for name in checkpoints.POLICY_FILES if kind == "policy" else checkpoints.DRAFTER_FILES:
        (directory / name).write_text("{}")
    (directory / "config.json").write_text(json.dumps({"ora_precision": stored} if stored else {"dtype": "bfloat16"}))
    first = _FIRST[kind]
    tensors = {f"{first}.weight": "F8_E4M3", f"{first}.row_scale": "F32"} if stored else {f"{first}.weight": "BF16"}
    safetensors(directory / "model.safetensors", {**tensors, **(_NVFP4[kind] if stored == "nvfp4" else {})})
    return directory


if __name__ == "__main__":
    for component in sys.argv[2:]:
        write(Path(sys.argv[1]) / component, *COMPONENTS[component])
