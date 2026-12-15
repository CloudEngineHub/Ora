"""Select and validate DFlash2 activation scales for an NVFP4 playground launch."""

import argparse
import hashlib
import json
import math
from pathlib import Path


def select_calibration(target: Path, drafter: Path, override: Path | None) -> Path | None:
    if json.loads((drafter / "config.json").read_text()).get("ora_precision") == "nvfp4":
        if override is not None:
            raise ValueError("The packed drafter includes its calibrated input scales")
        return None
    calibration = override or target / "draft-calibration.json"
    if override is None and not calibration.exists():
        calibration = Path(__file__).with_name("ora-draft-calibration.json")
        reference = json.loads(calibration.read_text())
        for directory, key in ((target, "policy_sha256"), (drafter, "drafter_sha256")):
            with (directory / "model.safetensors").open("rb") as weights:
                actual = hashlib.file_digest(weights, "sha256").hexdigest()
            if actual != reference[key]:
                raise ValueError(f"{directory} differs from pinned Ora. Supply its --draft-calibration FILE.")
    maxima = json.loads(calibration.read_text())["maxima"]
    layers = json.loads((drafter / "config.json").read_text())["num_hidden_layers"]
    expected = {
        f"layers.{i}.mlp.{projection}.weight" for i in range(layers) for projection in ("gate_up_proj", "down_proj")
    }
    if set(maxima) != expected or not all(math.isfinite(value) and value > 0 for value in maxima.values()):
        raise ValueError(
            f"{calibration} must contain a positive finite activation maximum for every drafter MLP projection"
        )
    return calibration.resolve(strict=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("drafter", type=Path)
    parser.add_argument("override", type=Path, nargs="?")
    args = parser.parse_args()
    print(select_calibration(args.target, args.drafter, args.override) or "")
