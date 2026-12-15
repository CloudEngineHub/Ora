"""Read Ora serving metadata, including the original combined checkpoint layout."""

import json
from pathlib import Path


def native_config(config: dict) -> tuple[dict, str]:
    if "ora_native_config" in config:
        return config["ora_native_config"], "ora_config.json"
    return config.get("one_model_native_config", {}), "one_model_config.json"


def stored_precision(checkpoint: Path) -> str | None:
    path = checkpoint / "config.json"
    return json.loads(path.read_text()).get("ora_precision") if path.is_file() else None


def policy_precision(checkpoint: Path) -> str | None:
    """Identify the serving mode, including NVFP4 exports that predate ora_precision."""
    config = json.loads((checkpoint / "config.json").read_text())
    if precision := config.get("ora_precision"):
        return "mixed" if precision == "nvfp4" else precision
    quantization = config.get("quantization_config") or {}
    sidecar = checkpoint / "hf_quant_config.json"
    if not quantization and sidecar.is_file():
        quantization = json.loads(sidecar.read_text()).get("quantization") or {}
    return "mixed" if quantization.get("quant_algo") == "NVFP4_AWQ" else None
