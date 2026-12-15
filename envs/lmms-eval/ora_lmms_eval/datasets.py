"""Dataset revisions and optional offline inputs for the Ora benchmark suites."""

import json
from pathlib import Path

import datasets

# Dataset revisions used to score the image benchmark suite.
REVISIONS = {
    "BLINK-Benchmark/BLINK": "a3666eb249237ba3d5eca8db21176cc47967e040",
    "FlagEval/ERQA": "6bf393250b0981c3f6dd77eb58b6d6879038633f",
    "FlagEval/EmbSpatial-Bench": "3c0e6b34b632de666a51091727c0128d07a54a6a",
    "chanhee-luke/RoboSpatial-Home": "7ef1b43b20087ef284e0e9017ef51dd143814c59",
    "echo840/OCRBench": "92a54bd1384387c178d5a07140a2d85e0a3d12e1",
    "lmms-lab-encoder/MMBench": "56ba1af8954932c4804bd3f522e05ed96e63b654",
    "lmms-lab-encoder/MMMU": "364f2e2eb107b36e07ff4c5a15f5947a759cef47",
    "lmms-lab/RealWorldQA": "907c4e5228fd1703c710ed937601cb5f89ab8d5c",
    "nyu-visionx/CV-Bench": "bc284db50d036958861cb60cdd7b77612052ce0d",
}


def configure_datasets(frozen: Path | None) -> None:
    """Install dataset selection before lmms-eval imports its task modules."""
    original = datasets.load_dataset
    manifests = {}
    if frozen is not None:
        for path in sorted(frozen.glob("*.json")):
            if path.name == "revisions.json":
                continue
            item = json.loads(path.read_text())
            if (
                path.stem != item["task"]
                or item["repo"] not in REVISIONS
                or item["revision"] != REVISIONS[item["repo"]]
            ):
                raise ValueError(f"Unexpected dataset identity in {path}")
            key = (item["repo"], item["name"])
            if key in manifests:
                raise ValueError(f"Duplicate frozen dataset {key}")
            manifests[key] = item
        if not manifests:
            raise ValueError(f"No dataset manifests in {frozen}")

    def load(path, name=None, **kwargs):
        if frozen is None:
            if path in REVISIONS:
                kwargs.setdefault("revision", REVISIONS[path])
                # Public benchmarks also set token: true. The Hub can supply
                # the configured credential when available, including for gated data.
                if kwargs.get("token") is True:
                    kwargs["token"] = None
            return original(path, name, **kwargs)
        key = (path, name)
        if key not in manifests:
            raise ValueError(f"Frozen dataset {key} missing from {frozen}")
        item = manifests[key]
        options = {
            k: v for k, v in kwargs.items() if k not in {"download_config", "num_proc", "cache_dir", "download_mode"}
        }
        if options != item["kwargs"]:
            raise ValueError(f"Dataset options for {key} differ from the frozen manifest: {options}")
        directory = frozen / item["task"]
        data = datasets.load_from_disk(str(directory))
        split = item["split"]
        if list(data) != [split] or len(data[split]) != item["samples"]:
            raise ValueError(f"Incomplete frozen dataset for {key}")
        if "fingerprint" in item:
            # load_from_disk can recompute a fingerprint after restoring the dataset format.
            stored = json.loads((directory / split / "state.json").read_text())
            if stored["_fingerprint"] != item["fingerprint"]:
                raise ValueError(f"Dataset fingerprint for {key} differs from the frozen manifest")
        return data

    datasets.load_dataset = load
