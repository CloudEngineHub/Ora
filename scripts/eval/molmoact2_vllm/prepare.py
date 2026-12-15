"""Create a Transformers 4 serving view of the verified Transformers 5 release."""

import argparse
import fcntl
import hashlib
import json
import tempfile
from pathlib import Path


def serving_configs(source: Path) -> dict:
    """Translate the release processor and tokenizer metadata to Transformers 4.57."""
    proc = json.loads((source / "processor_config.json").read_text())
    configs = {}
    for key, filename in [
        ("image_processor", "preprocessor_config.json"),
        ("video_processor", "video_preprocessor_config.json"),
    ]:
        config = proc.pop(key)
        config["processor_class"] = proc["processor_class"]
        configs[filename] = config
    configs["processor_config.json"] = proc
    tok = json.loads((source / "tokenizer_config.json").read_text())
    tok["additional_special_tokens"] = tok.pop("extra_special_tokens")
    configs["tokenizer_config.json"] = tok
    return configs


def prepare(source: Path | None, dest: Path) -> None:
    manifest = json.loads(Path(__file__).with_name("checkpoint.json").read_text())
    dest.parent.mkdir(parents=True, exist_ok=True)
    with (dest.parent / f".{dest.name}.install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if source is None:
            from huggingface_hub import snapshot_download

            source = Path(
                snapshot_download(
                    "allenai/MolmoAct2",
                    revision=manifest["revision"],
                    allow_patterns=list(manifest["hashes"]),
                    cache_dir=dest.parent / ".hub",
                )
            )
        for name, digest in manifest["hashes"].items():
            with (source / name).open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                    raise ValueError(f"MolmoAct2 release checksum mismatch: {name}")

        configs = serving_configs(source)
        links = {name: (source / name).resolve() for name in manifest["hashes"] if name not in configs}
        if dest.is_dir() and any(dest.iterdir()):
            matches = all(
                (dest / name).is_file() and (dest / name).samefile(path) for name, path in links.items()
            ) and all(
                (dest / name).is_file() and json.loads((dest / name).read_text()) == data
                for name, data in configs.items()
            )
            if not matches:
                raise FileExistsError(f"{dest} already contains a different model. Choose another destination.")
        else:
            with tempfile.TemporaryDirectory(dir=dest.parent, prefix=f".{dest.name}-") as temp:
                view = Path(temp) / "view"
                view.mkdir()
                for name, path in links.items():
                    (view / name).symlink_to(path)
                for name, config in configs.items():
                    (view / name).write_text(json.dumps(config))
                view.rename(dest)
    print(f"Verified allenai/MolmoAct2@{manifest['revision']} in {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="?", help="Local snapshot. Defaults to the pinned Hub revision.")
    parser.add_argument("view", type=Path, help="Destination for the vLLM serving view.")
    args = parser.parse_args()
    prepare(args.checkpoint, args.view)
