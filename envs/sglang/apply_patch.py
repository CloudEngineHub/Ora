"""Apply the content-verified streaming extension to the pinned serving environment."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from importlib import metadata
from pathlib import Path


def digest(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def publish_receipt(path: Path, receipt: dict) -> None:
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(json.dumps(receipt, indent=2) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
            sync_directory(path.parent)
        finally:
            temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--restore", action="store_true", help="Restore the verified upstream source before a patch upgrade."
    )
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent / "patches"
    manifest = json.loads((directory / "manifest.json").read_text())
    patch = directory / manifest["patch"]
    if digest(patch) != manifest["sha256"]:
        raise ValueError("The streaming patch does not match its manifest.")
    distribution = metadata.distribution("sglang")
    source = json.loads(distribution.read_text("direct_url.json"))
    if distribution.version != manifest["version"] or source["vcs_info"]["commit_id"] != manifest["revision"]:
        raise ValueError("Install the locked SGLang revision before applying this patch.")
    site = Path(distribution.locate_file("")).resolve()
    receipt_path = site / "sglang/one_model_patch.json"
    # A missing receipt keeps runtime validation closed during provisioning,
    # including failed checks and interrupted apply or restore operations.
    receipt_path.unlink(missing_ok=True)
    sync_directory(receipt_path.parent)
    current = {name: digest(site / name) for name in manifest["files"]}
    target_key, source_key = ("base", "patched") if args.restore else ("patched", "base")
    expected = {name: hashes[target_key] for name, hashes in manifest["files"].items()}
    already_target = current == expected
    if not already_target:
        base = {name: hashes[source_key] for name, hashes in manifest["files"].items()}
        if current != base:
            changed = [name for name in current if current[name] != base[name]]
            raise ValueError(f"Installed SGLang sources differ from the expected {source_key} state: {changed}")
        # Stop Git discovery above the temporary directory even when TMPDIR
        # belongs to a checkout, so site-package paths retain their meaning.
        with tempfile.TemporaryDirectory(prefix="ora-sglang-patch-") as temporary:
            environment = os.environ | {"GIT_CEILING_DIRECTORIES": str(Path(temporary).resolve().parent)}
            command = ["git", "apply", "--unsafe-paths", "-p2", f"--directory={site}"]
            if args.restore:
                command.append("--reverse")
            subprocess.run([*command, "--check", str(patch)], cwd=temporary, env=environment, check=True)
            subprocess.run([*command, str(patch)], cwd=temporary, env=environment, check=True)
    if {name: digest(site / name) for name in expected} != expected:
        raise ValueError("Resulting SGLang files do not match the expected content.")
    receipt = {
        "state": "restored" if args.restore else "applied",
        "upstream_revision": manifest["revision"],
        "patch_sha256": manifest["sha256"],
        "files": expected,
    }
    publish_receipt(receipt_path, receipt)
    print(json.dumps(receipt | ({"state": f"already_{target_key}"} if already_target else {})))


if __name__ == "__main__":
    main()
