"""Installer transitions use real Git patches and the public receipt validator."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ora.rl.rollout import sglang_serving

pytestmark = pytest.mark.cpu

UPSTREAM = b"mode = 'upstream'\n"
PATCHED = b"mode = 'streaming'\n"
ADDED = b"enabled = True\n"
PATCH = """diff --git a/python/sglang/srt/runtime.py b/python/sglang/srt/runtime.py
--- a/python/sglang/srt/runtime.py
+++ b/python/sglang/srt/runtime.py
@@ -1 +1 @@
-mode = 'upstream'
+mode = 'streaming'
diff --git a/python/sglang/srt/extension.py b/python/sglang/srt/extension.py
new file mode 100644
--- /dev/null
+++ b/python/sglang/srt/extension.py
@@ -0,0 +1 @@
+enabled = True
"""


@pytest.fixture
def installation(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / "apply_patch.py"
    spec = importlib.util.spec_from_file_location("sglang_patch_lifecycle_installer", path)
    installer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(installer)
    root = tmp_path / "repository"
    patch = root / "envs/sglang/patches/test.patch"
    patch.parent.mkdir(parents=True)
    patch.write_text(PATCH)
    package = tmp_path / "site-packages/sglang"
    source = package / "srt/runtime.py"
    source.parent.mkdir(parents=True)
    source.write_bytes(UPSTREAM)
    added = source.with_name("extension.py")
    manifest = {
        "version": "test-version",
        "revision": "test-revision",
        "patch": patch.name,
        "sha256": hashlib.sha256(patch.read_bytes()).hexdigest(),
        "files": {
            "sglang/srt/runtime.py": {
                "base": hashlib.sha256(UPSTREAM).hexdigest(),
                "patched": hashlib.sha256(PATCHED).hexdigest(),
            },
            "sglang/srt/extension.py": {"base": None, "patched": hashlib.sha256(ADDED).hexdigest()},
        },
    }
    patch.with_name("manifest.json").write_text(json.dumps(manifest))
    distribution = SimpleNamespace(
        version=manifest["version"],
        read_text=lambda name: json.dumps({"vcs_info": {"commit_id": manifest["revision"]}}),
        locate_file=lambda name: package.parent,
    )
    monkeypatch.setattr(installer, "__file__", str(patch.parent.parent / "apply_patch.py"))
    monkeypatch.setattr(installer.metadata, "distribution", lambda name: distribution)
    monkeypatch.setattr(sglang_serving, "__file__", str(root / "ora/rl/rollout/sglang_serving.py"))
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        sglang_serving.importlib.util,
        "find_spec",
        lambda name: SimpleNamespace(origin=str(package / "__init__.py")) if name == "sglang" else find_spec(name),
    )

    def run(restore=False):
        monkeypatch.setattr(sys, "argv", [str(path), *(["--restore"] if restore else [])])
        installer.main()

    def expected_receipt(restore=False):
        return {
            "state": "restored" if restore else "applied",
            "upstream_revision": manifest["revision"],
            "patch_sha256": manifest["sha256"],
            "files": {name: entry["base" if restore else "patched"] for name, entry in manifest["files"].items()},
        }

    return SimpleNamespace(
        installer=installer,
        source=source,
        added=added,
        receipt=package / "one_model_patch.json",
        run=run,
        expected_receipt=expected_receipt,
    )


def assert_runtime_state(installation, *, restore):
    assert installation.source.read_bytes() == (UPSTREAM if restore else PATCHED)
    assert installation.added.exists() is not restore
    assert json.loads(installation.receipt.read_text()) == installation.expected_receipt(restore)
    if restore:
        with pytest.raises(ValueError, match="receipt"):
            sglang_serving.validate_serving_runtime()
    else:
        sglang_serving.validate_serving_runtime()
        sglang_serving.validate_serving_runtime(audit_files=True)


def assert_unqualified(installation):
    assert not installation.receipt.exists()
    with pytest.raises(FileNotFoundError):
        sglang_serving.validate_serving_runtime()


def test_apply_reapply_restore_repeated_restore_and_apply_again(installation, capsys):
    for restore, state in [
        (False, "applied"),
        (False, "already_patched"),
        (True, "restored"),
        (True, "already_base"),
        (False, "applied"),
    ]:
        installation.run(restore)
        assert_runtime_state(installation, restore=restore)
        assert json.loads(capsys.readouterr().out)["state"] == state


@pytest.mark.parametrize("restore", [False, True])
@pytest.mark.parametrize("receipt_state", ["missing", "opposite", "wrong_identity", "invalid_json"])
def test_already_target_reconciles_missing_or_stale_receipt(installation, monkeypatch, restore, receipt_state):
    if not restore:
        installation.run()
    if receipt_state == "missing":
        installation.receipt.unlink(missing_ok=True)
    elif receipt_state == "invalid_json":
        installation.receipt.write_text("{")
    else:
        value = installation.expected_receipt(not restore if receipt_state == "opposite" else restore)
        if receipt_state == "wrong_identity":
            value["patch_sha256"] = "older-patch"
        installation.receipt.write_text(json.dumps(value))

    def forbidden(*args, **kwargs):
        raise AssertionError("Already-verified target sources must not be patched again.")

    monkeypatch.setattr(installation.installer.subprocess, "run", forbidden)
    installation.run(restore)
    assert_runtime_state(installation, restore=restore)


@pytest.mark.parametrize("restore", [False, True])
@pytest.mark.parametrize("after_mutation", [False, True])
def test_interrupted_source_transition_invalidates_receipt_and_can_reconcile(
    installation, monkeypatch, restore, after_mutation
):
    if restore:
        installation.run()
    original = installation.installer.subprocess.run

    def interrupted(command, **kwargs):
        assert_unqualified(installation)
        if "--check" in command:
            return original(command, **kwargs)
        if after_mutation:
            original(command, **kwargs)
        raise KeyboardInterrupt("Interrupted source transition")

    with monkeypatch.context() as interruption:
        interruption.setattr(installation.installer.subprocess, "run", interrupted)
        with pytest.raises(KeyboardInterrupt, match="source transition"):
            installation.run(restore)
    assert_unqualified(installation)
    installation.run(restore)
    assert_runtime_state(installation, restore=restore)


@pytest.mark.parametrize("restore", [False, True])
@pytest.mark.parametrize("after_replace", [False, True])
def test_receipt_publication_is_atomic_and_rerunnable(installation, monkeypatch, restore, after_replace):
    if restore:
        installation.run()
    original = installation.installer.os.replace

    def interrupted(source, target):
        assert Path(source).parent == installation.receipt.parent
        assert Path(target) == installation.receipt
        assert json.loads(Path(source).read_text()) == installation.expected_receipt(restore)
        assert_unqualified(installation)
        if after_replace:
            original(source, target)
        raise KeyboardInterrupt("Interrupted receipt publication")

    with monkeypatch.context() as interruption:
        interruption.setattr(installation.installer.os, "replace", interrupted)
        with pytest.raises(KeyboardInterrupt, match="receipt publication"):
            installation.run(restore)
    if after_replace:
        assert_runtime_state(installation, restore=restore)
    else:
        assert_unqualified(installation)
    installation.run(restore)
    assert_runtime_state(installation, restore=restore)


def test_partial_source_transition_fails_closed_on_both_retry_directions(installation, monkeypatch):
    original = installation.installer.subprocess.run

    def partial(command, **kwargs):
        assert_unqualified(installation)
        if "--check" in command:
            return original(command, **kwargs)
        installation.source.write_bytes(PATCHED)
        raise KeyboardInterrupt("Interrupted between source files")

    with monkeypatch.context() as interruption:
        interruption.setattr(installation.installer.subprocess, "run", partial)
        with pytest.raises(KeyboardInterrupt, match="between source files"):
            installation.run()
    for restore in (False, True):
        with pytest.raises(ValueError, match="sources differ"):
            installation.run(restore)
        assert_unqualified(installation)


def test_source_verification_failure_does_not_publish_receipt(installation, monkeypatch):
    original = installation.installer.subprocess.run

    def corrupt(command, **kwargs):
        result = original(command, **kwargs)
        if "--check" not in command:
            installation.source.write_bytes(b"unexpected source\n")
        return result

    monkeypatch.setattr(installation.installer.subprocess, "run", corrupt)
    with pytest.raises(ValueError, match="Resulting SGLang files"):
        installation.run()
    assert_unqualified(installation)


def test_detected_source_drift_invalidates_previous_applied_receipt(installation):
    installation.run()
    installation.source.write_bytes(b"unexpected source\n")
    with pytest.raises(ValueError, match="sources differ"):
        installation.run()
    assert_unqualified(installation)


def test_runtime_validation_remains_metadata_only_after_recovery(installation, monkeypatch):
    installation.run()
    installation.receipt.unlink()
    installation.run()

    def forbidden(*args, **kwargs):
        raise AssertionError("Routine runtime validation must not hash source or patch files.")

    monkeypatch.setattr(Path, "read_bytes", forbidden)
    sglang_serving.validate_serving_runtime()


def test_apply_restore_when_temporary_directory_is_inside_a_git_checkout(installation, tmp_path, monkeypatch):
    checkout = tmp_path / "checkout"
    installation.installer.subprocess.run(["git", "init", "--quiet", str(checkout)], check=True)
    temporary_root = checkout / "temporary-files"
    temporary_root.mkdir()
    monkeypatch.setattr(installation.installer.tempfile, "tempdir", str(temporary_root))
    for restore in (False, True):
        installation.run(restore)
        assert_runtime_state(installation, restore=restore)
