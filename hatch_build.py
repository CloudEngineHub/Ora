"""Bundle the complete abc-rigor Git tree in Ora's source and wheel distributions."""

import subprocess
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

SUBMODULE = "ora/external/abc-rigor"


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version: str, build_data: dict) -> None:
        if version == "editable":
            return

        root = Path(self.root)
        source = root / SUBMODULE
        if (root / ".git").exists():
            if not (source / ".git").exists():
                subprocess.run(["git", "submodule", "update", "--init", "--", SUBMODULE], cwd=root, check=True)
            revision = subprocess.check_output(["git", "rev-parse", f"HEAD:{SUBMODULE}"], cwd=root, text=True).strip()
            self._staging = TemporaryDirectory()
            staging = Path(self._staging.name)
            archive = staging / "abc-rigor.tar"
            subprocess.run(["git", "archive", f"--output={archive}", revision], cwd=source, check=True)
            source = staging / "abc-rigor"
            with tarfile.open(archive) as contents:
                contents.extractall(source, filter="data")
        # A source distribution already contains the tree exported by the Git build.
        elif not (source / "pyproject.toml").is_file():
            raise FileNotFoundError("Build Ora from its source distribution or a Git clone containing abc-rigor.")

        build_data["force_include"][str(source)] = SUBMODULE

    def finalize(self, version: str, build_data: dict, artifact_path: str) -> None:
        if hasattr(self, "_staging"):
            self._staging.cleanup()
