"""Run the pinned lmms-eval CLI with Ora's benchmark dataset revisions."""

import os
import runpy
from pathlib import Path

from ora_lmms_eval.datasets import configure_datasets

if __name__ == "__main__":
    frozen_data = os.environ.get("LMMS_FROZEN_DATA")
    configure_datasets(Path(frozen_data) if frozen_data else None)
    runpy.run_module("lmms_eval", run_name="__main__", alter_sys=True)
