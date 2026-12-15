#!/usr/bin/env python
"""The TensorRT streaming server for a mixed NVFP4/FP8 policy: scripts/serve_qwen35_trt_streaming.py with the NVFP4
load-time pieces of runtime.py. Same arguments, plus:

  --draft-calibration FILE   run the DFlash2 drafter's MLPs as NVFP4 from these activation maxima;
                             without it the drafter stays FP8, as in the plain server

Start it through scripts/export/serve_trt.sh --precision mixed.
"""

import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[3]), str(Path(__file__).resolve().parent)]
import runtime  # noqa: E402

from scripts import serve_qwen35_trt_streaming as serve  # noqa: E402

calibration = None
if "--draft-calibration" in sys.argv:
    i = sys.argv.index("--draft-calibration")
    calibration = Path(sys.argv[i + 1])
    del sys.argv[i : i + 2]
load_engine = serve._load_engine


def load(*args, **kwargs):
    engine = load_engine(*args, **kwargs)
    if not runtime.optimize(engine.model):
        raise SystemExit("serve.py: the checkpoint has no NVFP4 linears; serve it with scripts/export/serve_trt.sh")
    return engine


def load_draft_linears(model, drafter_dir):
    from ora.inference.checkpoint import stored_precision

    if calibration is None and stored_precision(drafter_dir) != "nvfp4":
        return {}
    modules, _ = runtime.load_mixed_draft_linears(model, drafter_dir, calibration)
    return modules


serve._load_engine = load
if __name__ == "__main__":
    serve.main(load_draft_linears=load_draft_linears)
