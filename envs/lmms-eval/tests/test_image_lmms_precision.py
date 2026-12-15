import json
import os
import sys

import pytest

from ora.inference.checkpoint import policy_precision
from scripts.eval.run_image_lmms import parse_args, server_command


@pytest.mark.parametrize("backend", ["sglang", "trt"])
def test_custom_checkpoint_reaches_backend_without_precision_override(tmp_path, monkeypatch, backend):
    (tmp_path / "ora_config.json").write_text("{}")
    (tmp_path / "config.json").write_text(json.dumps({"ora_precision": "custom"}))
    (tmp_path / "hf_quant_config.json").write_text("{}")
    monkeypatch.setattr(sys, "argv", ["lmms", "--backend", backend, "--checkpoint", str(tmp_path)])

    args = parse_args()
    command = server_command(args, args.checkpoint, os.environ.copy(), tmp_path)

    assert command[command.index("--checkpoint") + 1] == tmp_path
    assert "--precision" not in command
    assert policy_precision(tmp_path) == "custom"


@pytest.mark.parametrize("location", ["config.json", "hf_quant_config.json"])
def test_legacy_mixed_export_uses_modelopt_metadata(tmp_path, location):
    (tmp_path / "config.json").write_text("{}")
    key = "quantization_config" if location == "config.json" else "quantization"
    (tmp_path / location).write_text(json.dumps({key: {"quant_algo": "NVFP4_AWQ"}}))

    assert policy_precision(tmp_path) == "mixed"
