"""Exercise action replay startup and reporting without a GPU or server."""

import asyncio
import faulthandler
import json
import os
import sys
from types import SimpleNamespace

import pytest
import sglang

from serving.sglang import serve
from serving.sglang.scripts import action_latency


@pytest.fixture
def startup(monkeypatch, tmp_path):
    monkeypatch.setenv("SGLANG_VLM_CACHE_SIZE_MB", "512")
    monkeypatch.setenv("SGLANG_VIT_ENABLE_CUDA_GRAPH", "1")
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.delenv("PLAYGROUND_PRECISION", raising=False)
    monkeypatch.setattr(faulthandler, "register", lambda *args, **kwargs: None)
    monkeypatch.setattr(sys, "argv", ["serve.py", "--checkpoint", str(tmp_path)])
    (tmp_path / "config.json").write_text('{"ora_precision":"nvfp4"}')


@pytest.mark.parametrize("benchmark,expected", [(True, "0"), (False, "512")])
def test_cache_at_engine_import(startup, monkeypatch, benchmark, expected):
    if benchmark:
        sys.argv.extend(["--benchmark-actions", "report.json", "--probes", "clips.npz"])

    class EngineImport(Exception):
        pass

    def on_import(name):
        if name != "Engine":
            raise AttributeError(name)
        assert os.environ["SGLANG_VLM_CACHE_SIZE_MB"] == expected
        raise EngineImport

    monkeypatch.delattr(sglang, "Engine")
    monkeypatch.setattr(sglang, "__getattr__", on_import, raising=False)
    with pytest.raises(EngineImport):
        serve.main()


@pytest.mark.parametrize("cached_tokens,exit_code", [(0, 0), (1, 1)])
def test_replay_reports_vision_cache_and_rejects_kv_hits(startup, monkeypatch, tmp_path, cached_tokens, exit_code):
    report = tmp_path / "report.json"
    sys.argv.extend(["--benchmark-actions", str(report), "--probes", "clips.npz"])
    sys.argv.extend(["--max-clients", "6", "--max-context-tokens", "131072"])
    policy = SimpleNamespace(
        protocol=SimpleNamespace(action_schedule=[(8, 9)] * 5), newline_token_id=3, image_token_id=4, hidden_size=16
    )
    monkeypatch.setattr(serve, "Policy", lambda *args, **kwargs: policy)
    monkeypatch.setattr("ora.rl.rollout.sglang_session.Qwen35SglangSessionCfg", SimpleNamespace)
    monkeypatch.setattr(serve.torch.cuda, "get_device_capability", lambda: (10, 0))
    requests = [
        [{"session_params": {}, "sampling_params": {}} for _ in range(action_latency.WARMUP + action_latency.STEPS)]
        for _ in range(action_latency.CLIENTS)
    ]
    monkeypatch.setattr(action_latency, "prepare_replay", lambda policy, path: requests)

    class Engine:
        def __init__(self, **settings):
            assert os.environ["SGLANG_VLM_CACHE_SIZE_MB"] == "0"
            self.loop = asyncio.new_event_loop()
            self.tokenizer_manager = self

        async def open_session(self, req, request):
            return req.session_id

        async def close_session(self, req):
            pass

        async def async_generate(self, rid, **request):
            # A hit confined to warmup must still invalidate the run.
            hits = cached_tokens if rid.endswith(":0") else 0
            meta = {"prompt_tokens": 1069, "cached_tokens": hits, "finish_reason": {"type": "length"}}
            return {"output_ids": [8] * 5, "meta_info": meta}

        def shutdown(self):
            self.loop.close()

    monkeypatch.setattr(sglang, "Engine", Engine)
    assert serve.main() == exit_code
    result = json.loads(report.read_text())
    assert result["vlm_cache_size_mb"] == 0
    assert result["max_cached_tokens"] == cached_tokens
    assert result["errors"] == 0
