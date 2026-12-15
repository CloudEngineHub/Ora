"""The serving configuration must admit each request's declared sampling seed."""

from pathlib import Path
from types import SimpleNamespace

import torch
from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.sampling import sampling_batch_info
from sglang.srt.sampling.sampling_params import SamplingParams

from ora.rl.rollout.sglang_serving import SglangServingCfg


def test_public_serving_config_preserves_request_seeds_through_scheduler_batching(monkeypatch):
    settings = SglangServingCfg().engine_settings(Path("/unused"))
    monkeypatch.setattr(
        sampling_batch_info,
        "get_exec",
        lambda: SimpleNamespace(
            deterministic=SimpleNamespace(
                enable_deterministic_inference=settings.get("enable_deterministic_inference", False)
            ),
            features=SimpleNamespace(enable_custom_logit_processor=False, enable_watermark=False),
        ),
    )
    reqs = [
        Req(
            rid=f"episode-{seed}",
            origin_input_text=None,
            origin_input_ids=[3, 4],
            sampling_params=SamplingParams(max_new_tokens=3, sampling_seed=seed),
            vocab_size=16,
        )
        for seed in (970, 971, 972)
    ]
    for order in ((0, 1, 2), (2, 0), (1,)):
        batch = ScheduleBatch(reqs=[reqs[index] for index in order], device="cpu")
        actual = sampling_batch_info.SamplingBatchInfo.from_schedule_batch(batch, vocab_size=16)
        assert actual.sampling_seed is not None
        torch.testing.assert_close(actual.sampling_seed, torch.tensor([970 + index for index in order]))
