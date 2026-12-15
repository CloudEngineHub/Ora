"""Probability accounting and physical interpretation for gripper diagnostics."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from ora.inference.streaming.gripper_diagnostics import GripperDiagnostics, summarize_gripper

pytestmark = pytest.mark.cpu


def summary(scores=(3, 2, 1), retained=(0, 1), chosen=10, temperature=0.3):
    return summarize_gripper(
        scores=scores,
        retained=retained,
        token_ids=[10, 11, 12],
        trajectories=np.array([[0.1] * 5, [0.5] * 5, [0.9] * 5]),
        selected_token_id=chosen,
        measured=0.5,
        temperature=temperature,
    )


def test_closing_mass_excluded_by_topk():
    result = summary()
    assert result["mass_before"]["close"] > 0
    assert result["mass_after"]["close"] == 0
    assert sum(result["mass_after"].values()) == pytest.approx(1)
    assert result["retained_mass"] < 1
    assert result["selected_rank"] == 1


def test_closing_retained_and_sampled():
    result = summary(retained=(0, 1, 2), chosen=12)
    assert result["retained_mass"] == pytest.approx(1)
    assert result["mass_before"] == pytest.approx(result["mass_after"])
    assert result["selected_rank"] == 3
    assert result["candidates"][2]["selected"]


def test_greedy_and_equal_logit_actual_mask():
    result = summary(temperature=0, retained=(0,))
    assert result["mass_after"] == {"open": 1, "hold": 0, "close": 0}
    result = summary(scores=(1, 1, 1), retained=(2,), chosen=12)
    assert result["selected_rank"] == 1
    assert result["mass_after"]["close"] == 1
    assert result["retained_mass"] == pytest.approx(1 / 3)


def test_behavior_uses_observed_position_not_trajectory_slope():
    result = summarize_gripper(
        scores=[1],
        retained=[0],
        token_ids=[10],
        selected_token_id=10,
        trajectories=[[0.1, 0.2, 0.3, 0.35, 0.4]],
        measured=0.5,
        temperature=0.3,
    )
    assert result["candidates"][0]["behavior"] == "open"


def test_selected_outside_mask_rejected():
    with pytest.raises(ValueError, match="Selected token"):
        summary(chosen=12)


def test_record_matches_decoded_actions_and_observation(tmp_path):
    schedule = [list(range(i * 512, (i + 1) * 512)) for i in range(14)]

    def decode(ids):
        out = np.zeros((5, 14))
        out[:, 6] = (ids[12] - 12 * 512) / 511
        out[:, 13] = (ids[13] - 13 * 512) / 511
        return out

    path = tmp_path / "log.jsonl"
    recorder = GripperDiagnostics(path, schedule, decode)
    ids = [slot[-1] for slot in schedule]
    obs = SimpleNamespace(state=np.zeros(20), observation_seq=7, capture_time_ns=123)
    kw = dict(
        session_id="episode",
        observation=obs,
        token_ids=ids,
        scores=np.tile(np.arange(512), (2, 1)),
        retained=np.array([[511], [511]]),
        temperature=0.3,
        top_k=1,
        actions=decode(ids),
    )
    recorder.record(**kw)
    record = json.loads(path.read_text())
    assert record["session_id"] == "episode"
    assert record["observation_seq"] == 7
    assert record["arms"][1]["mass_after"]["close"] == 1
    assert record["arms"][0]["measured"] == 0
    kw["actions"] = np.zeros((5, 14))
    with pytest.raises(ValueError, match="differs from emitted"):
        recorder.record(**kw)
    assert len(path.read_text().splitlines()) == 1


def test_capture_retains_only_gripper_scores_without_consuming_rng():
    import torch

    from ora.inference.trtllm.graph_runner import Qwen35XdofGraphRunner

    runner = object.__new__(Qwen35XdofGraphRunner)
    runner._record_gripper_diagnostics = True
    runner._schedule = [list(range(512))] * 14
    runner._top_k = 10
    runner._temperature = 0.3
    scores = tuple(torch.arange(512).float() + i for i in range(13))
    rng_before = torch.get_rng_state().clone()
    masks = tuple(score.topk(10).indices for score in scores[-2:])
    runner._retain_gripper_diagnostics(SimpleNamespace(slot_scores=scores, gripper_retained_indices=masks))
    assert torch.equal(rng_before, torch.get_rng_state())
    logits, retained = runner.gripper_diagnostic_tensors
    assert logits.shape == (2, 512)
    assert torch.equal(logits[0], scores[-2])
    assert torch.equal(retained[1], scores[-1].topk(10).indices)
    runner._record_gripper_diagnostics = False
    runner._retain_gripper_diagnostics(None)


def test_probability_display_respects_float32_underflow():
    result = summary(scores=(0, -100, -200), retained=(0, 1, 2))
    assert result["mass_after"]["close"] == 0.0
    assert result["mass_before"]["close"] == 0.0
