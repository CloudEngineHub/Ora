"""Protocol supports and conditional probabilities survive request interleaving."""

from types import SimpleNamespace

import pytest
import torch

from ora.rl.rollout.sglang_protocol import Qwen35ProtocolLogitProcessor, Qwen35SglangProtocolCfg

pytestmark = pytest.mark.cpu


def protocol(**overrides):
    return Qwen35SglangProtocolCfg(
        **{
            "vocabulary_size": 14,
            "text_vocabulary_size": 8,
            "think_token_id": 1,
            "stop_token_id": 2,
            "done_token_id": 13,
            "action_schedule": ((8, 9), (10, 11), (12,)),
            **overrides,
        }
    )


def params(config, output_ids):
    return {"one_model_protocol": config.model_dump_json(), "__req__": SimpleNamespace(output_ids=output_ids)}


def test_batched_supports_and_probabilities_follow_each_request():
    config = protocol()
    processor = Qwen35ProtocolLogitProcessor()
    prefixes = [[], [8], [1, 3], [9, 11], [8, 10, 12]]
    supports = [(1, 8, 9, 13), (10, 11), (*range(8), 13), (12,), (2,)]
    raw = torch.arange(5 * 16, dtype=torch.float32).reshape(5, 16) / 10
    actual = processor(raw.clone(), [params(config, prefix) for prefix in prefixes])
    for row, support in enumerate(supports):
        indices = torch.tensor(support)
        expected = torch.log_softmax(raw[row, indices] / 0.7, dim=-1)
        torch.testing.assert_close(torch.log_softmax(actual[row] / 0.7, dim=-1)[indices], expected)
        assert torch.isfinite(actual[row]).nonzero().flatten().tolist() == sorted(support)
    assert config.decision(prefixes[-1]).forced
    assert not config.decision(prefixes[2]).forced


def test_repeated_calls_and_batch_compaction_do_not_advance_shared_state():
    config = protocol()
    processor = Qwen35ProtocolLogitProcessor()
    first, second = params(config, []), params(config, [8])
    scores = torch.zeros(2, 14)
    initial = processor(scores.clone(), [first, second])
    torch.testing.assert_close(processor(scores.clone(), [first, second]), initial)
    second["__req__"].output_ids.append(10)
    compacted = processor(scores[:1].clone(), [second])
    assert torch.isfinite(compacted[0]).nonzero().flatten().tolist() == [12]
    first["__req__"].output_ids.append(1)
    expanded = processor(scores.clone(), [second, first])
    assert torch.isfinite(expanded[1]).nonzero().flatten().tolist() == [*range(8), 13]


def test_different_protocols_do_not_share_cached_masks():
    processor = Qwen35ProtocolLogitProcessor()
    first = protocol()
    second = protocol(action_schedule=((10, 11), (8, 9)))
    result = processor(torch.zeros(2, 16), [params(first, []), params(second, [])])
    assert torch.isfinite(result[0]).nonzero().flatten().tolist() == [1, 8, 9, 13]
    assert torch.isfinite(result[1]).nonzero().flatten().tolist() == [1, 10, 11, 13]


@pytest.mark.parametrize("prefix", [[13], [7], [1, 2], [1, 13], [1, 12], [8, 9], [8, 10, 12, 2]])
def test_terminal_or_invalid_prefixes_fail(prefix):
    with pytest.raises(ValueError):
        protocol().decision(prefix)


@pytest.mark.parametrize(
    "override",
    [
        {"action_schedule": ()},
        {"action_schedule": ((8, 8),)},
        {"action_schedule": ((1, 8),)},
        {"action_schedule": ((14,),)},
        {"stop_token_id": 1},
        {"text_vocabulary_size": 15},
    ],
)
def test_invalid_checkpoint_protocol_fails(override):
    with pytest.raises(ValueError):
        protocol(**override)
