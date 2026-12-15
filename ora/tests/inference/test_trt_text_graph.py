"""Text-graph score contracts with CUDA capture replaced by CPU execution."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from ora.inference.trtllm.text_graph import CudaTextGraph

pytestmark = pytest.mark.cpu


class _Capture:
    def replay(self):
        pass


@pytest.fixture
def capture_on_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "CUDAGraph", _Capture)
    monkeypatch.setattr(torch.cuda, "graph", lambda graph: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args: None)
    return SimpleNamespace(
        attention_cache=SimpleNamespace(
            preserved_tokens=0,
            transient_tokens=0,
            single_token_graph_enabled=False,
            storage_generation=0,
        ),
        positions=SimpleNamespace(next_position=0),
        enable_single_token_graph=lambda **kwargs: None,
        snapshot_for_graph_capture=lambda **kwargs: None,
        prepare_single_token_graph_append=lambda: None,
        restore_after_graph_capture=lambda snapshot: None,
    )


def test_full_scores_preserve_vocabulary_before_score_selection_and_reset(capture_on_cpu):
    full_scores = torch.tensor([[1.0, 5.0, 2.0, 4.0]])
    hidden = torch.tensor([[3.0, 7.0]])
    model = SimpleNamespace(
        eviction_append=lambda *args, **kwargs: SimpleNamespace(hidden_states=hidden),
        eviction_full_scores_from_hidden=lambda value: full_scores,
    )
    graph = CudaTextGraph(
        model,
        capture_on_cpu,
        capacity_tokens=8,
        project_scores=lambda scores: scores[:, [1, 3]],
    )
    with pytest.raises(RuntimeError, match="no text append"):
        _ = graph.full_scores

    selected = graph.append(torch.tensor(2))
    torch.testing.assert_close(selected, torch.tensor([[5.0, 4.0]]))
    assert graph.full_scores is full_scores

    graph.reset()
    with pytest.raises(RuntimeError, match="no text append"):
        _ = graph.full_scores


def test_compact_hidden_projection_never_materializes_or_claims_full_scores(capture_on_cpu):
    hidden = torch.tensor([[2.0, 3.0]])
    compact_head = torch.tensor([[1.0, 4.0, 2.0], [5.0, 3.0, 6.0]])

    def reject_full_projection(value):
        raise AssertionError("compact decoding must not materialize full-vocabulary logits")

    model = SimpleNamespace(
        eviction_append=lambda *args, **kwargs: SimpleNamespace(hidden_states=hidden),
        eviction_full_scores_from_hidden=reject_full_projection,
    )
    graph = CudaTextGraph(
        model,
        capture_on_cpu,
        capacity_tokens=8,
        project_hidden_states=lambda value: value @ compact_head,
    )

    selected = graph.append(torch.tensor(2))
    torch.testing.assert_close(selected, torch.tensor([[17.0, 17.0, 22.0]]))
    with pytest.raises(RuntimeError, match="custom hidden-state projector"):
        _ = graph.full_scores
