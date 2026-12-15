"""CPU checks of the actual GDN and MRoPE integration points."""

from types import SimpleNamespace

import pytest
import torch
from sglang.srt.layers.attention.linear import gdn_backend
from sglang.srt.model_executor import forward_batch_info
from sglang.srt.session.attention_eviction import AttentionEvictionState


@pytest.mark.parametrize(
    "retained, expected", [(None, [False, False, True]), ([True, False, True], [True, False, True])]
)
def test_convolution_initial_state_is_independent_of_attention_length(monkeypatch, retained, expected):
    calls = []

    def convolve(values, *args, **kwargs):
        calls.append(kwargs["has_initial_state"].tolist())
        return values

    monkeypatch.setattr(gdn_backend, "causal_conv1d_fn", convolve)
    batch = SimpleNamespace(
        extend_prefix_lens=torch.tensor([0, 0, 4]),
        retained_recurrent_state=None if retained is None else torch.tensor(retained),
        extend_seq_lens_cpu=[1, 1, 1],
    )
    backend = SimpleNamespace(
        forward_metadata=SimpleNamespace(conv_block_table=None, query_start_loc=torch.tensor([0, 1, 2, 3]))
    )
    layer = SimpleNamespace(conv_weights=None, bias=None, activation=None)
    values = torch.arange(12).reshape(3, 4)
    actual = gdn_backend.GDNAttnBackend._convolve_prefill(backend, layer, batch, values, None, None)
    assert calls == [expected]
    torch.testing.assert_close(actual, values)


@pytest.mark.parametrize("on_policy", [False, True])
def test_explicit_multimodal_positions_survive_extend_and_decode(monkeypatch, on_policy):
    monkeypatch.setattr(
        forward_batch_info,
        "get_exec",
        lambda: SimpleNamespace(deterministic=SimpleNamespace(rl_on_policy_target=None)),
    )
    monkeypatch.setattr(forward_batch_info, "is_true_on_policy_enabled", lambda: on_policy)
    state = AttentionEvictionState(physical_tokens=50)
    positions = [[3, 4, 4, 4], [3, 4, 4, 5], [3, 4, 5, 4]]
    request = state.prepare([1, 2, 3, 4], positions, evict_to=None, prefill_only=False)
    batch = SimpleNamespace(
        reqs=[SimpleNamespace(eviction_request=request), SimpleNamespace(eviction_request=None)],
        multimodal_inputs=[None, None],
        extend_lens=[3, 2],
        prefix_lens=[1, 5],
    )
    forward = SimpleNamespace(seq_lens_cpu=torch.tensor([4, 7]))
    model = SimpleNamespace(device="cpu")
    forward_batch_info.ForwardBatch._compute_mrope_positions_extend(forward, model, batch)
    torch.testing.assert_close(
        forward.mrope_positions,
        torch.tensor([[4, 4, 4, 5, 6], [4, 4, 5, 5, 6], [4, 5, 4, 5, 6]]),
    )
    forward.seq_lens_cpu = torch.tensor([6, 11])
    forward.seq_lens = forward.seq_lens_cpu
    forward_batch_info.ForwardBatch._compute_mrope_positions_decode(forward, model, batch)
    torch.testing.assert_close(forward.mrope_positions, torch.tensor([[7, 10], [7, 10], [7, 10]]))
