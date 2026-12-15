"""Exercise the serving runner's real prefill view construction on CPU."""

from types import SimpleNamespace

import pytest
import torch
from sglang.srt.layers.attention.linear import gdn_backend
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import PrefillCudaGraphRunner
from sglang.srt.session.visual_capture import VisualCapture


@pytest.mark.parametrize("retained", [False, True])
def test_prefill_replay_preserves_evicted_recurrence_and_capture_ownership(monkeypatch, retained):
    capture = VisualCapture(resident_start=0, physical_start=42)
    batch = ForwardBatch(
        forward_mode=ForwardMode.EXTEND,
        batch_size=2,
        input_ids=torch.arange(4),
        req_pool_indices=torch.tensor([1, 2]),
        seq_lens=torch.tensor([2, 9]),
        out_cache_loc=torch.arange(4),
        seq_lens_sum=11,
        positions=torch.arange(4),
        mrope_positions=torch.arange(12).reshape(3, 4),
        extend_seq_lens=torch.tensor([2, 2]),
        extend_prefix_lens=torch.tensor([0, 7]),
        extend_start_loc=torch.tensor([0, 2]),
        extend_seq_lens_cpu=[2, 2],
        extend_prefix_lens_cpu=[0, 7],
        extend_num_tokens=4,
        retained_recurrent_state=torch.tensor([retained, False]),
        visual_captures=[capture, None],
        kv_loc_plan=SimpleNamespace(bind_replay=lambda *a, **k: None),
    )
    slots = {name: getattr(batch, name) for name in ("input_ids", "positions", "out_cache_loc", "mrope_positions")}
    registry = SimpleNamespace(
        fill_from=lambda *a, **k: None,
        has_slot=lambda name: name in slots,
        get_slot=lambda name: SimpleNamespace(slice_for=lambda *_: slots[name]),
    )
    runner = SimpleNamespace(
        capture_num_tokens=[4],
        _pad_to_bucket=lambda *_: 4,
        max_context_size=None,
        buffer_registry=registry,
        _use_draft_input_embeds=False,
        static_draft_hidden_states=None,
        _next_token_logits_buffer=lambda *_: None,
        _prefill_logits_buffer_rows=lambda *_: 2,
        backend=object(),
        capture_return_pooled_hidden_states=False,
        _is_full_backend=False,
        _prefill_static_buffers=None,
        enable_cp_bcg_capture=False,
        _shape_key=lambda *_: None,
        _prepare_forward_metadata_for_replay=lambda *_: None,
        model_runner=SimpleNamespace(
            attn_tp_sequence_sharded=lambda *_: False,
            kv_index_translator=None,
            prepare_dummy_forward_batch=lambda value: value,
        ),
    )
    replay, _ = PrefillCudaGraphRunner.load_batch(runner, batch)
    assert replay.visual_captures is not None
    assert replay.visual_captures[0] is capture
    assert replay.visual_captures[1] is None
    torch.testing.assert_close(replay.mrope_positions, batch.mrope_positions, rtol=0, atol=0)
    observed = []

    def convolve(values, *args, **kwargs):
        observed.append(kwargs["has_initial_state"].tolist())
        return values

    monkeypatch.setattr(gdn_backend, "causal_conv1d_fn", convolve)
    backend = SimpleNamespace(
        forward_metadata=SimpleNamespace(conv_block_table=None, query_start_loc=torch.tensor([0, 2, 4]))
    )
    layer = SimpleNamespace(conv_weights=None, bias=None, activation=None)
    values = torch.arange(16).reshape(4, 4)
    gdn_backend.GDNAttnBackend._convolve_prefill(backend, layer, replay, values, None, None)
    assert observed == [[retained, True]]
    assert not torch.cuda.is_initialized()
