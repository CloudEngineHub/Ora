"""Real TRT verification against stock-kernel prefix states and an ordinary-decode continuation.

Needs an H200-class GPU and a converted Qwen3.5 eviction artifact (``ONE_MODEL_TRT_ARTIFACT``).
"""

import os
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

pytestmark = pytest.mark.gpu

ARTIFACT = os.environ.get("ONE_MODEL_TRT_ARTIFACT")


@pytest.fixture(scope="module", params=["bf16", "fp8-row"])
def model(request):
    if ARTIFACT is None or not torch.cuda.is_available():
        pytest.skip("set ONE_MODEL_TRT_ARTIFACT to a converted artifact on a CUDA machine")
    pytest.importorskip("tensorrt_llm")
    from scripts import serve_qwen35_trt_streaming as serve

    return serve._load_engine(Path(ARTIFACT), max_seq_len=8192, decoder_weights=request.param).model


def _append(model, session, ids):
    start = session.positions.next_position
    positions = torch.arange(start, start + ids.numel(), device=ids.device).view(1, 1, -1).expand(3, 1, -1)
    return model.eviction_append(session, input_ids=ids, position_ids=positions, mrope_span=ids.numel())


def _record_prefix_bindings(bindings, accepted, states):
    def convolution(x, *args, conv_states, **kwargs):
        history = torch.cat((conv_states[0], x), dim=-1)
        width = conv_states.shape[-1]
        states["conv_state"] = history[:, accepted : accepted + width].unsqueeze(0).clone()
        return bindings.causal_conv1d_fn(x, *args, conv_states=conv_states, **kwargs)

    def recurrent(**kwargs):
        prefix_state = kwargs["initial_state_source"].clone()
        prefix = {name: kwargs[name][:, :accepted] for name in ("q", "k", "v", "g", "beta")}
        bindings.fused_recurrent_gated_delta_rule_update(
            **{
                **kwargs,
                **prefix,
                "initial_state_source": prefix_state,
                "cu_seqlens": torch.tensor([0, accepted], device=prefix_state.device),
                "disable_output_calculation": True,
            }
        )
        states["recurrent_state"] = prefix_state
        return bindings.fused_recurrent_gated_delta_rule_update(**kwargs)

    return replace(
        bindings,
        causal_conv1d_fn=convolution,
        fused_recurrent_gated_delta_rule_update=recurrent,
    )


@pytest.mark.parametrize("accepted", [2, 7, 16])
def test_commit_verify_matches_stock_prefix_states_and_decode_continuation(model, accepted):
    from ora.inference.trtllm.single_row_gemm import fp8_small_m_rows

    torch.manual_seed(accepted)
    prefix, block, probe = (torch.randint(0, 200000, (n,), device="cuda") for n in (300, 16, 1))
    sessions = []
    for _ in range(3):
        session = model.open_eviction_session(recurrent=True, transactional=False)
        session.allocate_attention_storage(4096)
        _append(model, session, prefix)
        session.finish_turn("preserve")
        _append(model, session, prefix[:7])
        sessions.append(session)
    speculative, plain, reference = sessions
    # Record accepted-prefix states from an ordinary full-block forward. Its projections and attention
    # have the verifier's batch shape; only stock convolution and recurrence compute the reference.
    expected_states = {}
    with ExitStack() as stack:
        for layer_id, cursor in reference._gdn_cursors.items():
            expected_states[layer_id] = {}
            stack.enter_context(
                patch.object(
                    cursor._runner,
                    "_bindings",
                    _record_prefix_bindings(cursor._runner._bindings, accepted, expected_states[layer_id]),
                )
            )
        with fp8_small_m_rows():
            _append(model, reference, block)
    speculative.begin_verify(16)
    with fp8_small_m_rows():
        _append(model, speculative, block)
    speculative.commit_verify(accepted)
    _append(model, plain, block[:accepted])
    for session in (speculative, plain):
        assert session.attention_cache.transient_tokens == 7 + accepted
        assert session.state.physical_tokens == 307 + accepted
    for layer_id, cursor in speculative._gdn_cursors.items():
        for name in ("recurrent_state", "conv_state"):
            a, b = getattr(cursor._state, name).float(), expected_states[layer_id][name].float()
            assert (a - b).norm() <= 1e-2 * b.norm(), name
    # The real short append separately checks the continuation across batching and kernel rounding.
    hidden = [_append(model, session, probe).hidden_states.float() for session in (speculative, plain)]
    assert torch.nn.functional.cosine_similarity(hidden[0], hidden[1]).item() > 0.999
    for session in sessions:
        session.close()


@pytest.mark.parametrize(
    ("top_k", "draft_temperature", "temperature"),
    [(10, 0.0, 0.1), (0, 0.0, 0.7), (100, 0.0, 1.0), (10, 0.5, 0.1), (10, 0.0, 0.0)],
)
def test_verify_graph_runs_every_sampling_contract(model, tmp_path, top_k, draft_temperature, temperature):
    """Each sampling contract captures and replays (sparse top-k, dense full-vocabulary or wide top-k, sampled
    drafts, greedy text), keeps a valid prefix and emits in-vocabulary tokens."""
    from ora.inference.trtllm.dflash import DFlashDrafter, DFlashDrafterWeights
    from ora.inference.trtllm.feature_tap import DEFAULT_DRAFTER_TARGET_LAYERS, TargetFeatureTap

    drafter_dir = os.environ.get("ONE_MODEL_DFLASH_DRAFTER")
    if drafter_dir is None:
        pytest.skip("set ONE_MODEL_DFLASH_DRAFTER to a drafter checkpoint")
    torch.manual_seed(0)
    session = model.open_eviction_session(recurrent=True, transactional=False)
    session.allocate_attention_storage(8192)
    session.feature_tap = TargetFeatureTap(
        DEFAULT_DRAFTER_TARGET_LAYERS, hidden_size=4096, max_rows=4096, device="cuda"
    )
    lm_head = model.llm.lm_head.weight
    weights = DFlashDrafterWeights.load(drafter_dir, lm_head=lm_head, device="cuda")
    drafter = DFlashDrafter(
        weights, embed_tokens=model.llm.model.embed_tokens.weight, lm_head=lm_head, capacity_rows=8192
    )
    _append(model, session, torch.randint(0, 200000, (500,), device="cuda"))
    drafter.ingest(0, session.feature_tap.features(500))
    graph = drafter.verify_graph(
        model, session, lm_head=lm_head, top_k=top_k, vocabulary_limit=248077, keep_token_id=None,
        excluded_token_id=None, stop_token_id=248046, task_done_token_id=None, draft_temperature=draft_temperature,
    )  # fmt: skip
    drafter.anchor_token.fill_(1000)
    drafter.anchor_row.fill_(drafter.rows)
    for _ in range(4):
        graph.launch(temperature)
        accepted, kept, next_token, _, *drafts = graph.collect()
        assert 0 <= accepted <= drafter.config.block_size - 1 and 1 <= kept <= accepted + 1
        assert 0 <= next_token < 248077 and all(0 <= d < 248077 for d in drafts)
