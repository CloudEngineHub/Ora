"""CPU integration coverage for TRT video chat and its persisted adapter configuration."""

from __future__ import annotations

import copy
import hashlib
import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import ora.inference.qwen3_5_trt_chat as chat_module
import ora.inference.qwen3_5_video_chat as native_chat
from ora.data.types import BaseObservation
from ora.inference.trtllm._runtime import GDNLayerRuntimeState, Qwen35EvictionAppendRequest, Qwen35EvictionRuntime
from ora.inference.trtllm.text_graph import CudaTextGraph

pytestmark = pytest.mark.cpu


class _Decoder:
    def __init__(self, tokenizer, thinking=False):
        self.thinking, self.first = thinking, True

    def push(self, token_id):
        prefix = "<think>\n" if self.thinking and self.first else ""
        self.first = False
        return prefix + {1: "A", 2: "B", 7: "<|im_start|>", 8: "<|reserved_0|>", 9: "[base9]"}[token_id]

    def finish(self):
        return ""


class _GDNRunner:
    token_dim = 0

    def empty_state(self):
        return GDNLayerRuntimeState()

    def clone_state(self, state):
        return copy.deepcopy(state)

    def run_recurrent(self, hidden, state):
        if not state.initialized:
            state.conv_state, state.recurrent_state = torch.zeros(1), torch.zeros(1)
        state.conv_state += hidden.shape[0]
        state.recurrent_state += hidden.sum()
        return hidden


class _Model:
    def __init__(self):
        self.appends, self.vision_calls = [], []
        self.candidates, self.head_calls = [1, 2, 4], 0
        self.mm_encoder = SimpleNamespace(
            visual=SimpleNamespace(patch_embed=SimpleNamespace(proj=SimpleNamespace(weight=torch.zeros(1)))),
            encode_batched=self._vision,
        )

    def open_eviction_session(self, *, recurrent, transactional):
        assert recurrent and not transactional
        return Qwen35EvictionRuntime(register_models=False).open_session_with_runners(
            gdn_runners={0: _GDNRunner()}, attention_layer_ids=(1,), recurrent=recurrent, transactional=transactional
        )

    def text_embedding_layer(self, ids):
        return ids[:, None].float().expand(-1, 3).clone()

    def _vision(self, pixels, grids):
        self.vision_calls.append((pixels.clone(), grids.clone()))
        return torch.arange(1, grids.shape[0] + 1, dtype=pixels.dtype)[:, None].expand(-1, 3) * 100

    def eviction_append(self, session, *, position_ids, mrope_span, input_ids=None, inputs_embeds=None):
        embeddings = self.text_embedding_layer(input_ids) if inputs_embeds is None else inputs_embeds
        self.appends.append((input_ids, embeddings.clone(), position_ids.clone(), mrope_span))
        key = embeddings[:, 0].reshape(1, 1, -1, 1)
        result = session.append(
            Qwen35EvictionAppendRequest(
                token_count=embeddings.shape[0],
                mrope_span=mrope_span,
                gdn_hidden_states={0: embeddings},
                attention_key_values={1: (key, key + 0.5)},
            )
        )
        return SimpleNamespace(hidden_states=result.gdn_outputs[0][-1:])

    def eviction_full_scores_from_hidden(self, hidden):
        token = self.candidates[min(self.head_calls, len(self.candidates) - 1)]
        self.head_calls += 1
        scores = torch.full((1, 16), -20.0)
        scores[:, token] = 10
        # Rows beyond the native language cutoff win unmasked sampling.
        scores[:, [10, 11, 12, 15]] = 100
        return scores


class _EagerGraph:
    """Use the real recurrent/cache transaction API without GPU capture."""

    def __init__(self, model, session, *, capacity_tokens):
        self.model, self.session, self.capacity_tokens = model, session, capacity_tokens
        self.reset_count = 0

    def reset(self):
        self.reset_count += 1

    def append(self, token):
        result = self.model.eviction_append(
            self.session,
            input_ids=token.reshape(1),
            position_ids=torch.full((3, 1, 1), self.session.positions.next_position),
            mrope_span=1,
        )
        return self.model.eviction_full_scores_from_hidden(result.hidden_states)

    def disable(self):
        self.session.disable_single_token_graph()


def _prefix(video=False):
    ids = torch.tensor([0, 11, 10, 0, 10, 0, 10, 0]) if video else torch.tensor([0, 0])
    positions = torch.tensor([0, 1, 2, 3, 2, 3, 2, 3]) if video else torch.arange(2)
    preserved = torch.tensor([True, False, False, True] if video else [True]).repeat_interleave(2)
    return {
        "input_ids": ids,
        "position_ids": positions.expand(3, -1).clone(),
        "attention_mask": torch.ones_like(ids),
        "mm_token_type_ids": torch.tensor([0, 1, 2, 0, 2, 0, 2, 0]) if video else torch.zeros_like(ids),
        "eviction_step_ids": torch.arange(4).repeat_interleave(2) if video else torch.zeros_like(ids),
        "eviction_preserved": preserved,
        "pixel_values": torch.full((4, 6), 255, dtype=torch.uint8) if video else None,
        "image_grid_thw": torch.tensor([[1, 2, 2]]) if video else None,
        "pixel_values_videos": torch.zeros((12, 6), dtype=torch.uint8) if video else None,
        "video_grid_thw": torch.tensor([[3, 2, 2]]) if video else None,
    }


def _obs(text="Describe."):
    return BaseObservation(kind="vlm", messages=[{"role": "user", "content": [{"type": "text", "text": text}]}])


@pytest.fixture
def make_chat(monkeypatch):
    monkeypatch.setattr(chat_module, "CudaTextGraph", _EagerGraph)
    monkeypatch.setattr(native_chat, "StableTextDecoder", _Decoder)

    def make(*, video=False, capacity=128):
        def prepare(obs, *, enable_thinking):
            adapter.calls.append(enable_thinking)
            return copy.deepcopy(adapter.prepared)

        adapter = SimpleNamespace(
            cfg=SimpleNamespace(eviction=True),
            processor=SimpleNamespace(tokenizer=SimpleNamespace(encode=lambda text, **kwargs: [3])),
            text_vocabulary_size=10,
            _image_stats=((0.5,) * 3, (0.5,) * 3),
            _hf_config=SimpleNamespace(
                image_token_id=11,
                video_token_id=10,
                vision_config=SimpleNamespace(spatial_merge_size=2),
                text_config=SimpleNamespace(eos_token_id=2, max_position_embeddings=10000),
            ),
            _get_special_token_ids=lambda: (7, 4, 5, 6),
            prepare_text_prefix=prepare,
            prepared=_prefix(video),
            calls=[],
        )
        return chat_module.TrtVideoChat(
            adapter, _Model(), device="cpu", max_context_tokens=capacity, allow_recurrent_approximation=True
        )

    return make


def _followup(chat):
    prepared = copy.deepcopy(chat.adapter.prepared)
    tail = torch.tensor([0, 0])
    next_position = chat._session.positions.next_position
    prepared["input_ids"] = torch.cat((chat._cached_ids, tail))
    prepared["position_ids"] = torch.cat(
        (chat._cached_positions, torch.arange(next_position, next_position + 2).expand(3, -1)), dim=-1
    )
    prepared["attention_mask"] = torch.ones_like(prepared["input_ids"])
    prepared["mm_token_type_ids"] = torch.cat((chat._cached_types, torch.zeros_like(tail)))
    prepared["eviction_preserved"] = torch.cat((chat._cached_preserved, torch.ones(2, dtype=torch.bool)))
    prepared["eviction_step_ids"] = torch.cat((chat._cached_steps, (chat._cached_steps[-1] + 1).expand(2)))
    chat.adapter.prepared = prepared
    chat.model.head_calls = 0


@pytest.mark.parametrize(
    "video,reused,capacity", [(False, False, 6), (True, False, 6), (False, True, 8), (True, True, 10)]
)
def test_capacity_is_rejected_before_embedding_or_prefill(make_chat, monkeypatch, video, reused, capacity):
    chat = make_chat(video=video, capacity=capacity)
    if reused:
        list(chat.stream_text_deltas(_obs(), max_new_tokens=1))
        _followup(chat)
    appends, vision_calls = len(chat.model.appends), len(chat.model.vision_calls)

    def unexpected(*args, **kwargs):
        raise AssertionError("oversized request reached embedding")

    monkeypatch.setattr(chat, "_embed_prefix", unexpected)
    with pytest.raises(ValueError, match="fixed K/V capacity"):
        list(chat.stream_text_deltas(_obs(), max_new_tokens=2 if reused else 4))
    assert (len(chat.model.appends), len(chat.model.vision_calls)) == (appends, vision_calls)
    assert chat._cached_ids is None
    assert chat._session.state.physical_tokens == 0


@pytest.mark.parametrize(
    "candidates,expected,limit,reason",
    [
        ([1, 2, 4], ["A", "B"], 4, "stop"),
        ([7, 8, 9, 4], ["<|im_start|>", "<|reserved_0|>", "[base9]"], 4, "stop"),
        ([2, 4], ["B"], 2, "stop"),
        ([1, 2, 4], ["A"], 1, "length"),
    ],
)
def test_native_vocabulary_canonical_suffix_and_cache_reuse(make_chat, candidates, expected, limit, reason):
    chat = make_chat()
    chat.model.candidates = candidates
    prepared = chat.adapter.prepare_text_prefix(_obs(), enable_thinking=False)
    assert list(chat.stream_text_deltas(_obs(), limit, model_input=prepared)) == expected
    assert len(chat.adapter.calls) == 1
    assert chat.last_diagnostics["finish_reason"] == reason
    assert chat.last_diagnostics["generated_tokens"] == len(expected)
    assert chat._cached_ids[2:].tolist() == [*candidates[: len(expected)], 4, 3]
    resident, _ = chat._session.attention_cache.resident(1)
    assert resident.flatten().tolist() == chat._cached_ids.tolist()
    assert chat._session.state.turn_tokens == 0
    assert chat._session.state.physical_tokens == chat._cached_ids.numel()
    _followup(chat)
    appends_before = len(chat.model.appends)
    assert list(chat.stream_text_deltas(_obs(), max_new_tokens=1)) == expected[:1]
    assert chat.last_diagnostics["cache_reused"]
    assert chat.model.appends[appends_before][1].shape[0] == 2
    assert chat._session.state.physical_tokens == chat._cached_ids.numel()


@pytest.mark.parametrize(
    "field",
    [
        None,
        "input_ids",
        "position_ids",
        "eviction_preserved",
        "mm_token_type_ids",
        "eviction_step_ids",
        "reasoning",
        "frames",
    ],
)
def test_video_cache_matches_history_layout_and_bound_frames(make_chat, field):
    chat, obs = make_chat(video=True), _obs()
    bound = {
        "type": "video",
        "frames": torch.zeros(2, 3, 2, 2, dtype=torch.uint8),
        "timestamps": torch.tensor([0.0, 0.5]),
        "window": (0.0, 1.0),
    }
    obs.messages[0]["content"].insert(0, bound)
    assert list(chat.stream_text_deltas(obs, max_new_tokens=1, enable_thinking=field == "reasoning")) == [
        "<think>\nA" if field == "reasoning" else "A"
    ]
    _followup(chat)
    # Keep the new layout valid while changing historical identity.
    if field == "eviction_step_ids":
        chat.adapter.prepared[field] += 1
    elif field == "eviction_preserved":
        chat.adapter.prepared[field][:2] = False
        chat.adapter.prepared["eviction_step_ids"][:2] = -1
    elif field == "reasoning":
        chat.adapter.prepared["input_ids"][8] = 5
    elif field == "frames":
        bound["frames"][0, 0, 0, 0] = 1
    elif field is not None:
        chat.adapter.prepared[field].view(-1)[0] += 1
    list(chat.stream_text_deltas(obs, max_new_tokens=1))
    assert chat.last_diagnostics["cache_reused"] == (field is None)
    assert len(chat.model.vision_calls) == (1 if field is None else 2)
    assert chat._graph.reset_count == 0
    assert chat.adapter.calls == [field == "reasoning", False]


@pytest.mark.parametrize("reuse", [False, True])
def test_video_prefill_normalization_eviction_and_resident_capacity(make_chat, reuse):
    chat = make_chat(video=True, capacity=12 if reuse else 7)
    chat.model.mm_encoder.visual.patch_embed.proj.weight = torch.zeros(1, dtype=torch.bfloat16)
    if not reuse:
        assert chat.adapter.prepared["input_ids"].numel() > chat.max_context_tokens
    list(chat.stream_text_deltas(_obs(), max_new_tokens=1))
    assert len(chat.model.vision_calls) == 1
    pixels, grids = chat.model.vision_calls[0]
    assert pixels.dtype == torch.bfloat16
    assert grids.dtype == torch.long
    assert grids.tolist() == [[1, 2, 2]] * 4
    torch.testing.assert_close(pixels[:4], torch.ones_like(pixels[:4]))
    torch.testing.assert_close(pixels[4:], -torch.ones_like(pixels[4:]))
    for step, (_, embeddings, positions, span) in enumerate(chat.model.appends[:4]):
        assert span == 2
        assert embeddings.dtype == torch.float32
        assert embeddings[int(step == 0)].tolist() == [100 * (step + 1)] * 3
        torch.testing.assert_close(positions[:, 0], chat.adapter.prepared["position_ids"][:, step * 2 : step * 2 + 2])
    # GDN consumes every patch. K/V retains the opening and last temporal unit.
    assert chat._session.state.physical_tokens == 11
    assert chat._session.attention_cache.preserved_tokens == 7
    assert chat._session.positions.next_position == 7
    if reuse:
        _followup(chat)
        assert list(chat.stream_text_deltas(_obs(), max_new_tokens=1)) == ["A"]
        assert chat.last_diagnostics["cache_reused"]
        assert len(chat.model.vision_calls) == 1
        assert chat._session.state.physical_tokens == 16
        assert chat._session.attention_cache.preserved_tokens == chat.max_context_tokens == 12


def test_cancel_clears_recurrent_kv_and_request(make_chat):
    chat = make_chat()
    stream = chat.stream_text_deltas(_obs(), max_new_tokens=32)
    assert next(stream) == "A"
    stream.close()
    assert chat.last_diagnostics == {}
    assert chat._cached_ids is None
    assert chat._session.state.physical_tokens == 0
    assert chat._session.attention_cache.preserved_tokens == 0
    assert chat._session._gdn_cursors[0].n_tokens == 0
    assert chat._graph.reset_count == 1


def test_independent_requests_rewind_on_the_same_storage(make_chat):
    chat = make_chat()
    list(chat.stream_text_deltas(_obs(), max_new_tokens=1))
    cache = chat._session.attention_cache
    keys, _ = cache.resident(1)
    expected_keys = keys.clone()
    state = chat._session._gdn_cursors[0]._state
    expected_recurrent = state.recurrent_state.clone()
    chat.model.head_calls = 0
    list(chat.stream_text_deltas(_obs(), max_new_tokens=1))
    repeated_keys, _ = cache.resident(1)
    assert not chat.last_diagnostics["cache_reused"]
    assert repeated_keys.data_ptr() == keys.data_ptr()
    assert state is chat._session._gdn_cursors[0]._state
    torch.testing.assert_close(repeated_keys, expected_keys)
    torch.testing.assert_close(state.recurrent_state, expected_recurrent)


@pytest.mark.parametrize("failure,message", [("decode", "failed decode"), ("eos", "selected logits must be finite")])
def test_request_error_resets_cached_state_and_allows_retry(make_chat, monkeypatch, failure, message):
    chat = make_chat()
    list(chat.stream_text_deltas(_obs(), max_new_tokens=1))
    _followup(chat)
    append = chat._graph.append

    def fail(token):
        append(token)
        raise RuntimeError("failed decode")

    with monkeypatch.context() as patch:
        if failure == "decode":
            patch.setattr(chat._graph, "append", fail)
        elif failure == "eos":
            scores = torch.zeros(1, 16)
            scores[0, chat._im_end_id] = float("nan")
            patch.setattr(chat.model, "eviction_full_scores_from_hidden", lambda hidden: scores)
        with pytest.raises(RuntimeError, match=message):
            list(chat.stream_text_deltas(_obs(), max_new_tokens=4))
    assert chat.last_diagnostics == {}
    assert chat._cached_ids is None
    assert chat._session.state.physical_tokens == 0
    assert chat._session.attention_cache.preserved_tokens == 0
    assert chat._session._gdn_cursors[0].n_tokens == 0
    chat.adapter.prepared, chat.model.head_calls = _prefix(), 0
    assert list(chat.stream_text_deltas(_obs(), max_new_tokens=4)) == ["A", "B"]


@torch.inference_mode()
def test_text_graph_restores_state_when_warmup_projection_fails(make_chat, monkeypatch):
    chat = make_chat()
    list(chat.stream_text_deltas(_obs(), max_new_tokens=1))
    session = chat._session
    before = session.export_portable_state()

    def fail(hidden):
        raise RuntimeError("warmup failed after mutation")

    monkeypatch.setattr(chat.model, "eviction_full_scores_from_hidden", fail)
    graph = CudaTextGraph(chat.model, session, capacity_tokens=chat.max_context_tokens)
    with pytest.raises(RuntimeError, match="warmup failed"):
        graph.append(torch.tensor(6))
    after = session.export_portable_state()
    assert after.pop("schema") == before.pop("schema")
    torch.testing.assert_close(after, before)
    assert int(session.attention_cache._graph_write_index) == before["preserved_tokens"]
    assert int(session.attention_cache.graph_resident_length) == before["preserved_tokens"] + 1
    assert graph.capture_count == 0 and graph._graph is None


@pytest.mark.parametrize(
    "defect,error,message",
    [
        (None, None, None),
        ("hash", ValueError, "SHA-256"),
        ("root", ValueError, "checkpoint-root"),
        ("class", TypeError, "Qwen3_5ActionModelCfg"),
        ("arch", ValueError, "colocated model/tokenizer"),
    ],
)
def test_checkpoint_sidecar_integrity(tmp_path, defect, error, message):
    from ora.models.qwen3_5_action.config import Qwen3_5ActionModelCfg

    raw = Qwen3_5ActionModelCfg(eviction=True, action_protocol="direct_action_v1").model_dump(mode="json")
    raw["arch_source"] = "Qwen/Qwen3.5-9B" if defect == "arch" else "."
    if defect == "class":
        raw["class_path"] = "ora.models.qwen3_5.vlm_model:Qwen3_5ModelCfg"
    sidecar = tmp_path / "one_model_config.json"
    sidecar.write_text(json.dumps(raw))
    metadata = {"path": sidecar.name, "sha256": hashlib.sha256(sidecar.read_bytes()).hexdigest()}
    if defect == "hash":
        metadata["sha256"] = "0" * 64
    elif defect == "root":
        outside = tmp_path.parent / f"{tmp_path.name}-outside.json"
        sidecar.rename(outside)
        sidecar.symlink_to(outside)
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5", "text_config": {}, "one_model_native_config": metadata})
    )
    with pytest.raises(error, match=message) if defect else nullcontext():
        cfg = chat_module._load_chat_cfg(tmp_path)
    if not defect:
        assert cfg.arch_source == str(tmp_path.resolve())
        assert cfg.pretrained is None
        assert cfg.eviction


@pytest.mark.requires_hf_hub
def test_serving_limit_overrides_saved_limit_after_validation_with_real_adapter(monkeypatch):
    from ora.models.qwen3_5.adapter import Qwen3_5ModelAdapter
    from ora.models.qwen3_5.vlm_model import Qwen3_5ModelCfg

    saved = Qwen3_5ModelCfg(arch_source="Qwen/Qwen3.5-9B", eviction=True, max_token_len=8)
    obs = _obs("hello " * 20)
    with pytest.raises(ValueError, match="max_token_len=8"):
        Qwen3_5ModelAdapter(saved).prepare_text_prefix(obs)

    def load(checkpoint):
        assert checkpoint.name == "engine"
        assert saved.max_token_len == 8
        return saved

    class AdapterProbe(chat_module.TrtVideoChat):
        def __init__(self, adapter, model, **kwargs):
            self.adapter = adapter
            self.strict_video_token_budget = kwargs["strict_video_token_budget"]
            self.video_token_budget = kwargs["video_token_budget"]

    monkeypatch.setattr(chat_module, "_load_chat_cfg", load)
    monkeypatch.setattr(chat_module, "_load_engine", lambda *args, **kwargs: SimpleNamespace(model=None))
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    chat = AdapterProbe.from_checkpoint(
        "engine",
        max_input_tokens=128,
        allow_recurrent_approximation=True,
        strict_video_token_budget=True,
        video_token_budget=8192,
    )
    prefix = chat.adapter.prepare_text_prefix(obs)
    assert 8 < prefix["input_ids"].numel() < 128
    assert saved.max_token_len == 8
    assert chat.strict_video_token_budget
    assert chat.video_token_budget == 8192
    with pytest.raises(ValueError, match="max_token_len=128"):
        chat.adapter.prepare_text_prefix(_obs("hello " * 200))


def test_trt_video_decode_forwards_sampling_configuration(make_chat, monkeypatch):
    decode = Mock(return_value={"type": "video"})
    monkeypatch.setattr(native_chat, "decode_chat_video", decode)
    chat = make_chat()
    chat.strict_video_token_budget = True
    chat.video_token_budget = 4096
    assert chat.decode_video("clip.mp4", max_decoded_bytes=321) == {"type": "video"}
    decode.assert_called_once_with(
        "clip.mp4",
        chat.adapter.cfg,
        token_budget=4096,
        max_decoded_bytes=321,
        strict_video_token_budget=True,
    )
