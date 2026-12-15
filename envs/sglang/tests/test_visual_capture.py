"""Capture actual compact prefill row layouts and reject incomplete transport."""

import weakref
from types import SimpleNamespace

import pytest
import torch
from sglang.srt.managers.schedule_batch import FINISH_ABORT, Modality, MultimodalDataItem
from sglang.srt.session.visual_capture import VisualCapture, capture_visual_rows, collect_visual_payloads


def mm(offsets, modality=Modality.IMAGE):
    return SimpleNamespace(mm_items=[MultimodalDataItem(modality=modality, offsets=offsets)])


def unpack(value):
    assert value["capture_abi"] == "qwen35-actor-postcast-image-v2"
    assert type(value["data"]) is bytes
    assert "sha256" not in value
    return torch.frombuffer(bytearray(value["data"]), dtype=torch.bfloat16).reshape(value["shape"])


def test_export_preserves_all_bf16_bits_in_independent_immutable_bytes():
    values = torch.arange(65_536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).reshape(256, 256)
    expected = values.view(torch.uint8).numpy().tobytes()
    capture = VisualCapture(resident_start=0, physical_start=0)
    capture.expect(list(range(256)))
    capture.append(list(range(256)), values)
    owned = capture.parts[0]
    assert owned.data_ptr() != values.data_ptr()
    values.zero_()

    payload = capture.export()
    assert payload["token_indices"] == list(range(256))
    assert payload["shape"] == [256, 256]
    assert payload["dtype"] == "bfloat16"
    assert unpack(payload).view(torch.uint8).numpy().tobytes() == expected
    owned.zero_()
    assert payload["data"] == expected
    assert not capture.parts and not capture.events


def test_export_synchronizes_pending_copies_before_materializing_bytes():
    capture = VisualCapture(resident_start=0, physical_start=0)
    capture.expect([0])
    capture.append([0], torch.zeros((1, 4), dtype=torch.bfloat16))
    owned = capture.parts[0]
    synchronized = []

    def synchronize():
        owned.fill_(7)
        synchronized.append(True)

    capture.events.append(SimpleNamespace(synchronize=synchronize))
    payload = capture.export()
    assert synchronized == [True]
    torch.testing.assert_close(unpack(payload), torch.full((1, 4), 7, dtype=torch.bfloat16), rtol=0, atol=0)
    assert not capture.events


@pytest.mark.parametrize("part_count", [1, 2])
def test_export_releases_owned_parts_after_sync_and_keeps_payload_alive(monkeypatch, part_count):
    capture = VisualCapture(resident_start=0, physical_start=5)
    capture.expect(list(range(part_count)))
    synchronized = []
    owned_refs = []
    for index in range(part_count):
        capture.append([index], torch.zeros((1, 4), dtype=torch.bfloat16))
        owned = capture.parts[-1]
        owned_refs.append(weakref.ref(owned))

        def synchronize(part=owned, ordinal=index):
            part.fill_(ordinal + 11)
            synchronized.append(ordinal)

        capture.events.append(SimpleNamespace(synchronize=synchronize))
    del owned, synchronize
    concatenate = torch.cat
    concatenations = []

    def checked_cat(parts, dim):
        assert part_count > 1
        assert synchronized == list(range(part_count))
        concatenations.append(tuple(part.data_ptr() for part in parts))
        return concatenate(parts, dim=dim)

    monkeypatch.setattr(torch, "cat", checked_cat)
    payload = capture.export()
    assert len(concatenations) == (part_count > 1)
    assert synchronized == list(range(part_count))
    assert all(reference() is None for reference in owned_refs)
    assert not capture.parts and not capture.events
    del capture
    assert payload["token_indices"] == list(range(5, 5 + part_count))
    torch.testing.assert_close(
        unpack(payload),
        torch.tensor([[11 + index] * 4 for index in range(part_count)], dtype=torch.bfloat16),
        rtol=0,
        atol=0,
    )


def test_single_noncontiguous_part_preserves_logical_row_order(monkeypatch):
    values = torch.arange(12, dtype=torch.bfloat16).reshape(4, 3).T
    capture = VisualCapture(resident_start=0, physical_start=0)
    capture.expect([0, 1, 2])
    capture.append([0, 1, 2], values)
    assert not capture.parts[0].is_contiguous()

    def reject_cat(*args, **kwargs):
        raise AssertionError("A single capture part does not need concatenation.")

    monkeypatch.setattr(torch, "cat", reject_cat)
    torch.testing.assert_close(unpack(capture.export()), values, rtol=0, atol=0)


def test_compacted_interleaved_chunks_preserve_ownership_and_physical_positions():
    a = VisualCapture(resident_start=1, physical_start=10)
    b = VisualCapture(resident_start=0, physical_start=0)
    metadata = [mm([(1, 3)]), mm([(0, 1)])]
    first = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
    capture_visual_rows([a, b], metadata, [0, 0], [2, 2], first)
    first.zero_()
    second = torch.arange(20, 28, dtype=torch.bfloat16).reshape(2, 4)
    capture_visual_rows([a], [metadata[0]], [2], [2], second)
    second.zero_()
    a_payload, b_payload = a.export(), b.export()
    assert a_payload["token_indices"] == [10, 11, 12]
    assert b_payload["token_indices"] == [0, 1]
    torch.testing.assert_close(
        unpack(a_payload), torch.tensor([[4, 5, 6, 7], [20, 21, 22, 23], [24, 25, 26, 27]], dtype=torch.bfloat16)
    )
    torch.testing.assert_close(unpack(b_payload), torch.arange(8, 16, dtype=torch.bfloat16).reshape(2, 4))
    assert not a.parts and not b.parts
    with pytest.raises(RuntimeError, match="already exported"):
        a.export()


def test_retained_prefix_images_are_not_recaptured():
    capture = VisualCapture(resident_start=5, physical_start=100)
    metadata = mm([(1, 2), (6, 7)])
    values = torch.arange(20, dtype=torch.bfloat16).reshape(5, 4)
    capture_visual_rows([capture], [metadata], [5], [5], values)
    result = capture.export()
    assert result["token_indices"] == [101, 102]
    torch.testing.assert_close(unpack(result), values[1:3])


def test_incomplete_duplicate_and_changed_ownership_fail():
    capture = VisualCapture(resident_start=0, physical_start=0)
    capture.expect([1, 2])
    capture.append([1], torch.zeros((1, 4), dtype=torch.bfloat16))
    with pytest.raises(RuntimeError, match="incomplete"):
        capture.export()
    with pytest.raises(ValueError, match="duplicate"):
        capture.append([1], torch.zeros((1, 4), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="ownership changed"):
        capture.expect([1, 3])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_capture_requires_consumed_bf16_dtype(dtype):
    capture = VisualCapture(resident_start=0, physical_start=0)
    capture.expect([0])
    with pytest.raises(ValueError, match="post-cast BF16"):
        capture.append([0], torch.zeros((1, 4), dtype=dtype))


def test_inflight_and_aborted_requests_never_export_partial_features():
    capture = VisualCapture(resident_start=0, physical_start=0)
    capture.expect([0])
    capture.append([0], torch.ones((1, 4), dtype=torch.bfloat16))
    active = SimpleNamespace(visual_capture=capture, finished=lambda: False)
    other = SimpleNamespace(visual_capture=None, finished=lambda: False)
    assert collect_visual_payloads([active, other]) == [[], []]
    assert len(capture.parts) == 1
    active.finished = lambda: True
    active.finished_reason = FINISH_ABORT("cancelled")
    assert collect_visual_payloads([active, other]) == [[], []]
    assert not capture.parts


def test_completed_payload_remains_aligned_with_mixed_request_batch():
    capture = VisualCapture(resident_start=0, physical_start=0)
    capture.expect([0])
    capture.append([0], torch.ones((1, 4), dtype=torch.bfloat16))
    done = SimpleNamespace(visual_capture=capture, finished=lambda: True, finished_reason=None)
    other = SimpleNamespace(visual_capture=None, finished=lambda: True)
    rows = collect_visual_payloads([other, done, other])
    assert rows[0] == rows[2] == []
    assert rows[1][0]["token_indices"] == [0]


def test_real_multimodal_placement_captures_postcast_rows(monkeypatch):
    from sglang.srt.managers import mm_utils

    image_rows = torch.tensor([[1.001, 2.003, 3.005, 4.007], [5.009, 6.011, 7.013, 8.015]])
    mask = torch.tensor([[False], [True], [True], [False]])
    monkeypatch.setattr(mm_utils, "get_embedding_and_mask", lambda **kwargs: (image_rows, mask, kwargs["input_ids"]))
    monkeypatch.setattr(mm_utils, "get_server_args", lambda: None)
    item = MultimodalDataItem(modality=Modality.IMAGE, offsets=[(1, 2)], pad_value=11)
    capture = VisualCapture(resident_start=0, physical_start=0)
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_decode=lambda: False, is_target_verify=lambda: False),
        contains_mm_inputs=lambda: True,
        mm_inputs=[SimpleNamespace(mm_items=[item])],
        visual_captures=[capture],
        extend_prefix_lens_cpu=[0],
        extend_seq_lens_cpu=[4],
        spec_algorithm=None,
        input_embeds=None,
    )
    embedding = torch.nn.Embedding(12, 4, dtype=torch.bfloat16)
    output = mm_utils.prepare_mm_inputs(
        torch.tensor([0, 11, 11, 1]),
        batch,
        SimpleNamespace(get_input_embeddings=lambda: embedding),
        {},
        data_embedding_funcs={Modality.IMAGE: lambda items: image_rows},
    )
    captured = unpack(capture.export())
    torch.testing.assert_close(captured, output[[1, 2]], rtol=0, atol=0)
    torch.testing.assert_close(captured, image_rows.to(torch.bfloat16), rtol=0, atol=0)
    assert not torch.equal(captured.float(), image_rows)
