"""Pin the image-only SGLang request and the launcher readiness contract."""

import os
from types import SimpleNamespace

import pytest
import torch
from fastapi.testclient import TestClient

from ora.inference.qwen3_5_chat_server import ChatServerCfg, create_app
from ora.inference.qwen3_5_sglang_chat import OraTextLogitProcessor, _image_request

pytestmark = pytest.mark.cpu


def test_multimodal_prefix_preserves_images_and_position_ids():
    adapter = SimpleNamespace(
        _hf_config=SimpleNamespace(image_token_id=4, vision_config=SimpleNamespace(spatial_merge_size=2)),
        _image_stats=((0, 0, 0), (1, 1, 1)),
    )
    ids = torch.tensor([1, 4, 2, 4, 3])
    positions = torch.tensor([[9, 10, 11, 12, 13], [9, 13, 11, 14, 13], [9, 14, 11, 15, 13]])
    prepared = {
        "input_ids": ids,
        "position_ids": positions,
        "image_grid_thw": torch.tensor([[1, 2, 2], [1, 2, 2]]),
        "pixel_values": torch.arange(8, dtype=torch.uint8)[:, None].expand(-1, 3),
    }
    request = _image_request(prepared, adapter, device="cpu")
    assert request["input_ids"] == ids.tolist()
    assert request["mrope_positions"] == (positions - 9).tolist()
    (image,) = request["image_data"]
    assert image["image_grid_thw"].tolist() == [[1, 2, 2], [1, 2, 2]]
    assert torch.equal(image["pixel_values"][:, 0], torch.arange(8, dtype=torch.bfloat16) / 255)


def test_action_tokens_are_masked_for_each_row():
    logits = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    masked = OraTextLogitProcessor()(logits, [{"text_vocabulary_size": 2}, {"text_vocabulary_size": 3}])
    assert masked.argmax(-1).tolist() == [1, 2]
    assert torch.isneginf(masked[0, 2:]).all() and torch.isneginf(masked[1, 3:]).all()


def test_health_identifies_server_process_and_preserves_status(tmp_path):
    app = create_app(SimpleNamespace(), ChatServerCfg(media_root=tmp_path, model_name="tiny-chat"))
    with TestClient(app) as client:
        status = {"model": "tiny-chat", "busy": False}
        assert client.get("/status").json() == status
        assert client.get("/health").json() == {**status, "pid": os.getpid()}
