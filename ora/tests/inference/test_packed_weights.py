import pytest
import torch

from ora.inference.packed_weights import expand_row_weights


@pytest.mark.parametrize("w8a8", [False, True])
def test_row_scales_after_backend_rounding(w8a8):
    packed = torch.tensor([[1, -1], [2, 4]], dtype=torch.float8_e4m3fn)
    scales = torch.tensor([0.5, 2.0])
    replacement = torch.tensor([-1.125], dtype=torch.float8_e4m3fn)
    weights = {
        "proj.weight": packed,
        "proj.row_scale": scales,
        "proj.w8a8_indices": torch.tensor([1], dtype=torch.int32),
        "proj.w8a8_values": replacement.view(torch.uint8),
        "norm.weight": torch.ones(2),
    }
    expand_row_weights(weights, w8a8=w8a8)
    assert set(weights) == {"proj.weight", "norm.weight"}
    expected = torch.tensor([[0.5, -0.5625 if w8a8 else -0.5], [4, 8]], dtype=torch.bfloat16)
    torch.testing.assert_close(weights["proj.weight"], expected, rtol=0, atol=0)
    assert packed[0, 1].float().item() == -1
