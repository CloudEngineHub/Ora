"""Target-feature tap used by drafters that condition on the target's own layer outputs."""

import pytest
import torch

from ora.inference.trtllm.feature_tap import TargetFeatureTap

pytestmark = pytest.mark.cpu


def test_tap_copies_only_tapped_layers_in_order():
    tap = TargetFeatureTap((1, 3), hidden_size=4, max_rows=8, device="cpu", dtype=torch.float32)
    for layer_id in range(4):
        tap.capture(layer_id, torch.full((5, 4), float(layer_id)))
    features = tap.features(5)
    assert features.shape == (5, 2, 4)
    assert torch.equal(features[:, 0], torch.full((5, 4), 1.0))
    assert torch.equal(features[:, 1], torch.full((5, 4), 3.0))


def test_tap_holds_the_latest_append_and_bounds_rows():
    tap = TargetFeatureTap((0,), hidden_size=2, max_rows=4, device="cpu", dtype=torch.float32)
    tap.capture(0, torch.arange(12.0).reshape(6, 2))
    assert torch.equal(tap.features(4)[:, 0], torch.arange(8.0).reshape(4, 2))
    tap.capture(0, torch.full((1, 2), -1.0))
    assert torch.equal(tap.features(2)[:, 0], torch.tensor([[-1.0, -1.0], [2.0, 3.0]]))
    with pytest.raises(RuntimeError, match="at most 4 rows"):
        tap.features(5)


def test_tap_rejects_duplicate_layers():
    with pytest.raises(ValueError, match="unique"):
        TargetFeatureTap((1, 1), hidden_size=2, max_rows=2, device="cpu")
