import torch
from molmoact2_adapter.model import image_attention_groups


def test_joint_image_attention_without_cross_request_leakage():
    # One decode token, then two prompts. Labels between images remain causal.
    positions = torch.tensor([31, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3])
    mask = torch.tensor([0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0], dtype=torch.bool)
    got = image_attention_groups(mask, positions)
    assert len(got) == 2
    for (begin, end, queries, allow), region in zip(got, [(1, 8), (8, 12)], strict=True):
        start, stop = region
        local = mask[start:stop]
        reference = torch.ones(stop - start, stop - start, dtype=torch.bool).tril() | (local[:, None] & local[None, :])
        assert begin == start and end == int(queries[-1]) + 1
        assert queries.tolist() == (local.nonzero().flatten() + start).tolist()
        torch.testing.assert_close(allow, reference[queries - start, : end - start])
        # There are no valid keys after the last image for any of these queries.
        assert not reference[queries - start, end - start :].any()
