"""Verify serving images stay uint8 through preprocessing."""

import pytest

from ora.models.qwen3_5.adapter_utils import create_qwen3_5_processor


@pytest.mark.cpu
@pytest.mark.requires_hf_hub
def test_processor_keeps_uint8_passthrough_contract():
    """The processor must leave rescale/normalize OFF.

    ``pixel_values`` stay uint8 all the way to the GPU and are normalized in the
    model forward, so a processor that re-enabled either would double-normalize —
    silently, since shapes and dtypes downstream would still look plausible.

    Asserts the contract rather than a backend class name: the resolved class is a
    transformers-internal detail that ``_load_class_with_fallback`` can change
    without notice, and pinning it would make this test report on which backend
    was available rather than on the property the adapters depend on.
    """
    proc = create_qwen3_5_processor("Qwen/Qwen3.5-9B", min_pixels=65536, max_pixels=16777216)
    assert proc.image_processor.do_rescale is False, (
        "image processor has rescale ENABLED; pixel_values must stay uint8 for the "
        "GPU-side normalization in Qwen3_5Model.forward."
    )
    assert proc.image_processor.do_normalize is False, (
        "image processor has normalize ENABLED; the model forward normalizes, so this would double-normalize."
    )
