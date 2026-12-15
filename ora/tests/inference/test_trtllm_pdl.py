"""PDL instructions are compiled into a kernel only when its PDL switch is on (SM90+); off, none are emitted."""

import pytest
import torch

pytestmark = pytest.mark.gpu


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("enabled", [False, True])
def test_pdl_instructions_follow_the_compile_time_switch(enabled):
    import triton
    import triton.language as tl

    from ora.inference.trtllm import pdl

    if enabled and torch.cuda.get_device_capability() < (9, 0):
        pytest.skip("griddepcontrol needs SM90")

    @triton.jit
    def _copy(src, dst, n, PDL: tl.constexpr):
        pdl.wait(PDL)
        offsets = tl.arange(0, 128)
        values = tl.load(src + offsets, mask=offsets < n)
        pdl.launch_dependents(PDL)
        tl.store(dst + offsets, values, mask=offsets < n)

    src = torch.arange(100, device="cuda", dtype=torch.float32)
    dst = torch.empty_like(src)
    compiled = _copy[(1,)](src, dst, 100, PDL=enabled, launch_pdl=enabled)
    torch.cuda.synchronize()
    assert torch.equal(dst, src)
    assert ("griddepcontrol" in compiled.asm["ptx"]) is enabled


def test_launch_options_disable_pdl_off_gpu():
    from ora.inference.trtllm import pdl

    assert pdl.launch_options(torch.zeros(1)) == {"launch_pdl": False, "PDL": False}
