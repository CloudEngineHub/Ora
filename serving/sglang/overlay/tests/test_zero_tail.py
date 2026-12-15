"""gdn_prefill_graph._zero_tail_ == masked_fill(token_index >= n, 0) for random shapes / n (bitwise)."""
import sys, types, torch
sys.path.insert(0, __file__.rsplit("/tests/", 1)[0])
import gdn_prefill_graph as G
torch.manual_seed(0); ok = True
for T in (1, 63, 64, 65, 1000, 11392):
    for n in sorted({0, 1, T // 3, T - 1, T}):
        meta = types.SimpleNamespace(num_logical_tokens=torch.tensor([n], dtype=torch.int32, device="cuda"),
                                     token_index=torch.arange(T, dtype=torch.int32, device="cuda"))
        for shape, dim in (((T, 16, 128), 0), ((T, 32), 0), ((1, T, 32, 128), 1), ((T,), 0)):
            x = torch.randn(shape, device="cuda").to(torch.bfloat16) if len(shape) != 2 else torch.randn(shape, device="cuda")
            x[..., :1] = float("nan") if x.dtype == torch.float32 else x[..., :1]
            m = (meta.token_index >= meta.num_logical_tokens).view(*([1] * dim), -1, *([1] * (x.dim() - dim - 1)))
            ref = x.masked_fill(m, 0); y = x.clone(); G._zero_tail_(y, meta, dim)
            same = torch.equal(torch.nan_to_num(ref, 7.0), torch.nan_to_num(y, 7.0)) and torch.equal(ref.isnan(), y.isnan())
            ok &= same
            if not same: print("MISMATCH", shape, dim, n)
print("bitwise", ok); assert ok
