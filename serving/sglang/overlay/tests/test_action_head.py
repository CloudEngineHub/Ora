"""action_head: sub-vocabulary lm_head == full lm_head on the action columns (real policy lm_head, bf16)."""
import sys, torch
from safetensors import safe_open
ck = sys.argv[1]
with safe_open(f"{ck}/model.safetensors", "pt", device="cuda") as f:
    name = next(k for k in f.keys() if k.endswith("lm_head.weight"))
    W = f.get_tensor(name)
U = torch.tensor(sorted(set(range(W.shape[0] - 4096 * 2, W.shape[0])) | {5, 11, 248044}), device="cuda")  # stand-in
if len(sys.argv) > 2:
    U = torch.tensor([int(t) for t in sys.argv[2].split(",")], device="cuda")
Ws = W.index_select(0, U).contiguous()
torch.manual_seed(0); worst, neq = 0.0, 0
for M in (1, 2, 4, 8, 12, 16, 20, 28, 40, 64, 160):
    h = (torch.randn(M, W.shape[1], device="cuda") * 2).to(W.dtype)
    full = torch.matmul(h, W.T)[:, U]
    sub = torch.matmul(h, Ws.T)
    torch.testing.assert_close(full, sub, atol=0.1, rtol=0.01)
    d = (full.float() - sub.float()).abs().max().item(); worst = max(worst, d); neq += int(not torch.equal(full, sub))
    print(f"M={M:3d} equal={torch.equal(full, sub)} max|d|={d:.3g}")
print(f"|U|={len(U)} vocab={W.shape[0]} worst={worst:.3g} unequal_shapes={neq}")
