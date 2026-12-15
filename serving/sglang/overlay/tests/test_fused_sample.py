"""gc.sample (fused candidate sampler) == sampling compute()'s final logits, per verify row, token level.
Guard off: against the exact law softmax(L). Guard on (random chain): fused vs logits path, both Monte Carlo."""
import os, sys, types
import torch
sys.path[:0] = [sys.argv[1], sys.argv[2], os.path.join(sys.argv[1], "tests")]
os.environ.setdefault("TEST_N", "1")
import test_tail_graph as T  # builds the fake protocol; its law loop runs with N=1 (cheap)
import dflash_gpu_chain as gc

dev, B, N = "cuda", T.B, 20000
worst = 0.0
for guard_mode in (False, True):
    for seed in range(6):
        base, D, logits, entry = T.build(seed, guard_mode, seed % 2 == 1)
        R = D.shape[0]
        prep = gc.prepare(base, logits.device, logits.shape[-1])
        assert gc.sample_ok(prep, logits.shape[-1])
        dv = torch.tensor(prep.vals, dtype=torch.float64, device=dev)
        st = gc._fired_state(logits.device, 1)
        xs, ys = [], []
        for _ in range(N):
            st.zero_()
            xs.append(gc.sample(logits, D, entry.indices, dv, prep, B))
            if guard_mode:
                st.zero_()
                L, _ = gc.compute(logits, D, entry.indices, dv, prep, B)
                ys.append((L.float() - torch.empty_like(L).exponential_().log_()).argmax(-1).view(R, B))
        X = torch.stack(xs).view(N, -1)
        if not guard_mode:
            st.zero_()
            L, _ = gc.compute(logits, D, entry.indices, dv, prep, B)
            p = L.float().softmax(-1)
        else:
            Y = torch.stack(ys).view(N, -1)
        for row in range(R * B):
            e = torch.bincount(X[:, row], minlength=T.V).float() / N
            q = p[row] if not guard_mode else torch.bincount(Y[:, row], minlength=T.V).float() / N
            d = 0.5 * (e - q).abs().sum().item()
            worst = max(worst, d)
            assert d < (0.03 if not guard_mode else 0.05), (guard_mode, seed, row, d)
        print(f"guard={guard_mode} seed={seed}: ok", flush=True)
print(f"FUSED SAMPLE OK, worst token-level TV {worst:.3f}")
