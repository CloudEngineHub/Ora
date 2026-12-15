"""Tail graph (chain -> sample -> accept, one CUDA graph) has the law of chain + speculative sampling with one-hot q.

Guard off: the chain is deterministic, so the accept-length law and the bonus law at each accept length are exact
(prod p_j(d_j+1), then p without the rejected draft); the replayed graph's empirical frequencies must match them.
Guard on (the chain itself is random): graph vs eager chain + an independent rejection sampler, both Monte Carlo.
"""
import json, random, sys, types
import torch
sys.path[:0] = [sys.argv[1], sys.argv[2]]  # overlay, serving/sglang
import serve
import dflash_gpu_chain as gc
import dflash_tail_graph as tg

dev = "cuda"
import os
TV = int(os.environ.get("TEST_TV", "600"))  # TEST_TV=20000: text support spans several 4096-wide vocab tiles
V, THINK, STOP, DONE, NL, TERM, TB = TV + 400, TV + 1, TV + 2, TV + 3, 10, 11, TV - 1
slots = [list(range(TV + 10 + 60 * k, TV + 10 + 60 * k + 40)) for k in range(5)]
key = json.dumps({"action_schedule": slots, "vocabulary_size": V, "text_vocabulary_size": TV, "think_token_id": THINK,
                  "stop_token_id": STOP, "done_token_id": DONE})
proc = serve.FastProtocolProcessor()
B, N = int(os.environ.get("TEST_B", "8")), int(os.environ.get("TEST_N", "4000"))  # TEST_B=4: short action-round verify


class Req:
    def __init__(self, out, cap):
        self.output_ids = out
        if cap is not None:
            self.sampling_params = types.SimpleNamespace(max_new_tokens=len(out) + cap)

    def get_stop_token_ids(self):
        return {TERM, TB}


def params(out, cap=None, chat=False, guard=None, samp=(1.0, 10, 0.6, 25)):
    return {"one_model_protocol": key, "sampling": list(samp), "suffix": [NL, TERM, TB], "force": None, "chat": chat,
            "guard": guard, "__req__": Req(out, cap)}


proc(torch.randn(1, V, device=dev), [params([])])  # warm the processor cache (route call)


def build(seed, guard_mode, cap):
    rnd = random.Random(seed)
    base, drafts = [], []
    prev = [slots[0][3], slots[1][5], slots[2][7], slots[3][9], slots[4][1], STOP, NL]
    for r in range(6):
        c = rnd.randint(0, 8) if cap else None
        if r % 3 == 0:
            s0 = rnd.randint(1, 4)
            out = prev[:s0] if rnd.random() < 0.7 else [slots[0][3]] + [slots[k][rnd.randint(0, 39)] for k in range(1, s0)]
            d = [out[-1]] + [prev[min(s0 + m - 1, 6)] if rnd.random() < 0.6 else slots[min(s0 + m - 1, 4)][rnd.randint(0, 39)]
                             for m in range(1, B)]
            base.append(params(out, c, guard=([rnd.randint(1, 3)] + prev) if guard_mode else None))
        else:
            out = [THINK] + [rnd.randint(0, TV - 2) for _ in range(rnd.randint(0, 5))]
            if rnd.random() < 0.3:
                out.append(STOP)
            d = [out[-1]] + [rnd.choice([rnd.randint(0, TV - 2), STOP, NL, TERM]) for _ in range(B - 1)]
            base.append(params(out, c, chat=r % 3 == 2))
        drafts.append(d)
    R = len(base)
    # sharp logits so the drafts are often accepted (long accept runs get exercised)
    logits = (torch.randn(R * B, V, generator=torch.Generator().manual_seed(seed)) * 3).to(dev)
    D = torch.tensor(drafts, device=dev)
    for i, d in enumerate(drafts):
        for j in range(B - 1):
            logits[i * B + j, d[j + 1]] += 6.0
    entry = types.SimpleNamespace(rows=list(range(R)), indices=torch.arange(R, device=dev), processor=proc)
    return base, D, logits, entry


def ref_sample(L, D):
    """Independent rejection sampler: accept d with p(d), else sample p without d; bonus at the end."""
    R = D.shape[0]
    p = L.float().softmax(-1).view(R, B, -1)
    acc = torch.zeros(R, dtype=torch.long, device=dev)
    bonus = torch.zeros(R, dtype=torch.long, device=dev)
    for i in range(R):
        a = 0
        while True:
            if a == B - 1:
                bonus[i] = torch.multinomial(p[i, a], 1)[0]
                break
            d = int(D[i, a + 1])
            if torch.rand(()) < p[i, a, d]:
                a += 1
                continue
            q = p[i, a].clone()
            q[d] = 0
            bonus[i] = torch.multinomial(q / q.sum(), 1)[0]
            break
        acc[i] = a
    return acc, bonus


def hist(x, n):
    return torch.bincount(x, minlength=n).float() / x.numel()


def tv(a, b):
    return 0.5 * (a - b).abs().sum().item()


if __name__ == "__main__":
    worst = 0.0
    for guard_mode in (False, True):
        for cap in (False, True):
            for seed in range(6):
                base, D, logits, entry = build(seed, guard_mode, cap)
                R = D.shape[0]
                st = gc._fired_state(logits.device, 1)
                outs = []
                for _ in range(N):
                    st.zero_()
                    acc, commit, bonus, out = tg.run(logits, entry, base, D, B)
                    outs.append(torch.stack([acc.long(), bonus]))
                G = torch.stack(outs)  # [N, 2, R]
                if not guard_mode:
                    L = logits.clone()
                    gc._state.clear()
                    assert gc.chain(L, entry, base, D, entry.rows, entry.indices, B)
                    p = L.float().softmax(-1).view(R, B, -1)
                    for i in range(R):
                        pd = torch.stack([p[i, j, D[i, j + 1]] for j in range(B - 1)])
                        law = torch.zeros(B, device=dev)
                        run = 1.0
                        for a in range(B - 1):
                            law[a] = run * (1 - pd[a])
                            run = run * pd[a]
                        law[B - 1] = run
                        worst = max(worst, d := tv(hist(G[:, 0, i], B), law))
                        assert d < 0.05, (seed, cap, i, d, law.tolist())
                        for a in range(B):  # bonus law at each accept length with enough samples
                            m = G[:, 0, i] == a
                            if m.sum() < 800:
                                continue
                            q = p[i, a].clone()
                            if a < B - 1:
                                q[D[i, a + 1]] = 0
                            q = q / q.sum()
                            e = hist(G[m.nonzero()[:, 0], 1, i], V)
                            top = q.topk(20).indices
                            worst = max(worst, d := (e[top] - q[top]).abs().max().item())
                            assert d < 0.05, ("bonus", seed, cap, i, a, d)
                else:
                    ref = []
                    for _ in range(N // 4):
                        L = logits.clone()
                        st.zero_()
                        assert gc.chain(L, entry, base, D, entry.rows, entry.indices, B)
                        ref.append(ref_sample(L, D)[0])
                    Rf = torch.stack(ref)
                    for i in range(R):
                        worst = max(worst, d := tv(hist(G[:, 0, i], B), hist(Rf[:, i], B)))
                        assert d < 0.08, ("guard", seed, cap, i, d)
                print(f"guard={guard_mode} cap={cap} seed={seed}: ok (graphs {len(tg._graphs)})", flush=True)
    print(f"ALL OK, worst deviation {worst:.3f}")
