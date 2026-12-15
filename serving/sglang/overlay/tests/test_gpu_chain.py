"""GPU verify chain == Python optimistic chain (real FastProtocolProcessor), incl. repeat guard and post-stop rejection."""
import json, random, sys, types
import torch
sys.path[:0] = [sys.argv[1], sys.argv[2]]  # overlay, serving/sglang
import serve
import dflash_serving_patches as dsp
import dflash_gpu_chain as gc

dev = "cuda"
V, TV, THINK, STOP, DONE, NL, TERM, TB = 1000, 600, 601, 602, 603, 10, 11, 599
slots = [list(range(610 + 60 * k, 610 + 60 * k + 40)) for k in range(5)]
key = json.dumps({"action_schedule": slots, "vocabulary_size": V, "text_vocabulary_size": TV, "think_token_id": THINK,
                  "stop_token_id": STOP, "done_token_id": DONE})
proc = serve.FastProtocolProcessor()


CAP = [None]  # None: no length cap; else rng -> max_new_tokens = len(out) + rng.randint(0, B)


class Req:
    def __init__(self, out, pool):
        self.output_ids = out
        if CAP[0] is not None:
            self.sampling_params = types.SimpleNamespace(max_new_tokens=len(out) + CAP[0].randint(0, 8))

    def get_stop_token_ids(self):
        return {TERM, TB}


def params(out, pool, chat=False, guard=None, samp=(0.1, 10, 0.6, 25)):
    return {"one_model_protocol": key, "sampling": list(samp), "suffix": [NL, TERM, TB], "force": None, "chat": chat,
            "guard": guard, "__req__": Req(out, pool)}


B = 8
# warm the processor cache (route call)
proc(torch.randn(1, V, device=dev), [params([], 0)])


def case(seed, guard_mode, u=0.0, cap=False):
    g = torch.Generator().manual_seed(seed)
    rnd = random.Random(seed)
    CAP[0] = random.Random(seed + 7) if cap else None
    base, drafts = [], []
    prev = [slots[0][3], slots[1][5], slots[2][7], slots[3][9], slots[4][1], STOP, NL]
    for r in range(6):
        kind = r % 3
        if kind == 0:  # action turn, s0 = 1..4; drafts follow prev sometimes
            s0 = rnd.randint(1, 4)
            out = prev[:s0] if rnd.random() < 0.7 else [slots[0][3]] + [slots[k][rnd.randint(0, 39)] for k in range(1, s0)]
            d = [out[-1]] + [prev[min(s0 + m - 1, 6)] if rnd.random() < 0.6 else slots[min(s0 + m - 1, 4)][rnd.randint(0, 39)]
                             for m in range(1, B)]
            gd = ([rnd.randint(1, 3)] + prev) if guard_mode else None
            base.append(params(out, 10 + r, guard=gd))
        else:  # reasoning / chat text, drafts may run into stop, newline, terminal
            out = [THINK] + [rnd.randint(0, TV - 2) for _ in range(rnd.randint(0, 5))]
            if rnd.random() < 0.3:
                out.append(STOP)
            d = [out[-1]] + [rnd.choice([rnd.randint(0, TV - 2), STOP, NL, TERM]) for _ in range(B - 1)]
            base.append(params(out, 10 + r, chat=kind == 2))
        drafts.append(d)
    R = len(base)
    logits = torch.randn(R * B, V, generator=g).to(dev)
    D = torch.tensor(drafts, device=dev)
    idx = torch.arange(R, device=dev)
    entry = types.SimpleNamespace(rows=list(range(R)), indices=idx, processor=proc)
    a, b = logits.clone(), logits.clone()
    random.random = lambda: u  # u=0: guard fires whenever p(prev) > 0; u~1: never fires (not-fired branch)
    dsp._chain_optimistic(a, entry, base, drafts, list(range(R)), idx, B)
    # optimistic chain marks post-stop rows separately; emulate the shipped path (dead rows one-hot)
    for p in base:
        b2 = getattr(p["__req__"], "_omni_guard", None)
        if b2 is not None:
            del p["__req__"]._omni_guard
    gc._state.clear()
    ok = gc.chain(b, entry, base, D, list(range(R)), idx, B, rand=lambda *s, device=None: torch.full(s, u, device=device))
    assert ok
    fa, fb = torch.isfinite(a), torch.isfinite(b)
    same_mask = torch.equal(fa, fb)
    diff = (a[fa & fb] - b[fa & fb]).abs().max().item() if (fa & fb).any() else 0.0
    bad = (fa != fb).any(-1).nonzero().flatten().tolist()
    return same_mask, diff, bad


for gm, u, cap in ((False, 0.0, False), (True, 0.0, False), (True, 1.0 - 1e-12, False), (True, 0.0, True),
                   (False, 0.0, True)):
    res = [case(s, gm, u, cap) for s in range(200)]
    n_ok = sum(m and d < 1e-5 for m, d, _ in res)
    print(f"guard={gm} u={u:.3g} cap={cap}: {n_ok}/200 identical; worst diff {max(d for _, d, _ in res):.3g}; first bad rows "
          f"{next((b for m, d, b in res if not m), None)}")

CAP[0] = None
# debug one case
import dflash_gpu_chain as gc2
g = torch.Generator().manual_seed(0)
out = [THINK, 5, 6]
base = [params(out, 3)]
drafts = [[6, 7, 8, STOP, NL, TERM, 9, 9]]
logits = torch.randn(B, V, generator=g).to(dev)
entry = types.SimpleNamespace(rows=[0], indices=torch.arange(1, device=dev), processor=proc)
a, b = logits.clone(), logits.clone()
dsp._chain_optimistic(a, entry, base, drafts, [0], entry.indices, B)
gc2.chain(b, entry, base, torch.tensor(drafts, device=dev), [0], entry.indices, B)
for r in range(B):
    fa, fb = torch.isfinite(a[r]), torch.isfinite(b[r])
    ra = (a[r][fa & fb] / logits[r][fa & fb]).mean().item() if (fa & fb).any() else None
    rb = (b[r][fa & fb] / logits[r][fa & fb]).mean().item() if (fa & fb).any() else None
    print(r, "finite", int(fa.sum()), int(fb.sum()), "scale", ra, rb)
