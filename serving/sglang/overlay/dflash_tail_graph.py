"""DFLASH verify tail as one CUDA graph: protocol chain -> sample -> accept (no per-kernel launches, no host sync).

Eagerly the tail is ~120 small launches per round (the GPU chain, upstream's dense speculative-sampling accept,
commit) for ~0.3 ms of GPU work: at 1-10 robots the round is launch-bound. Here one graph per (bs, top-k, guard,
stop width) replays it. The only host input is the chain's per-request facts, written into the graph's pinned
buffer before the replay (its H2D copy is a graph node). Acceptance is exact-match sampling, exact for greedy
(one-hot) drafts: x_j ~ softmax(L_j) (the request temperature is 1, the chain applies the protocol's temperature
and top-k); accept draft j+1 while x_j == draft j+1; the bonus is x at the first mismatch. Rejecting d with
probability 1 - p(d) and then sampling p without d is the same law (upstream's dense relu(p - q) path).
Disable with DFLASH_TAIL_GRAPH=0.
"""
import os

import torch

import dflash_gpu_chain as gc

ENABLED = os.environ.get("DFLASH_TAIL_GRAPH", "1") == "1"
FUSED = os.environ.get("DFLASH_FUSED_SAMPLE", "1") == "1"  # candidate sampler (gc.sample) when it covers the round
_graphs = {}
_pool = [None]


class _Tail:
    def __init__(self, logits, drafts, prep, block):
        dev = logits.device
        R, n = prep.R, len(prep.vals)
        self.pin = torch.zeros(n, dtype=torch.float64).pin_memory()
        self.dev = torch.zeros(n, dtype=torch.float64, device=dev)
        self.idx = torch.arange(R, device=dev)
        self.accept_len = torch.zeros(R, dtype=torch.int32, device=dev)
        self.commit_lens = torch.zeros(R, dtype=torch.int32, device=dev)
        self.bonus = torch.zeros(R, dtype=torch.int64, device=dev)
        self.out_tokens = torch.zeros(R, block, dtype=torch.int64, device=dev)
        self.logits, self.drafts, self.prep, self.block = logits, drafts, prep, block
        self.fused = FUSED and gc.sample_ok(prep, logits.shape[-1])
        self.graph = None

    def body(self):
        self.dev.copy_(self.pin, non_blocking=True)
        R, B = self.prep.R, self.block
        if self.fused:  # one fused vocabulary pass -> top candidates -> sample (same law as the logits below)
            x = gc.sample(self.logits, self.drafts, self.idx, self.dev, self.prep, self.block)
        else:
            L, _ = gc.compute(self.logits, self.drafts, self.idx, self.dev, self.prep, self.block)
            # exponential race: argmax(L - log E) ~ softmax(L); -inf rows keep their support
            x = (L.float() - torch.empty_like(L, dtype=torch.float32).exponential_().log_()).argmax(-1).view(R, B)
        D = self.drafts[:R].long()
        acc = (x[:, :-1] == D[:, 1:]).int().cumprod(1).sum(1)  # accepted drafts
        self.accept_len.copy_(acc)
        self.commit_lens.copy_(acc + 1)
        bonus = x.gather(1, acc.long()[:, None])
        self.bonus.copy_(bonus[:, 0])
        out = torch.cat([D[:, 1:], torch.zeros_like(D[:, :1])], 1).scatter_(1, acc.long()[:, None], bonus)
        self.out_tokens.copy_(out)

    def run(self, prep):
        self.prep = prep
        self.pin.copy_(torch.tensor(prep.vals, dtype=torch.float64))
        if self.graph is None:  # this round runs eagerly (also the warm-up); the next ones replay
            self.body()
            out = self._outputs()
            torch.cuda.synchronize()
            if _pool[0] is None:
                _pool[0] = torch.cuda.graph_pool_handle()
            g = torch.cuda.CUDAGraph()
            try:  # the capture records but does not run: state (guard memo) and outputs are this round's eager ones
                with torch.cuda.graph(g, pool=_pool[0], capture_error_mode="thread_local"):
                    self.body()
                self.graph = g
            except Exception:  # noqa: BLE001 - this key stays eager (its round already ran)
                import logging

                logging.getLogger("dflash").exception("tail graph capture failed (R=%d)", self.prep.R)
                self.graph = False
            return out
        if self.graph is False:
            self.body()
        else:
            self.graph.replay()
        return self._outputs()

    def _outputs(self):
        return self.accept_len.clone(), self.commit_lens.clone(), self.bonus.clone(), self.out_tokens.clone()


def run(logits, entry, base, drafts, block):
    """Graph tail for one verify round, or None (the caller keeps the eager chain + upstream accept)."""
    if not ENABLED:
        return None
    rows = list(entry.rows)
    if rows != list(range(len(rows))) or logits.shape[0] != len(rows) * block:
        return None
    prep = gc.prepare(base, logits.device, logits.shape[-1])
    if prep is None:
        return None
    key = (prep.R, prep.P, prep.NS, prep.kmax, prep.any_guard, FUSED and gc.sample_ok(prep, logits.shape[-1]), id(prep.proto), logits.data_ptr(), drafts.data_ptr(),
           logits.dtype, block)  # fmt: skip
    t = _graphs.get(key)
    if t is None:
        t = _graphs[key] = _Tail(logits, drafts, prep, block)
    return t.run(prep)
