"""Replay a GPU-only function as a CUDA graph keyed by its static shapes (one launch instead of dozens).

``GraphedCall(fn, stable)`` runs ``fn(**tensors, **consts)``: the first call per key runs eagerly (warm-up:
autotune, lazy init), the second captures, later calls replay. Inputs named in ``stable`` are used in place when
they are the very tensor seen at capture (same data_ptr, shape, stride), else copied into the graph's own buffer;
all other tensor inputs are always copied in (small index tensors). ``fn`` must be pure GPU work on fixed shapes
with no host reads, returning nothing (it writes persistent buffers, e.g. KV pools).
"""
import logging

import torch

_pool = [None]
logger = logging.getLogger("omni.graph_call")


def _spec(t):
    return tuple(t.shape), tuple(t.stride()), t.dtype, t.device


class _Entry:
    __slots__ = ("calls", "graph", "static")

    def __init__(self):
        self.calls, self.graph, self.static = 0, None, None


class GraphedCall:
    def __init__(self, fn, stable=(), name="graph_call"):
        self.fn, self.stable, self.name = fn, set(stable), name
        self.entries = {}

    def __call__(self, tensors: dict, consts: dict, key=()):
        k = (key, tuple(sorted((n, _spec(t)) for n, t in tensors.items())), tuple(sorted(consts.items())))
        e = self.entries.get(k)
        if e is None:
            e = self.entries[k] = _Entry()
        e.calls += 1
        if e.graph is False or e.calls == 1:  # eager (warm-up, or capture failed)
            return self.fn(**tensors, **consts)
        if e.graph is None:
            e.static = {n: (t if n in self.stable else t.clone()) for n, t in tensors.items()}
            torch.cuda.synchronize()
            if _pool[0] is None:
                _pool[0] = torch.cuda.graph_pool_handle()
            g = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(g, pool=_pool[0], capture_error_mode="thread_local"):
                    self.fn(**e.static, **consts)
                e.graph = g
            except Exception:  # noqa: BLE001 - this key stays eager
                logger.exception("%s: capture failed for %s", self.name, k[:1])
                e.graph = False
                return self.fn(**tensors, **consts)
        for n, t in tensors.items():
            s = e.static[n]
            if t.data_ptr() != s.data_ptr():
                s.copy_(t)
        e.graph.replay()
