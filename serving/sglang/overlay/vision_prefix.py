"""Vision encoder serving for heterogeneous concurrent robots (camera setups/resolutions differ per request).

Exact: cached tensors are the values the same code computes (OMNI_VISION_PREFIX_CHECK=1 recomputes every call and
asserts torch.equal); graph replay and the eager tail run the same kernels.

1. Encode per request (mm_schedule): upstream sends every cache-miss image of the extend batch through ONE vision
   call, so the vision graph key is the grids of all co-batched requests -- a combinatorial key space under random
   arrivals with mixed cameras, and a robot's features depended on who it was batched with. Here each request's
   misses are one call (the embedding cache still dedups identical images), so keys are per camera setup.
2. Graph cache that never fails (one_model_vision_tail): upstream raises (uncaught, the prefill dies) once 64 layouts
   or 1.5 GB are cached. Here: LRU eviction, a layout is captured on its 2nd sighting (one-off resolutions run
   eagerly instead of paying a capture), a capture failure runs that layout eagerly. Weight check: same fields over
   the parameter list taken per weight generation (was a ~1.8 ms named_parameters walk per call).
3. Host prefix (qwen3_vl): the pos-embed interpolation and rotary cos/sin depend only on each image's grid and the
   weights: per-image LRU cache + concat. `max_seqlen` from the host grids (was a `.item()` device sync).
Disable with OMNI_VISION_PREFIX=0.
"""
import os
import threading
from collections import OrderedDict

import torch

ENABLED = os.environ.get("OMNI_VISION_PREFIX", "1") == "1"
CHECK = os.environ.get("OMNI_VISION_PREFIX_CHECK") == "1"
_MAX_IMAGES = 512  # cached per-image grid layouts per model
_tl = threading.local()
_params = {}  # id(model) -> named parameters, refreshed whenever a vision graph cache (weight generation) is built


def _version(p):
    return None if p.is_inference() else p._version


def install_schedule(module):
    """mm_schedule: one vision call per request's cache misses (OMNI_VISION_PER_REQUEST=0: upstream's one call for the
    whole extend batch -- k concurrent robots then cost one encoder pass instead of k in a row; the per-request call
    keeps vision graph keys per camera setup, which matters only where the vision graph runs)."""
    if os.environ.get("OMNI_VISION_PER_REQUEST", "1") == "0":
        return
    orig = module._batch_encode_per_image_misses

    def per_request(data_embedding_func, per_image_requests, device):
        if len(per_image_requests) <= 1:
            return orig(data_embedding_func, per_image_requests, device)
        out = {}
        for r in per_image_requests:  # later requests hit the embedding cache for images an earlier one encoded
            out.update(orig(data_embedding_func, [r], device))
        return out

    module._batch_encode_per_image_misses = per_request


def install_tail(module):
    """one_model_vision_tail: LRU graph cache with eager first sightings; cheap weight identity."""

    def weight_identity(model):
        ps = _params.get(id(model))
        if ps is None:
            ps = _params[id(model)] = tuple(model.named_parameters())
        return tuple((n, id(p), p.data_ptr(), tuple(p.shape), p.stride(), p.dtype, p.device, _version(p))
                     for n, p in ps)

    cls, init = module.ExactTailCache, module.ExactTailCache.__init__

    def __init__(self, tail, model, *a, **k):
        _params.pop(id(model), None)  # a new weight generation: take the module's current parameters
        init(self, tail, model, *a, **k)
        self._omni_seen, self._omni_eager_keys = OrderedDict(), set()

    def run(self, inputs):
        if self.retired:
            raise module.UnsupportedCapture("This vision cache belongs to a retired weight generation.")
        if weight_identity(self.model) != self.weights:
            raise module.UnsupportedCapture("Visual weights changed outside a completed reload generation.")
        try:
            key = module.layout_key(inputs, self.model, self.metadata_type, self.limits)
        except module.UnsupportedCapture:
            key = None  # e.g. above max_input_tokens: eager
        entry = self.entries.get(key) if key is not None else None
        if entry is None and key is not None and key not in self._omni_eager_keys:
            if self._omni_seen.pop(key, None) is None:  # first sighting: eager, remember
                self._omni_seen[key] = True
                while len(self._omni_seen) > 4 * self.limits.max_graphs:
                    self._omni_seen.popitem(last=False)
            else:
                entry = _capture(self, inputs, key)
        if entry is None:
            self.eager = getattr(self, "eager", 0) + 1
            return inputs.invoke(self.tail, self.model)
        self.entries.move_to_end(key)
        out = self.executor.replay(entry, inputs)
        self.replays += 1
        return out

    def _capture(self, inputs, key):
        need = sum(t.numel() * t.element_size() for t in inputs.tensors()) + (
            inputs.x.shape[0] // self.model.spatial_merge_size ** 2) * self.model.out_hidden_size * inputs.x.element_size()
        if need > self.limits.max_retained_tensor_bytes:
            self._omni_eager_keys.add(key)
            return None
        evict = len(self.entries) >= self.limits.max_graphs or \
            self.retained_tensor_bytes + need > self.limits.max_retained_tensor_bytes
        if evict:
            torch.cuda.current_stream(inputs.x.device).synchronize()  # no replay of an evicted graph in flight
        while self.entries and (len(self.entries) >= self.limits.max_graphs
                                or self.retained_tensor_bytes + need > self.limits.max_retained_tensor_bytes):
            _, old = self.entries.popitem(last=False)
            self.retained_tensor_bytes -= old.retained_tensor_bytes
        try:
            entry = self.executor.create(inputs, self.tail, self.model, self.limits.warmups)
        except Exception:  # noqa: BLE001 - this layout runs eagerly from now on
            import logging
            logging.getLogger("omni.vision").exception("vision graph capture failed; layout runs eagerly")
            self._omni_eager_keys.add(key)
            return None
        entry.retained_tensor_bytes = need
        self.entries[key] = entry
        self.retained_tensor_bytes += need
        self.captures += 1
        return entry

    module.weight_identity, cls.__init__, cls.run = weight_identity, __init__, run


def _cached_per_image(name, fn, weights):
    def wrapped(self, grid_thw):
        if isinstance(grid_thw, torch.Tensor) or not grid_thw:
            return fn(self, grid_thw)
        cache = self.__dict__.get("_omni_prefix_" + name)
        if cache is None:
            cache = self.__dict__["_omni_prefix_" + name] = OrderedDict()
        gen = getattr(getattr(self, "one_model_vision_tail", None), "generation", None)
        wkey = (gen, tuple((w.data_ptr(), _version(w)) for w in weights(self)))
        parts = []
        for g in grid_thw:
            k = (tuple(int(v) for v in g), wkey)
            v = cache.get(k)
            if v is None:
                v = cache[k] = fn(self, [list(k[0])])
                if len(cache) > _MAX_IMAGES:
                    cache.popitem(last=False)
            else:
                cache.move_to_end(k)
            parts.append(v)
        if isinstance(parts[0], tuple):
            out = parts[0] if len(parts) == 1 else tuple(torch.cat(c, dim=0) for c in zip(*parts))
        else:
            out = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
        if CHECK:
            fresh = fn(self, grid_thw)
            same = all(map(torch.equal, out, fresh)) if isinstance(out, tuple) else torch.equal(out, fresh)
            assert same, f"vision prefix cache {name}: cached != recomputed for grids {grid_thw}"
        return out

    return wrapped


def install_vl(module):
    """qwen3_vl: per-image cached pos-embed / rotary tensors, host max_seqlen (no .item() sync)."""
    cls = module.Qwen3VLMoeVisionModel
    pos_w = lambda self: (self.pos_embed.weight,)  # noqa: E731
    for n in ("fast_pos_embed_interpolate_from_list", "fast_pos_embed_interpolate_vectorized"):
        if hasattr(cls, n):
            setattr(cls, n, _cached_per_image(n, getattr(cls, n), pos_w))
    cls.rot_pos_emb = _cached_per_image("rot_pos_emb", cls.rot_pos_emb, lambda self: ())  # fixed rotary table

    fwd, prep = cls.forward, module.prepare_vision_attention_metadata

    def forward(self, x, grid_thw):
        g = grid_thw if isinstance(grid_thw, list) else grid_thw.tolist()
        _tl.max_seqlen = max(int(h) * int(w) for _, h, w in g) if g else None
        try:
            return fwd(self, x, grid_thw)
        finally:
            _tl.max_seqlen = None

    def prepare(cu_seqlens, device, *, max_seqlen=None, **kw):
        if max_seqlen is None:
            max_seqlen = getattr(_tl, "max_seqlen", None)
        return prep(cu_seqlens, device, max_seqlen=max_seqlen, **kw)

    cls.forward, module.prepare_vision_attention_metadata = forward, prepare
