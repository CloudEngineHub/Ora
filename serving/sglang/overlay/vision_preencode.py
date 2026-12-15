"""Vision encoding off the prefill path: a request's new images are encoded on a side stream when it arrives.

Upstream encodes cache-miss images inside the prefill forward, so every decode row co-batched with a new prefill
waits for the ViT (mixed chunk) and the GPU runs ViT and decode serially. Here:
1. on arrival (Scheduler._add_request_to_queue) the request's new cache-miss images go through the SAME per-request
   call the forward makes (mm_schedule._batch_encode_per_image_misses, one call per request, same item order), on a
   dedicated side stream; the embeddings land in the embedding cache and the forward finds them there;
2. the request is held out of the waiting queue until its encode event completes, so decode batches keep launching
   on the main stream while the ViT runs; when nothing else can run the scheduler waits for the event;
3. every ViT call (also a forward-time miss after cache eviction) runs on the side stream: the vision graph cache
   replays on one stream, and the caller waits for it; a forward that hits an embedding still in flight waits for
   its producer event.
Same function, same inputs, same grouping as the forward's per-request call when a request's new images fit one
prefill chunk (always for the policy's turns); a longer new segment falls back to the forward-time encode.
Disable with OMNI_VISION_PREENCODE=0.
"""
import os
import sys
from collections import deque

import torch

_side = {}  # device index -> side stream
_producer = {}  # embedding data_ptr -> event of the side-stream encode that wrote it
_inflight = deque()  # (event, data_ptrs) in issue order, for _producer cleanup
_stats = {"preencoded": 0, "held": 0, "synced": 0, "forward_wait": 0, "checked": 0, "mismatch": 0}
CHECK = os.environ.get("OMNI_VISION_PREENCODE_CHECK") == "1"  # forward re-encodes pre-encoded items, asserts equal
_owner = {}  # CHECK: embedding data_ptr -> rid whose pre-encode produced it


def side_stream(device):
    i = device.index if isinstance(device, torch.device) and device.index is not None else torch.cuda.current_device()
    s = _side.get(i)
    if s is None:
        s = _side[i] = torch.cuda.Stream(device=i)
    return s


def _gc():
    while _inflight and _inflight[0][0].query():
        ev, ptrs, t0 = _inflight.popleft()
        _stats["vit_ms"] = round(_stats.get("vit_ms", 0.0) + t0.elapsed_time(ev), 1)
        for p in ptrs:
            if _producer.get(p) is ev:
                del _producer[p]


def install_vl(module):
    """qwen3_vl: every image-feature call runs on the side stream; the caller's stream waits for it."""
    cls = module.Qwen3VLForConditionalGeneration
    orig = cls.get_image_feature

    def get_image_feature(self, items):
        cur = torch.cuda.current_stream()
        side = side_stream(cur.device)
        if cur == side:
            return orig(self, items)
        side.wait_stream(cur)
        with torch.cuda.stream(side):
            out = orig(self, items)
        cur.wait_stream(side)
        for t in out if isinstance(out, (list, tuple)) else (out,):
            t.record_stream(cur)
        return out

    cls.get_image_feature = get_image_feature


def _check(func, per_image_requests, out):
    for r in per_image_requests:  # the group the forward would have encoded: this request's pre-encoded items
        got = [(it, out[(it.hash, n)]) for _, it, n in r.overlapping if (it.hash, n) in out]
        got = [(it, e) for it, e in got if e.data_ptr() in _owner]
        if not got:
            continue
        fresh = func([it for it, _ in got])
        fresh = list(fresh) if isinstance(fresh, (list, tuple)) else \
            torch.split(fresh.reshape(-1, fresh.shape[-1]), [e.shape[0] for _, e in got])
        for (it, e), f in zip(got, fresh):
            _stats["checked"] += 1
            if not torch.equal(e, f.reshape(e.shape)):
                _stats["mismatch"] += 1
                print(f"[vision_preencode] MISMATCH max|d|={(e.float() - f.reshape(e.shape).float()).abs().max().item():g}",
                      file=sys.stderr, flush=True)


def install_schedule(module):
    """mm_schedule: a forward that hits an embedding whose side-stream encode is still running waits for it."""
    prev = module._batch_encode_per_image_misses

    def encode(data_embedding_func, per_image_requests, device):
        out = prev(data_embedding_func, per_image_requests, device)
        if CHECK:
            _check(data_embedding_func, per_image_requests, out)
        if _producer:
            cur = torch.cuda.current_stream()
            for v in out.values():
                ev = _producer.get(v.data_ptr())
                if ev is not None and not ev.query():
                    cur.wait_event(ev)
                    _stats["forward_wait"] += 1
        return out

    module._batch_encode_per_image_misses = encode


def install_scheduler(module):
    from sglang.srt.managers import mm_schedule as mms
    from sglang.srt.disaggregation.utils import DisaggregationMode
    from sglang.srt.managers.schedule_batch import Req

    ext = Req.extend_image_inputs

    def extend_image_inputs(self, image_inputs):
        self._omni_new_items = list(getattr(image_inputs, "mm_items", None) or ())
        return ext(self, image_inputs)

    Req.extend_image_inputs = extend_image_inputs

    cls = module.Scheduler
    orig_add, orig_next, orig_abort = cls._add_request_to_queue, cls.get_next_batch_to_run, cls.abort_request

    def new_items(self, req):
        mm = getattr(req, "multimodal_inputs", None)
        items = getattr(mm, "mm_items", None)
        if not items or mms.embedding_cache is None or any(len(it.offsets) != 1 or it.is_audio() for it in items):
            _stats["skip_items"] = _stats.get("skip_items", 0) + 1
            return None
        # items already in the context (an earlier session turn) are prefix, never encoded by this forward
        seg = max(0, len(req.origin_input_ids) - self.server_args.chunked_prefill_size) \
            if self.server_args.chunked_prefill_size and self.server_args.chunked_prefill_size > 0 else 0
        fresh = getattr(req, "_omni_new_items", None)  # this turn's items (a session req also carries earlier turns')
        new = items if fresh is None else [it for it in items if any(it is f for f in fresh)]
        if not new or min(it.offsets[0][0] for it in new) < seg:
            k = "skip_seg" if new else "skip_nonew"
            _stats[k] = _stats.get(k, 0) + 1
            return None  # the new segment may span chunks: keep the forward-time encode
        miss = []
        for it in new:
            c = mms.embedding_cache.get_single(it.hash)
            if c is None or mms._embedding_token_count(c.embedding) != it.offsets[0][1] - it.offsets[0][0] + 1:
                miss.append(it)
        if not miss:
            _stats["skip_hit"] = _stats.get("skip_hit", 0) + 1
        return new if miss else None

    def _add_request_to_queue(self, req, is_retracted=False):
        items = None
        if not is_retracted and self.disaggregation_mode == DisaggregationMode.NULL:
            try:
                items = new_items(self, req)
            except Exception as e:  # noqa: BLE001 - unexpected layout: forward-time encode
                items = None
                if not _stats.get("skip_exc"):
                    print(f"[vision_preencode] new_items failed: {e!r}", file=sys.stderr, flush=True)
                _stats["skip_exc"] = _stats.get("skip_exc", 0) + 1
            _stats["calls"] = _stats.get("calls", 0) + 1
            if _stats["calls"] % 200 == 0:
                print(f"[vision_preencode] {_stats}", file=sys.stderr, flush=True)
        if items is None:
            return orig_add(self, req, is_retracted)
        model = self.tp_worker.model_runner.model
        dev = next(model.visual.parameters()).device
        side = side_stream(dev)
        info = mms.PerImageRequestInfo(req_idx=0, items=items, items_offset=[it.offsets[0] for it in items],
                                       extend_prefix_len=items[0].offsets[0][0],
                                       extend_seq_len=items[-1].offsets[0][1] + 1 - items[0].offsets[0][0])
        t0 = torch.cuda.Event(enable_timing=True)
        with torch.no_grad(), torch.cuda.stream(side):
            t0.record(side)  # the forward's grad mode (cached tensors are reused there)
            out = mms._batch_encode_per_image_misses(model.get_image_feature, [info], dev)
            ev = torch.cuda.Event(enable_timing=True)
            ev.record(side)
        main = torch.cuda.current_stream(dev)
        ptrs = []
        for v in out.values():
            v.record_stream(main)
            _producer[v.data_ptr()] = ev
            ptrs.append(v.data_ptr())
            if CHECK:
                _owner[v.data_ptr()] = req.rid
        _inflight.append((ev, ptrs, t0))
        self._omni_pending.append((req, ev))
        _stats["preencoded"] += 1

    def flush(self, block=False):
        q = self._omni_pending
        if block and q and not q[0][1].query():
            q[0][1].synchronize()
            _stats["synced"] += 1
        while q and q[0][1].query():
            req, ev = q.popleft()
            orig_add(self, req)
        _gc()

    def get_next_batch_to_run(self, running_batch, last_batch):
        if not hasattr(self, "_omni_pending"):
            self._omni_pending = deque()
        if self._omni_pending:
            flush(self)
        plan = orig_next(self, running_batch=running_batch, last_batch=last_batch)
        if plan.batch_to_run is None and self._omni_pending:
            flush(self, block=True)  # nothing else to run: wait for the encode, schedule it next iteration
        elif self._omni_pending:
            _stats["held"] += 1
        return plan

    def abort_request(self, recv_req):
        q = getattr(self, "_omni_pending", None)
        if q:
            keep = deque()
            for req, ev in q:
                if recv_req.abort_all or req.rid.startswith(recv_req.rid):
                    ev.synchronize()
                    orig_add(self, req)  # into the waiting queue, where the abort finds it
                else:
                    keep.append((req, ev))
            self._omni_pending = keep
        return orig_abort(self, recv_req)

    def _add_wrapped(self, req, is_retracted=False):
        if not hasattr(self, "_omni_pending"):
            self._omni_pending = deque()
        return _add_request_to_queue(self, req, is_retracted)

    cls._add_request_to_queue, cls.get_next_batch_to_run, cls.abort_request = _add_wrapped, get_next_batch_to_run, \
        abort_request
    cls._omni_preencode_stats = staticmethod(lambda: dict(_stats))
