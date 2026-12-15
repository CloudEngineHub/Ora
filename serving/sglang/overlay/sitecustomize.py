import dflash_hooks  # noqa: F401  DFLASH serving patches (no-op without speculative_algorithm DFLASH)
"""Loaded by every server process (incl. SGLang's scheduler) via PYTHONPATH: a *generation* request commits the
attention eviction itself, so a turn needs no separate prefill-only flush request.

The pinned patch (envs/sglang 0001-attention-eviction) evicts only on a prefill-only flush whose tokens are all
consumed. Our turns end with forced `<|im_end|> \\n D`: decode steps consume `<|im_end|>` and `\\n`, the terminal
D is never consumed and is dropped. A request sends evict_attention_to = -1 - R (R = resident length before the
turn); at commit, a turn whose first sampled token is in OMNI_KEEP_ROUTES (reasoning) keeps everything consumed,
any other turn (action) is evicted back to R.
"""

import os

try:
    from sglang.srt.session import attention_eviction as _ae
except Exception:  # not an SGLang environment
    _ae = None

if _ae is not None and not getattr(_ae, "_omni_generation_eviction", False):
    _prepare, _finish = _ae.AttentionEvictionState.prepare, _ae.AttentionEvictionState.finish
    _KEEP = {int(t) for t in os.environ.get("OMNI_KEEP_ROUTES", "").split(",") if t}

    def prepare(self, input_ids, positions, *, evict_to, prefill_only):
        if evict_to is None or evict_to >= 0:
            return _prepare(self, input_ids, positions, evict_to=evict_to, prefill_only=prefill_only)
        if prefill_only:
            raise ValueError("Deferred eviction is for generation requests.")
        request = _prepare(self, input_ids, positions, evict_to=None, prefill_only=False)
        object.__setattr__(request, "evict_to", 1 << 62)  # admission: nothing evicted, no media split
        object.__setattr__(request, "_omni_resident", -1 - evict_to)
        return request

    def finish(self, request, *, input_ids, output_ids, consumed_len):
        resident = getattr(request, "_omni_resident", None)
        if resident is None:
            return _finish(self, request, input_ids=input_ids, output_ids=output_ids, consumed_len=consumed_len)
        output_ids = list(output_ids)
        if consumed_len != len(input_ids) + len(output_ids) - 1:
            # An aborted turn (client gone mid-turn: no forced final token). Raising here kills the scheduler and every
            # other session on the engine; commit what was consumed without eviction, as upstream does.
            object.__setattr__(request, "evict_to", None)
            return _finish(self, request, input_ids=input_ids, output_ids=output_ids, consumed_len=consumed_len)
        keep = bool(output_ids) and output_ids[0] in _KEEP
        object.__setattr__(request, "evict_to", consumed_len if keep else resident)
        return _finish(self, request, input_ids=input_ids, output_ids=output_ids[:-1], consumed_len=consumed_len)

    _ae.AttentionEvictionState.prepare, _ae.AttentionEvictionState.finish = prepare, finish
    _ae._omni_generation_eviction = True


# --- Full prefill CUDA graphs for the hybrid GDN model -------------------------------------------------------------
# SGLang captures prefill graphs before decode graphs, but MambaAttnBackendBase allocates its per-batch-size static
# graph buffers only in init_cuda_graph_state (called by the decode capture), so full prefill capture indexes an
# empty list. Allocate them once, lazily, sized for every graph (req_to_token_pool.size >= decode bs and prefill
# request slots); later calls are no-ops so prefill and decode graphs share the same static buffers by pointer.
try:
    from sglang.srt.layers.attention import hybrid_linear_attn_backend as _hla
except Exception:
    _hla = None

if _hla is not None and not getattr(_hla, "_omni_graph_state", False):
    _Base = _hla.MambaAttnBackendBase
    _init_state, _out_graph = _Base.init_cuda_graph_state, _Base.init_forward_metadata_out_graph

    def _ensure_state(self, max_bs=None):
        if getattr(self, "_omni_state_bs", 0):
            return
        n = max(self.req_to_token_pool.size, max_bs or 0)
        _init_state(self, n, n)
        self._omni_state_bs = n

    def init_cuda_graph_state(self, max_bs, max_num_tokens):
        if max_num_tokens != max_bs:  # speculative verify shapes: keep upstream behaviour
            _init_state(self, max_bs, max_num_tokens)
            self._omni_state_bs = max_bs  # DFLASH: _ensure_state must not re-size the verify buffers
            return
        _ensure_state(self, max_bs)

    def init_forward_metadata_out_graph(self, forward_batch, in_capture=False):
        _ensure_state(self)
        return _out_graph(self, forward_batch, in_capture=in_capture)

    _Base.init_cuda_graph_state, _Base.init_forward_metadata_out_graph = init_cuda_graph_state, init_forward_metadata_out_graph
    _hla._omni_graph_state = True

# --- GDN extend inside breakable prefill CUDA graphs (overlay/gdn_prefill_graph.py) --------------------------------
if _hla is not None:
    try:
        import gdn_prefill_graph as _gpg
    except ImportError:
        _gpg = None
    if _gpg is not None:
        _gpg.install()
