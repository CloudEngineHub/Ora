"""GDN extend captured inside SGLang's breakable prefill CUDA graphs (port of linear/kda_prefill_graph.py).

Upstream only KDA runs its linear-attention extend on static per-bucket tables; the GDN backend derives chunk
indices, chunk offsets and conv launch grids on the host (`prepare_chunk_indices(...).tolist()`, `seq_lens_cpu`), so
every breakable prefill graph breaks at each of the 24 GDN layers and replays ~15 kernels + Python per layer eagerly.
Here the GDN backend reuses KDA's `KDAPrefillGraphMetadata` (same 64-token delta-rule chunks, conv blocks, padded
sequences/slots) and runs conv -> qkv split -> gating -> l2norm -> cumsum -> intra -> h -> o on those tables, with
launch grids that depend only on the bucket. Numerics are the eager kernels' (same Triton kernels, same order).
Disable with OMNI_GDN_PREFILL_GRAPH=0. Prefix-cache state tracking (mamba extra buffer) is not supported: falls back.
"""

import os

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.fla.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from sglang.kernels.ops.attention.fla.chunk_fwd import chunk_gated_delta_rule_fwd_intra
from sglang.kernels.ops.attention.fla.chunk_o import chunk_fwd_kernel_o
from sglang.kernels.ops.attention.fla.cumsum import chunk_local_cumsum
from sglang.kernels.ops.attention.fla.l2norm import l2norm_fwd
from sglang.kernels.ops.attention.linear.fused_gdn_gating import fused_gdn_gating
from sglang.kernels.ops.attention.triton_gdn_fused_proj import fused_qkv_split_gdn_prefill
from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_fn
from sglang.srt.layers.attention.linear import gdn_backend as _gb
from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend
from sglang.srt.runtime_context import get_exec

CHUNK = 64


def _chunk_fwd_o(q, k, v, h, g, scale, cu_seqlens, chunk_indices):
    # chunk_o.chunk_fwd_o with caller-built chunk_indices (upstream rebuilds them on the host).
    _, T, Hg, K = q.shape
    H, V = v.shape[-2], v.shape[-1]
    o = torch.zeros_like(v)
    NT = chunk_indices.shape[0]
    chunk_fwd_kernel_o[lambda m: (triton.cdiv(V, m["BV"]), NT, H)](
        q, k, v, h, g, o, cu_seqlens, chunk_indices, scale, T=T, H=H, Hg=Hg, K=K, V=V, BT=CHUNK, BK=128, BV=64,
        USE_G=True, IS_VARLEN=True, num_warps=4, num_stages=2)
    return o


@triton.jit
def _zero_tail_kernel(x, n_ptr, T, C, BT: tl.constexpr, BC: tl.constexpr):
    n = tl.load(n_ptr)
    t0 = tl.program_id(0) * BT
    if t0 + BT > n:  # only blocks that reach the padding write
        r = t0 + tl.arange(0, BT)[:, None]
        m = (r >= n) & (r < T)
        for c0 in range(0, C, BC):
            c = c0 + tl.arange(0, BC)[None, :]
            tl.store(x + r.to(tl.int64) * C + c, tl.zeros((BT, BC), x.dtype.element_ty), mask=m & (c < C))


def _zero_tail_(x, meta, dim):
    """In place: rows >= num_logical_tokens along `dim` (the bucket padding, a contiguous tail) set to 0. Same
    values as x.masked_fill(token_index >= num_logical_tokens, 0) but writes only the tail."""
    T = x.shape[dim]
    if not x.is_contiguous() or any(x.shape[i] != 1 for i in range(dim)):
        return None
    C = x.numel() // T
    _zero_tail_kernel[(triton.cdiv(T, 64),)](x, meta.num_logical_tokens, T, C, 64, 128)
    return x


def _flashinfer_extend(kern, q, k, v, g, beta, ssm_states, meta):
    """FlashInferGDNKernel.extend on padded tables. Upstream remaps padded slots (-1) onto a real pool slot and
    index_copy_s every row's final state back, so a padded (zero-length) row rewrites that slot's OLD state in a race
    with the real request that owns it. Padded rows use the dummy slot at index zero."""
    from sglang.kernels.ops.attention.fla.l2norm import gdn_prefill_qkv_prepare_fwd

    T, Hv, Dv = q.shape[1], v.shape[2], v.shape[3]
    qf, kf, vf = gdn_prefill_qkv_prepare_fwd(q[0], k[0], v[0])
    # Bucket padding rows (after the last real token) hold stale / uninitialized activations. The kernel's last
    # chunk of the final packed sequence reads 64 rows: eager, the allocation ends there and TMA zero-fills; on the
    # bucket the rows continue into padding, and a NaN/Inf there survives the row mask (0 * NaN) into the real
    # sequence's state. Zero them (g = 0: decay 1), as the eager allocation end does.
    pad = meta.token_index >= meta.num_logical_tokens
    inputs = {q.data_ptr(), k.data_ptr(), v.data_ptr()}

    def z(x):  # buffers fresh from prepare/gating: zero the padding tail in place; inputs (aliased v) are copied
        if x.data_ptr() not in inputs and _zero_tail_(x, meta, 0) is not None:
            return x
        return x.masked_fill(pad.view(-1, *([1] * (x.dim() - 1))), 0)
    qf, kf, vf, g, beta = z(qf), z(kf), z(vf), z(g[0])[None], z(beta[0])[None]
    idx = meta.cache_indices.to(torch.int64)
    valid = idx >= 0
    # Empty padded rows access the reserved dummy state slot.
    o, _ = kern._prefill_fn(q=qf, k=kf, v=vf, g=torch.exp(g[0].to(torch.float32)), beta=beta[0].to(torch.float32),
                            scale=None, initial_state=ssm_states, output_final_state=True,
                            cu_seqlens=meta.cu_seqlens.to(torch.int64), use_qk_l2norm_in_kernel=False, output=None,
                            output_state=ssm_states, state_checkpoints=None, checkpoint_cu_starts=None,
                            checkpoint_every_n_tokens=0, state_indices=torch.where(valid, idx, 0))
    return o.view(1, T, Hv, Dv)


def gdn_extend_in_graph(layer, meta, conv_states, ssm_states, mixed_qkv, a, b, dispatcher=None):
    """GDNAttnBackend.forward_extend (plain extend) on bucket-static tables. Returns [1, T, H, V].
    With a FlashInfer dispatcher, the chunked delta rule is the eager FlashInfer kernel itself (host-sync free,
    padded sequences have zero length); otherwise the Triton fla chain below on the static chunk tables."""
    T = mixed_qkv.shape[0]
    x = causal_conv1d_fn(mixed_qkv.transpose(0, 1), layer.conv_weights, layer.bias, activation=layer.activation,
                         conv_states=conv_states, has_initial_state=meta.has_initial_state,
                         cache_indices=meta.cache_indices, query_start_loc=meta.cu_seqlens, seq_lens_cpu=None,
                         block_table=meta.conv_block_table).transpose(0, 1)[:T]
    q, k, v = fused_qkv_split_gdn_prefill(x, layer.num_q_heads, layer.num_k_heads, layer.num_v_heads,
                                          layer.head_q_dim, layer.head_k_dim, layer.head_v_dim)
    g, beta = fused_gdn_gating(layer.A_log, a, b, layer.dt_bias)
    if dispatcher is not None:
        o = _flashinfer_extend(dispatcher.extend_kernel, q, k, v, g, beta, ssm_states, meta)
        if _zero_tail_(o, meta, 1) is None:
            o.masked_fill_((meta.token_index >= meta.num_logical_tokens).view(1, -1, 1, 1), 0)
        return o
    q, k, v, g, beta = (t.contiguous() for t in (q, k, v, g, beta))  # ChunkGatedDeltaRuleFunction's input_guard
    dtype = q.dtype
    q, k = l2norm_fwd(q), l2norm_fwd(k)
    cu, ci = meta.cu_seqlens, meta.chunk_indices
    g = chunk_local_cumsum(g, chunk_size=CHUNK, cu_seqlens=cu, chunk_indices=ci)
    w, u, _ = chunk_gated_delta_rule_fwd_intra(k=k, v=v, g=g, beta=beta, cu_seqlens=cu, chunk_indices=ci)
    h, v_new = chunk_gated_delta_rule_fwd_h(k=k, w=w, u=u, g=g, initial_state=ssm_states,
                                            initial_state_indices=meta.cache_indices, cu_seqlens=cu,
                                            chunk_indices=ci, chunk_offsets=meta.chunk_offsets, inplace_update=True)
    o = _chunk_fwd_o(q, k, v_new, h, g, k.shape[-1] ** -0.5, cu, ci).to(dtype)
    if _zero_tail_(o, meta, 1) is None:
        o.masked_fill_((meta.token_index >= meta.num_logical_tokens).view(1, -1, 1, 1), 0)
    return o


def install():
    G = _gb.GDNAttnBackend
    if getattr(G, "_omni_prefill_graph", False) or os.environ.get("OMNI_GDN_PREFILL_GRAPH", "1") == "0":
        return
    G.prefill_graph_max_seqs = int(os.environ.get("OMNI_GDN_PREFILL_GRAPH_MAX_SEQS", "16"))
    G.prefill_graph_metadata = None

    def supports_prefill_graph_extend(self):
        kern = type(self.kernel_dispatcher.extend_kernel).__name__
        return kern in ("TritonGDNKernel", "FlashInferGDNKernel") and not get_exec().mamba.enable_mamba_extra_buffer

    def _retained(self, forward_batch):
        r = forward_batch.retained_recurrent_state  # streaming sessions: state carried without a prefix
        meta = self.prefill_graph_metadata
        if r is not None:
            bs = forward_batch.batch_size
            meta.has_initial_state[:bs] |= r[:bs]

    def init_prefill_graph_metadata(self, forward_batch):
        meta = KDAAttnBackend.init_prefill_graph_metadata(self, forward_batch)
        _retained(self, forward_batch)
        return meta

    def refresh_prefill_graph_metadata(self, meta, forward_batch):
        KDAAttnBackend.refresh_prefill_graph_metadata(self, meta, forward_batch)
        _retained(self, forward_batch)

    _init_fm, _extend = G.init_forward_metadata, G.forward_extend

    def init_forward_metadata(self, forward_batch):
        self.prefill_graph_metadata = None  # an eager forward never runs on a bucket's tables
        return _init_fm(self, forward_batch)

    def forward_extend(self, layer, forward_batch, mixed_qkv, a, b, **kw):
        meta = self.prefill_graph_metadata
        if meta is None or forward_batch.forward_mode.is_target_verify() or self.mis_metadata is not None:
            return _extend(self, layer, forward_batch, mixed_qkv, a, b, **kw)
        cache = self.req_to_token_pool.mamba2_layer_cache(layer.layer_id)
        conv, ssm = cache.conv[0], cache.temporal
        assert conv.is_contiguous() and ssm.is_contiguous(), "GDN prefill graph needs a contiguous state pool"
        fi = type(self.kernel_dispatcher.extend_kernel).__name__ == "FlashInferGDNKernel"
        dispatcher = self.kernel_dispatcher if fi else None
        return gdn_extend_in_graph(layer, meta, conv, ssm, mixed_qkv, a, b, dispatcher)

    G.supports_prefill_graph_extend = supports_prefill_graph_extend
    G.prefill_graph_extend_active = KDAAttnBackend.prefill_graph_extend_active
    G.init_prefill_graph_metadata = init_prefill_graph_metadata
    G.refresh_prefill_graph_metadata = refresh_prefill_graph_metadata
    G._prefill_graph_cache_indices = KDAAttnBackend._prefill_graph_cache_indices
    G._fill_prefill_graph_metadata = KDAAttnBackend._fill_prefill_graph_metadata
    G._prefill_graph_track_rows = KDAAttnBackend._prefill_graph_track_rows
    G.init_forward_metadata, G.forward_extend = init_forward_metadata, forward_extend
    G._omni_prefill_graph = True
