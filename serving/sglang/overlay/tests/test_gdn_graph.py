"""Eager GDN extend vs graph-captured gdn_extend_in_graph: outputs + conv/ssm state, varlen, replay with new lens."""
import sys, types
import torch
sys.path.insert(0, sys.argv[1])
from gdn_prefill_graph import gdn_extend_in_graph
from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule
from sglang.kernels.ops.attention.linear.fused_gdn_gating import fused_gdn_gating
from sglang.kernels.ops.attention.triton_gdn_fused_proj import fused_qkv_split_gdn_prefill
from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_fn
from sglang.srt.layers.attention.linear.kda_prefill_graph import KDAPrefillGraphMetadata

torch.manual_seed(0)
d = torch.device("cuda")
Hk, Hv, Dk, Dv, KW, SLOTS = 16, 32, 128, 128, 4, 24
L = types.SimpleNamespace(num_q_heads=Hk, num_k_heads=Hk, num_v_heads=Hv, head_q_dim=Dk, head_k_dim=Dk,
                          head_v_dim=Dv, activation="silu")
DIM = 2 * Hk * Dk + Hv * Dv
L.conv_weights = torch.randn(DIM, KW, device=d, dtype=torch.bfloat16) * 0.3
L.bias = None
L.A_log = torch.randn(Hv, device=d, dtype=torch.float32) * 0.5
L.dt_bias = torch.randn(Hv, device=d, dtype=torch.bfloat16) * 0.5
conv0 = torch.randn(SLOTS, DIM, KW - 1, device=d, dtype=torch.bfloat16)
ssm0 = torch.randn(SLOTS, Hv, Dv, Dk, device=d, dtype=torch.float32) * 0.1


def inputs(lens):
    T = sum(lens)
    return (torch.randn(T, DIM, device=d, dtype=torch.bfloat16), torch.randn(T, Hv, device=d, dtype=torch.bfloat16),
            torch.randn(T, Hv, device=d, dtype=torch.bfloat16))


def eager(lens, prefix, slots, x, a, b, conv, ssm):
    cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), device=d, dtype=torch.int32)
    idx = torch.tensor(slots, device=d, dtype=torch.int32)
    hs = torch.tensor(prefix, device=d) > 0
    y = causal_conv1d_fn(x.transpose(0, 1), L.conv_weights, L.bias, activation="silu", conv_states=conv,
                         has_initial_state=hs, cache_indices=idx, query_start_loc=cu, seq_lens_cpu=lens).transpose(0, 1)
    q, k, v = fused_qkv_split_gdn_prefill(y, Hk, Hk, Hv, Dk, Dk, Dv)
    g, beta = fused_gdn_gating(L.A_log, a, b, L.dt_bias)
    o = chunk_gated_delta_rule(q=q, k=k, v=v, g=g, beta=beta, initial_state=ssm, initial_state_indices=idx,
                                  cu_seqlens=cu, head_first=False, use_qk_l2norm_in_kernel=True)[0]
    return o


BUCKET, MAXS = 4544, 16
meta = KDAPrefillGraphMetadata.allocate(num_tokens=BUCKET, max_seqs_cap=MAXS, track=False,
                                        cache_index_dtype=torch.int32, device=d)
sx = torch.zeros(BUCKET, DIM, device=d, dtype=torch.bfloat16)
sa = torch.zeros(BUCKET, Hv, device=d, dtype=torch.bfloat16)
sb = torch.zeros(BUCKET, Hv, device=d, dtype=torch.bfloat16)
gconv, gssm = conv0.clone(), ssm0.clone()


def fill(lens, prefix, slots):
    meta.fill(extend_seq_lens=lens, cache_indices=torch.tensor(slots, device=d, dtype=torch.int32),
              extend_prefix_lens=torch.tensor(prefix, device=d), track_rows=None)


fill([1133, 64], [0, 5], [0, 1])
s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for _ in range(2):
        gdn_extend_in_graph(L, meta, gconv, gssm, sx, sa, sb)
torch.cuda.current_stream().wait_stream(s)
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    gout = gdn_extend_in_graph(L, meta, gconv, gssm, sx, sa, sb)

worst = 0
for lens, prefix in [([1133], [0]), ([1133, 1140, 1, 1], [3000, 0, 9, 9]), ([1133] * 4, [1, 1, 1, 1]),
                     ([700, 1, 1, 1, 1, 1, 1, 1, 1, 1], [0] + [50] * 9), ([65, 63, 64, 1, 128], [0, 1, 0, 1, 1])]:
    slots = list(range(3, 3 + len(lens)))
    x, a, b = inputs(lens); T = x.shape[0]
    ce, se = conv0.clone(), ssm0.clone()
    ref = eager(lens, prefix, slots, x, a, b, ce, se)
    gconv.copy_(conv0); gssm.copy_(ssm0)
    sx.zero_(); sa.zero_(); sb.zero_(); sx[:T] = x; sa[:T] = a; sb[:T] = b
    fill(lens, prefix, slots); graph.replay(); torch.cuda.synchronize()
    do = (gout[:, :T].float() - ref.float()).abs().max().item()
    dc = (gconv - ce).abs().max().item(); ds = (gssm - se).abs().max().item()
    tail = gout[:, T:].abs().max().item() if T < BUCKET else 0.0
    worst = max(worst, do, dc, ds)
    print(f"lens={lens[:4]}.. n={len(lens)} out={do:.3g} conv={dc:.3g} ssm={ds:.3g} tail={tail} ref_scale={ref.abs().max().item():.3g}")

assert worst == 0, f"graph and eager Triton GDN diverged by {worst}"
