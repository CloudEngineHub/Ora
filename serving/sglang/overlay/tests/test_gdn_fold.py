"""GDN verify commit: ring + fold (no per-draft snapshots) must be BITWISE equal to the snapshot path it replaces.

A: recurrent verify writes all 16 intermediate fp32 states, commit copies state[accept-1] (today's DFlash path).
B: the same verify kernel ring-writes raw k / v / gate / beta, commit folds the accepted prefix into the checkpoint.
Checks verify outputs and committed states with torch.equal over random batches, accept lengths and slot maps.
"""
import sys
import torch
sys.path.insert(0, __file__.rsplit('/tests/', 1)[0])
from sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent import fused_sigmoid_gating_delta_rule_update
from sglang.kernels.ops.attention.linear.gdn_replayssm_spec_fold import commit_gdn_replayssm_fold_all_layers

import os
dev, H, HV, K, V, T = "cuda", 16, 32, 128, 128, 16
TB = int(os.environ.get("TB", T))  # verify block (<= ring length T): the short action-round verify
torch.manual_seed(0)
bad = 0
for trial in range(int(sys.argv[1]) if len(sys.argv) > 1 else 30):
    bs = [1, 2, 3, 5, 7, 10][trial % 6]
    S = 40
    slots = torch.randperm(S - 1, device=dev)[:bs].int() + 1
    acc = torch.randint(1, TB + 1, (bs,), device=dev, dtype=torch.int32)
    A_log = torch.randn(HV, device=dev) * 0.5
    dt_bias = torch.randn(HV, device=dev) * 0.5
    q = torch.randn(1, bs * TB, H, K, device=dev, dtype=torch.bfloat16)
    k = torch.randn(1, bs * TB, H, K, device=dev, dtype=torch.bfloat16)
    v = torch.randn(1, bs * TB, HV, V, device=dev, dtype=torch.bfloat16)
    a = torch.randn(bs * TB, HV, device=dev, dtype=torch.bfloat16)
    b = torch.randn(bs * TB, HV, device=dev, dtype=torch.bfloat16)
    state0 = torch.randn(S, HV, V, K, device=dev) * 0.1
    cu = torch.arange(0, bs * TB + 1, TB, device=dev, dtype=torch.int32)
    common = dict(A_log=A_log, dt_bias=dt_bias, q=q, k=k, v=v, a=a, b=b, initial_state_indices=slots, cu_seqlens=cu,
                  use_qk_l2norm_in_kernel=True, softplus_beta=1.0, softplus_threshold=20.0, is_kda=False,
                  disable_state_update=True)
    # A: snapshots
    sa = state0.clone()
    inter = torch.zeros(bs + 1, TB, HV, V, K, device=dev)
    oa = fused_sigmoid_gating_delta_rule_update(initial_state_source=sa, intermediate_states_buffer=inter,
                                                intermediate_state_indices=torch.arange(bs, device=dev, dtype=torch.int32),
                                                cache_steps=TB, **common)
    for i in range(bs):
        sa[slots[i]] = inter[i, acc[i] - 1]
    # B: ring + fold
    sb = state0.clone()
    rawv = torch.zeros(S, HV, T, V, device=dev, dtype=torch.bfloat16)
    rawk = torch.zeros(S, H, T, K, device=dev, dtype=torch.bfloat16)
    g = torch.zeros(S, HV, T, device=dev)
    beta = torch.zeros(S, HV, T, device=dev)
    fn = fused_sigmoid_gating_delta_rule_update
    if trial % 2:  # the served path: gdn_fold's narrow-tile ring verify
        import gdn_fold, sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent as R
        if not hasattr(R, "_omni_fold"):
            gdn_fold.install_kernel(R); R._omni_fold = True
        fn = R.fused_sigmoid_gating_delta_rule_update
    ob = fn(initial_state_source=sb, cache_ring=True, replayssm_rawv=rawv,
                                                replayssm_rawk=rawk, replayssm_g=g, replayssm_beta=beta, **common)
    assert torch.equal(sb, state0), "verify must not touch the checkpoint"
    commit_gdn_replayssm_fold_all_layers(sb[None], rawv[None], rawk[None], g[None], beta[None], slots, acc,
                                         max_cache_len=T, num_k_heads=H)
    eq_o, eq_s = torch.equal(oa, ob), torch.equal(sa, sb)
    d = (sa - sb).abs().max().item()
    if not (eq_o and eq_s):
        bad += 1
    print(f"trial {trial} bs={bs}: outputs equal={eq_o} states equal={eq_s} max|dstate|={d:.3g}", flush=True)
print("BITWISE OK" if bad == 0 else f"MISMATCH in {bad} trials")
