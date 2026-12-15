"""DFLASH GDN verify without per-draft state snapshots (exact: tests/test_gdn_fold.py checks bitwise equality).

The recurrent target verify wrote all 16 fp32 GDN states per request and layer (~8.6 GB scratch, ~335 MB of writes
per layer per round at 10 requests) only so the commit could copy the accepted one. Here verify ring-writes each
step's raw k / v / gate / beta instead (upstream's CACHE_RING mode of the same kernel, ~200 KB per slot and layer)
and the commit folds the accepted prefix into the checkpoint in one launch for all layers (upstream's bitwise
clone of the recurrence). Upstream wires this for KDA only; this adds the GDN + DFLASH pieces:
  1. the pool: rings for every mamba slot, `replayssm_spec_fold`, no `intermediate_ssm`;
  2. the DFLASH commit (update_mamba_state_after_mtp_verify): fold, then the usual conv rollback;
  3. the ring verify launch uses the SM90 narrow tile (BV=4, as the snapshot verify; bit-identical).
Disable with DFLASH_GDN_FOLD=0.
"""
import dataclasses
import logging
import os
import threading

import torch

ENABLED = os.environ.get("DFLASH_GDN_FOLD", "1") == "1"
logger = logging.getLogger("omni.gdn_fold")
_ring = threading.local()


_TILE = os.environ.get("OMNI_GDN_TILE", "1") == "1"  # 0: upstream BV=4 at every batch size


def install_kernel(module):
    """fused_sigmoid_gating_recurrent: narrow tile for the GDN ring verify (the snapshot verify already uses it)."""
    sel, fn = module._select_recurrent_launch_config, module.fused_sigmoid_gating_delta_rule_update

    def select(n, h, hv, k, v, is_kda, target_verify=False, *, cache_steps=0):
        if getattr(_ring, "on", False) and not is_kda:  # same tile family as the snapshot verify it replaces
            bv, w = sel(n, h, hv, k, v, is_kda, target_verify=True, cache_steps=cache_steps)
            if (bv, w) == (4, 1) and _TILE:  # wider single-warp tiles: bit-identical on SM90 (each V column is
                return (4 if n <= 2 else 8 if n <= 5 else 16), 1  # independent), fewer serial CTAs at bs>=3
            return bv, w
        return sel(n, h, hv, k, v, is_kda, target_verify=target_verify, cache_steps=cache_steps)

    def update(*args, cache_ring=False, **kwargs):
        _ring.on = bool(cache_ring)
        try:
            return fn(*args, cache_ring=cache_ring, **kwargs)
        finally:
            _ring.on = False

    module._select_recurrent_launch_config, module.fused_sigmoid_gating_delta_rule_update = select, update


def install_pool(module):
    """memory_pool: give the speculative GDN pool fold rings instead of per-draft snapshots."""
    cls = module.HybridReqToTokenPool
    init = cls.__init__

    def __init__(self, *args, **kwargs):
        init(self, *args, **kwargs)
        try:
            _attach(getattr(self, "mamba_pool", None), module)
        except Exception:  # noqa: BLE001 - keep the snapshot path
            logger.exception("gdn fold: ring allocation failed, keeping per-draft snapshots")

    cls.__init__ = __init__


def _attach(pool, module):
    from sglang.srt.runtime_context import get_spec

    if pool is None or (get_spec().speculative_algorithm or "").upper() != "DFLASH":
        return
    mc = pool.mamba_cache
    if not isinstance(mc, module.MambaPool.SpeculativeState) or mc.intermediate_ssm is None:
        return
    if getattr(pool, "replayssm_is_kda", False) or mc.replayssm_rawv is not None or mc.replayssm_d is not None:
        return
    L, S, HV, V, K = mc.temporal.shape  # [layers, slots, HV, V, K]
    T = mc.intermediate_ssm.shape[2]  # draft tokens per verify
    ch = max(mc.conv[0].shape[-2:])  # conv channels = 2 * H * K (q, k) + HV * V (the other dim is the kernel tail)
    H = (ch - HV * V) // (2 * K)
    if H <= 0 or HV % H:
        logger.warning("gdn fold: unexpected conv layout %s, keeping snapshots", tuple(mc.conv[0].shape))
        return
    dev, act = mc.temporal.device, mc.conv[0].dtype
    need = L * S * T * (HV * V * 2 + H * K * 2 + HV * 8)
    if need > mc.intermediate_ssm.numel() * mc.intermediate_ssm.element_size():
        logger.warning("gdn fold: rings (%.2f GB) larger than the snapshots, keeping snapshots", need / 2**30)
        return
    rings = dict(
        replayssm_rawv=torch.zeros(L, S, HV, T, V, dtype=act, device=dev),
        replayssm_rawk=torch.zeros(L, S, H, T, K, dtype=act, device=dev),
        replayssm_g=torch.zeros(L, S, HV, T, dtype=torch.float32, device=dev),
        replayssm_beta=torch.zeros(L, S, HV, T, dtype=torch.float32, device=dev),
    )
    freed = mc.intermediate_ssm.numel() * mc.intermediate_ssm.element_size()
    pool.mamba_cache = dataclasses.replace(mc, intermediate_ssm=None, **rings)
    pool.replayssm_spec_fold = True
    torch.cuda.empty_cache()
    print(f"[gdn-fold] verify ring-writes + commit fold: rings {need / 2**30:.2f} GB, freed snapshots "
          f"{freed / 2**30:.2f} GB (layers={L} slots={S} heads={H}/{HV} T={T})", flush=True)


def install_commit(module):
    """hybrid_linear_attn_backend: the DFLASH commit folds the accepted window (GDN), then rolls back conv."""
    cls = module.HybridLinearAttnBackend
    orig = cls.update_mamba_state_after_mtp_verify

    def update(self, last_correct_step_indices, mamba_track_indices, mamba_steps_to_track, model,
               req_pool_indices=None):
        lab = self.linear_attn_backend
        pool = lab.req_to_token_pool.mamba_pool
        if not getattr(pool, "replayssm_spec_fold", False) or getattr(pool, "replayssm_is_kda", False):
            return orig(self, last_correct_step_indices, mamba_track_indices, mamba_steps_to_track, model,
                        req_pool_indices=req_pool_indices)
        from sglang.kernels.ops.attention.linear.gdn_replayssm_spec_fold import commit_gdn_replayssm_fold_after_verify
        from sglang.srt.layers.attention.linear.utils import pp_spec_stable_rows_enabled

        n = last_correct_step_indices.shape[0]
        src = None
        if pp_spec_stable_rows_enabled() and req_pool_indices is not None:
            src = req_pool_indices[:n]
            idx = lab._translate_mamba_indices(lab.req_to_token_pool.get_mamba_indices(req_pool_indices[:n]))
        else:
            idx = lab.forward_metadata.mamba_cache_indices[:n]
        if mamba_track_indices is not None:
            mamba_track_indices = lab._translate_mamba_indices(mamba_track_indices)
        commit_gdn_replayssm_fold_after_verify(
            spec_state=lab.req_to_token_pool.get_speculative_mamba2_params_all_layers(), state_batch_indices=idx,
            accept_lens=last_correct_step_indices + 1, last_correct_step_indices=last_correct_step_indices,
            mamba_track_indices=mamba_track_indices, mamba_steps_to_track=mamba_steps_to_track, src_indices_raw=src,
            null_block_id=-1)

    cls.update_mamba_state_after_mtp_verify = update
