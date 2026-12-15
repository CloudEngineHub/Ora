"""Install the DFLASH serving patches into this interpreter (import once, before SGLang is imported).

 1. (always; DFLASH_SERVING_PATCHES=0 disables, see dflash_serving_patches.py)
    a. attention-eviction sessions may open with --speculative-algorithm DFLASH;
    b. a finished DFLASH turn commits its unforwarded bonus token as unconsumed (eviction accounting);
    c. DFLASH target-verify rows get the session's explicit M-RoPE positions (as decode does);
    d. DFlash2 drafts walk the selector's argmax path (one-hot q, lossless; DFLASH_GREEDY_DRAFTS=0 disables);
    e. verify row j of a DFLASH block runs the request's custom logit processor with output_ids + drafts[1..j].
 2. draft-vocab restriction (test only, DFLASH_DRAFT_VOCAB=<draft_vocab.safetensors>): mask DFlash2 candidate
    top-k to the drafter's draft vocabulary, like the TRT drafter. Measured no effect on acceptance.
"""
import importlib.abc, importlib.util, os, sys


_PATCHES = {}
if os.environ.get("DFLASH_SERVING_PATCHES", "1") == "1":
    import dflash_serving_patches as _dsp
    _PATCHES["sglang.srt.session.session_controller"] = _dsp.install_eviction_with_dflash
    _PATCHES["sglang.srt.session.streaming_session"] = _dsp.install_spec_eviction_commit
    _PATCHES["sglang.srt.model_executor.forward_batch_info"] = _dsp.install_verify_explicit_mrope
    def _worker(module):
        _dsp.install_custom_logit_chain(module)
        if os.environ.get("DFLASH_GREEDY_DRAFTS", "1") == "1":
            _dsp.install_greedy_drafts(module)
    _PATCHES["sglang.srt.speculative.dflash_worker_v2"] = _worker

def _aligned_head(module):
    """The draft candidate projection `hidden @ lm_head.weight[:num_org].T` with an odd org vocab (the policy: 252175)
    makes cuBLAS fall back to an align-1 SM75 kernel (2.4 ms per draft round on H200). Project the 16-aligned
    prefix (sm90 kernel) and the few tail rows separately, then join: same logits, ~2.5x faster."""
    import torch

    orig = module._project_candidate_logits

    def project(hidden, lm_head, *, num_org, use_quant_head):
        if use_quant_head or num_org % 16 == 0:
            return orig(hidden, lm_head, num_org=num_org, use_quant_head=use_quant_head)
        w = lm_head.weight
        a = num_org // 16 * 16
        h = hidden.to(w.dtype)
        return torch.cat([torch.matmul(h, w[:a].T), torch.matmul(h, w[a:num_org].T)], dim=-1)

    module._project_candidate_logits = project


if os.environ.get("DFLASH_GDN_FOLD", "1") == "1":  # GDN verify: ring + exact fold commit, no per-draft snapshots
    import gdn_fold as _gf
    _PATCHES["sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent"] = _gf.install_kernel
    _PATCHES["sglang.srt.mem_cache.memory_pool"] = _gf.install_pool
    _PATCHES["sglang.srt.layers.attention.hybrid_linear_attn_backend"] = _gf.install_commit

if os.environ.get("OMNI_VISION_PREFIX", "1") == "1":  # vision: per-request encode, LRU graph cache, cached prefix
    import vision_prefix as _vp
    _PATCHES["sglang.srt.model_executor.one_model_vision_tail"] = _vp.install_tail
    _PATCHES["sglang.srt.models.qwen3_vl"] = _vp.install_vl
    _PATCHES["sglang.srt.managers.mm_schedule"] = _vp.install_schedule

if os.environ.get("OMNI_VISION_PREENCODE", "0") == "1":  # ViT on a side stream at arrival, off the prefill path
    import vision_preencode as _vpe

    def _chain(name, fn):
        prev = _PATCHES.get(name)
        _PATCHES[name] = (lambda m: (prev(m), fn(m))) if prev else fn
    _chain("sglang.srt.models.qwen3_vl", _vpe.install_vl)
    _chain("sglang.srt.managers.mm_schedule", _vpe.install_schedule)
    _chain("sglang.srt.managers.scheduler", _vpe.install_scheduler)

if os.environ.get("OMNI_VIT_ROPE", "1") == "1":  # ViT rotary: one tiled Triton launch (bit-identical)
    import vit_rope as _vr
    _PATCHES["sglang.srt.layers.attention.vision"] = _vr.install

if os.environ.get("OMNI_FP8_PAD", "1") == "1":  # fp8 GEMM at a faster padded row count (bit-identical rows)
    import fp8_pad as _fp
    _PATCHES["sglang.srt.layers.quantization.fp8"] = _fp.install

if os.environ.get("OMNI_ACTION_HEAD", "1") == "1":  # action-only verify: lm_head over the action sub-vocabulary
    import action_head as _ah
    _PATCHES["sglang.srt.layers.logits_processor"] = _ah.install

if os.environ.get("DFLASH_ALIGNED_HEAD", "1") == "1":
    _PATCHES["sglang.srt.models.dflash"] = _aligned_head

if os.environ.get("DFLASH_DRAFT_VOCAB"):
    def _vocab(module):
        import torch
        from safetensors.torch import load_file
        ids, cache, orig = load_file(os.environ["DFLASH_DRAFT_VOCAB"])["ids"].long(), {}, module._project_candidate_logits

        def patched(hidden, lm_head, *, num_org, use_quant_head):
            logits = orig(hidden, lm_head, num_org=num_org, use_quant_head=use_quant_head)
            key = (logits.device, logits.shape[-1], logits.dtype)
            if key not in cache:
                bias = torch.full((logits.shape[-1],), float("-inf"), dtype=logits.dtype)
                bias[ids[ids < logits.shape[-1]]] = 0
                cache[key] = bias.to(logits.device)
            return logits + cache[key]

        module._project_candidate_logits = patched
    _prev = _PATCHES.get("sglang.srt.models.dflash")
    _PATCHES["sglang.srt.models.dflash"] = (lambda m: (_prev(m), _vocab(m))) if _prev else _vocab


class _PostImport(importlib.abc.MetaPathFinder):
    """Run a patch right after its target module executes (no eager sglang import here)."""

    def find_spec(self, name, path, target=None):
        if name not in _PATCHES:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return None
        loader, patch = spec.loader, _PATCHES.pop(name)

        class _Loader(importlib.abc.Loader):
            def create_module(self, spec):
                return loader.create_module(spec)

            def exec_module(self, module):
                loader.exec_module(module)
                try:
                    patch(module)
                except Exception as e:  # never break the interpreter
                    print(f"[patch_site] {name} patch failed: {e!r}", file=sys.stderr)

        spec.loader = _Loader()
        return spec


from draft_precision import register as register_draft_precision

register_draft_precision(_PATCHES)

for _skip in filter(None, os.environ.get("DFLASH_SKIP_PATCHES", "").split(",")):  # debugging: module names
    _PATCHES.pop(_skip, None)
for _name in [n for n in _PATCHES if n in sys.modules]:  # already imported: patch now
    _PATCHES.pop(_name)(sys.modules[_name])
if _PATCHES:
    sys.meta_path.insert(0, _PostImport())
