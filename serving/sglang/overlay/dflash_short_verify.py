"""Action-only DFLASH rounds verify a short block (DFLASH_SHORT_BLOCK, default 4) instead of the drafter's 16.

An action round skips the drafter: its drafts are the bonus repeated plus the protocol-forced suffix, so at most the
suffix (3 tokens) can be accepted after the sampled token and rows 4..15 of the 16-token verify were pure waste
(~15/16 of the round's rows at 10 robots). The law is unchanged: the same verify + chain + exact-match acceptance,
over fewer draft positions (every accepted run in the short block was also the accepted run in the long one).

Mechanism (EAGLE's adaptive-step pattern): at worker init a second target attention backend and verify CUDA graph
runner are captured with speculative_num_draft_tokens = SB; an eligible action round swaps them in together with
the worker's block-sized buffers, runs the unchanged DFLASH round, and swaps back. The scheduler reads the block
width from the result (speculative_num_draft_tokens). Disable with DFLASH_SHORT_BLOCK=0.
"""
import logging
import os

SB = int(os.environ.get("DFLASH_SHORT_BLOCK", "4"))
logger = logging.getLogger("omni.short_verify")
_ATTRS = ("block_size", "_block_pos_offsets", "_draft_block_spec_info", "_draft_block_ids_buf",
          "_draft_block_positions_buf", "_draft_block_tokens_buf", "_draft_verify_out_cache_loc_buf",
          "_draft_block_end_buf", "_draft_seq_lens_cpu_buf", "_accept_len_buf", "_commit_lens_bufs", "_bonus_id_bufs",
          "_out_tokens_bufs", "_new_seq_lens_bufs", "_accept_bonus_buffer_cap", "_accept_bonus_buffer_slot")  # fmt: skip


def build(worker, module):
    """Capture the short-block verify runtime (called once after DFlashWorkerV2.__init__)."""
    if SB <= 1 or SB >= int(worker.block_size):
        return
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner
    from sglang.srt.runtime_context import get_context, get_spec

    mr = worker.target_worker.model_runner
    long_runner = mr.decode_cuda_graph_runner
    if long_runner is None:
        logger.warning("short verify: target has no verify CUDA graphs, disabled")
        return
    B, steps = int(worker.block_size), get_spec().speculative_num_steps
    ctx = get_context()
    ctx.override("omni.short_verify.capture", speculative_num_draft_tokens=SB)
    try:
        ws = mr.init_new_workspace
        try:
            be = mr._get_attention_backend(init_new_workspace=True)
        finally:
            mr.init_new_workspace = ws
        import action_head

        with action_head.capture(worker.device):  # action rows: lm_head over the action sub-vocabulary only
            runner = DecodeCudaGraphRunner(mr, attn_backend=be, speculative_num_steps=steps,
                                           speculative_num_draft_tokens=SB)
    finally:
        ctx.override("omni.short_verify.restore", speculative_num_draft_tokens=B)
    dev = worker.device
    attrs = {a: None for a in _ATTRS}
    attrs.update(block_size=SB, _accept_bonus_buffer_cap=0, _accept_bonus_buffer_slot=0,
                 _block_pos_offsets=module.build_block_pos_offsets(length=SB, device=dev),
                 _draft_block_spec_info=module.make_draft_block_spec_info(draft_token_num=SB, device=dev))
    worker._omni_short = {"attrs": attrs, "be": be, "runner": runner}
    import action_head

    print(f"[short-verify] action rounds verify {SB} tokens (graphs for bs {getattr(runner, 'capture_bs', None)}), "
          f"lm_head {'action sub-vocabulary' if action_head.enabled() else 'full'}", flush=True)


def install(module):
    """dflash_worker_v2: capture the short runtime right after the worker's own CUDA graphs."""
    cls = module.DFlashWorkerV2
    orig = cls.init_cuda_graphs

    def init_cuda_graphs(self):
        orig(self)
        try:
            build(self, module)
        except Exception:  # noqa: BLE001 - serve with the full block
            logger.exception("short verify: capture failed, action rounds keep the full block")
            self.__dict__.pop("_omni_short", None)

    cls.init_cuda_graphs = init_cuda_graphs


def eligible(worker) -> bool:
    return worker.__dict__.get("_omni_short") is not None


def enter(worker):
    st, mr = worker._omni_short, worker.target_worker.model_runner
    st["long"] = {a: getattr(worker, a, None) for a in _ATTRS}, mr.attn_backend, mr.decode_cuda_graph_runner
    for a, v in st["attrs"].items():
        setattr(worker, a, v)
    mr.attn_backend, mr.decode_cuda_graph_runner = st["be"], st["runner"]


def leave(worker):
    st, mr = worker._omni_short, worker.target_worker.model_runner
    st["attrs"] = {a: getattr(worker, a, None) for a in _ATTRS}  # keep the lazily sized short buffers
    attrs, mr.attn_backend, mr.decode_cuda_graph_runner = st.pop("long")
    for a, v in attrs.items():
        setattr(worker, a, v)
