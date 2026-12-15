"""MolmoAct2 image-to-text, using the release processor and vLLM's Molmo2 backbone."""

import torch
from torch.nn import functional as F
from vllm.model_executor.models import molmo2 as m
from vllm.multimodal import MULTIMODAL_REGISTRY


class Processor(m.Molmo2ProcessorWrapper):
    @property
    def block(self):
        h, w = self.get_base_grid_size(is_video=False)
        return [self.im_start_id] + [self.image_patch_id] * (h * w) + [self.im_end_id]

    def __call__(self, text=None, images=None, videos=None, return_tensors=None, **kwargs):
        if videos:
            raise ValueError("The MolmoAct2 LMMS adapter is image/text only")
        out = self.processor(text=text, images=images, return_tensors=return_tensors, **kwargs)
        out.pop("attention_mask", None)
        out.pop("token_type_ids", None)
        if "image_grids" in out:
            grids = out.pop("image_grids")
            counts = grids[:, :2].prod(dim=1)
            if (
                grids[:, 2:].any()
                or not (out["image_num_crops"] == 1).all()
                or not (counts == len(self.block) - 2).all()
            ):
                raise ValueError("Expected one native resize view per image")
            out["image_num_pooled_patches"] = counts
            out["image_num_patches"] = out["image_num_crops"] * out["pixel_values"].shape[1]
            out["image_tokens"] = torch.tensor(self.block).repeat(len(grids))
            out["num_image_tokens"] = torch.full((len(grids),), len(self.block), dtype=torch.long)
        return out


class Info(m.Molmo2ProcessingInfo):
    def get_hf_processor(self, **kwargs):
        return Processor(self.ctx.get_hf_processor(**kwargs), self.ctx.get_hf_config())

    def get_supported_mm_limits(self):
        return {"image": None}

    def get_num_image_tokens(self, *, image_height, image_width, processor):
        return len(processor.block)

    def get_image_size_with_most_features(self):
        h, w = self.get_hf_processor().base_image_input_size
        return m.ImageSize(height=h, width=w)


class MultiModalProcessor(m.Molmo2MultiModalProcessor):
    def _get_prompt_updates(self, mm_items, hf_processor_mm_kwargs, out_mm_kwargs):
        processor = self.info.get_hf_processor(**hf_processor_mm_kwargs)
        return [
            m.PromptReplacement(modality="image", target=[processor.image_placeholder_id], replacement=processor.block)
        ]


def image_attention_groups(image_mask, positions):
    """Build the release's `causal | (image_query & image_key)` within each prompt.

    Retain the paged kernel for all causal text queries. Image queries only need
    keys through the last image, including any interleaved labels (Image 1, …).
    """
    length = len(image_mask)
    starts = (positions[:length] == 0).nonzero().flatten().tolist()
    groups = []
    for start, stop in zip(starts, [*starts[1:], length]):
        idx = image_mask[start:stop].nonzero().flatten()
        if not idx.numel():
            continue
        end = int(idx[-1]) + 1
        keys = torch.arange(end, device=positions.device)
        allowed = image_mask[start : start + end][None, :] | (idx[:, None] >= keys[None, :])
        groups.append((start, start + end, idx + start, allowed))
    if sum(len(g[2]) for g in groups) != int(image_mask.sum()):
        raise RuntimeError("Image prefill was split or reused; disable chunking and prefix caching")
    return groups


@MULTIMODAL_REGISTRY.register_processor(MultiModalProcessor, info=Info, dummy_inputs=m.Molmo2DummyInputsBuilder)
class MolmoAct2ForConditionalGeneration(m.Molmo2ForConditionalGeneration):
    def __init__(self, *, vllm_config, prefix=""):
        if (
            not vllm_config.model_config.enforce_eager
            or vllm_config.cache_config.enable_prefix_caching
            or vllm_config.scheduler_config.enable_chunked_prefill
            or vllm_config.parallel_config.pipeline_parallel_size != 1
        ):
            raise ValueError("MolmoAct2 requires eager, full prefill, prefix caching off, and PP=1")
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._pending_image_mask = None
        self._image_groups = []
        for block in self.model.layers:
            block.self_attn.attn.register_forward_hook(self._correct_image_attention)

    def _correct_image_attention(self, layer, args, output):
        if not self._image_groups:
            return output
        q, k, v = args[:3]
        d = layer.head_size
        for start, stop, indices, allowed in self._image_groups:
            query = q[indices].reshape(-1, layer.num_heads, d).transpose(0, 1)[None]
            key = k[start:stop].reshape(-1, layer.num_kv_heads, d).transpose(0, 1)[None]
            val = v[start:stop].reshape(-1, layer.num_kv_heads, d).transpose(0, 1)[None]
            image_out = F.scaled_dot_product_attention(query, key, val, attn_mask=allowed, enable_gqa=True)
            output[indices] = image_out[0].transpose(0, 1).reshape(len(indices), -1)
        return output

    def embed_input_ids(self, input_ids, multimodal_embeddings=None, *, is_multimodal=None, handle_oov_mm_token=False):
        self._pending_image_mask = (
            is_multimodal if multimodal_embeddings is not None and len(multimodal_embeddings) else None
        )
        return super().embed_input_ids(
            input_ids, multimodal_embeddings, is_multimodal=is_multimodal, handle_oov_mm_token=handle_oov_mm_token
        )

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs):
        mask = self._pending_image_mask
        self._pending_image_mask = None
        self._image_groups = image_attention_groups(mask, positions) if mask is not None else []
        try:
            return super().forward(input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)
        finally:
            self._image_groups = []

    def _process_image_input(self, image_input):
        embeddings = super()._process_image_input(image_input)
        tokens = image_input["image_tokens"].split(image_input["num_image_tokens"].tolist())
        for emb, ids in zip(embeddings, tokens, strict=True):
            patches = ids == self.img_patch_id
            emb[patches] += self.get_language_model().embed_input_ids(ids[patches])
        return embeddings

    def compute_logits(self, hidden_states):
        scores = super().compute_logits(hidden_states)
        if scores is not None:
            cfg = self.config
            start = cfg.action_token_start_id
            scores[:, [cfg.action_output_token_id, cfg.action_start_token_id, cfg.action_end_token_id]] = -torch.inf
            scores[:, start : start + cfg.num_action_tokens] = -torch.inf
        return scores

    def load_weights(self, weights):
        return super().load_weights(
            (name, value)
            for name, value in weights
            if not name.startswith("model.action_expert.") and name != "model.transformer.rotary_emb.inv_freq"
        )
