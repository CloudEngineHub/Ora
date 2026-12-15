"""DFlash block drafter for the eviction runtime: context ingest from tapped target features, and block drafts.

The drafter conditions on target features of the rows the target keeps in full attention (its kept stream), at
positions equal to their K/V row index, so it follows eviction for free: an evicted turn's rows are never ingested,
and the next kept turn overwrites the rows after the preserved prefix.

Per row, the drafter projects the concatenated tapped layers through ``fc`` and ``hidden_norm`` and caches every
layer's context K (``k_norm`` and RoPE at the row) and V. A draft runs one block ``[anchor token, mask x (B-1)]`` at
rows ``anchor .. anchor+B-1`` against the cached context: sliding-window layers attend causally within the block
and to context rows inside the window, the full-attention layer to every context row and the whole block. Slots
``1 .. B-1`` are projected by the target's shared LM head.

Checkpoint: z-lab ``DFlashDraftModel`` key names (``config.json`` + ``model.safetensors``) plus ``mask_embedding``,
the block's mask-token input embedding; the target's embedding table and LM head are shared, not stored.

DFlash 2 checkpoints (z-lab ``DFlash2DraftModel``) add a two-tap dynamic convolution over the block's rows before
and after every attention and MLP sublayer, and a path selector: greedy drafts follow the best-scoring successor
among each slot's top-k candidates (``U(b) + <A(prev) * H(h), B(b)>``) instead of each slot's argmax. Drafts stay
deterministic proposals, so acceptance is unchanged and lossless.

Draft vocabulary (proposal restriction): a checkpoint's optional ``draft_vocab.safetensors`` lists the ascending
token ids the drafter may propose; drafting then reads only those LM-head rows. The target still verifies and
samples over its whole vocabulary, so a token outside the draft vocabulary is never proposed but is still produced
whenever the target samples it (that block just stops early).
"""

from __future__ import annotations

import bisect
import json
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file


@dataclass(frozen=True)
class DFlashDrafterConfig:
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    sliding_window: int | None
    sliding_layers: tuple[bool, ...]
    block_size: int
    target_layer_ids: tuple[int, ...]
    # DFlash 2: dynamic block convolutions around every sublayer (kernel > 0) and the candidate path selector.
    conv_kernel_size: int = 0
    conv_group_size: int = 16
    selector_rank: int = 0
    selector_top_k: int = 16

    @classmethod
    def from_json(cls, raw: dict) -> DFlashDrafterConfig:
        draft = raw.get("dflash_config", {})
        rope = raw.get("rope_parameters") or {}
        layer_types = raw.get("layer_types") or ["full_attention"] * raw["num_hidden_layers"]
        return cls(
            hidden_size=raw["hidden_size"],
            intermediate_size=raw["intermediate_size"],
            num_layers=raw["num_hidden_layers"],
            num_heads=raw["num_attention_heads"],
            num_kv_heads=raw["num_key_value_heads"],
            head_dim=raw.get("head_dim", raw["hidden_size"] // raw["num_attention_heads"]),
            rms_norm_eps=raw["rms_norm_eps"],
            rope_theta=float(rope.get("rope_theta", raw.get("rope_theta", 1e7))),
            sliding_window=raw.get("sliding_window") if raw.get("use_sliding_window", True) else None,
            sliding_layers=tuple(kind == "sliding_attention" for kind in layer_types),
            block_size=int(draft.get("block_size", 16)),
            target_layer_ids=tuple(draft["target_layer_ids"]),
            conv_kernel_size=int(draft.get("conv_kernel_size", 0)),
            conv_group_size=int(draft.get("conv_group_size", 16)),
            selector_rank=int(draft.get("selector_rank", 0)),
            selector_top_k=int(draft.get("selector_top_k", 16)),
        )


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],), weight, eps)


def _linear(
    x: torch.Tensor, weight: torch.Tensor, quantized: tuple[torch.Tensor, torch.Tensor] | None = None
) -> torch.Tensor:
    """``x @ weight.T``; 2-16 rows with wide outputs take one weight pass, over ``quantized`` FP8 rows if given."""
    if 2 <= x.shape[0] <= 16 and weight.shape[0] >= 4096 and x.is_cuda and x.stride(-1) == 1:
        if quantized is not None:
            from ora.inference.trtllm.fp8_weights import small_m_gemm as fp8_small_m_gemm

            return fp8_small_m_gemm(x, *quantized)
        from ora.inference.trtllm.single_row_gemm import small_m_gemm

        return small_m_gemm(x, weight)
    return F.linear(x, weight)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


@dataclass(frozen=True)
class DFlashDrafterWeights:
    """A drafter checkpoint's configuration and weights, shared by every session of one server.

    ``tensors`` holds dense weights, ``fp8`` holds row-quantized projections, and ``packed_linears`` holds
    calibrated modules. Only the short-row FP8 mode needs both dense and FP8 weights for a projection.
    """

    config: DFlashDrafterConfig
    tensors: dict[str, torch.Tensor]
    fp8: dict[str, tuple[torch.Tensor, torch.Tensor]]
    # Ascending ids the drafter may propose (its LM head keeps only these rows), or None: the whole vocabulary.
    draft_vocab: torch.Tensor | None = None
    fp8_all_rows: bool = False
    packed_linears: dict[str, torch.nn.Module] = field(default_factory=dict)

    @classmethod
    def load(
        cls,
        checkpoint: str | Path,
        *,
        lm_head: torch.Tensor,
        device: torch.device | str,
        dtype: torch.dtype = torch.bfloat16,
        draft_vocab: str | Path | None = None,
        precision: str = "fp8-row",
        packed_linears: dict[str, torch.nn.Module] | None = None,
    ) -> DFlashDrafterWeights:
        """``draft_vocab``: a safetensors file of ascending token ``ids`` the drafter may propose (default: the
        checkpoint's ``draft_vocab.safetensors`` if present, else the whole vocabulary). Proposals only shape which
        tokens get verified; the target still samples over its whole vocabulary, so output stays lossless."""
        from ora.inference.trtllm.fp8_weights import quantize_rows

        if precision not in ("bf16", "fp8-row", "fp8", "mixed"):
            raise ValueError(f"Unknown DFlash precision {precision}")
        checkpoint = Path(checkpoint)
        vocab_file = Path(draft_vocab) if draft_vocab is not None else checkpoint / "draft_vocab.safetensors"
        vocab = None
        if vocab_file.is_file():
            vocab = load_file(str(vocab_file), device=str(device))["ids"].long()
            if not bool((vocab[1:] > vocab[:-1]).all()) or int(vocab[-1]) >= lm_head.shape[0]:
                raise ValueError(f"{vocab_file}: draft vocabulary ids must be ascending and inside the vocabulary")
            lm_head = lm_head.index_select(0, vocab)
        raw_config = json.loads((checkpoint / "config.json").read_text())
        stored = raw_config.get("ora_precision")
        if stored in ("fp8", "nvfp4") and precision != {"fp8": "fp8", "nvfp4": "mixed"}[stored]:
            raise ValueError(f"DFlash checkpoint precision {stored} is incompatible with {precision}")
        config = DFlashDrafterConfig.from_json(raw_config)
        tensors, fp8 = {}, {}
        packed_linears = packed_linears or {}
        all_rows = precision in ("fp8", "mixed")
        with safe_open(str(checkpoint / "model.safetensors"), framework="pt", device="cpu") as source:

            def load_linear(name: str, *parts: str, use_fp8: bool, short_rows: bool = True) -> None:
                if name in packed_linears:
                    return
                if stored in ("fp8", "nvfp4") and use_fp8:
                    names = parts or (name,)
                    packed = [source.get_tensor(key).to(device) for key in names]
                    scales = [source.get_tensor(key.removesuffix(".weight") + ".row_scale").to(device) for key in names]
                    if any(q.dtype != torch.float8_e4m3fn or s.shape != (q.shape[0],) for q, s in zip(packed, scales)):
                        raise ValueError(f"Invalid packed FP8 drafter projection {name}")
                    fp8[name] = (torch.cat(packed), torch.cat(scales)) if parts else (packed[0], scales[0])
                    return
                if parts:
                    # Source tensors are CPU views. Copy each into its final row range on the destination device.
                    first, second = (source.get_tensor(part) for part in parts)
                    if first.ndim != 2 or first.shape[1:] != second.shape[1:]:
                        raise ValueError(f"incompatible projection shapes for {name}: {first.shape}, {second.shape}")
                    rows = first.shape[0]
                    weight = torch.empty((rows + second.shape[0], first.shape[1]), device=device, dtype=dtype)
                    weight[:rows].copy_(first)
                    weight[rows:].copy_(second)
                else:
                    weight = source.get_tensor(name).to(device=device, dtype=dtype)
                if use_fp8:
                    fp8[name] = quantize_rows(weight)
                else:
                    tensors[name] = weight
                    if precision == "fp8-row" and short_rows and weight.shape[0] >= 4096:
                        fp8[name] = quantize_rows(weight)

            if "mask_embedding" not in source.keys():
                raise ValueError("drafter checkpoint has no mask_embedding")
            dense_names = ["mask_embedding", "hidden_norm.weight", "norm.weight"]
            load_linear("fc.weight", use_fp8=all_rows)
            if config.selector_rank:
                load_linear("candidate_selector.hidden_projection.weight", use_fp8=precision == "fp8", short_rows=False)
                dense_names.extend(
                    ("candidate_selector.predecessor_codebook.weight", "candidate_selector.successor_codebook.weight")
                )
            for layer in range(config.num_layers):
                p = f"layers.{layer}."
                for projection in ("q_proj", "o_proj"):
                    load_linear(p + f"self_attn.{projection}.weight", use_fp8=all_rows)
                load_linear(
                    p + "self_attn.kv_proj.weight",
                    p + "self_attn.k_proj.weight",
                    p + "self_attn.v_proj.weight",
                    use_fp8=precision == "fp8",
                )
                load_linear(
                    p + "mlp.gate_up_proj.weight",
                    p + "mlp.gate_proj.weight",
                    p + "mlp.up_proj.weight",
                    use_fp8=precision == "fp8",
                )
                load_linear(p + "mlp.down_proj.weight", use_fp8=precision == "fp8")
                dense_names.extend(
                    p + n
                    for n in (
                        "input_layernorm.weight",
                        "post_attention_layernorm.weight",
                        "self_attn.q_norm.weight",
                        "self_attn.k_norm.weight",
                    )
                )
                if config.conv_kernel_size:
                    for conv in ("attention_conv.", "mlp_conv."):
                        dense_names.extend((p + conv + "base_kernel", p + conv + "kernel_projection.weight"))
            for name in dense_names:
                tensors[name] = source.get_tensor(name).to(device=device, dtype=dtype)
        if all_rows or (precision == "fp8-row" and lm_head.shape[0] >= 4096):
            fp8["lm_head"] = quantize_rows(lm_head)
        if precision != "fp8-row":
            print(f"TRT_DRAFT_PRECISION {precision} rowfp8={len(fp8)}", flush=True)
        if vocab is not None and not all_rows:
            tensors["draft_lm_head"] = lm_head.to(dtype)
        del lm_head
        if torch.device(device).type == "cuda":
            # Return unused conversion buffers before other replicas start on this device.
            torch.cuda.empty_cache()
        return cls(
            config=config,
            tensors=tensors,
            fp8=fp8,
            draft_vocab=vocab,
            fp8_all_rows=all_rows,
            packed_linears=packed_linears,
        )


class DFlashDrafter:
    """One session's drafter: shared weights plus fixed-shape context K/V caches indexed by kept row.

    The full-attention layer caches every context row (``capacity_rows``). A sliding-window layer only ever sees
    the last ``window - 1`` context rows, so it keeps a ring of ``window + block`` slots tagged with their row; the
    extra ``block`` slots keep rows a verify wrote past the next anchor from evicting rows still in the window.
    Every shape is fixed, and ``draft`` reads its anchor from device tensors, so a draft can be graph-captured.
    """

    def __init__(
        self,
        weights: DFlashDrafterWeights,
        *,
        embed_tokens: torch.Tensor,
        lm_head: torch.Tensor,
        capacity_rows: int,
    ) -> None:
        self.config = cfg = weights.config
        self.weights = weights.tensors
        self._fp8 = weights.fp8
        self._fp8_all_rows = weights.fp8_all_rows
        self._packed_linears = weights.packed_linears
        sample = self.weights["mask_embedding"] if "mask_embedding" in self.weights else self.weights["fc.weight"]
        self.device, self.dtype = device, dtype = sample.device, sample.dtype
        self.embed_tokens = embed_tokens
        # Draft logits cover the draft vocabulary (positions into ``draft_vocab``), or every token.
        self.draft_vocab = weights.draft_vocab
        self.lm_head = weights.tensors.get("draft_lm_head") if self.draft_vocab is not None else lm_head
        self.capacity_rows = capacity_rows
        block = cfg.block_size
        self._sliding = [bool(kind) and cfg.sliding_window is not None for kind in cfg.sliding_layers]
        self.ring_slots = (cfg.sliding_window or 0) + block
        self._keys, self._values = [], []
        for sliding in self._sliding:
            rows = self.ring_slots if sliding else capacity_rows
            self._keys.append(torch.zeros(cfg.num_kv_heads, rows, cfg.head_dim, dtype=dtype, device=device))
            self._values.append(torch.zeros(cfg.num_kv_heads, rows, cfg.head_dim, dtype=dtype, device=device))
        self._ring_rows = torch.full((self.ring_slots,), -1, dtype=torch.long, device=device)
        half = torch.arange(0, cfg.head_dim, 2, dtype=torch.int64, device=device).float() / cfg.head_dim
        self._inv_freq = 1.0 / (cfg.rope_theta**half)
        self._block_offsets = torch.arange(block, device=device)
        self._capacity_index = torch.arange(capacity_rows, device=device)
        self._attention_scratch: dict = {}
        # Device draft inputs: the anchor token and its row. ``draft()`` reads them, so replays need no host values.
        self.anchor_token = torch.zeros((), dtype=torch.long, device=device)
        self.anchor_row = torch.zeros((), dtype=torch.long, device=device)
        # Context rows ingested so far (host bookkeeping).
        self.rows = 0
        self.stats = DraftStats()
        self._mask_positions: dict[tuple, dict] = {}
        # Runners own their verification families. Sharing through weak references makes the runner cache's
        # eviction budgets also bound these families, including their bucket captures and owned streams.
        self.graphs: weakref.WeakValueDictionary[tuple, DFlashVerifyGraph] = weakref.WeakValueDictionary()

    def verify_graph(self, model, session, **contract) -> DFlashVerifyGraph:
        """This session's captured verify iteration for one sampling contract, shared by every runner using it."""
        key = tuple(sorted(contract.items()))
        graph = self.graphs.get(key)
        if graph is None:
            graph = self.graphs[key] = DFlashVerifyGraph(model, session, self, **contract)
        return graph

    def _w(self, name: str) -> torch.Tensor:
        return self.weights[name]

    def _draft_linear(self, x: torch.Tensor, name: str) -> torch.Tensor:
        packed = self._packed_linears.get(name)
        if packed is not None:
            return packed.quant_method.apply(packed, x, None)
        quantized = self._fp8.get(name)
        if self._fp8_all_rows and quantized is not None:
            from ora.inference.trtllm.fp8_weights import row_gemm

            return row_gemm(x, *quantized)
        weight = self.lm_head if name == "lm_head" else self.weights[name]
        return _linear(x, weight, quantized)

    def _rope(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Rotary tables of ``positions``, row-first: FP32 half-width ``[rows, hd/2]`` for the fused CUDA kernels,
        full-width ``[rows, 1, hd]`` in the compute dtype otherwise."""
        freqs = positions.float()[:, None] * self._inv_freq[None, :]
        if freqs.is_cuda:
            return freqs.cos(), freqs.sin()
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(self.dtype)[:, None, :], emb.sin().to(self.dtype)[:, None, :]

    def _norm_rope(self, x: torch.Tensor, weight: str, rope: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """rope(rms_norm(x) * w) of ``x`` [rows, heads, hd]."""
        if x.is_cuda:
            from ora.inference.trtllm.draft_fusions import norm_rope

            return norm_rope(x.contiguous(), self._w(weight), *rope, self.config.rms_norm_eps)
        x = _rms_norm(x, self._w(weight), self.config.rms_norm_eps)
        return x * rope[0] + _rotate_half(x) * rope[1]

    def _write_layer_kv(
        self, layer: int, hidden: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor], index: torch.Tensor
    ) -> None:
        """Project ``hidden`` [rows, D] to the layer's K/V and write row ``r`` to cache slot ``index[r]``."""
        cfg, prefix = self.config, f"layers.{layer}.self_attn."
        rows = hidden.shape[0]
        key_value = self._draft_linear(hidden, prefix + "kv_proj.weight").view(rows, 2, cfg.num_kv_heads, -1)
        if key_value.is_cuda:
            from ora.inference.trtllm.draft_fusions import write_key_value

            write_key_value(
                key_value.contiguous(),
                self._w(prefix + "k_norm.weight"),
                *rope,
                index,
                self._keys[layer],
                self._values[layer],
                cfg.rms_norm_eps,
            )
            return
        key, value = key_value.unbind(1)
        key = self._norm_rope(key, prefix + "k_norm.weight", rope)
        self._keys[layer].index_copy_(1, index, key.transpose(0, 1))
        self._values[layer].index_copy_(1, index, value.transpose(0, 1))

    def _add_norm(self, hidden: torch.Tensor, delta: torch.Tensor, weight: str) -> tuple[torch.Tensor, torch.Tensor]:
        """``(hidden + delta, rms_norm(hidden + delta) * w)``."""
        if hidden.is_cuda:
            from ora.inference.trtllm.draft_fusions import add_rms_norm

            return add_rms_norm(hidden, delta, self._w(weight), self.config.rms_norm_eps)
        hidden = hidden + delta
        return hidden, _rms_norm(hidden, self._w(weight), self.config.rms_norm_eps)

    def _mlp(self, normed: torch.Tensor, prefix: str) -> torch.Tensor:
        gate_up = self._draft_linear(normed, prefix + "mlp.gate_up_proj.weight")
        if gate_up.is_cuda:
            from ora.inference.trtllm.draft_fusions import silu_mul

            activated = silu_mul(gate_up)
        else:
            gate, up = gate_up.chunk(2, dim=-1)
            activated = F.silu(gate) * up
        return self._draft_linear(activated, prefix + "mlp.down_proj.weight")

    def write_context(self, rows: torch.Tensor, features: torch.Tensor) -> None:
        """Cache context K/V of kept rows ``rows`` (device ``[n]``) from tapped ``[n, layers, hidden]`` features."""
        cfg = self.config
        hidden = self._draft_linear(features.reshape(features.shape[0], -1).to(self.dtype), "fc.weight")
        hidden = _rms_norm(hidden, self._w("hidden_norm.weight"), cfg.rms_norm_eps)
        rope = self._rope(rows)
        # A ring keeps only its newest ``ring_slots`` rows; older ones of a long write would collide.
        ring = slice(max(0, rows.shape[0] - self.ring_slots), None)
        slots = rows[ring] % self.ring_slots
        for layer, sliding in enumerate(self._sliding):
            if sliding:
                self._write_layer_kv(layer, hidden[ring], (rope[0][ring], rope[1][ring]), slots)
            else:
                self._write_layer_kv(layer, hidden, rope, rows)
        self._ring_rows.index_copy_(0, slots, rows[ring])

    @torch.no_grad()
    def ingest(self, start: int, features: torch.Tensor) -> None:
        """Cache context rows ``[start, start + len(features))``, eagerly (turn prefixes and tails)."""
        rows = features.shape[0]
        if start > self.rows:
            raise ValueError(f"ingest at row {start} leaves a gap after {self.rows} cached rows")
        if start + rows > self.capacity_rows:
            raise ValueError(f"drafter context capacity {self.capacity_rows} rows exceeded")
        self.write_context(torch.arange(start, start + rows, device=self.device), features)
        self.rows = start + rows

    def rewind(self) -> None:
        """Clear episode context in place while retaining fixed storage and verification captures."""
        self._ring_rows.fill_(-1)
        for cache in (*self._keys, *self._values):
            cache.zero_()
        self.rows = 0

    def reset(self) -> None:
        """Clear episode context and invalidate verification captures."""
        self.rewind()
        for graph in self.graphs.values():
            graph.reset()

    def close(self) -> None:
        """Release the caches and captured graphs (the session is over; the shared weights stay)."""
        for graph in self.graphs.values():
            graph.reset()
        self.graphs.clear()
        self._keys.clear()
        self._values.clear()
        self._attention_scratch.clear()

    def truncate(self, rows: int) -> None:
        """Forget context rows at and after ``rows``; drafts never attend past their anchor, and later ingests
        overwrite them."""
        if rows > self.rows:
            raise ValueError(f"cannot truncate {self.rows} cached rows to {rows}")
        self.rows = rows

    def _attend(self, layer: int, query: torch.Tensor, sliding: bool, full_slots: int) -> torch.Tensor:
        """``query`` [B, heads, hd] against a layer's cache (its ring, or the first ``full_slots`` rows) -> [B,
        heads*hd], with the mask of ``draft_scores``: split-KV kernel on CUDA, dense reference elsewhere."""
        slots = self.ring_slots if sliding else full_slots
        if query.is_cuda:
            from ora.inference.trtllm.draft_attention import draft_attention

            return draft_attention(
                query,
                self._keys[layer],
                self._values[layer],
                self.anchor_row,
                slots=slots,
                slot_rows=self._ring_rows if sliding else None,
                window=self.config.sliding_window if sliding else 0,
                scratch=self._attention_scratch,
            )
        return self._reference_attend(layer, query, self._attention_bias(sliding, slots))

    def _attention_bias(self, sliding: bool, slots: int) -> torch.Tensor:
        """[B, slots] additive mask: the full layer sees rows before the anchor and the whole block; a sliding layer
        sees context rows inside its window and the block causally."""
        block, anchor = self.config.block_size, self.anchor_row
        query_rows = (anchor + self._block_offsets)[:, None]
        if sliding:
            ring = self._ring_rows[None, :]
            context = (ring >= 0) & (ring < anchor) & (query_rows - ring < self.config.sliding_window)
            visible = context | ((ring >= anchor) & (ring <= query_rows))
        else:
            visible = (self._capacity_index[None, :slots] < anchor + block).expand(block, -1)
        return torch.zeros((), device=self.device).masked_fill(~visible, float("-inf"))

    def _reference_attend(self, layer: int, query: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        """Dense attention of ``query`` against a layer's first ``bias.shape[1]`` cache slots.

        Query heads are folded onto their K/V head, so each K/V row is read once for all of its query heads.
        """
        cfg = self.config
        block = query.shape[0]
        groups = cfg.num_heads // cfg.num_kv_heads
        folded = query.view(block, cfg.num_kv_heads, groups, cfg.head_dim).permute(1, 2, 0, 3)
        folded = folded.reshape(cfg.num_kv_heads, groups * block, cfg.head_dim)
        slots = bias.shape[1]
        keys = self._keys[layer][:, :slots].transpose(1, 2)
        if folded.is_cuda:
            scores = torch.bmm(folded, keys, out_dtype=torch.float32)
        else:
            scores = torch.bmm(folded.float(), keys.float())
        scores = (scores.view(cfg.num_kv_heads, groups, block, slots) * cfg.head_dim**-0.5 + bias).view_as(scores)
        attended = torch.softmax(scores, dim=-1).to(self.dtype) @ self._values[layer][:, :slots]
        return attended.view(cfg.num_kv_heads, groups, block, cfg.head_dim).permute(2, 0, 1, 3).reshape(block, -1)

    def draft_scores(self, context_slots: int | None = None) -> torch.Tensor:
        """Full-vocabulary logits ``[B-1, vocab]`` for the block at ``anchor_row`` (device inputs, fixed shapes).

        The full-attention layer reads its first ``context_slots`` rows (default: all), which must cover the
        anchor and its block; a graph per slot bucket keeps that read proportional to the context.

        The block's own K/V are written into the caches at its rows (a later context write of the same rows
        replaces them), so attention reads one fixed-size cache per layer with no concatenation.
        """
        cfg = self.config
        block = cfg.block_size
        hidden = torch.cat(
            (
                F.embedding(self.anchor_token.reshape(1), self.embed_tokens).to(self.dtype),
                self._w("mask_embedding").reshape(1, -1).expand(block - 1, -1),
            )
        )
        positions = self.anchor_row + self._block_offsets
        rope = self._rope(positions)
        full_slots = context_slots or self.capacity_rows
        if cfg.sliding_window is not None:
            slots = positions % self.ring_slots
            self._ring_rows.index_copy_(0, slots, positions)
        # Each residual add is fused with the norm that reads its sum: the next layer's input norm, or the final one.
        normed = _rms_norm(hidden, self._w("layers.0.input_layernorm.weight"), cfg.rms_norm_eps)
        for layer, sliding in enumerate(self._sliding):
            prefix = f"layers.{layer}."
            normed, attention_taps = self._conv_in(normed, prefix + "attention_conv.")
            query = self._draft_linear(normed, prefix + "self_attn.q_proj.weight").view(block, cfg.num_heads, -1)
            query = self._norm_rope(query, prefix + "self_attn.q_norm.weight", rope)
            self._write_layer_kv(layer, normed, rope, slots if sliding else positions)
            attended = self._attend(layer, query, sliding, full_slots)
            hidden, normed = self._conv_add_norm(
                hidden,
                self._draft_linear(attended, prefix + "self_attn.o_proj.weight"),
                attention_taps,
                prefix + "attention_conv.",
                prefix + "post_attention_layernorm.weight",
            )
            last = layer + 1 == len(self._sliding)
            normed, mlp_taps = self._conv_in(normed, prefix + "mlp_conv.")
            hidden, normed = self._conv_add_norm(
                hidden,
                self._mlp(normed, prefix),
                mlp_taps,
                prefix + "mlp_conv.",
                "norm.weight" if last else f"layers.{layer + 1}.input_layernorm.weight",
            )
        self.draft_hidden = normed  # the selector's input (final-normed block rows)
        return self._draft_linear(normed[1:], "lm_head")

    def _conv_taps(self, x: torch.Tensor, prefix: str) -> torch.Tensor:
        """Dynamic corrections ``[rows, 2 (in, out), kernel, groups]`` of a DFlash 2 convolution pair."""
        cfg = self.config
        groups = cfg.hidden_size // cfg.conv_group_size
        weight = self._w(prefix + "kernel_projection.weight")
        if x.is_cuda and 2 <= x.shape[0] <= 16:
            from ora.inference.trtllm.single_row_gemm import small_m_gemm

            taps = small_m_gemm(x.contiguous(), weight)  # one weight pass, no split-K reduction launch
        else:
            taps = F.linear(x, weight)
        return taps.view(x.shape[0], 2, cfg.conv_kernel_size, groups)

    def _conv_add_norm(
        self, hidden: torch.Tensor, delta: torch.Tensor, taps: torch.Tensor | None, prefix: str, weight: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``_add_norm`` of a sublayer output through its DFlash 2 output convolution (fused on CUDA)."""
        if taps is None:
            return self._add_norm(hidden, delta, weight)
        if hidden.is_cuda:
            from ora.inference.trtllm.draft_fusions import conv_add_rms_norm

            return conv_add_rms_norm(
                hidden,
                delta.contiguous(),
                self._w(prefix + "base_kernel")[1],
                taps,
                self.config.conv_group_size,
                self._w(weight),
                self.config.rms_norm_eps,
            )
        return self._add_norm(hidden, self._conv_out(delta, taps, prefix), weight)

    def _block_conv(self, x: torch.Tensor, base: torch.Tensor, taps: torch.Tensor) -> torch.Tensor:
        cfg = self.config
        if x.is_cuda:
            from ora.inference.trtllm.draft_fusions import block_conv

            return block_conv(x.contiguous(), base, taps, cfg.conv_group_size)
        dynamic = taps.repeat_interleave(cfg.conv_group_size, dim=-1).float()  # [rows, kernel, D]
        out = torch.zeros_like(x, dtype=torch.float32)
        for j in range(cfg.conv_kernel_size):
            shifted = F.pad(x[: x.shape[0] - j].float(), (0, 0, j, 0))
            out += (base[j].float() + dynamic[:, j]) * shifted
        return out.to(x.dtype)

    def _conv_in(self, x: torch.Tensor, prefix: str) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The convolved sublayer input and the output convolution's taps (identity without DFlash 2)."""
        if not self.config.conv_kernel_size:
            return x, None
        taps = self._conv_taps(x, prefix)
        return self._block_conv(x, self._w(prefix + "base_kernel")[0], taps[:, 0]), taps[:, 1]

    def _conv_out(self, x: torch.Tensor, taps: torch.Tensor | None, prefix: str) -> torch.Tensor:
        if taps is None:
            return x
        return self._block_conv(x, self._w(prefix + "base_kernel")[1], taps)

    def draft_topk(
        self,
        scores: torch.Tensor,
        k: int,
        *,
        vocabulary_limit: int | None,
        keep_token_id: int | None,
        excluded_token_id: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``masked_topk`` of draft logits under the text sampler's masks: FP32 values and full-vocabulary ids."""
        from ora.inference.trtllm.masked_topk import masked_topk

        vocab = self.draft_vocab
        if vocab is None:
            return masked_topk(
                scores,
                k,
                vocabulary_limit=vocabulary_limit,
                keep_token_id=keep_token_id,
                excluded_token_id=excluded_token_id,
            )
        values, positions = masked_topk(
            scores, k, **self._draft_masks(vocabulary_limit, keep_token_id, excluded_token_id)
        )
        return values, vocab[positions]

    def _draft_masks(self, vocabulary_limit: int | None, keep_token_id: int | None, excluded_token_id: int | None):
        """The sampler's masks as draft-vocabulary positions (ids ascending: ``id < limit`` is a position bound)."""
        key = (vocabulary_limit, keep_token_id, excluded_token_id)
        cached = self._mask_positions.get(key)
        if cached is None:
            ids = self.draft_vocab.tolist()

            def position(token: int | None) -> int | None:
                index = bisect.bisect_left(ids, token) if token is not None else len(ids)
                return index if index < len(ids) and ids[index] == token else None

            cached = self._mask_positions[key] = {
                "vocabulary_limit": None if vocabulary_limit is None else bisect.bisect_left(ids, vocabulary_limit),
                "keep_token_id": position(keep_token_id),
                "excluded_token_id": position(excluded_token_id),
            }
        return cached

    def select_drafts(
        self, unary: torch.Tensor, candidates: torch.Tensor, temperature: float = 0.0
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """DFlash 2 drafts [B-1] from each slot's candidates (FP32 logits / ids [B-1, k]) and the last
        ``draft_scores`` block (the selector's hidden rows and the anchor token): the selector's best path, or at
        ``temperature`` > 0 a path sampled from its per-slot softmax, with those distributions over the candidates
        [B-1, k] (the proposal q; ``None`` when greedy)."""
        projected = self._draft_linear(self.draft_hidden[1:], "candidate_selector.hidden_projection.weight")
        predecessor = self._w("candidate_selector.predecessor_codebook.weight")
        successor = self._w("candidate_selector.successor_codebook.weight")
        if unary.is_cuda:
            from ora.inference.trtllm.draft_fusions import select_path

            uniform = torch.rand(candidates.shape[0], device=unary.device) if temperature > 0 else None
            return select_path(unary.contiguous(), candidates.contiguous(), projected.contiguous(), predecessor,
                               successor, self.anchor_token, temperature, uniform)  # fmt: skip
        previous, drafts, rows = self.anchor_token.reshape(1), [], []
        for slot in range(candidates.shape[0]):
            gate = predecessor[previous[0]].float() * projected[slot].float()
            scores = unary[slot].float() + successor[candidates[slot]].float() @ gate
            if temperature > 0:
                rows.append(torch.softmax(scores / temperature, dim=-1))
                pick = torch.multinomial(rows[-1], 1)[0]
            else:
                pick = scores.argmax()
            previous = candidates[slot, pick].reshape(1)
            drafts.append(previous)
        return torch.cat(drafts), (torch.stack(rows) if rows else None)


def text_distribution(
    scores: torch.Tensor,
    *,
    temperature: torch.Tensor | float,
    top_k: int,
    vocabulary_limit: int | None,
    keep_token_id: int | None,
    excluded_token_id: int | None,
) -> torch.Tensor:
    """The text sampler's per-row next-token distribution ``[rows, vocab]`` (one-hot argmax at temperature 0).

    Same masking as graph text decoding: the text vocabulary (plus the task-done token), an excluded token, then
    top-k and temperature.
    """
    scores = scores.float()
    masked = scores.clone()
    if vocabulary_limit is not None:
        masked[:, vocabulary_limit:] = float("-inf")
        if keep_token_id is not None:
            masked[:, keep_token_id] = scores[:, keep_token_id]
    if excluded_token_id is not None:
        masked[:, excluded_token_id] = float("-inf")
    temperature = torch.as_tensor(temperature, dtype=torch.float32, device=scores.device)
    k = top_k if 0 < top_k < masked.shape[-1] else masked.shape[-1]
    values, indices = torch.topk(masked, k, dim=-1)
    divisor = torch.where(temperature > 0, temperature, torch.ones_like(temperature))
    probabilities = torch.softmax((values - values[:, :1]) / divisor, dim=-1)
    greedy = torch.zeros_like(probabilities)
    greedy[:, 0] = 1.0
    probabilities = torch.where(temperature > 0, probabilities, greedy)
    return torch.zeros_like(masked).scatter_(-1, indices, probabilities)


def text_topk(
    scores: torch.Tensor,
    *,
    temperature: torch.Tensor | float,
    top_k: int,
    vocabulary_limit: int | None,
    keep_token_id: int | None,
    excluded_token_id: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``text_distribution`` as its ``top_k`` support (CUDA): ``(probabilities [rows, k], ids [rows, k])``."""
    from ora.inference.trtllm.masked_topk import masked_topk

    values, ids = masked_topk(
        scores,
        top_k,
        vocabulary_limit=vocabulary_limit,
        keep_token_id=keep_token_id,
        excluded_token_id=excluded_token_id,
    )
    temperature = torch.as_tensor(temperature, dtype=torch.float32, device=scores.device)
    divisor = torch.where(temperature > 0, temperature, torch.ones_like(temperature))
    probabilities = torch.softmax((values - values[:, :1]) / divisor, dim=-1)
    greedy = torch.zeros_like(probabilities)
    greedy[:, 0] = 1.0
    return torch.where(temperature > 0, probabilities, greedy), ids


def speculative_accept(
    draft_ids: torch.Tensor,
    target_probabilities: torch.Tensor,
    draft_probabilities: torch.Tensor,
    generator: torch.Generator | None = None,
) -> tuple[int, torch.Tensor]:
    """Lossless speculative sampling of a drafted block against the target's per-row distributions.

    ``target_probabilities`` ``[B, vocab]``: row ``i`` is the target's distribution for the token after block row
    ``i``. Draft ``i`` was sampled from ``draft_probabilities[i]`` and is accepted with probability
    ``min(1, p_i(d) / q_i(d))``; the first rejection resamples from ``max(p_i - q_i, 0)``, and full acceptance
    samples a bonus from the last row. Returns (accepted drafts, the next token).
    """
    drafts = draft_ids.shape[0]
    picked = draft_ids[:, None]
    ratio = target_probabilities[:drafts].gather(-1, picked)[:, 0] / draft_probabilities.gather(-1, picked)[:, 0]
    uniform = torch.rand(drafts, device=draft_ids.device, generator=generator)
    accepted = int((uniform < ratio).int().cumprod(0).sum())
    residual = target_probabilities[accepted]
    if accepted < drafts:
        residual = (residual - draft_probabilities[accepted]).clamp_min(0)
    return accepted, torch.multinomial(residual / residual.sum(), 1, generator=generator)[0]


def greedy_draft_accept(
    draft_ids: torch.Tensor,
    target_probabilities: torch.Tensor,
    target_ids: torch.Tensor,
    uniform: torch.Tensor,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``speculative_accept`` for deterministic drafts against targets given by their top-k support, on device.

    ``target_probabilities``/``target_ids`` ``[B, k]`` (``text_topk``): row ``i``'s distribution for the token after
    block row ``i``. Draft ``i`` (a one-hot proposal) is kept with probability ``p_i(draft i)`` against
    ``uniform[i]``; after the first rejection the next token is drawn from that row without the rejected draft, and
    after full acceptance from the last row. Returns (per-draft accepted mask, cut at the first rejection; the next
    token), as device tensors, so the step is graph-capturable.
    """
    drafts = draft_ids.shape[0]
    hits = target_ids[:drafts] == draft_ids[:, None]
    accepted_mask = (uniform < (target_probabilities[:drafts] * hits).sum(-1)).long().cumprod(0)
    row = accepted_mask.sum().reshape(1)
    rejected = torch.cat((draft_ids, draft_ids.new_full((1,), -1))).index_select(0, row)
    row_ids = target_ids.index_select(0, row)[0]
    residual = target_probabilities.index_select(0, row)[0] * (row_ids != rejected)
    return accepted_mask, row_ids.gather(0, torch.multinomial(residual / residual.sum(), 1, generator=generator))[0]


@dataclass
class DraftStats:
    """Running counts of one session's verify iterations (accepted drafts per block)."""

    iterations: int = 0
    accepted: int = 0
    tokens: int = 0

    def record(self, *, accepted: int, block: int) -> None:
        del block
        self.iterations += 1
        self.accepted += accepted
        self.tokens += accepted + 1

    @property
    def tokens_per_iteration(self) -> float:
        return self.tokens / self.iterations if self.iterations else float("nan")


def _release_capture_stream(graphs: dict[int, torch.cuda.CUDAGraph], stream: Any, device: torch.device) -> None:
    from ora.inference.trtllm.fp8_weights import release_stream_scratch

    graphs.clear()
    release_stream_scratch(device, int(stream.handle))
    stream.close()


class DFlashVerifyGraph:
    """One CUDA graph per speculative iteration: draft a block, verify it in one target append, accept, commit.

    Replay reads the anchor token and row from the drafter's device inputs and leaves them at the next block's,
    so consecutive replays need no host values but the M-RoPE start of the block. Per replay the host reads one
    small result tensor: accepted drafts, kept rows, the next token, the drafts and how the block ended.

    Commit keeps the anchor and the accepted drafts, cut after a stop token or before a task-done token among them;
    the next token is the target's resample (or bonus) after the last accepted draft.

    Bucket captures share an owned stream and retire together. Their cuBLAS workspace stays independent of
    prefix captures and other sampling contracts.
    """

    # The block ended the turn: at a stop token (its trailing tokens still to append, or already in the block),
    # or at a task-done token.
    FINISH_NONE, FINISH_STOP, FINISH_DONE, FINISH_STOP_COMPLETE = 0, 1, 2, 3

    def __init__(
        self,
        model,
        session,
        drafter: DFlashDrafter,
        *,
        lm_head: torch.Tensor,
        top_k: int,
        vocabulary_limit: int | None,
        keep_token_id: int | None,
        excluded_token_id: int | None,
        stop_token_id: int,
        task_done_token_id: int | None,
        trailing_token_ids: tuple[int, ...] = (),
        draft_temperature: float = 0.0,
    ) -> None:
        self.model, self.session, self.drafter = model, session, drafter
        # The text sampler's temperature, copied in before every launch (runners keep their own).
        self.temperature = torch.zeros((), dtype=torch.float32, device=drafter.device)
        self.block = drafter.config.block_size
        self._lm_head = lm_head
        self._sampling = {
            "temperature": self.temperature,
            "top_k": top_k,
            "vocabulary_limit": vocabulary_limit,
            "keep_token_id": keep_token_id,
            "excluded_token_id": excluded_token_id,
        }
        self._draft_temperature = float(draft_temperature)
        # Greedy drafts against a top-k sampler need only each target row's top-k support; sampled drafts, or a
        # sampler over the whole vocabulary (top_k 0) or a wide top-k, take the dense path.
        self._sparse_target = not self._draft_temperature and 0 < top_k <= self.SPARSE_TOP_K
        self._draft_temperature_tensor = torch.full((), self._draft_temperature, device=drafter.device)
        self._stop_id = stop_token_id
        if len(trailing_token_ids) >= drafter.config.block_size - 1:
            raise ValueError("trailing tokens must fit in a block after a stop token")
        self._trailing = torch.tensor(trailing_token_ids or (0,), dtype=torch.long, device=drafter.device)
        self._trailing_count = len(trailing_token_ids)
        self._done_id = -1 if task_done_token_id is None else task_done_token_id
        device = drafter.device
        self._offsets = torch.arange(self.block, device=device)
        self._positions = torch.zeros(3, 1, self.block, dtype=torch.long, device=device)
        # accepted, kept rows, next token, finish code, then the B-1 drafts
        self.result = torch.zeros(4 + self.block - 1, dtype=torch.long, device=device)
        self._graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._capture_stream: torch.cuda.Stream | None = None
        self._storage_generation: int | None = None
        self._slots = drafter.capacity_rows

    # Widest target top-k the sparse acceptance takes (``masked_topk``'s limit).
    SPARSE_TOP_K = 64

    # Full-layer context sizes with their own captured graph; few sizes keep captures out of most episodes.
    SLOT_BUCKETS = (16384, 65536, 262144)

    def context_slots(self) -> int:
        """Full-layer slots a draft at the current row reads: the smallest bucket that holds it, capped."""
        needed = self.drafter.rows + self.block
        return min(self.drafter.capacity_rows, next((b for b in self.SLOT_BUCKETS if b >= needed), needed))

    def _draft(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The block's drafts and their proposal distributions (``None``: greedy, a one-hot proposal).

        Drafts are masked like the target's sampler. The drafter is trained on tokens the target sampled, so its
        unscaled softmax models the target's sampling distribution; ``draft_temperature`` rescales it and 0 takes
        the argmax.
        """
        drafter = self.drafter
        scores = drafter.draft_scores(self._slots)
        selector = drafter.config.selector_rank > 0
        masks = {name: self._sampling[name] for name in ("vocabulary_limit", "keep_token_id", "excluded_token_id")}
        if not self._draft_temperature:
            values, ids = drafter.draft_topk(scores, drafter.config.selector_top_k if selector else 1, **masks)
            if selector:
                return drafter.select_drafts(values, ids)[0], None
            return ids[:, 0], None
        vocabulary = self._lm_head.shape[0]
        if selector:
            # A sampled path; its proposal is the selector's softmax over each slot's (masked) candidates.
            values, ids = drafter.draft_topk(scores, drafter.config.selector_top_k, **masks)
            drafts, rows = drafter.select_drafts(values, ids, self._draft_temperature)
            q = torch.zeros(scores.shape[0], vocabulary, dtype=torch.float32, device=scores.device)
            return drafts, q.scatter_(-1, ids, rows)
        if drafter.draft_vocab is None:
            sampling = {**self._sampling, "temperature": self._draft_temperature_tensor}
            probabilities = text_distribution(scores, **sampling)
            return torch.multinomial(probabilities, 1)[:, 0], probabilities
        # Sample over the draft vocabulary, then express the proposal over the whole vocabulary for acceptance.
        sampling = {**self._sampling, **drafter._draft_masks(**masks), "temperature": self._draft_temperature_tensor}
        probabilities = text_distribution(scores, **sampling)
        drafts = drafter.draft_vocab[torch.multinomial(probabilities, 1)[:, 0]]
        q = torch.zeros(scores.shape[0], vocabulary, dtype=torch.float32, device=scores.device)
        return drafts, q.index_copy_(1, drafter.draft_vocab, probabilities)

    def _step(self) -> None:
        drafter, session, block = self.drafter, self.session, self.block
        drafts, draft_probabilities = self._draft()
        drafts_count = block - 1
        never = torch.full((), block, dtype=torch.long, device=drafts.device)
        slots = self._offsets[:drafts_count]
        if self._trailing_count:
            # The turn's trailing tokens follow a stop deterministically: verify them in the same block, so an
            # accepted stop completes the turn without another target append.
            drafted_stop = drafts == self._stop_id
            stop_slot = torch.where(drafted_stop.any(), drafted_stop.int().argmax(), never)
            forced = (slots > stop_slot) & (slots <= stop_slot + self._trailing_count)
            trailing = self._trailing.index_select(0, (slots - stop_slot - 1).clamp(0, self._trailing_count - 1))
            drafts = torch.where(forced, trailing, drafts)
        block_ids = torch.cat((drafter.anchor_token.reshape(1), drafts))
        from ora.inference.trtllm.single_row_gemm import fp8_small_m_rows

        # A verify append scores single tokens, so FP8-row serving verifies with its FP8 decode weights.
        with fp8_small_m_rows():
            appended = self.model.eviction_append(
                session, input_ids=block_ids, position_ids=self._positions, mrope_span=block
            )
        target_scores = _linear(appended.hidden_states, self._lm_head)
        uniform = torch.rand(drafts_count, device=drafts.device)
        if self._sparse_target:
            # Greedy drafts against a top-k sampler: only each target row's top-k support matters.
            target_probabilities, target_ids = text_topk(target_scores, **self._sampling)
            accepted_mask, next_token = greedy_draft_accept(drafts, target_probabilities, target_ids, uniform)
        else:
            picked = drafts[:, None]
            probabilities = text_distribution(target_scores, **self._sampling)
            ratio = probabilities[:drafts_count].gather(-1, picked)[:, 0]
            if draft_probabilities is not None:
                ratio = ratio / draft_probabilities.gather(-1, picked)[:, 0]
            else:
                draft_probabilities = torch.zeros_like(probabilities[:drafts_count]).scatter_(-1, picked, 1.0)
            accepted_mask = (uniform < ratio).long().cumprod(0)
            # Residual max(p - q, 0) after the first rejection; past the last draft q is zero: the bonus row.
            padded = torch.cat((draft_probabilities, torch.zeros_like(draft_probabilities[:1])))
            row = accepted_mask.sum().reshape(1)
            residual = (probabilities.index_select(0, row) - padded.index_select(0, row))[0].clamp_min(0)
            next_token = torch.multinomial(residual / residual.sum(), 1)[0]
        accepted = accepted_mask.sum()
        live = accepted_mask.bool()
        stop_hit = live & (drafts == self._stop_id)
        done_hit = live & (drafts == self._done_id)
        first_stop = torch.where(stop_hit.any(), stop_hit.int().argmax(), never)
        first_done = torch.where(done_hit.any(), done_hit.int().argmax(), never)
        kept = torch.minimum(torch.minimum(accepted + 1, first_stop + 2), first_done + 1)
        finish = torch.where(
            first_done + 1 == kept,
            torch.full_like(kept, self.FINISH_DONE),
            torch.where(first_stop + 2 == kept, torch.full_like(kept, self.FINISH_STOP), torch.zeros_like(kept)),
        )
        if self._trailing_count:
            complete = (finish == self.FINISH_STOP) & (first_stop + self._trailing_count < drafts_count)
            kept = torch.where(complete, kept + self._trailing_count, kept)
            finish = torch.where(complete, torch.full_like(finish, self.FINISH_STOP_COMPLETE), finish)
        session.commit_verify_on_device(kept)
        drafter.write_context(drafter.anchor_row + self._offsets, session.feature_tap.features(block))
        drafter.anchor_row.add_(kept)
        drafter.anchor_token.copy_(next_token)
        self.result[0].copy_(accepted)
        self.result[1].copy_(kept)
        self.result[2].copy_(next_token)
        self.result[3].copy_(finish)
        self.result[4:].copy_(drafts)

    def _set_positions(self) -> None:
        self._positions.copy_((self.session.positions.next_position + self._offsets).view(1, 1, -1).expand(3, 1, -1))

    def _capture(self, slots: int) -> None:
        if self._capture_stream is None:
            from cuda.core import Device

            # PyTorch releases cuBLAS workspaces by capture stream when a graph is destroyed.
            # This stream belongs to this graph family; all its bucket captures are retired together.
            # cuda.core creates an owned stream outside PyTorch's round-robin stream pool.
            device = Device(self.drafter.device.index)
            device.set_current()
            owner = device.create_stream()
            self._capture_stream = torch.cuda.ExternalStream(int(owner.handle), device=self.drafter.device)
            self._capture_cleanup = weakref.finalize(
                self, _release_capture_stream, self._graphs, owner, self.drafter.device
            )
        current = torch.cuda.current_stream(self.drafter.device)
        self._capture_stream.wait_stream(current)
        try:
            with torch.cuda.stream(self._capture_stream):
                self._capture_on_stream(slots)
        finally:
            current.wait_stream(self._capture_stream)

    def _capture_on_stream(self, slots: int) -> None:
        session = self.session
        self._slots = slots
        snapshot = session.snapshot_for_graph_capture(max_turn_tokens=self.block, allow_open_turn=True)
        anchor = (self.drafter.anchor_token.clone(), self.drafter.anchor_row.clone())
        try:
            # Warm every kernel eagerly first: Triton kernels compiled during capture invalidate it.
            session.begin_verify(self.block)
            self._step()
            torch.cuda.synchronize()
        finally:
            session.abort_verify()
            session.restore_after_graph_capture(snapshot)
            self.drafter.anchor_token.copy_(anchor[0])
            self.drafter.anchor_row.copy_(anchor[1])
        self._set_positions()
        graph = self._graphs[slots] = torch.cuda.CUDAGraph()
        session.begin_verify(self.block)
        try:
            with torch.cuda.graph(graph, stream=self._capture_stream):
                self._step()
        finally:
            session.abort_verify()
            # Capture ran the append's host bookkeeping once without executing it.
            session.restore_after_graph_capture(snapshot)
        self._storage_generation = session.attention_storage_generation

    def launch(self, temperature: torch.Tensor | float | None = None) -> None:
        """Start one iteration on the GPU (at ``temperature``, if given); ``collect`` returns its result."""
        if isinstance(temperature, torch.Tensor):
            self.temperature.copy_(temperature)
        elif temperature is not None:
            self.temperature.fill_(temperature)
        if self._storage_generation != self.session.attention_storage_generation:
            self._graphs.clear()
        slots = self.context_slots()
        if slots not in self._graphs:
            self._capture(slots)
        self._set_positions()
        self._graphs[slots].replay()

    def collect(self) -> list[int]:
        """Wait for the launched iteration; returns ``[accepted, kept, next token, finish code, *drafts]``."""
        values = self.result.tolist()
        self.session.record_verify(rows=self.block, accepted_rows=values[1])
        self.drafter.rows += values[1]
        return values

    def run(self) -> list[int]:
        """One iteration, launched and collected."""
        self.launch()
        return self.collect()

    def reset(self) -> None:
        """Drop the captured graphs (their storage addresses changed or the session ended)."""
        self._graphs.clear()
