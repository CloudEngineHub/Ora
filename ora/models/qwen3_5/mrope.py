"""Standalone MRoPE position-ID computation for Qwen3.5.

Computes 3D position IDs (temporal, height, width) for interleaved text+vision
tokens. Ported from HF ``Qwen3_5Model.get_rope_index`` / ``get_vision_position_ids``
so it can run in DataLoader workers on CPU. Passing the result into the model's
``forward`` as ``position_ids`` skips HF's in-forward ``compute_3d_position_ids``
path, whose ``.tolist()`` + ``itertools.groupby`` over the batch would otherwise
force a ``torch.compile`` graph break in the training hot path.

Driven by ``mm_token_type_ids`` (0 = text, 1 = image, 2 = video), which the HF
processor emits alongside ``input_ids``.

A bit-exact equivalence test against HF's ``get_rope_index`` lives in the test
suite, so this stays in sync if the upstream algorithm changes.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from ora.models.qwen3_5.multimodal import (
    QWEN3_5_MODALITY_SPEC_BY_TOKEN_TYPE,
    QWEN3_5_MODALITY_SPECS,
    Qwen3_5TokenTypeRuns,
    expand_canonical_grid_thw,
    extract_token_type_runs,
)


def _vision_position_ids(
    start_position: int,
    grid_thw,
    spatial_merge_size: int,
) -> torch.Tensor:
    """Spatial position ids for one image or split video temporal unit.

    Returns ``(3, llm_grid_t * llm_grid_h * llm_grid_w)`` temporal/height/width
    indices offset by ``start_position``. ``temp_merge_size`` and
    ``time_interval`` are fixed to 1; video grids are split to ``t=1`` before
    this helper is called, matching HF ``get_vision_position_ids`` semantics.
    """
    llm_grid_t = int(grid_thw[0])
    llm_grid_h = int(grid_thw[1]) // spatial_merge_size
    llm_grid_w = int(grid_thw[2]) // spatial_merge_size

    position_temporal = torch.arange(llm_grid_t)
    position_width = torch.arange(llm_grid_w) + start_position
    position_height = torch.arange(llm_grid_h) + start_position

    position_width = position_width.repeat(llm_grid_h * llm_grid_t)
    position_height = position_height.repeat_interleave(llm_grid_w).repeat(llm_grid_t)
    position_temporal = position_temporal.repeat_interleave(llm_grid_h * llm_grid_w) + start_position

    return torch.stack([position_temporal, position_height, position_width], dim=0)


def _layout_mrope_range(
    token_types: Qwen3_5TokenTypeRuns | torch.Tensor | Sequence[int],
    start_pos: int,
    grid_iters: dict[int, object],
    spatial_merge_size: int,
    *,
    token_start: int = 0,
    token_end: int | None = None,
) -> tuple[torch.Tensor, int]:
    """Lay out one contiguous token range as 3D MRoPE from ``start_pos``.

    The shared core of both ``compute_mrope_positions`` (whole sequence) and
    ``gapped_mrope_positions`` (per eviction turn) — keeping the text-``arange`` /
    vision-spatial-grid layout AND the position-span accounting in ONE place so the two
    producers cannot drift (a run-layout bug would otherwise pass whichever producer's
    tests don't cover images).

    Args:
        token_types: Compact token-type runs or modality ids for the source sequence.
        start_pos: MRoPE position offset this range starts at.
        grid_iters: modality-keyed grid iterators, consumed in stream order.
        spatial_merge_size: vision encoder spatial merge size.
        token_start: First source token included in this range.
        token_end: Exclusive source-token end. Defaults to the full source sequence.

    Returns:
        ``(positions_3xN, span)`` — the selected range's ``(3, N)`` position ids,
        and the MRoPE position span consumed (``start_pos + span`` is where the
        next range begins).
    """
    if not isinstance(token_types, Qwen3_5TokenTypeRuns):
        if not isinstance(token_types, torch.Tensor):
            token_types = torch.as_tensor(token_types)
        token_types = extract_token_type_runs(token_types)

    current_pos = start_pos
    pieces: list[torch.Tensor] = []
    compact_runs = token_types.compact_runs(token_start, token_end)
    for modality_type, run_start, run_end in compact_runs.tolist():
        run_len = run_end - run_start
        if modality_type == 0:
            pieces.append(torch.arange(run_len).view(1, -1).expand(3, -1) + current_pos)
            current_pos += run_len
        else:
            spec = QWEN3_5_MODALITY_SPEC_BY_TOKEN_TYPE.get(modality_type)
            if spec is None:
                raise ValueError(f"MRoPE received unknown modality token type {modality_type}")
            grid_iter = grid_iters[spec.token_type_id]
            if grid_iter is None:
                raise ValueError(f"MRoPE token run for modality {modality_type} has no grid metadata")
            try:
                grid_thw = next(grid_iter)
            except StopIteration as exc:
                raise ValueError(
                    f"MRoPE grid metadata for modality {modality_type} ended before its token runs"
                ) from exc
            vision_positions = _vision_position_ids(current_pos, grid_thw, spatial_merge_size)
            if vision_positions.shape[1] != run_len:
                raise ValueError(
                    f"MRoPE modality {modality_type} token run has length {run_len}, "
                    f"but grid {tuple(int(value) for value in grid_thw)} describes "
                    f"{vision_positions.shape[1]} merged tokens"
                )
            pieces.append(vision_positions)
            current_pos += max(int(grid_thw[1]), int(grid_thw[2])) // spatial_merge_size

    positions = torch.cat(pieces, dim=1).reshape(3, -1) if pieces else torch.zeros(3, 0, dtype=torch.long)
    return positions, current_pos - start_pos


def _validate_grid_iterators_exhausted(grid_iters: dict[int, object]) -> None:
    """Require every supplied image/video grid row to match one token run."""
    sentinel = object()
    for modality_type, grid_iter in grid_iters.items():
        if grid_iter is not None and next(grid_iter, sentinel) is not sentinel:
            raise ValueError(f"MRoPE grid metadata for modality {modality_type} has unconsumed rows")


def compute_mrope_positions(
    input_ids: torch.Tensor,
    mm_token_type_ids: torch.Tensor,
    image_grid_thw: torch.Tensor | None,
    spatial_merge_size: int,
    *,
    video_grid_thw: torch.Tensor | None = None,
    token_type_runs: Qwen3_5TokenTypeRuns | None = None,
) -> torch.Tensor:
    """Compute 3D MRoPE position IDs for one text/image/video sample.

    Args:
        input_ids: ``(T,)`` token IDs (already expanded with vision pads).
        mm_token_type_ids: ``(T,)`` modality ids — 0 = text, 1 = image, 2 = video.
        image_grid_thw: ``(num_images, 3)`` grid dims per image, or None.
        video_grid_thw: Canonical ``(num_videos, 3)`` grids. Each row is expanded
            to one ``[1, h, w]`` row per temporal patch before layout.
        spatial_merge_size: Vision encoder spatial merge size.
        token_type_runs: Optional precomputed compact layout from processor
            validation. When absent, it is derived from ``mm_token_type_ids``.

    Returns:
        ``(3, T)`` temporal/height/width position IDs.
    """
    canonical_grids = {
        "image": image_grid_thw,
        "video": video_grid_thw,
    }
    expanded_grids = {
        spec.token_type_id: expand_canonical_grid_thw(spec, canonical_grids[spec.modality])
        for spec in QWEN3_5_MODALITY_SPECS
    }
    grid_iters = {
        token_type_id: iter(grid_thw) if grid_thw is not None else None
        for token_type_id, grid_thw in expanded_grids.items()
    }
    token_type_runs = token_type_runs or extract_token_type_runs(mm_token_type_ids)
    positions, _span = _layout_mrope_range(token_type_runs, 0, grid_iters, spatial_merge_size)
    _validate_grid_iterators_exhausted(grid_iters)
    return positions


def validate_mrope_position_range(position_ids: torch.Tensor, max_position_embeddings: int) -> None:
    """Require one document's MRoPE positions to stay in the pretrained range.

    Packed rows may exceed this limit because every constituent document starts
    its positions from zero. The adapter calls this before packing, after any
    truncation or eviction-specific position layout is complete.
    """
    max_position_id = int(position_ids.max())
    if max_position_id >= max_position_embeddings:
        raise ValueError(
            f"Qwen3.5 document position id {max_position_id} exceeds the pretrained "
            f"max_position_embeddings={max_position_embeddings} range (last valid id "
            f"{max_position_embeddings - 1}). Shorten or pre-filter this document; "
            "the packed-row token budget may remain larger because positions reset per document."
        )


def gapped_mrope_positions(
    layout: "list",
    mm_token_type_ids: torch.Tensor,
    image_grid_thw: torch.Tensor | None,
    spatial_merge_size: int,
    *,
    video_grid_thw: torch.Tensor | None = None,
    token_type_runs: Qwen3_5TokenTypeRuns | None = None,
) -> torch.Tensor:
    """3D MRoPE position IDs under a context-eviction segment layout.

    The eviction analog of ``compute_mrope_positions``: instead of one monotone cursor over
    the whole sequence, each segment's window starts where the eviction cursor discipline says
    (``gapped_turn_starts``) — evicted acted-steps REUSE a
    transient position window, preserved segments extend a contiguous prefix — and each segment's tokens
    are laid out as 3D MRoPE from that start via the SAME ``_layout_mrope_range`` helper
    ``compute_mrope_positions`` uses. Critically the cursor advances by each segment's MRoPE
    position-span (``max(h,w)//merge`` for an image run), NOT its token count, so a preserved
    image segment's spatial extent is accounted for and no prefix↔transient RoPE hole reopens.

    Args:
        layout: ``Turn`` or ``Segment`` objects tiling ``[0, T)``.
        mm_token_type_ids: ``(T,)`` modality ids (0=text, 1=image, 2=video).
        image_grid_thw: ``(num_images, 3)`` grid dims per image, or None.
        video_grid_thw: Canonical ``(num_videos, 3)`` video grids, or None.
        spatial_merge_size: vision encoder spatial merge size.
        token_type_runs: Optional compact layout already validated by the processor.

    Returns:
        ``(3, T)`` temporal/height/width position IDs under the eviction layout.
    """
    from ora.models.qwen3_5.eviction import gapped_turn_starts

    token_type_runs = token_type_runs or extract_token_type_runs(mm_token_type_ids)
    canonical_grids = {
        "image": image_grid_thw,
        "video": video_grid_thw,
    }
    expanded_grids = {
        spec.token_type_id: expand_canonical_grid_thw(spec, canonical_grids[spec.modality])
        for spec in QWEN3_5_MODALITY_SPECS
    }
    grid_iters = {
        token_type_id: iter(grid_thw) if grid_thw is not None else None
        for token_type_id, grid_thw in expanded_grids.items()
    }

    # ONE pass over the grid iterator: lay each segment out at relative offset 0, recording its
    # relative segment + MRoPE span. _layout_mrope_range(start=S) == _layout_mrope_range(start=0)+S
    # (every position is current_pos + <relative>, current_pos seeded at start), so a segment
    # placed at its cursor start is its relative layout shifted by that start — no re-layout, O(T).
    rel_segs: list[torch.Tensor] = []
    spans: list[int] = []
    for segment in layout:
        seg, span = _layout_mrope_range(
            token_type_runs,
            0,
            grid_iters,
            spatial_merge_size,
            token_start=segment.start,
            token_end=segment.end,
        )
        rel_segs.append(seg)
        spans.append(span)
    _validate_grid_iterators_exhausted(grid_iters)

    # The eviction cursor discipline decides each segment's start from its precomputed
    # modality-aware span (advance by MRoPE span, not token count).
    starts = gapped_turn_starts(layout, spans)

    T = layout[-1].end if layout else 0
    out = torch.zeros(3, T, dtype=torch.long)
    for segment, seg, start in zip(layout, rel_segs, starts, strict=True):
        out[:, segment.start : segment.end] = seg + start
    return out
