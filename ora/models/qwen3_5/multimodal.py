"""Typed Qwen3.5 multimodal conversion and layout contracts."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal

import torch

Qwen3_5Modality = Literal["image", "video"]
TokenRange = tuple[int, int]


@dataclass(frozen=True, slots=True)
class Qwen3_5ModalitySpec:
    """Immutable tensor and layout metadata for one Qwen3.5 vision modality."""

    modality: Qwen3_5Modality
    placeholder: str
    token_id_config_attr: str
    token_type_id: int
    pixel_values_key: str
    grid_thw_key: str
    patch_counts_key: str
    token_ranges_key: str
    split_temporal_units: bool


QWEN3_5_MODALITY_SPECS = (
    Qwen3_5ModalitySpec(
        modality="image",
        placeholder="<|image_pad|>",
        token_id_config_attr="image_token_id",
        token_type_id=1,
        pixel_values_key="pixel_values",
        grid_thw_key="image_grid_thw",
        patch_counts_key="image_patch_counts",
        token_ranges_key="image_token_ranges_cpu",
        split_temporal_units=False,
    ),
    Qwen3_5ModalitySpec(
        modality="video",
        placeholder="<|video_pad|>",
        token_id_config_attr="video_token_id",
        token_type_id=2,
        pixel_values_key="pixel_values_videos",
        grid_thw_key="video_grid_thw",
        patch_counts_key="video_patch_counts",
        token_ranges_key="video_token_ranges_cpu",
        split_temporal_units=True,
    ),
)
QWEN3_5_MODALITY_SPEC_BY_NAME: Mapping[Qwen3_5Modality, Qwen3_5ModalitySpec] = MappingProxyType(
    {spec.modality: spec for spec in QWEN3_5_MODALITY_SPECS}
)
QWEN3_5_MODALITY_SPEC_BY_TOKEN_TYPE: Mapping[int, Qwen3_5ModalitySpec] = MappingProxyType(
    {spec.token_type_id: spec for spec in QWEN3_5_MODALITY_SPECS}
)


@dataclass(frozen=True, slots=True)
class Qwen3_5TokenTypeRuns:
    """Compact CPU metadata for contiguous token-type runs."""

    token_type_ids: torch.Tensor
    starts: torch.Tensor
    ends: torch.Tensor
    sequence_length: int

    @property
    def ranges(self) -> torch.Tensor:
        """Return all half-open ranges as an ``(R, 2)`` tensor."""
        return torch.stack((self.starts, self.ends), dim=1)

    def ranges_for(self, token_type_id: int) -> tuple[TokenRange, ...]:
        """Return half-open ranges carrying ``token_type_id``."""
        ranges = self.ranges_tensor_for(token_type_id)
        return tuple((int(start), int(end)) for start, end in ranges.tolist())

    def ranges_tensor_for(self, token_type_id: int) -> torch.Tensor:
        """Return tensorized half-open ranges carrying ``token_type_id``."""
        selected = self.token_type_ids == token_type_id
        return torch.stack((self.starts[selected], self.ends[selected]), dim=1)

    def contains(self, token_type_id: int) -> bool:
        """Return whether any run carries ``token_type_id``."""
        return bool((self.token_type_ids == token_type_id).any())

    def compact_runs(self, start: int = 0, end: int | None = None) -> torch.Tensor:
        """Return clipped ``(token_type, start, end)`` rows for a token range."""
        end = self.sequence_length if end is None else end
        if start < 0 or end < start or end > self.sequence_length:
            raise ValueError(f"token run slice [{start}, {end}) is outside sequence length {self.sequence_length}")
        if start == end:
            return torch.empty((0, 3), dtype=torch.long)

        first = int(torch.searchsorted(self.ends, start, right=True))
        stop = int(torch.searchsorted(self.starts, end))
        starts = self.starts[first:stop].clone()
        ends = self.ends[first:stop].clone()
        starts[0] = max(int(starts[0]), start)
        ends[-1] = min(int(ends[-1]), end)
        ranges = torch.stack((starts, ends), dim=1)
        return torch.cat((self.token_type_ids[first:stop, None].to(torch.long), ranges), dim=1)


def extract_token_type_runs(token_types: torch.Tensor) -> Qwen3_5TokenTypeRuns:
    """Extract contiguous token-type runs with one tensorized CPU scan."""
    if token_types.device.type != "cpu":
        raise ValueError("Qwen3.5 token runs must be derived from CPU token metadata")
    if token_types.ndim != 1:
        raise ValueError(f"Qwen3.5 token types must be one-dimensional, got {tuple(token_types.shape)}")

    sequence_length = token_types.numel()
    if sequence_length == 0:
        return Qwen3_5TokenTypeRuns(
            token_type_ids=token_types.new_empty((0,)),
            starts=torch.empty((0,), dtype=torch.long),
            ends=torch.empty((0,), dtype=torch.long),
            sequence_length=0,
        )

    change_starts = torch.nonzero(token_types[1:] != token_types[:-1], as_tuple=False).flatten() + 1
    starts = torch.cat((torch.zeros(1, dtype=torch.long), change_starts))
    ends = torch.cat((starts[1:], torch.tensor([sequence_length], dtype=torch.long)))
    return Qwen3_5TokenTypeRuns(
        token_type_ids=token_types[starts],
        starts=starts,
        ends=ends,
        sequence_length=sequence_length,
    )


@dataclass(frozen=True, slots=True)
class Qwen3_5VisionInput:
    """Transient tensors for one modality at a Qwen3.5 component boundary."""

    modality: Qwen3_5Modality
    pixel_values: torch.Tensor
    grid_thw: torch.Tensor

    @property
    def spec(self) -> Qwen3_5ModalitySpec:
        """Return the immutable registry entry for this payload."""
        return QWEN3_5_MODALITY_SPEC_BY_NAME[self.modality]


@dataclass(frozen=True, slots=True)
class Qwen3_5ProcessorOutput:
    """Transient, named single-sample output from the Qwen3.5 processor."""

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    mm_token_type_ids: torch.Tensor
    vision_inputs: tuple[Qwen3_5VisionInput, ...]

    def __post_init__(self) -> None:
        modalities = tuple(vision.modality for vision in self.vision_inputs)
        expected = tuple(spec.modality for spec in QWEN3_5_MODALITY_SPECS if spec.modality in modalities)
        if modalities != expected or len(set(modalities)) != len(modalities):
            raise ValueError(
                "Qwen3.5 processor vision inputs must be unique and registry-ordered "
                f"(image then video); got {modalities}"
            )

    @classmethod
    def from_processor_mapping(cls, inputs: Mapping[str, Any]) -> Qwen3_5ProcessorOutput:
        """Build a typed single-sample result from an HF processor mapping."""
        token_tensors = {
            key: _unbatch_single_sample_tensor(inputs, key)
            for key in ("input_ids", "attention_mask", "mm_token_type_ids")
        }
        vision_inputs: list[Qwen3_5VisionInput] = []
        for spec in QWEN3_5_MODALITY_SPECS:
            pixel_values = inputs.get(spec.pixel_values_key)
            grid_thw = inputs.get(spec.grid_thw_key)
            if (pixel_values is None) != (grid_thw is None):
                raise ValueError(
                    f"Qwen3.5 processor {spec.pixel_values_key} and {spec.grid_thw_key} must be provided together"
                )
            if pixel_values is None:
                continue
            vision = Qwen3_5VisionInput(
                modality=spec.modality,
                pixel_values=pixel_values,
                grid_thw=grid_thw,
            )
            validate_vision_input(vision)
            vision_inputs.append(vision)
        return cls(**token_tensors, vision_inputs=tuple(vision_inputs))

    def vision_input(self, modality: Qwen3_5Modality) -> Qwen3_5VisionInput | None:
        """Return one modality payload, or ``None`` when it is absent."""
        return next((vision for vision in self.vision_inputs if vision.modality == modality), None)

    @property
    def pixel_values(self) -> torch.Tensor | None:
        """Return image patches for the flat forward contract."""
        vision = self.vision_input("image")
        return None if vision is None else vision.pixel_values

    @property
    def image_grid_thw(self) -> torch.Tensor | None:
        """Return canonical image grids for the flat forward contract."""
        vision = self.vision_input("image")
        return None if vision is None else vision.grid_thw

    @property
    def pixel_values_videos(self) -> torch.Tensor | None:
        """Return video patches for the flat forward contract."""
        vision = self.vision_input("video")
        return None if vision is None else vision.pixel_values

    @property
    def video_grid_thw(self) -> torch.Tensor | None:
        """Return canonical video grids for the flat forward contract."""
        vision = self.vision_input("video")
        return None if vision is None else vision.grid_thw


def vision_inputs_from_flat_kwargs(
    values: Mapping[str, torch.Tensor | None],
) -> tuple[Qwen3_5VisionInput, ...]:
    """Build registry-ordered transient vision payloads from flat forward kwargs."""
    vision_inputs: list[Qwen3_5VisionInput] = []
    for spec in QWEN3_5_MODALITY_SPECS:
        pixel_values = values[spec.pixel_values_key]
        grid_thw = values[spec.grid_thw_key]
        if (pixel_values is None) != (grid_thw is None):
            raise ValueError(f"{spec.pixel_values_key} and {spec.grid_thw_key} must be provided together")
        if pixel_values is None:
            continue
        if not isinstance(pixel_values, torch.Tensor):
            raise TypeError(f"{spec.pixel_values_key} must be a tensor, got {type(pixel_values).__name__}")
        if not isinstance(grid_thw, torch.Tensor):
            raise TypeError(f"{spec.grid_thw_key} must be a tensor, got {type(grid_thw).__name__}")
        if pixel_values.ndim != 2:
            raise ValueError(f"{spec.pixel_values_key} must have rank 2, got {tuple(pixel_values.shape)}")
        if grid_thw.ndim != 2 or grid_thw.shape[1] != 3:
            raise ValueError(f"{spec.grid_thw_key} must have shape (N, 3), got {tuple(grid_thw.shape)}")
        if grid_thw.dtype != torch.long:
            raise TypeError(f"{spec.grid_thw_key} must be int64, got {grid_thw.dtype}")
        vision_inputs.append(
            Qwen3_5VisionInput(
                modality=spec.modality,
                pixel_values=pixel_values,
                grid_thw=grid_thw,
            )
        )
    return tuple(vision_inputs)


def _unbatch_single_sample_tensor(inputs: Mapping[str, Any], key: str) -> torch.Tensor:
    value = inputs[key]
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"Qwen3.5 processor {key} must be a tensor, got {type(value).__name__}")
    if value.ndim != 2 or value.shape[0] != 1:
        raise ValueError(f"Qwen3.5 processor {key} must have shape (1, T), got {tuple(value.shape)}")
    return value[0]


def validate_vision_input(vision: Qwen3_5VisionInput) -> None:
    """Validate one CPU-side modality payload before collation or MRoPE."""
    spec = vision.spec
    pixel_values = vision.pixel_values
    grid_thw = vision.grid_thw
    if not isinstance(pixel_values, torch.Tensor):
        raise TypeError(f"Qwen3.5 {spec.pixel_values_key} must be a tensor, got {type(pixel_values).__name__}")
    if not isinstance(grid_thw, torch.Tensor):
        raise TypeError(f"Qwen3.5 {spec.grid_thw_key} must be a tensor, got {type(grid_thw).__name__}")
    if pixel_values.device.type != "cpu" or grid_thw.device.type != "cpu":
        raise ValueError(f"Qwen3.5 {spec.modality} payload validation must run on CPU before device transfer")
    if pixel_values.ndim != 2:
        raise ValueError(f"Qwen3.5 {spec.pixel_values_key} must have rank 2, got shape {tuple(pixel_values.shape)}")
    if grid_thw.ndim != 2 or grid_thw.shape[1] != 3:
        raise ValueError(f"Qwen3.5 {spec.grid_thw_key} must have shape (N, 3), got {tuple(grid_thw.shape)}")
    if pixel_values.dtype != torch.uint8:
        raise TypeError(f"Qwen3.5 {spec.pixel_values_key} must be uint8, got {pixel_values.dtype}")
    if grid_thw.dtype != torch.long:
        raise TypeError(f"Qwen3.5 {spec.grid_thw_key} must be int64, got {grid_thw.dtype}")
    if grid_thw.shape[0] == 0:
        raise ValueError(f"Qwen3.5 {spec.grid_thw_key} must contain at least one grid row")
    if not bool((grid_thw > 0).all()):
        raise ValueError(f"Qwen3.5 {spec.grid_thw_key} values must be positive")
    expected_rows = int(grid_thw.prod(dim=-1).sum())
    if pixel_values.shape[0] != expected_rows:
        raise ValueError(
            f"Qwen3.5 {spec.pixel_values_key} has {pixel_values.shape[0]} patch rows, "
            f"but {spec.grid_thw_key} describes {expected_rows}"
        )


def expand_canonical_grid_thw(
    spec: Qwen3_5ModalitySpec,
    grid_thw: torch.Tensor | None,
    *,
    output_size: int | None = None,
) -> torch.Tensor | None:
    """Expand canonical grids to ordered vision-tower/MRoPE units."""
    if grid_thw is None:
        return None
    if spec.split_temporal_units:
        expanded = torch.repeat_interleave(
            grid_thw,
            grid_thw[:, 0],
            dim=0,
            output_size=output_size,
        )
        expanded[:, 0] = 1
    else:
        expanded = grid_thw
        if output_size is not None and expanded.shape[0] != output_size:
            raise ValueError(
                f"{spec.modality} canonical grids expand to {expanded.shape[0]} units, "
                f"not requested output_size={output_size}"
            )
    return expanded


def canonical_grid_patch_counts(
    spec: Qwen3_5ModalitySpec,
    grid_thw: torch.Tensor | None,
) -> tuple[int, ...] | None:
    """Return one CPU patch count per expanded vision unit."""
    if grid_thw is None:
        return None
    if grid_thw.device.type != "cpu":
        raise ValueError(f"{spec.modality} patch counts must be derived from CPU grid metadata")
    expanded = expand_canonical_grid_thw(spec, grid_thw)
    return tuple(int(count) for count in expanded.prod(dim=-1).tolist())


def contiguous_modality_token_ranges(
    token_types: torch.Tensor | Qwen3_5TokenTypeRuns,
    spec: Qwen3_5ModalitySpec,
) -> tuple[TokenRange, ...]:
    """Return ordered half-open token ranges for one modality."""
    runs = token_types if isinstance(token_types, Qwen3_5TokenTypeRuns) else extract_token_type_runs(token_types)
    return runs.ranges_for(spec.token_type_id)


def video_patch_token_intervals(
    input_ids: torch.Tensor,
    token_type_runs: Qwen3_5TokenTypeRuns,
    video_grid_thw: torch.Tensor,
    vision_boundary_token_ids: tuple[int, int],
) -> tuple[tuple[TokenRange, ...], ...]:
    """Return complete timestamp+vision intervals for each video temporal patch.

    The processor emits an outer vision wrapper around each source video and,
    inside it, one ``timestamp + vision_start + video pads + vision_end`` block
    per temporal patch. Returned ranges cover those inner blocks only; callers
    decide how surrounding prompt/answer text belongs to eviction segments.
    """
    if input_ids.device.type != "cpu" or video_grid_thw.device.type != "cpu":
        raise ValueError("video patch intervals must be derived on CPU before device transfer")
    if input_ids.ndim != 1:
        raise ValueError(f"input_ids must be one-dimensional, got {tuple(input_ids.shape)}")
    if video_grid_thw.ndim != 2 or video_grid_thw.shape[1] != 3:
        raise ValueError(f"video_grid_thw must have shape (N, 3), got {tuple(video_grid_thw.shape)}")

    video_spec = QWEN3_5_MODALITY_SPEC_BY_NAME["video"]
    pad_ranges = token_type_runs.ranges_for(video_spec.token_type_id)
    temporal_counts = tuple(int(value) for value in video_grid_thw[:, 0].tolist())
    expected_runs = sum(temporal_counts)
    if len(pad_ranges) != expected_runs:
        raise ValueError(f"video token runs ({len(pad_ranges)}) do not match temporal patches ({expected_runs})")

    vision_start_id, vision_end_id = vision_boundary_token_ids
    boundary_positions = (
        torch.nonzero(
            (input_ids == vision_start_id) | (input_ids == vision_end_id),
            as_tuple=False,
        )
        .reshape(-1)
        .tolist()
    )
    grouped: list[tuple[TokenRange, ...]] = []
    run_offset = 0
    for video_index, temporal_count in enumerate(temporal_counts):
        intervals: list[TokenRange] = []
        previous_inner_end = None
        for patch_index in range(temporal_count):
            run_start, run_end = pad_ranges[run_offset + patch_index]
            inner_start = run_start - 1
            inner_end = run_end
            if inner_start < 0 or inner_end >= input_ids.shape[0]:
                raise ValueError(
                    f"video {video_index} patch {patch_index} pad range [{run_start}, {run_end}) "
                    "has no complete inner vision wrapper"
                )
            if int(input_ids[inner_start]) != vision_start_id or int(input_ids[inner_end]) != vision_end_id:
                raise ValueError(
                    f"video {video_index} patch {patch_index} does not match vision_start + video pads + vision_end"
                )

            if previous_inner_end is None:
                boundary_index = bisect_left(boundary_positions, inner_start) - 1
                if boundary_index < 0:
                    raise ValueError(f"video {video_index} has no outer vision_start before its first patch")
                outer_start = boundary_positions[boundary_index]
                if int(input_ids[outer_start]) != vision_start_id:
                    raise ValueError(f"video {video_index} first patch is not nested inside an outer vision_start")
                patch_start = outer_start + 1
            else:
                patch_start = previous_inner_end + 1

            if patch_start >= inner_start:
                raise ValueError(f"video {video_index} patch {patch_index} has no timestamp text")
            intervals.append((patch_start, inner_end + 1))
            previous_inner_end = inner_end

        outer_end = previous_inner_end + 1
        if outer_end >= input_ids.shape[0] or int(input_ids[outer_end]) != vision_end_id:
            raise ValueError(f"video {video_index} has no outer vision_end after its final patch")
        grouped.append(tuple(intervals))
        run_offset += temporal_count

    return tuple(grouped)


def validate_packed_vision_metadata(
    spec: Qwen3_5ModalitySpec,
    patch_counts: Sequence[int] | None,
    token_ranges: Sequence[TokenRange] | None,
    *,
    pixel_rows: int | None,
) -> None:
    """Validate the paired CPU metadata generated for one packed modality."""
    if (patch_counts is None) != (token_ranges is None):
        raise ValueError(
            f"{spec.modality} patch counts and token ranges must be provided together; "
            f"got patch_counts={patch_counts is not None}, token_ranges={token_ranges is not None}"
        )
    if patch_counts is None:
        if pixel_rows is not None:
            raise ValueError(f"{spec.modality} pixels are present without packed patch metadata")
        return
    counts = tuple(int(count) for count in patch_counts)
    ranges = tuple((int(start), int(end)) for start, end in token_ranges)
    if len(counts) != len(ranges):
        raise ValueError(
            f"packed {spec.modality} patch counts ({len(counts)}) do not match token ranges ({len(ranges)})"
        )
    if any(count <= 0 for count in counts):
        raise ValueError(f"packed {spec.modality} patch counts must be positive, got {counts}")
    previous_end = 0
    for start, end in ranges:
        if start < previous_end or end <= start:
            raise ValueError(f"packed {spec.modality} token ranges must be positive and ordered, got {ranges}")
        previous_end = end
    if pixel_rows is None or sum(counts) != pixel_rows:
        raise ValueError(
            f"packed {spec.modality} patch counts describe {sum(counts)} rows, but pixel tensor has {pixel_rows}"
        )


def validate_processor_output(
    output: Qwen3_5ProcessorOutput,
    *,
    spatial_merge_size: int,
    placeholder_token_ids: Mapping[Qwen3_5Modality, int],
) -> Qwen3_5TokenTypeRuns:
    """Validate one processor sample and return its compact token-type layout."""
    for name, tensor in (
        ("input_ids", output.input_ids),
        ("attention_mask", output.attention_mask),
        ("mm_token_type_ids", output.mm_token_type_ids),
    ):
        if tensor.ndim != 1:
            raise ValueError(f"Qwen3.5 processor {name} must have rank 1, got shape {tuple(tensor.shape)}")
        if tensor.dtype != torch.long:
            raise TypeError(f"Qwen3.5 processor {name} must be int64, got {tensor.dtype}")
    if output.attention_mask.shape != output.input_ids.shape:
        raise ValueError(
            "Qwen3.5 processor attention_mask shape must match input_ids; "
            f"got {tuple(output.attention_mask.shape)} and {tuple(output.input_ids.shape)}"
        )
    if output.mm_token_type_ids.shape != output.input_ids.shape:
        raise ValueError(
            "Qwen3.5 processor mm_token_type_ids shape must match input_ids; "
            f"got {tuple(output.mm_token_type_ids.shape)} and {tuple(output.input_ids.shape)}"
        )
    if spatial_merge_size <= 0:
        raise ValueError(f"spatial_merge_size must be positive, got {spatial_merge_size}")

    token_type_runs = extract_token_type_runs(output.mm_token_type_ids)
    valid_token_type_mask = token_type_runs.token_type_ids == 0
    for spec in QWEN3_5_MODALITY_SPECS:
        valid_token_type_mask |= token_type_runs.token_type_ids == spec.token_type_id
    invalid_token_types = torch.unique(
        token_type_runs.token_type_ids[~valid_token_type_mask],
        sorted=True,
    )
    if invalid_token_types.numel():
        raise ValueError(
            f"Qwen3.5 processor emitted unknown mm token types {[int(value) for value in invalid_token_types.tolist()]}"
        )

    placeholder_ids = torch.tensor(
        [placeholder_token_ids[spec.modality] for spec in QWEN3_5_MODALITY_SPECS],
        dtype=output.input_ids.dtype,
    )
    placeholder_positions = torch.nonzero(torch.isin(output.input_ids, placeholder_ids), as_tuple=False).flatten()
    placeholder_values = output.input_ids[placeholder_positions]

    merge_area = spatial_merge_size**2
    for spec in QWEN3_5_MODALITY_SPECS:
        placeholder_token_id = placeholder_token_ids[spec.modality]
        ranges = contiguous_modality_token_ranges(token_type_runs, spec)
        expected_placeholder_count = sum(end - start for start, end in ranges)
        actual_placeholder_count = int((placeholder_values == placeholder_token_id).sum())
        runs_match_placeholder = all(
            bool((output.input_ids[start:end] == placeholder_token_id).all()) for start, end in ranges
        )
        if actual_placeholder_count != expected_placeholder_count or not runs_match_placeholder:
            raise ValueError(
                f"{spec.modality} placeholder tokens and mm_token_type_ids == {spec.token_type_id} do not match"
            )

        vision = output.vision_input(spec.modality)
        if vision is None:
            if ranges:
                raise ValueError(
                    f"{spec.modality} token runs are present without {spec.pixel_values_key}/{spec.grid_thw_key}"
                )
            continue

        validate_vision_input(vision)
        if bool((vision.grid_thw[:, 1:] % spatial_merge_size != 0).any()):
            raise ValueError(
                f"Qwen3.5 processor {spec.grid_thw_key} spatial dimensions must be divisible by "
                f"spatial_merge_size={spatial_merge_size}"
            )
        expanded_grid = expand_canonical_grid_thw(spec, vision.grid_thw)
        if len(ranges) != expanded_grid.shape[0]:
            raise ValueError(
                f"{spec.modality} token runs ({len(ranges)}) do not match "
                f"expanded grid units ({expanded_grid.shape[0]})"
            )
        expected_lengths = tuple(int(row.prod()) // merge_area for row in expanded_grid)
        actual_lengths = tuple(end - start for start, end in ranges)
        if actual_lengths != expected_lengths:
            raise ValueError(
                f"{spec.modality} token run lengths {actual_lengths} do not match "
                f"merged grid lengths {expected_lengths}"
            )
    return token_type_runs


__all__ = [
    "QWEN3_5_MODALITY_SPECS",
    "QWEN3_5_MODALITY_SPEC_BY_NAME",
    "QWEN3_5_MODALITY_SPEC_BY_TOKEN_TYPE",
    "Qwen3_5Modality",
    "Qwen3_5ModalitySpec",
    "Qwen3_5ProcessorOutput",
    "Qwen3_5TokenTypeRuns",
    "Qwen3_5VisionInput",
    "canonical_grid_patch_counts",
    "contiguous_modality_token_ranges",
    "expand_canonical_grid_thw",
    "extract_token_type_runs",
    "validate_packed_vision_metadata",
    "validate_processor_output",
    "validate_vision_input",
    "video_patch_token_intervals",
    "vision_inputs_from_flat_kwargs",
]
