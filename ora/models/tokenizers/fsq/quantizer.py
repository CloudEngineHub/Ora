"""Finite scalar quantization used by the frozen action codec."""

from __future__ import annotations

import math

import torch
from torch import nn


class GroupedFSQ(nn.Module):
    """Quantize latent features with independent mixed-radix FSQ groups."""

    def __init__(self, width: int, groups: int, levels: tuple[int, ...], latent_positions: int) -> None:
        super().__init__()
        if groups < 1 or any(level < 2 for level in levels):
            raise ValueError(f"FSQ requires groups >= 1 and levels >= 2, got groups={groups}, levels={levels}")
        self.groups = int(groups)
        self.levels = tuple(int(level) for level in levels)
        self.dims_per_group = len(self.levels)
        self.latent_positions = int(latent_positions)
        self.codebook_size = math.prod(self.levels)
        self.in_proj = nn.Linear(width, self.groups * self.dims_per_group)
        self.out_proj = nn.Linear(self.groups * self.dims_per_group, width)

        half_span = torch.tensor([(level - 1) / 2 for level in self.levels], dtype=torch.float32)
        grid_shift = torch.tensor(
            [0.5 if level % 2 == 0 else 0.0 for level in self.levels],
            dtype=torch.float32,
        )
        radix = torch.tensor(
            [math.prod(self.levels[index + 1 :]) for index in range(self.dims_per_group)],
            dtype=torch.long,
        )
        self.register_buffer("half_span", half_span)
        self.register_buffer("grid_shift", grid_shift)
        self.register_buffer("radix", radix)

    def _bound(self, hidden: torch.Tensor) -> torch.Tensor:
        grouped = self.in_proj(hidden.float()).reshape(*hidden.shape[:-1], self.groups, self.dims_per_group)
        return torch.tanh(grouped) * self.half_span

    def quantize(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return quantized features and local codebook IDs."""
        with torch.autocast(hidden.device.type, enabled=False):
            bounded = self._bound(hidden)
            rounded = torch.round(bounded + self.grid_shift) - self.grid_shift
            quantized = bounded + (rounded - bounded).detach()
            token_ids = ((rounded + self.half_span).round().long() * self.radix).sum(dim=-1)
            return self.out_proj(quantized.flatten(-2)), token_ids

    def features_from_ids(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Reconstruct quantized latent features from local codebook IDs."""
        if token_ids.shape[-1] != self.groups:
            raise ValueError(f"expected {self.groups} FSQ groups, got shape {tuple(token_ids.shape)}")
        if bool(((token_ids < 0) | (token_ids >= self.codebook_size)).any()):
            raise ValueError(f"FSQ token IDs must lie in [0,{self.codebook_size})")
        levels = torch.tensor(self.levels, device=token_ids.device)
        digits = (token_ids.long().unsqueeze(-1) // self.radix) % levels
        values = digits.float() - self.half_span
        return self.out_proj(values.flatten(-2))
