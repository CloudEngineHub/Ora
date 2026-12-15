"""Transformer encoder and decoder for the frozen FSQ action codec."""

from __future__ import annotations

import torch
from torch import nn


class TransformerBlock(nn.Module):
    """Pre-norm self-attention followed by a feed-forward block."""

    def __init__(self, width: int, heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm_attention = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm_mlp = nn.LayerNorm(width)
        hidden = int(width * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        normed = self.norm_attention(tokens)
        tokens = tokens + self.attention(normed, normed, normed, need_weights=False)[0]
        return tokens + self.mlp(self.norm_mlp(tokens))


class TemporalTransformerEncoder(nn.Module):
    """Encode an action chunk into a fixed number of latent positions."""

    def __init__(
        self,
        width: int,
        depth: int,
        latent_positions: int,
        chunk_length: int,
        heads: int,
        action_dim: int,
    ) -> None:
        super().__init__()
        self.chunk_length = int(chunk_length)
        self.latent_positions = int(latent_positions)
        self.action_dim = int(action_dim)
        self.input = nn.Linear(self.action_dim, width)
        self.frame_positions = nn.Parameter(torch.randn(self.chunk_length, width) * 0.02)
        self.latent_queries = nn.Parameter(torch.randn(self.latent_positions, width) * 0.02)
        self.blocks = nn.ModuleList(TransformerBlock(width, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(width)

    def forward(self, actions: torch.Tensor) -> torch.Tensor:
        if actions.shape[-2:] != (self.chunk_length, self.action_dim):
            raise ValueError(
                f"expected actions [...,{self.chunk_length},{self.action_dim}], got {tuple(actions.shape)}"
            )
        frames = self.input(actions) + self.frame_positions
        queries = self.latent_queries.expand(len(actions), -1, -1)
        tokens = torch.cat((queries, frames), dim=1)
        for block in self.blocks:
            tokens = block(tokens)
        return self.norm(tokens[:, : self.latent_positions])


class TemporalTransformerDecoder(nn.Module):
    """Decode quantized latent positions back to an action chunk."""

    def __init__(
        self,
        width: int,
        depth: int,
        latent_positions: int,
        chunk_length: int,
        heads: int,
        action_dim: int,
    ) -> None:
        super().__init__()
        self.chunk_length = int(chunk_length)
        self.latent_positions = int(latent_positions)
        self.latent_positions_embed = nn.Parameter(torch.randn(self.latent_positions, width) * 0.02)
        self.frame_queries = nn.Parameter(torch.randn(self.chunk_length, width) * 0.02)
        self.blocks = nn.ModuleList(TransformerBlock(width, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, action_dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.shape[-2] != self.latent_positions:
            raise ValueError(f"expected {self.latent_positions} latent positions, got {tuple(features.shape)}")
        latents = features + self.latent_positions_embed
        queries = self.frame_queries.expand(len(features), -1, -1)
        tokens = torch.cat((queries, latents), dim=1)
        for block in self.blocks:
            tokens = block(tokens)
        return self.output(self.norm(tokens[:, : self.chunk_length]))
