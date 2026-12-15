"""Inference-only transformer FSQ codec matching the pinned checkpoint."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

from .quantizer import GroupedFSQ
from .transformer import TemporalTransformerDecoder, TemporalTransformerEncoder


def mu_law_warp(values: torch.Tensor, mu: float, limit: float) -> torch.Tensor:
    """Signed-log companding on ``[-limit, limit]`` (G.711 form, range-preserving).

    ``F(y) = sign(y) * ln(1 + mu * |y| / limit) / ln(1 + mu) * limit`` expands
    magnitudes near zero while preserving zero and the endpoints.
    Stateless: a fixed function of the value and ``mu``.
    """
    scaled = values.abs() / limit
    return torch.sign(values) * torch.log1p(mu * scaled) / math.log1p(mu) * limit


def mu_law_unwarp(values: torch.Tensor, mu: float, limit: float) -> torch.Tensor:
    """Inverse of ``mu_law_warp`` on ``[-limit, limit]``."""
    scaled = values.abs() / limit
    return torch.sign(values) * torch.expm1(scaled * math.log1p(mu)) / mu * limit


@dataclass(frozen=True)
class FSQCodecSpec:
    """Checkpoint arguments that determine the codec and token layout."""

    architecture: str
    encoder_type: str
    rotation_representation: str
    width: int
    depth: int
    decoder_depth: int
    heads: int
    chunk_length: int
    latent_positions: int
    fsq_groups: int
    fsq_levels: tuple[int, ...]
    factored_gripper: bool
    tangent_rotation: bool
    per_step_gripper: bool
    token_dropout: float
    clip_value: float
    mu_law: float
    action_start_offset_range: tuple[int, int]

    @property
    def action_dimension(self) -> int:
        return 20


class FSQTokenizer(nn.Module):
    """Frozen non-factored transformer autoencoder with grouped FSQ."""

    def __init__(self, spec: FSQCodecSpec) -> None:
        super().__init__()
        self.spec = spec
        self.horizon = spec.chunk_length
        self.chunk_length = spec.chunk_length
        self.compressed_length = spec.latent_positions
        self.width = spec.width
        self.depth = spec.depth
        self.decoder_depth = spec.decoder_depth
        self.factored_gripper = spec.factored_gripper
        self.tangent_rotation = spec.tangent_rotation
        self.token_dropout = spec.token_dropout
        self.encoder_type = spec.encoder_type

        self.encoder = TemporalTransformerEncoder(
            spec.width,
            spec.depth,
            spec.latent_positions,
            spec.chunk_length,
            spec.heads,
            spec.action_dimension,
        )
        self.quantizer = GroupedFSQ(
            spec.width,
            spec.fsq_groups,
            spec.fsq_levels,
            spec.latent_positions,
        )
        self.decoder = TemporalTransformerDecoder(
            spec.width,
            spec.decoder_depth,
            spec.latent_positions,
            spec.chunk_length,
            spec.heads,
            spec.action_dimension,
        )

    @property
    def action_dimension(self) -> int:
        return self.spec.action_dimension

    @property
    def policy_codebook_sizes(self) -> tuple[int, ...]:
        return (self.quantizer.codebook_size,) * self.quantizer.groups

    @property
    def policy_slot_codebooks(self) -> tuple[int, ...]:
        return tuple(range(self.quantizer.groups)) * self.compressed_length

    @property
    def policy_slot_offsets(self) -> tuple[int, ...]:
        sizes = self.policy_codebook_sizes
        offsets = tuple(sum(sizes[:index]) for index in range(len(sizes)))
        return tuple(offsets[codebook] for codebook in self.policy_slot_codebooks)

    @property
    def policy_slot_sizes(self) -> tuple[int, ...]:
        sizes = self.policy_codebook_sizes
        return tuple(sizes[codebook] for codebook in self.policy_slot_codebooks)

    @property
    def policy_steps_per_chunk(self) -> int:
        return len(self.policy_slot_codebooks)

    @property
    def policy_vocabulary_size(self) -> int:
        return sum(self.policy_codebook_sizes)

    def _bound_output(self, prediction: torch.Tensor) -> torch.Tensor:
        arms = prediction.reshape(len(prediction), self.horizon, 2, 10)
        motion = 4.0 * torch.tanh(arms[..., :9] / 4.0)
        gripper = arms[..., 9:].sigmoid()
        return torch.cat((motion, gripper), dim=-1).reshape(
            len(prediction),
            self.horizon,
            self.action_dimension,
        )

    def _compand(self, actions: torch.Tensor) -> torch.Tensor:
        """Mu-law warp the clipped normalized motion channels when the codec trained with ``mu_law``.

        The encoder and decoder operate in the warped space; grippers stay in ``[0, 1]``.
        """
        if not self.spec.mu_law:
            return actions
        arms = actions.reshape(len(actions), self.horizon, 2, 10)
        motion = mu_law_warp(arms[..., :9], self.spec.mu_law, self.spec.clip_value)
        return torch.cat((motion, arms[..., 9:]), dim=-1).reshape(actions.shape)

    def _uncompand(self, actions: torch.Tensor) -> torch.Tensor:
        """Inverse of ``_compand``: back to the affine q01/q99 normalized space."""
        if not self.spec.mu_law:
            return actions
        arms = actions.reshape(len(actions), self.horizon, 2, 10)
        motion = mu_law_unwarp(arms[..., :9], self.spec.mu_law, self.spec.clip_value)
        return torch.cat((motion, arms[..., 9:]), dim=-1).reshape(actions.shape)

    def encode_policy_tokens(self, actions: torch.Tensor) -> torch.Tensor:
        """Encode normalized action chunks to per-slot local IDs."""
        _, token_ids = self.quantizer.quantize(self.encoder(self._compand(actions)))
        return token_ids.reshape(len(actions), self.policy_steps_per_chunk)

    def decode_policy_tokens(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Decode per-slot local IDs to normalized action chunks."""
        local = token_ids.reshape(len(token_ids), self.compressed_length, self.quantizer.groups)
        features = self.quantizer.features_from_ids(local)
        return self._uncompand(self._bound_output(self.decoder(features)))
