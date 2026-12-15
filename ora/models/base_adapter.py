"""Observation validation and normalization used by serving adapters."""

from __future__ import annotations

import numpy as np

from ora.data.types import BaseObservation
from ora.models.base_module import BaseModuleCfg

_QUANTILE_REGULARIZE_CLIP = 4.0


def _quantile_regularize_params(
    norm_stats: dict,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray, np.ndarray]:
    """Resolve the frozen-codec affine transform and dimension masks."""
    q01 = np.asarray(norm_stats["q01"], dtype=np.float32)
    q99 = np.asarray(norm_stats["q99"], dtype=np.float32)
    offset = np.asarray(norm_stats["offset"], dtype=np.float32)
    gripper_mask = np.asarray(norm_stats["gripper_mask"], dtype=np.float32)
    if q01.ndim != 1 or q99.shape != q01.shape:
        raise ValueError(f"quantile_regularize q01/q99 must be matching vectors, got {q01.shape}/{q99.shape}")
    if offset.shape != q01.shape or gripper_mask.shape != q01.shape:
        raise ValueError(
            "quantile_regularize offset/gripper_mask must match q01/q99; "
            f"got {offset.shape}/{gripper_mask.shape} vs {q01.shape}"
        )
    if not np.all((gripper_mask == 0.0) | (gripper_mask == 1.0)):
        raise ValueError("quantile_regularize gripper_mask must contain only 0/1 values")
    scale = np.maximum(np.abs(q01 - offset), np.abs(q99 - offset))
    gripper_idx = np.flatnonzero(gripper_mask).astype(np.int64)
    scale[gripper_idx] = 1.0
    if np.any(scale <= 0) or not np.isfinite(scale).all():
        raise ValueError("quantile_regularize scale must be positive and finite")
    motion_idx = np.flatnonzero(1.0 - gripper_mask).astype(np.int64)
    return offset, scale, len(q01), motion_idx, gripper_idx


def reject_video_content(obs: BaseObservation, adapter_name: str) -> None:
    """Reject video items in an inference path that supports images only."""
    videos = obs.video_contents()
    if videos:
        raise NotImplementedError(f"{adapter_name} does not support VideoContent; found {len(videos)} video item(s).")


class BaseModelAdapter(object):
    """Keep the checkpoint configuration with its adapter."""

    def __init__(self, cfg: BaseModuleCfg) -> None:
        self.cfg = cfg


class FMVLAAdapter(BaseModelAdapter):
    """Apply the checkpoint’s state and action normalization."""

    @staticmethod
    def _validate_norm_stats_keys(
        stats: dict,
        norm_type: str,
        stats_name: str,
    ) -> None:
        """Validate that norm stats keys match the configured norm type.

        Raises ``ValueError`` on mismatch to prevent silent wrong
        normalization (e.g., using mean/std when the model expects q01/q99).
        """
        keys = set(stats.keys())
        if norm_type == "quantile":
            if "q01" not in keys or "q99" not in keys:
                raise ValueError(
                    f"{stats_name}_norm_type='quantile' but {stats_name} norm stats "
                    f"are missing 'q01'/'q99' keys. Got keys: {sorted(keys)}."
                )
        elif norm_type == "quantile_regularize":
            required = {"q01", "q99", "offset", "gripper_mask"}
            missing = sorted(required - keys)
            if missing:
                raise ValueError(
                    f"{stats_name}_norm_type='quantile_regularize' but {stats_name} norm stats "
                    f"are missing {missing}. Got keys: {sorted(keys)}."
                )
        elif norm_type == "zscore":
            if "mean" not in keys or "std" not in keys:
                raise ValueError(
                    f"{stats_name}_norm_type='zscore' but {stats_name} norm stats "
                    f"are missing 'mean'/'std' keys. Got keys: {sorted(keys)}."
                )

    @staticmethod
    def _normalize(
        x: np.ndarray,
        norm_type: str,
        norm_stats: dict,
    ) -> np.ndarray:
        """Normalize using the configured method.

        Only normalizes the first ``stat_dim`` dims (number of entries in
        ``norm_stats``). Remaining dims (zero-padded action dims) are left
        as-is. ``_validate_norm_stats_keys`` enforces the required key set
        upstream, so we index ``q01``/``q99``/``mean``/``std`` directly.
        """
        if norm_type == "quantile":
            q01 = np.array(norm_stats["q01"], dtype=np.float32)
            q99 = np.array(norm_stats["q99"], dtype=np.float32)
            stat_dim = len(q01)
            out = x.copy()
            out[..., :stat_dim] = (x[..., :stat_dim] - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0
            return out
        elif norm_type == "quantile_regularize":
            offset, scale, stat_dim, motion_idx, gripper_idx = _quantile_regularize_params(norm_stats)
            out = x.copy()
            normalized = (x[..., :stat_dim] - offset) / scale
            normalized[..., motion_idx] = np.clip(
                normalized[..., motion_idx],
                -_QUANTILE_REGULARIZE_CLIP,
                _QUANTILE_REGULARIZE_CLIP,
            )
            normalized[..., gripper_idx] = np.clip(normalized[..., gripper_idx], 0.0, 1.0)
            out[..., :stat_dim] = normalized
            return out
        elif norm_type == "zscore":
            mean = np.array(norm_stats["mean"], dtype=np.float32)
            std = np.array(norm_stats["std"], dtype=np.float32)
            stat_dim = len(mean)
            out = x.copy()
            out[..., :stat_dim] = (x[..., :stat_dim] - mean) / np.maximum(std, 1e-3)
            return out
        else:
            raise ValueError(f"Unknown norm_type: {norm_type}")

    @staticmethod
    def _denormalize(
        x: np.ndarray,
        norm_type: str,
        norm_stats: dict,
    ) -> np.ndarray:
        """Denormalize using the configured method. Inverse of ``_normalize``."""
        if norm_type == "quantile":
            q01 = np.array(norm_stats["q01"], dtype=np.float32)
            q99 = np.array(norm_stats["q99"], dtype=np.float32)
            stat_dim = len(q01)
            out = x.copy()
            out[..., :stat_dim] = (x[..., :stat_dim] + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01
            return out
        elif norm_type == "quantile_regularize":
            offset, scale, stat_dim, _, _ = _quantile_regularize_params(norm_stats)
            out = x.copy()
            out[..., :stat_dim] = x[..., :stat_dim] * scale + offset
            return out
        elif norm_type == "zscore":
            mean = np.array(norm_stats["mean"], dtype=np.float32)
            std = np.array(norm_stats["std"], dtype=np.float32)
            stat_dim = len(mean)
            out = x.copy()
            out[..., :stat_dim] = x[..., :stat_dim] * np.maximum(std, 1e-3) + mean
            return out
        else:
            raise ValueError(f"Unknown norm_type: {norm_type}")
