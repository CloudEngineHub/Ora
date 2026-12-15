"""Strict checkpoint construction and shared CPU loading for the FSQ codec."""

from __future__ import annotations

import hashlib
import math
import threading
from collections.abc import Mapping
from pathlib import Path
from weakref import WeakValueDictionary

import torch

from .model import FSQCodecSpec, FSQTokenizer

SUPPORTED_ARCHITECTURE = "h32_conv_fsq"
SUPPORTED_ENCODER_TYPE = "transformer"
SUPPORTED_ROTATION_REPRESENTATION = "rot6d"

_CODEC_CACHE: WeakValueDictionary[tuple[str, str], FSQTokenizer] = WeakValueDictionary()
_CODEC_CACHE_LOCK = threading.Lock()


def _argument(arguments: Mapping[str, object], name: str, expected_type: type) -> object:
    value = arguments[name]
    if type(value) is not expected_type:
        raise TypeError(
            f"FSQ checkpoint argument {name!r} must have type {expected_type.__name__}, got {type(value).__name__}"
        )
    return value


def file_sha256(path: str | Path) -> str:
    """Compute a file's full SHA-256 digest."""
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def codec_spec_from_arguments(arguments: Mapping[str, object]) -> FSQCodecSpec:
    """Parse and validate the inference-relevant checkpoint arguments."""
    required = {
        "architecture",
        "encoder_type",
        "rotation_representation",
        "width",
        "depth",
        "decoder_depth",
        "heads",
        "chunk_length",
        "latent_positions",
        "fsq_groups",
        "fsq_levels",
        "factored_gripper",
        "tangent_rotation",
        "per_step_gripper",
        "token_dropout",
        "clip_value",
        "mu_law",
    }
    missing = sorted(required - set(arguments))
    if missing:
        raise ValueError(f"FSQ checkpoint arguments are missing required fields: {missing}")
    fsq_levels = arguments["fsq_levels"]
    if not isinstance(fsq_levels, (list, tuple)) or any(type(level) is not int for level in fsq_levels):
        raise TypeError("FSQ checkpoint argument 'fsq_levels' must be a list or tuple of integers")
    action_start_offset_range = arguments.get("start_offset_range", (0, 0))
    if (
        not isinstance(action_start_offset_range, (list, tuple))
        or len(action_start_offset_range) != 2
        or any(type(value) is not int for value in action_start_offset_range)
    ):
        raise TypeError("FSQ checkpoint argument 'start_offset_range' must contain two integers")
    action_start_offset_range = tuple(action_start_offset_range)
    if action_start_offset_range[0] < 0 or action_start_offset_range[1] < action_start_offset_range[0]:
        raise ValueError("FSQ checkpoint start_offset_range must satisfy 0 <= low <= high")
    spec = FSQCodecSpec(
        architecture=_argument(arguments, "architecture", str),
        encoder_type=_argument(arguments, "encoder_type", str),
        rotation_representation=_argument(arguments, "rotation_representation", str),
        width=_argument(arguments, "width", int),
        depth=_argument(arguments, "depth", int),
        decoder_depth=_argument(arguments, "decoder_depth", int),
        heads=_argument(arguments, "heads", int),
        chunk_length=_argument(arguments, "chunk_length", int),
        latent_positions=_argument(arguments, "latent_positions", int),
        fsq_groups=_argument(arguments, "fsq_groups", int),
        fsq_levels=tuple(fsq_levels),
        factored_gripper=_argument(arguments, "factored_gripper", bool),
        tangent_rotation=_argument(arguments, "tangent_rotation", bool),
        per_step_gripper=_argument(arguments, "per_step_gripper", bool),
        token_dropout=_argument(arguments, "token_dropout", float),
        clip_value=_argument(arguments, "clip_value", float),
        mu_law=_argument(arguments, "mu_law", float),
        action_start_offset_range=action_start_offset_range,
    )
    if spec.architecture != SUPPORTED_ARCHITECTURE:
        raise ValueError(f"FSQ runtime requires architecture={SUPPORTED_ARCHITECTURE!r}, got {spec.architecture!r}")
    if spec.action_start_offset_range[1] > spec.chunk_length:
        raise ValueError("FSQ checkpoint start_offset_range must not exceed chunk_length")
    if spec.encoder_type != SUPPORTED_ENCODER_TYPE:
        raise ValueError(f"FSQ runtime requires encoder_type={SUPPORTED_ENCODER_TYPE!r}, got {spec.encoder_type!r}")
    if spec.rotation_representation != SUPPORTED_ROTATION_REPRESENTATION:
        raise ValueError(
            "FSQ runtime requires "
            f"rotation_representation={SUPPORTED_ROTATION_REPRESENTATION!r}, "
            f"got {spec.rotation_representation!r}"
        )
    if spec.factored_gripper or spec.tangent_rotation or spec.per_step_gripper:
        raise ValueError("FSQ runtime supports only the non-factored, non-tangent gripper layout")
    if not math.isfinite(spec.mu_law) or spec.mu_law < 0.0:
        raise ValueError("FSQ checkpoint mu_law must be finite and non-negative")
    if arguments.get("mu_law_gripper", False) is not False:
        raise ValueError("FSQ runtime requires mu_law_gripper=False")
    if spec.token_dropout != 0.0:
        raise ValueError(f"FSQ runtime requires token_dropout=0, got {spec.token_dropout}")
    if spec.width < 1 or spec.depth < 1 or spec.decoder_depth < 1 or spec.heads < 1:
        raise ValueError("FSQ transformer width, depth, decoder_depth, and heads must be positive")
    if spec.width % spec.heads:
        raise ValueError(f"FSQ width={spec.width} must be divisible by heads={spec.heads}")
    if spec.chunk_length < 1 or spec.latent_positions < 1:
        raise ValueError("FSQ chunk_length and latent_positions must be positive")
    return spec


def build_fsq_codec(arguments: Mapping[str, object]) -> FSQTokenizer:
    """Build an unloaded codec from checkpoint arguments."""
    return FSQTokenizer(codec_spec_from_arguments(arguments))


def load_fsq_codec(checkpoint_path: str, expected_sha256: str) -> FSQTokenizer:
    """Verify, restricted-load, freeze, and process-share a CPU codec."""
    resolved = str(Path(checkpoint_path).resolve(strict=True))
    key = (resolved, expected_sha256)
    with _CODEC_CACHE_LOCK:
        cached = _CODEC_CACHE.get(key)
        if cached is not None:
            return cached

        actual_sha256 = file_sha256(resolved)
        if actual_sha256 != expected_sha256:
            raise ValueError(
                f"FSQ checkpoint SHA-256 mismatch for {resolved}: expected {expected_sha256}, got {actual_sha256}"
            )
        checkpoint = torch.load(resolved, map_location="cpu", weights_only=True, mmap=True)
        arguments = checkpoint["arguments"]
        if not isinstance(arguments, Mapping):
            raise TypeError("FSQ checkpoint 'arguments' must be a mapping")
        with torch.device("cpu"):
            codec = build_fsq_codec(arguments)
        codec.load_state_dict(checkpoint["model"], strict=True)
        codec.eval().requires_grad_(False)
        codec.share_memory()
        _CODEC_CACHE[key] = codec
        return codec
