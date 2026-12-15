"""Version validation for Qwen3.5 action export sidecars."""

from __future__ import annotations

from collections.abc import Mapping

CURRENT_ACTION_SIDECAR_SCHEMA_VERSION = 6
SUPPORTED_ACTION_SIDECAR_SCHEMA_VERSIONS = frozenset({4, 5, 6})


def validate_action_sidecar_schema(
    metadata: Mapping[str, object],
    sidecar: Mapping[str, object],
) -> int:
    """Validate metadata/sidecar schema agreement and return the version."""
    metadata_version = metadata.get("schema_version")
    if type(metadata_version) is not int:
        raise ValueError("one_model_action_config.schema_version must be an integer")
    if metadata_version not in SUPPORTED_ACTION_SIDECAR_SCHEMA_VERSIONS:
        raise ValueError(f"unsupported action sidecar schema version: {metadata_version}")
    if metadata_version >= CURRENT_ACTION_SIDECAR_SCHEMA_VERSION:
        if sidecar.get("schema") not in {"ora.qwen3_5_action", "one_model.qwen3_5_action"}:
            raise ValueError("action sidecar schema must be 'one_model.qwen3_5_action'")

    if "schema_version" not in sidecar:
        if metadata_version >= CURRENT_ACTION_SIDECAR_SCHEMA_VERSION:
            raise ValueError("action sidecar is missing schema_version")
    else:
        sidecar_version = sidecar["schema_version"]
        if type(sidecar_version) is not int:
            raise ValueError("action sidecar schema_version must be an integer")
        if sidecar_version != metadata_version:
            raise ValueError(
                f"action sidecar schema version mismatch: metadata={metadata_version}, sidecar={sidecar_version}"
            )
    action_start_offset_from_sidecar(metadata_version, sidecar)
    return metadata_version


def action_start_offset_from_sidecar(
    schema_version: int,
    sidecar: Mapping[str, object],
) -> int:
    """Return the trained offset, applying omission defaults only to legacy schemas."""
    if "trained_action_start_offset_steps" not in sidecar:
        if schema_version >= CURRENT_ACTION_SIDECAR_SCHEMA_VERSION:
            raise ValueError("action sidecar is missing trained_action_start_offset_steps")
        return 0
    offset = sidecar["trained_action_start_offset_steps"]
    if type(offset) is not int or offset < 0:
        raise ValueError("action sidecar trained_action_start_offset_steps must be a non-negative integer")
    horizon = sidecar.get("emitted_action_horizon")
    if horizon is None:
        if offset > 0:
            raise ValueError("nonzero trained_action_start_offset_steps requires emitted_action_horizon")
        return offset
    if type(horizon) is not int or horizon <= 0:
        raise ValueError("action sidecar emitted_action_horizon must be a positive integer or null")
    if offset > horizon:
        raise ValueError("action sidecar trained_action_start_offset_steps must not exceed emitted_action_horizon")
    return offset
