"""Shared ABC evaluation defaults for measured-anchor policies."""

from __future__ import annotations

from collections.abc import Mapping

from ora.sim.abc.scene import DEFAULT_GRIPPER

DEFAULT_EVAL_OPTIONS = {
    "dataset_tcp_bridge": True,
    "gripper_convention": "canonical",
    "gripper": DEFAULT_GRIPPER,
}

DEFAULT_PROMPT_OVERRIDES = {
    "turn_mug_right_side_up": "turn the mug right side up",
    "load_plates_into_dish_rack": "load the plates into the dish rack",
    "hang_mug_on_mug_rack": "hang the mug on the mug rack",
}


def resolve_prompt(task: str, episode_prompt: str, override: str | None = None) -> str:
    """Resolve explicit, task-default, then episode-sampled instructions."""
    return override if override is not None else DEFAULT_PROMPT_OVERRIDES.get(task, episode_prompt)


def apply_eval_defaults(config: Mapping) -> dict:
    """Return a config with shared eval settings and prompt overrides resolved."""
    configured_prompts = config.get("prompt_overrides", {})
    if configured_prompts is None:
        configured_prompts = {}
    if not isinstance(configured_prompts, Mapping):
        raise ValueError("prompt_overrides must be an object mapping task names to prompts")
    return {
        **DEFAULT_EVAL_OPTIONS,
        **config,
        "prompt_overrides": {**DEFAULT_PROMPT_OVERRIDES, **configured_prompts},
    }
