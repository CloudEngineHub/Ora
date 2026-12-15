"""Model-input-only XDOF gripper perturbations for controlled debugging."""

from dataclasses import replace

import numpy as np


def perturb_gripper_state(observation, amplitude, rng):
    """Copy the observation and perturb only canonical gripper dimensions 9/19."""
    if not np.isfinite(amplitude) or not 0 <= amplitude <= 1:
        raise ValueError("Gripper noise amplitude must be in [0,1]")
    if amplitude == 0:
        return observation
    if observation.state.shape != (20,):
        raise ValueError("Gripper state noise requires the XDOF 20D state")
    state = observation.state.copy()
    state[[9, 19]] = np.clip(state[[9, 19]] + rng.uniform(-amplitude, amplitude, size=2), 0, 1)
    return replace(observation, state=state)
