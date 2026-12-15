"""Model-only XDOF state noise for training-compatible robustness checks.
Noise is applied in physical units before normalization/tokenization. The session
and observation sequence replace the training episode ID and absolute frame key;
reusing an observation in a session therefore reuses its perturbation.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from ora.inference.streaming.backend import EpisodeContext, StreamingObservation
from ora.utils.math_utils import rot6d_to_rotmat, rotmat_to_rot6d


def apply_training_state_noise(observation: StreamingObservation, context: EpisodeContext) -> StreamingObservation:
    """Copy and perturb the two EEF states; never alter controller feedback."""
    if not observation.proprioception_enabled or not observation.proprioception_noise:
        return observation
    if observation.state.shape != (20,):
        raise ValueError("Training proprioception noise requires two 10D EEF rot6d states")
    state = observation.state.astype(np.float64, copy=True)
    for block, base in enumerate((0, 10)):
        payload = json.dumps(
            [
                context.seed if context.seed is not None else 42,
                context.robot_id,
                context.session_id,
                f"state-noise:{observation.observation_seq}:{block}",
            ],
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode()
        seed = int.from_bytes(hashlib.sha256(payload).digest()[:16], "big")
        rng = np.random.default_rng(seed)
        state[base : base + 3] += rng.normal(0.0, 0.005, size=3)
        rotation = rot6d_to_rotmat(state[base + 3 : base + 9])
        noise = Rotation.from_rotvec(rng.normal(0.0, np.deg2rad(1.0), size=3)).as_matrix()
        state[base + 3 : base + 9] = rotmat_to_rot6d(noise @ rotation)
        state[base + 9] = np.clip(state[base + 9] + rng.normal(0.0, 0.025), 0.0, 1.0)
    return replace(observation, state=state.astype(observation.state.dtype))
