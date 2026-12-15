"""Keep observation perturbations separate from physical controller readings."""

from dataclasses import dataclass

import numpy as np
import pytest

from ora.inference.streaming.gripper_state_noise import perturb_gripper_state

pytestmark = pytest.mark.cpu


@dataclass(frozen=True)
class Observation:
    state: np.ndarray


def test_noise_is_bounded_independent_and_does_not_mutate_real_state():
    raw = np.full(20, 0.5, dtype=np.float32)
    obs = Observation(raw)
    rng = np.random.default_rng(42)
    samples = [perturb_gripper_state(obs, 0.05, rng).state for _ in range(100)]
    values = np.stack(samples)
    assert np.array_equal(raw, np.full(20, 0.5, dtype=np.float32))
    assert np.all(values[:, [9, 19]] >= 0.45)
    assert np.all(values[:, [9, 19]] <= 0.55)
    other = [i for i in range(20) if i not in (9, 19)]
    assert np.all(values[:, other] == 0.5)
    assert not np.array_equal(values[:, 9], values[:, 19])
    assert values.dtype == np.float32


def test_boundary_clipping_and_disabled_rng():
    obs = Observation(np.zeros(20, dtype=np.float32))
    rng = np.random.default_rng(42)
    before = rng.bit_generator.state
    assert perturb_gripper_state(obs, 0, rng) is obs
    assert before == rng.bit_generator.state
    values = np.stack([perturb_gripper_state(obs, 0.05, rng).state for _ in range(30)])
    assert np.all(values >= 0)
    assert np.any(values[:, 9] == 0)
    assert np.any(values[:, 9] > 0)
    assert np.array_equal(perturb_gripper_state(obs, 0.05, np.random.default_rng(42)).state, values[0])
