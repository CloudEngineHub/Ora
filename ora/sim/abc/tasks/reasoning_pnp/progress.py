"""Read-only rollout scores and undiscounted differences for reasoning tasks."""

from dataclasses import dataclass
from math import isfinite

REWARD_VERSION = "reasoning_pnp_progress_v3"
PUZZLE_REWARD_VERSION = "reasoning_pnp_puzzles_v3"


@dataclass(frozen=True)
class ProgressScore:
    """A state score; consumers read it once per rollout or difference adjacent states.

    Attributes:
        fraction: Verified progress in [0, 1], including any task quality factor.
        training_reward: Current verified state score in [0, 1].
        completed: Number of committed task events.
        total: Task's normalization denominator.
        quality: Task quality multiplier in [0, 1].
        eligible: Whether the current state satisfies progress constraints.
    """

    fraction: float
    training_reward: float
    completed: int
    total: int
    quality: float
    eligible: bool

    def metrics(self) -> dict[str, float | int | bool | str]:
        """Return privileged evaluator metadata, separate from policy observations."""
        return {
            "progress_reward_version": REWARD_VERSION,
            "progress": self.fraction,
            "training_reward": self.training_reward,
            "progress_steps": self.completed,
            "progress_total": self.total,
            "progress_quality": self.quality,
            "progress_eligible": self.eligible,
        }


def score_progress(
    *,
    completed: int,
    total: int,
    eligible: bool,
    quality: float = 1.0,
    terminal_reward: float | None = None,
) -> ProgressScore:
    """Score verified task events, with terminal outcomes taking precedence.

    A nonterminal score is ``completed / total * quality``. Ineligible
    states score zero. Terminal outcomes use their explicit reward, including
    zero for a loss. No state is modified and no positive-only accumulation occurs.
    """
    if not 0 <= completed <= total or total <= 0:
        raise ValueError("progress requires 0 <= completed <= total and total > 0")
    if not 0 <= quality <= 1:
        raise ValueError("quality must be finite and in [0, 1]")
    if terminal_reward is not None and not 0 <= terminal_reward <= 1:
        raise ValueError("terminal reward must be finite and in [0, 1]")
    fraction = completed / total * quality if eligible else 0.0
    reward = fraction if terminal_reward is None else terminal_reward if eligible else 0.0
    return ProgressScore(fraction, reward, completed, total, quality, eligible)


def progress_reward_delta(previous: float, current: float) -> float:
    """Difference adjacent scores from the same episode, retaining negative changes.

    Start a new accumulator after reset. With discount one, a sum of these
    differences is exactly the final score minus the initial score. Do not sum
    state scores, clip negative differences, or add terminal rewards a second time.
    Scores may be negative when a task includes cumulative mistake costs.
    """
    if not all(isfinite(value) for value in (previous, current)):
        raise ValueError("state scores must be finite")
    return current - previous
