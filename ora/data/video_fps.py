"""Select frame rates for video chat within duration and token budgets."""

from __future__ import annotations

import logging
import math
import random
from collections.abc import Callable

logger = logging.getLogger(__name__)


def frames_in_interval(start_sec: float, end_sec: float, fps: float) -> int:
    """Number of frames sampled over one absolute ``[start, end)`` interval.

    Frames sit at ``start + k/fps`` for ``k = 0, 1, …`` strictly inside the
    window. The initial estimate is adjusted against that exact timestamp
    predicate so endpoint-subtraction roundoff cannot add or remove a sample.
    The budget estimate and decoder MUST agree on this, so both call here.
    """
    if not all(math.isfinite(value) for value in (start_sec, end_sec, fps)):
        raise ValueError(f"start_sec, end_sec, and fps must be finite, got {start_sec}, {end_sec}, {fps}")
    if end_sec <= start_sec:
        raise ValueError(f"window must satisfy end_sec > start_sec, got [{start_sec}, {end_sec})")
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")

    count = max(1, math.ceil((end_sec - start_sec) * fps))
    while count > 1 and not (start_sec + (count - 1) / fps < end_sec):
        count -= 1
    while start_sec + count / fps < end_sec:
        count += 1
    return count


def frames_in_window(duration_sec: float, fps: float) -> int:
    """Duration-only frame-count estimate for callers without absolute endpoints."""
    if not math.isfinite(duration_sec) or not math.isfinite(fps):
        raise ValueError(f"duration_sec and fps must be finite, got {duration_sec}, {fps}")
    if duration_sec <= 0:
        raise ValueError(f"duration_sec must be positive, got {duration_sec}")
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    return max(1, math.floor(duration_sec * fps))


def candidate_fps(source_fps: float, fps_range: tuple[float, float]) -> list[float]:
    """Divisor-of-source candidate fps within ``[lo, hi]`` (and ``<= source_fps``).

    ``source_fps / k`` for integer ``k >= 1`` gives clean frame strides (every
    ``k``-th source frame). Returned high-to-low (densest sampling first).
    """
    lo, hi = fps_range
    if not (0 < lo <= hi):
        raise ValueError(f"fps_range must satisfy 0 < lo <= hi, got {fps_range}")
    if source_fps <= 0:
        raise ValueError(f"source_fps must be positive, got {source_fps}")
    hi = min(hi, source_fps)
    if hi < lo:
        # Source is slower than the floor — the only honest sampling rate is the
        # source itself (can't upsample past real frames).
        return [source_fps]
    k_min = max(1, math.ceil(source_fps / hi))
    k_max = math.floor(source_fps / lo)
    return [source_fps / k for k in range(k_min, k_max + 1)]


def select_fps(
    *,
    duration_sec: float | None = None,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    source_fps: float,
    tokens_per_frame: int | None = None,
    estimate_tokens: Callable[[int], int] | None = None,
    token_budget: int,
    fps_range: tuple[float, float] = (0.5, 10.0),
    seed: int | None = None,
) -> float:
    """Pick a sampling fps for a ``[start, end)`` window: budget-capped, then randomized.

    Args:
        duration_sec: Window duration for the zero-based compatibility path.
            Mutually exclusive with ``end_sec``.
        start_sec: Inclusive window start in clip seconds.
        end_sec: Exclusive window end in clip seconds. When provided, the
            start/end-aware count is used directly.
        source_fps: the clip's own frame rate (candidate fps are its divisors).
        tokens_per_frame: Optional fixed cost per frame for legacy callers.
            Mutually exclusive with ``estimate_tokens``.
        estimate_tokens: Model-produced count for a candidate's sampled frame
            count, including video resizing and temporal merging.
        token_budget: Target ceiling on estimated vision tokens; honoured when any
            candidate fits, else the sparsest fps is used and the overflow is logged.
        fps_range: ``(lo, hi)`` inclusive bounds on the chosen fps.
        seed: seeds the choice among budget-fitting candidates; ``None`` picks the
            densest fitting fps deterministically (no randomization).

    Returns:
        The chosen sampling fps (one of the divisor candidates).
    """
    if (tokens_per_frame is None) == (estimate_tokens is None):
        raise ValueError("provide exactly one of tokens_per_frame or estimate_tokens")
    if tokens_per_frame is not None and tokens_per_frame <= 0:
        raise ValueError(f"tokens_per_frame must be positive, got {tokens_per_frame}")
    if token_budget <= 0:
        raise ValueError(f"token_budget must be positive, got {token_budget}")
    if end_sec is None:
        if duration_sec is None:
            raise ValueError("select_fps requires either duration_sec or end_sec")
        if start_sec != 0.0:
            raise ValueError("duration_sec mode requires start_sec=0; provide end_sec for an absolute interval")

        def frame_count(fps: float) -> int:
            return frames_in_window(duration_sec, fps)

        window_duration = duration_sec
    elif duration_sec is not None:
        raise ValueError("select_fps accepts duration_sec or end_sec, not both")
    else:

        def frame_count(fps: float) -> int:
            return frames_in_interval(start_sec, end_sec, fps)

        window_duration = end_sec - start_sec

    candidates = candidate_fps(source_fps, fps_range)  # high-to-low

    def token_count(fps: float) -> int:
        frames = frame_count(fps)
        return estimate_tokens(frames) if estimate_tokens is not None else frames * tokens_per_frame

    fitting = [fps for fps in candidates if token_count(fps) <= token_budget]
    if not fitting:
        # Even the sparsest candidate overflows the budget (a very long window).
        # Take the lowest fps (fewest frames) and surface the overflow loudly —
        # never silently drop frames to fit.
        floor_fps = candidates[-1]
        n = frame_count(floor_fps)
        logger.warning(
            "select_fps: window %.1fs at min fps %.3g still needs %d frames "
            "(%d tokens) > budget %d — decoding at the floor fps and overflowing.",
            window_duration,
            floor_fps,
            n,
            token_count(floor_fps),
            token_budget,
        )
        return floor_fps

    if seed is None:
        return fitting[0]  # densest fitting fps
    return random.Random(seed).choice(fitting)


__all__ = ["candidate_fps", "frames_in_interval", "frames_in_window", "select_fps"]
