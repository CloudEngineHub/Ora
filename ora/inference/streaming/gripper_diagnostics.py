"""CPU interpretation of existing XDOF gripper logits; never generates actions."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np


def summarize_gripper(
    *, scores, retained, token_ids, trajectories, selected_token_id, measured, temperature, threshold=0.02
):
    """Compare final candidate targets with measured closure at observation time."""
    scores = np.asarray(scores, dtype=np.float64)
    trajectories = np.asarray(trajectories, dtype=np.float64)
    token_ids = np.asarray(token_ids, dtype=np.int64)
    retained = np.asarray(retained, dtype=np.int64)
    if scores.shape != (len(token_ids),) or trajectories.shape != (len(token_ids), 5):
        raise ValueError("Expected one logit and five physical targets per gripper code")
    if not np.isfinite(scores).all() or not np.isfinite(trajectories).all() or not np.isfinite(measured):
        raise ValueError("Non-finite gripper diagnostics")
    if not np.isfinite(temperature) or temperature < 0:
        raise ValueError("Invalid temperature")
    if retained.size == 0 or np.any(retained < 0) or np.any(retained >= len(scores)):
        raise ValueError("Invalid retained code indices")
    mask = np.zeros(len(scores), dtype=bool)
    mask[retained] = True
    chosen = np.flatnonzero(token_ids == selected_token_id)
    if len(chosen) != 1 or not mask[chosen[0]]:
        raise ValueError("Selected token absent from retained candidates")
    if temperature == 0:
        before = np.zeros(len(scores))
        before[int(np.argmax(scores))] = 1.0
    else:
        # Match the sampler's float32 temperature scaling and underflow.
        values = scores.astype(np.float32) / np.float32(temperature)
        values -= values.max()
        before = np.exp(values)
        before /= before.sum()
    retained_mass = float(before[mask].sum())
    if retained_mass <= 0:
        raise ValueError("Retained candidates have no probability")
    after = np.zeros(len(scores), dtype=np.float32)
    if temperature == 0:
        after[:] = before
    else:
        kept_values = scores[retained].astype(np.float32) / np.float32(temperature)
        kept_values -= kept_values.max()
        kept_probabilities = np.exp(kept_values)
        after[retained] = kept_probabilities / kept_probabilities.sum()
    change = trajectories[:, -1] - measured
    behavior = np.where(change > threshold, "close", np.where(change < -threshold, "open", "hold"))
    # Equal-logit candidates share a competition rank; actual GPU mask is recorded
    # separately so ties at the top-k boundary are not guessed on the CPU.
    ranks = 1 + (scores[:, None] < scores[None, :]).sum(axis=1)
    return {
        "measured": float(measured),
        "threshold": threshold,
        "selected_token_id": int(selected_token_id),
        "selected_rank": int(ranks[chosen[0]]),
        "retained_mass": retained_mass,
        "mass_before": {kind: float(before[behavior == kind].sum()) for kind in ("open", "hold", "close")},
        "mass_after": {kind: float(after[behavior == kind].sum()) for kind in ("open", "hold", "close")},
        "candidates": [
            {
                "token_id": int(token_ids[i]),
                "rank": int(ranks[i]),
                "logit": float(scores[i]),
                "probability_before": float(before[i]),
                "probability_after": float(after[i]),
                "retained": bool(mask[i]),
                "selected": int(token_ids[i]) == selected_token_id,
                "trajectory": trajectories[i].tolist(),
                "behavior": str(behavior[i]),
            }
            for i in np.argsort(-scores, kind="stable")
        ],
    }


class GripperDiagnostics:
    """Cache physical code trajectories and append observation-linked records."""

    def __init__(self, path, schedule, decode):
        if len(schedule) != 14 or any(len(slot) != 512 for slot in schedule[-2:]):
            raise ValueError("Gripper diagnostics support only XDOF bimanual H=5")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.ids = np.asarray(schedule[-2:], dtype=np.int64)
        baseline = [slot[0] for slot in schedule]
        self.trajectories = []
        # Once per session, using the actual adapter's physical action decoder.
        for arm, slot in enumerate((12, 13)):
            trajectories = []
            for token in schedule[slot]:
                codes = baseline.copy()
                codes[slot] = token
                trajectories.append(np.asarray(decode(codes))[:, (6, 13)[arm]].copy())
            self.trajectories.append(np.stack(trajectories))

    def record(
        self,
        *,
        session_id,
        observation,
        token_ids,
        scores,
        retained,
        temperature,
        top_k,
        actions,
        model_state=None,
        noise_amplitude=0.0,
    ):
        if observation.state.shape != (20,):
            raise ValueError("Expected canonical 20D XDOF observation state")
        arms = []
        for i, arm in enumerate(("left", "right")):
            result = summarize_gripper(
                scores=scores[i],
                retained=retained[i],
                token_ids=self.ids[i],
                trajectories=self.trajectories[i],
                selected_token_id=token_ids[12 + i],
                measured=observation.state[(9, 19)[i]],
                temperature=temperature,
            )
            selected = next(c for c in result["candidates"] if c["selected"])
            if not np.allclose(selected["trajectory"], actions[:, (6, 13)[i]], atol=1e-6, rtol=0):
                raise ValueError("Diagnostic trajectory differs from emitted action")
            result["model_input"] = float((observation.state if model_state is None else model_state)[(9, 19)[i]])
            arms.append({"arm": arm, **result})
        event = {
            "type": "gripper_diagnostic",
            "session_id": session_id,
            "observation_seq": observation.observation_seq,
            "capture_time_ns": observation.capture_time_ns,
            "time": time.time(),
            "gripper_state_noise": noise_amplitude,
            "temperature": temperature,
            "top_k": top_k,
            "classification": "final_target_minus_observed_gripper; threshold=0.02; 0=open,1=closed",
            "conditioning": "Each slot is conditional on the sampled preceding action tokens",
            "probabilities": "Reconstructed on CPU in float32 from captured logits and GPU top-k indices",
            "arms": arms,
        }
        with self.path.open("a") as stream:
            stream.write(json.dumps(event, separators=(",", ":"), allow_nan=False) + "\n")
