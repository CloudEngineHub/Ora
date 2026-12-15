"""yamctl (C) vs the numpy reference (control_ref.py): playback, ramp and proprio must be bitwise equal.

Randomized chunk streams exercise every playback path (bootstrap ramp, on-time successors, late chunks with one-interval
extrapolation and late acceptance, recovery blends, stationary-arm holds and releases, pause/resume and speed < 1).
A separate deterministic stream exercises alternating stationary arms.
"""

from pathlib import Path

import numpy as np
import pytest

from ora.robot import yamctl
from ora.tests.robot import control_ref as ref

ROOT = Path(__file__).resolve().parents[3]
STATION = ROOT / "serving/sglang/omni_yam/data/mujoco/yam/yam_station_visual.xml"
BOUNDS = np.array([[-2.6, 2.6], [0.0, 3.6], [0.0, 3.6], [-1.6, 1.6], [-1.6, 1.6], [-2.1, 2.1], [0.0, 1.0]] * 2)


def _state(p):
    return (p.position.tobytes(), p.underflows, p.started_once, p.row, p.deadline, p.extrapolating, p.connected,
            p.last_time)


def _same(a, b, what):
    assert a.tobytes() == b.tobytes(), f"{what}: max |diff| {np.abs(a - b).max():.3g}"


def _stream(rng, n_chunks, period, speed, chunk_rows=5):
    """A random sequence of (time step, action) events: enqueue a chunk now / later, pause, resume, sample."""
    q = rng.uniform(BOUNDS[:, 0] + 0.3, BOUNDS[:, 1] - 0.3)
    q[[6, 13]] = rng.uniform(0, 1, 2)
    events, t, ident = [], 0.0, 0.0
    for k in range(n_chunks):
        steps = rng.normal(0, 0.02, (chunk_rows, 14)).cumsum(0)
        knots = np.clip(q + steps, BOUNDS[:, 0], BOUNDS[:, 1])
        q = knots[-1]
        arms = [(False, False), (True, False), (False, True)][rng.integers(0, 3) if rng.random() < 0.4 else 0]
        ident += 1.0 + rng.random()
        late = rng.random() < 0.3
        events.append(("enqueue", ident, knots, t + (rng.uniform(0, 3) * period if late else 0.0), arms))
        for _ in range(int(rng.integers(chunk_rows - 2, chunk_rows + 3) * period / (1 / 500))):
            t += 1 / 500 * (rng.uniform(0.5, 1.5) if rng.random() < 0.1 else 1.0)
            events.append(("sample", t))
            if rng.random() < 0.01:  # paused: samples hold, a second chunk may queue, resume shifts the clock
                events.append(("pause",))
                for _ in range(3):
                    t += 1 / 500
                    events.append(("sample", t))
                if rng.random() < 0.5:
                    ident += 1.0
                    events.append(("enqueue", ident, np.clip(q + rng.normal(0, 0.02, (chunk_rows, 14)).cumsum(0), BOUNDS[:, 0], BOUNDS[:, 1]), t, (False, False)))
                t += rng.uniform(0, 0.2)
                events.append(("resume", t))
    return events


def _run(cls, events, period, speed, bounds):
    p, out, log = None, [], []
    for e in events:
        try:
            if p is None:
                p = cls(period, bounds, np.clip(e[2][0] + 0.05, bounds[:, 0], bounds[:, 1]), 0.0, speed=speed)
            if e[0] == "enqueue":
                p.enqueue(e[1], e[2], e[3], stationary_arms=np.asarray(e[4], bool))
            elif e[0] == "sample":
                out.append(p.sample(e[1]))
                log.append(_state(p) + (tuple(p.events),))
                p.events.clear()
            elif e[0] == "pause":
                p.pause()
            else:
                p.resume(e[1])
        except ValueError as exc:
            log.append(("error", str(exc)))
    return np.array(out), log


@pytest.mark.parametrize("seed", range(40))
def test_playback_random(seed):
    rng = np.random.default_rng(seed)
    period, speed = 1 / 30 / [1.0, 0.5, 0.8][seed % 3], [1.0, 0.5, 0.8][seed % 3]
    events = _stream(rng, 25, period, speed)
    a, la = _run(ref.LinearChunkPlayback, events, period, speed, BOUNDS)
    b, lb = _run(yamctl.LinearChunkPlayback, events, period, speed, BOUNDS)
    _same(a, b, f"seed {seed} targets")
    assert la == lb, f"seed {seed}: state/event logs differ"


def test_playback_stationary_arms():
    """Compare alternating held arms at varying readiness and sampling times."""
    rng = np.random.default_rng(7)
    bounds = np.array([[-np.pi, np.pi]] * 14)
    bounds[[6, 13]] = [0.0, 1.0]
    events, t = [], 0.0
    start = np.zeros(14)
    for i in range(40):
        stationary = (i % 4 in (0, 1), i % 4 in (0, 2))
        steps = rng.normal(0, 0.02, size=(5, 14))
        steps[:, np.repeat(stationary, 7)] = 0
        knots = np.clip(start + steps.cumsum(axis=0), bounds[:, 0], bounds[:, 1])
        start = knots[-1]
        events.append(("enqueue", float(i + 1), knots, t + (0.05 if rng.random() < 0.2 else 0.0), stationary))
        for _ in range(int(rng.integers(60, 100))):
            t += 1 / 500
            events.append(("sample", t))
    a, la = _run(ref.LinearChunkPlayback, events, 1 / 30, 1.0, bounds)
    b, lb = _run(yamctl.LinearChunkPlayback, events, 1 / 30, 1.0, bounds)
    _same(a, b, "alternating stationary arms")
    assert la == lb


def test_ramp_random():
    rng = np.random.default_rng(0)
    for _ in range(500):
        a, b = rng.uniform(-2, 2, 14), rng.uniform(-2, 2, 14)
        speed, t0 = rng.uniform(0.25, 1.0), rng.uniform(0, 10)
        fo, fn = ref.FixedTargetPlayback(a, b, 1 / 30, speed, t0), yamctl.FixedTargetPlayback(a, b, 1 / 30, speed, t0)
        assert fo.duration == fn.duration
        for now in t0 + np.linspace(-0.1, fo.duration * 1.2, 50):
            (x, fx), (y, fy) = fo.sample(now), fn.sample(now)
            assert fx == fy
            _same(x, y, "ramp")


def test_stationary_cube_kernel():
    """The settle's cube is numpy's (SVML on AVX-512 hosts, libm elsewhere): checked on 6-joint arm slices."""
    rng = np.random.default_rng(3)
    for _ in range(2000):
        x = rng.uniform(0, 1, 6)
        out = np.empty(6)
        yamctl._library().yc_cube(int(_svml()), x.ctypes.data, out.ctypes.data, 6)
        _same(x**3, out, "cube")


def _svml():
    return yamctl._library().yc_svml()


def test_encoder_random():
    eo, en = ref.EefStateEncoder(str(STATION)), yamctl.EefStateEncoder(STATION)
    lo, hi = eo.model.jnt_range[:, 0], eo.model.jnt_range[:, 1]
    rng = np.random.default_rng(0)
    for _ in range(2000):
        q = rng.uniform(-2, 2, 14)
        q[[6, 13]] = rng.uniform(0, 1, 2)
        _same(eo.encode(q), en.encode(q), "proprio")
    del lo, hi


def test_errors_match():
    for args in [(0.0, BOUNDS, np.zeros(14) + 0.5, 0.0), (1 / 30, BOUNDS, np.full(14, np.nan), 0.0)]:
        with pytest.raises(ValueError) as a:
            ref.LinearChunkPlayback(*args)
        with pytest.raises(ValueError) as b:
            yamctl.LinearChunkPlayback(*args)
        assert str(a.value) == str(b.value)
    po, pn = ref.LinearChunkPlayback(1 / 30, BOUNDS, np.full(14, 0.5), 0.0), yamctl.LinearChunkPlayback(1 / 30, BOUNDS, np.full(14, 0.5), 0.0)
    for bad in [(1.0, np.full((5, 14), 9.0), 0.0), (0.0, np.full((5, 14), 0.5), 0.0)]:
        with pytest.raises(ValueError) as a:
            po.enqueue(*bad)
        with pytest.raises(ValueError) as b:
            pn.enqueue(*bad)
        assert str(a.value) == str(b.value)


def test_rest_ramp_is_the_return_to_rest_ramp():
    """Home / Zero Joint (sim and real): the return-to-rest trajectory (>= 3 s, speed 1)."""
    rng, a = np.random.default_rng(0), np.zeros(14)
    for b in [np.full(14, 0.01), *(rng.uniform(BOUNDS[:, 0], BOUNDS[:, 1]) for _ in range(20)), BOUNDS[:, 1]]:
        old, new = yamctl.FixedTargetPlayback(a, b, 3.0, 1.0, 0.0), yamctl.rest_ramp(a, b, 0.0)
        assert new.duration == pytest.approx(old.duration) and new.duration >= 3.0
        assert new.sample(new.duration)[1] and _same(new.sample(new.duration)[0], b, "endpoint") is None
