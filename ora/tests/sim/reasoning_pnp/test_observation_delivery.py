"""Paced reasoning cues must reach the model before the native task advances."""

import os

import numpy as np
import pytest


@pytest.mark.reasoning_pnp_validation
@pytest.mark.skipif(os.environ.get("MUJOCO_GL") != "egl", reason="Requires headless EGL camera rendering")
def test_station_delivers_all_visual_cues_before_manipulation(monkeypatch):
    pytest.importorskip("abc_sim")
    monkeypatch.setenv("ABC_PREFETCH", "0")
    monkeypatch.setenv("ABC_MJB_CACHE", "0")
    from ora.playground.stations.abc_da import DaAbcStation
    from ora.sim.abc.tasks.reasoning_pnp.puzzles.runtime import ACTIVE, PHASE, PREVIEW, PREVIEW_ACK

    station = DaAbcStation("reasoning_pnp_observe_then_place", 0, "abc_crank", view=False, sim_clock="lockstep")
    try:
        data = station.env.data
        station.capture_view()
        assert station.observation_token is None
        assert data.userdata[PHASE] == PREVIEW
        assert data.userdata[PREVIEW_ACK] == 0

        observed = []
        hold = np.zeros((5, 20))
        hold[:, [3, 7, 13, 17]] = 1  # identity rotation for each arm
        for _ in range(60):
            capture = station.capture()
            token = station.observation_token
            if token is not None and (not observed or token[1] != observed[-1]):
                observed.append(token[1])
            hold[:, [9, 19]] = capture["state"][[9, 19]]
            station.submit(hold, lookahead=False).done.result(timeout=15)
            if data.userdata[PHASE] == ACTIVE:
                break
        assert observed == [0, 1, 2, 3, 4]
        assert data.userdata[PHASE] == ACTIVE
    finally:
        station.close()
