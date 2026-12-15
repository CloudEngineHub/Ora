"""Parity + timing of the compiled IK (ora/robot/yamctl.py) against the mink path (YamKinematics.plan_mink).

pytest serving/sglang/omni_yam/tests/test_fast_ik.py      # parity asserts
python serving/sglang/omni_yam/tests/test_fast_ik.py      # parity + timing report
Needs mujoco/mink/daqp on the path (YAM_DEPS, default the NFS deps-yam).

1e-9 cannot hold everywhere: _track keeps the lowest-objective iterate, and once an arm has converged consecutive
iterates (up to ~1e-8 apart, the velocity break) have objectives equal to the last few ulps, so any roundoff decides
the pick. mink itself flips these under another OpenBLAS kernel (OPENBLAS_CORETYPE=Haswell moves its output by up to
6e-8). check_row therefore proves each larger diff is such a tie: identical trajectories, roundoff-explained pick.
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
_SG = Path(__file__).resolve().parents[2]
_REPO = _SG.parents[1]
for _p in (_SG, _REPO,
           os.environ.get('YAM_DEPS', str(_SG / 'deps'))):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from omni_yam.kinematics import YamKinematics  # noqa: E402

TOL = 1e-9
_K = None


def kin() -> YamKinematics:
    global _K
    if _K is None:
        _K = YamKinematics()
        assert _K._fast is not None, 'fast IK failed to initialize'
    return _K


class Arms:
    """Controller-frame FK of both arms, to build reachable Rot6D targets relative to an anchor."""

    def __init__(self, k: YamKinematics):
        c = k.controller
        self.models, self.datas = c.models, [mujoco.MjData(m) for m in c.models]
        self.site = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, n) for m, n in zip(c.models, c.eef_site_names)]
        self.qidx, self.origins, self.bounds = c._qpos_indices, c._ik_frame_origins, c._joint_bounds
        self.rot6d = c._rot6d_to_matrix

    def pose(self, arm, q6):
        d = self.datas[arm]
        d.qpos[:] = 0
        d.qpos[self.qidx[arm]] = q6
        mujoco.mj_kinematics(self.models[arm], d)
        return d.site_xmat[self.site[arm]].reshape(3, 3).copy(), d.site_xpos[self.site[arm]].copy()

    def row(self, q14, anchor, grippers=(0.5, 0.5), offset=None, spin=None):
        """Action row whose goal is FK(q14) (+ optional translation offset / extra rotation about z)."""
        row = np.zeros(20)
        for arm in range(2):
            o = 10 * arm
            R, t = self.pose(arm, q14[7 * arm:7 * arm + 6])
            if spin is not None:
                c, s = np.cos(spin[arm]), np.sin(spin[arm])
                R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ R
            if offset is not None:
                t = t + offset[arm]
            D = R @ self.rot6d(anchor[o + 3:o + 9], 'anchor').T
            row[o:o + 3] = t + self.origins[arm] - anchor[o:o + 3]
            row[o + 3:o + 9] = np.r_[D[:, 0], D[:, 1]]
            row[o + 9] = grippers[arm]
        return row


def random_q(rng, margin=0.15):
    b = kin().controller._joint_bounds
    q = np.zeros(14)
    for arm in range(2):
        lo, hi = b[arm][:, 0] + margin, b[arm][:, 1] - margin
        q[7 * arm:7 * arm + 6] = rng.uniform(lo, hi)
        q[7 * arm + 6] = rng.uniform(0, 1)
    return q


def episode(rng, kind, chunks=6):
    """Yield (chunk, anchor, seed, previous) like act_server: seed/previous = last two planned rows."""
    k, arms = kin(), Arms(kin())
    b = k.controller._joint_bounds
    q = random_q(rng)
    if kind == 'limits':  # park a few joints right at / just inside their bounds
        for arm in range(2):
            for j in rng.choice(6, 3, replace=False):
                q[7 * arm + j] = b[arm][j, rng.integers(2)] + rng.choice([0.0, 1e-9, -1e-7, 1e-4]) * rng.choice([-1, 1])
                q[7 * arm + j] = np.clip(q[7 * arm + j], *b[arm][j])
    seed, previous, measured = q.copy(), None, q.copy()
    step = {'walk': 0.02, 'fast': 0.15, 'limits': 0.05, 'far': 0.02, 'stationary': 0.02, 'still': 0.0}[kind]
    for _ in range(chunks):
        anchor = k.encode(measured).astype(np.float32).astype(np.float64)
        grip = rng.uniform(0, 1, (5, 2))
        grip[rng.random((5, 2)) < 0.2] = rng.choice([0.0, 1.0])
        rows, target = [], measured.copy()
        for r in range(5):
            target = target + rng.normal(0, step, 14)
            if kind == 'limits':  # push past the bounds
                for arm in range(2):
                    target[7 * arm:7 * arm + 6] += 0.1 * np.sign(target[7 * arm:7 * arm + 6] - b[arm].mean(1))
            off = spin = None
            if kind == 'far':
                off = rng.normal(0, 0.6, (2, 3))
                spin = rng.uniform(-np.pi, np.pi, 2)
            rows.append(arms.row(target, anchor, grip[r], off, spin))
        chunk = np.array(rows)
        if kind == 'stationary':  # one arm holds the anchor exactly
            arm = rng.integers(2)
            chunk[:, 10 * arm:10 * arm + 9] = np.r_[0, 0, 0, 1, 0, 0, 0, 1, 0]
        if kind == 'still':
            chunk[:, :9] = chunk[0, :9]
            chunk[:, 10:19] = chunk[0, 10:19]
        yield chunk.astype(np.float32) if rng.random() < 0.5 else chunk, anchor, seed, previous
        planned, _ = k.plan_mink(chunk, anchor, seed, previous)
        seed, previous = planned[-1].copy(), planned[-2].copy()
        measured = planned[2] + np.r_[rng.normal(0, 1e-3, 6), 0, rng.normal(0, 1e-3, 6), 0]
        measured[[6, 13]] = rng.uniform(0, 1, 2)


def replica(ctl, seed, action, anchor, previous):
    """VirtualLeaderEefController.compute_joint_targets/_track, unchanged math, recording every iterate and cost.
    Asserted bitwise equal to the controller below, so it can explain any fast-vs-mink difference."""
    import mink
    goals = []
    for arm in range(2):
        o = 10 * arm
        D, A = ctl._rot6d_to_matrix(action[o + 3:o + 9], 'action'), ctl._rot6d_to_matrix(anchor[o + 3:o + 9], 'anchor_state')
        goals.append(mink.SE3.from_rotation_and_translation(
            rotation=mink.SO3.from_matrix(D @ A), translation=anchor[o:o + 3] + action[o:o + 3] - ctl._ik_frame_origins[arm]))
    targets, arms = seed.copy(), []
    for arm, sl in enumerate(ctl.ARM_STATE_SLICES):
        config, idx, b = ctl._configurations[arm], ctl._qpos_indices[arm], ctl._joint_bounds[arm]
        ctl._frame_tasks[arm].set_target(goals[arm])
        q0 = np.clip(seed[sl], b[:, 0], b[:, 1])
        prev = q0 if previous is None else np.clip(previous[sl], b[:, 0], b[:, 1])
        whole = ctl._base_qs[arm].copy(); whole[idx] = q0; config.update(whole)
        ctl._continuity_tasks[arm].set_target(whole)
        acc = whole.copy(); acc[idx] = 2 * q0 - prev; ctl._acceleration_tasks[arm].set_target(acc)
        tasks = ctl._task_stacks[arm]
        best_q, best_cost, best_i = config.q.copy(), ctl._objective(config, tasks), 0
        iterates, costs = [config.q[idx].copy()], [best_cost]
        for ev in range(1, ctl.max_evaluations + 1):
            v = mink.solve_ik(config, tasks, dt=1.0, solver='daqp', limits=ctl._limit_stacks[arm], safety_break=True)
            config.integrate_inplace(v, dt=1.0)
            config.check_limits(safety_break=True)
            whole = config.q.copy(); whole[idx] = np.clip(whole[idx], b[:, 0], b[:, 1]); config.update(whole)
            cost = ctl._objective(config, tasks)
            iterates.append(config.q[idx].copy()); costs.append(cost)
            if cost < best_cost:
                best_q, best_cost, best_i = config.q.copy(), cost, ev
            if np.linalg.norm(v[ctl._dof_indices[arm]]) <= 1e-8:
                break
        targets[sl] = best_q[idx]
        arms.append(dict(evals=ev, best=best_i, iterates=iterates, costs=costs))
    targets[[6, 13]] = action[[9, 19]]
    return targets, arms


NOISE = dict(cost=0.0, iterate=0.0)  # worst fast-vs-mink residual-norm / iterate discrepancy seen


def check_row(ctl, fast, action, anchor, seed, previous):
    """One row on identical inputs. Returns per-arm (|diff|, is_tie). Every iterate must match mink to TOL and every
    objective to 1e-14 in residual-norm units; a final diff above TOL must then be a best-cost tie that the cost roundoff explains:
    mink's own costs of the two candidate iterates differ by less than the fast-vs-mink evaluation discrepancy."""
    import ctypes
    action, anchor, seed = (np.asarray(x, np.float64) for x in (action, anchor, seed))
    ref = ctl.compute_joint_targets(seed, action, anchor, previous_seed_state=previous)
    ref_diag = [dict(d) for d in ctl.last_solve]
    rep, arms = replica(ctl, seed, action, anchor, previous)
    assert np.array_equal(rep, ref), 'replica drifted from the controller'
    trace = np.zeros((2, 25, 7))
    fast._lib.fik_set_trace(ctypes.c_void_p(trace.ctypes.data))
    try:
        out, fd = fast.track(action, anchor, seed, previous)
    finally:
        fast._lib.fik_set_trace(None)
    assert out[6] == ref[6] and out[13] == ref[13]  # gripper passthrough
    res = []
    for arm, sl in enumerate(ctl.ARM_STATE_SLICES):
        a, f, tr = arms[arm], fd[arm], trace[arm]
        assert int(f[3]) == a['evals'] == ref_diag[arm]['evaluations'] and bool(f[4]) == ref_diag[arm]['converged']
        cr, cf = np.array(a['costs']), tr[:a['evals'] + 1, 6]
        dq = max(float(np.abs(np.array(a['iterates']) - tr[:a['evals'] + 1, :6]).max()), 0.0)
        # cost = |r|^2, so a residual roundoff dr moves it by ~2|r| dr: compare in residual units
        dc = float((np.abs(cf - cr) / (2 * np.sqrt(cr) + 1e-300)).max())
        NOISE['cost'], NOISE['iterate'] = max(NOISE['cost'], dc), max(NOISE['iterate'], dq)
        assert dq <= TOL and dc <= 1e-14, f'trajectories diverged: iterate {dq:.3g}, residual {dc:.3g}'
        d = float(np.abs(out[sl] - ref[sl]).max())
        fb, rb = int(f[5]), a['best']
        tie = fb != rb
        assert np.abs(tr[fb, :6] - out[sl]).max() == 0.0
        if tie:
            assert cr[fb] - cr[rb] <= abs(cf[fb] - cr[fb]) + abs(cf[rb] - cr[rb]), f'not a roundoff tie: {fb} vs {rb} {cr[fb]!r} {cr[rb]!r}'
        else:
            assert d <= TOL
            for key, j in (('pose_error', 0), ('position_error_m', 1), ('orientation_error_rad', 2)):
                assert abs(ref_diag[arm][key] - f[j]) <= TOL
        res.append((d, tie))
    return res


def compare_chunk(chunk, anchor, seed, previous):
    """Whole plan() (stationary flags, grippers, chained rows) plus every row isolated on mink's own inputs."""
    k = kin()
    ref, ref_st = k.plan_mink(chunk, anchor, seed, previous)
    rows, st = k.plan(chunk, anchor, seed, previous)
    assert st == ref_st
    assert np.array_equal(np.array(rows)[:, [6, 13]], np.asarray(chunk, np.float64)[:, [9, 19]])
    chunk_diff = float(np.abs(np.array(rows) - np.array(ref)).max())
    per_arm, s, p = [], np.asarray(seed, np.float64), previous
    for r in range(5):
        per_arm += check_row(k.controller, k._fast, np.asarray(chunk, np.float64)[r], anchor, s, p)
        p, s = s, ref[r].copy()
    return chunk_diff, per_arm, ref_st


KINDS = ('walk', 'fast', 'limits', 'far', 'stationary', 'still')


def run_parity(episodes=12, seed=0):
    rng, stats = np.random.default_rng(seed), {}
    for kind in KINDS:
        st = stats[kind] = dict(chunks=0, solves=0, ties=0, exact_max=0.0, tie_max=0.0, chunk_max=0.0, flags=set())
        for _ in range(episodes):
            for args in episode(rng, kind):
                cd, per_arm, flags = compare_chunk(*args)
                st['chunks'] += 1; st['chunk_max'] = max(st['chunk_max'], cd); st['flags'].add(flags)
                for d, tie in per_arm:
                    st['solves'] += 1; st['ties'] += tie
                    key = 'tie_max' if tie else 'exact_max'
                    st[key] = max(st[key], d)
    return stats


@pytest.mark.parametrize('kind', KINDS)
def test_parity(kind):
    rng = np.random.default_rng(KINDS.index(kind))
    for _ in range(4):
        for args in episode(rng, kind):
            chunk_diff, _, _ = compare_chunk(*args)  # per-row asserts inside
            assert chunk_diff <= 1e-6, f'{kind}: chained chunk |diff| {chunk_diff:.3g} rad'


def test_acceleration_cost():
    """The acceleration PostureTask (cost > 0) is mirrored too."""
    from ora.robot.controllers import VirtualLeaderEefController
    from ora.robot.yamctl import FastIK
    from omni_yam.kinematics import ARM_MJCF, package_root
    c = VirtualLeaderEefController(model=str(package_root() / ARM_MJCF), arm_joint_names=[f'joint{i}' for i in range(1, 7)] * 2,
                                   eef_site_names=['grasp_site'] * 2, ik_frame_origins=kin().ik_frame_origins,
                                   continuity_cost=0.3, acceleration_cost=0.2)
    fast, rng = FastIK(c), np.random.default_rng(3)
    for args in episode(rng, 'walk', chunks=4):
        chunk, anchor, seed, previous = (np.asarray(a, np.float64) if a is not None else None for a in args)
        s, p = seed, previous
        for action in chunk:  # previous matters here: acceleration target 2 q0 - previous
            check_row(c, fast, action, anchor, s, p)
            p, s = s, c.compute_joint_targets(s, action, anchor, previous_seed_state=p).copy()


def test_invalid_inputs_raise_like_mink():
    k, rng = kin(), np.random.default_rng(1)
    chunk, anchor, seed, previous = next(episode(rng, 'walk'))
    chunk = np.asarray(chunk, np.float64)
    bad = []
    c = chunk.copy(); c[2, 9] = 1.5; bad.append((c, anchor, seed))           # gripper out of range
    c = chunk.copy(); c[1, 4] = np.nan; bad.append((c, anchor, seed))        # nonfinite action
    c = chunk.copy(); c[3, 3:9] = 0; bad.append((c, anchor, seed))           # degenerate Rot6D
    a = anchor.copy(); a[13:19] = 0; bad.append((chunk, a, seed))            # degenerate anchor
    s = seed.copy(); s[0] = np.inf; bad.append((chunk, anchor, s))           # nonfinite seed
    bad.append((chunk[:4], anchor, seed))                                    # wrong chunk length
    for c, a, s in bad:
        with pytest.raises(ValueError) as ref:
            k.plan_mink(c, a, s, None)
        assert k._fast.plan(c, a, s, None, position_threshold=0.002, rotation_threshold=0.0175) is None
        with pytest.raises(ValueError) as got:
            k.plan(c, a, s, None)
        assert str(got.value) == str(ref.value)


def test_env_switch(monkeypatch):
    monkeypatch.setenv('OMNI_FAST_IK', '0')
    assert YamKinematics()._fast is None


def _timing():
    import shutil
    import threading
    from ora.robot import yamctl as fast_ik
    k, rng = kin(), np.random.default_rng(7)
    # first use in a fresh process: gcc build into an empty dir, then a process that finds the cached .so
    import subprocess
    build = Path(fast_ik.__file__).with_name('.yamctl_build') / f'cold-{os.getpid()}'
    probe = ('import time; t = time.perf_counter(); from ora.robot import yamctl as fast_ik; fast_ik._library(); b = time.perf_counter() - t; '
             'from omni_yam.kinematics import YamKinematics; k = YamKinematics(); t = time.perf_counter(); fast_ik.FastIK(k.controller); '
             'print(b * 1e3, (time.perf_counter() - t) * 1e3)')
    times = []
    for _ in range(2):
        out = subprocess.run([sys.executable, '-c', probe], env={**os.environ, 'YAMCTL_BUILD': str(build),
                             'PYTHONPATH': os.pathsep.join(sys.path)}, capture_output=True, text=True, check=True)
        times.append([float(x) for x in out.stdout.split()[-2:]])
    shutil.rmtree(build)
    print(f'first use: gcc build + load {times[0][0]:.0f} ms (once per source hash, cached on NFS), cached load {times[1][0]:.1f} ms; '
          f'FastIK(controller) {times[1][1]:.1f} ms; no JIT warm-up: the first plan() runs at full speed')

    def bench(gen, n):
        ts_fast, ts_ref = [], []
        for chunk, anchor, seed, previous in gen(n):
            t = time.perf_counter(); k.plan(chunk, anchor, seed, previous); ts_fast.append(time.perf_counter() - t)
            if len(ts_ref) < 40:
                t = time.perf_counter(); k.plan_mink(chunk, anchor, seed, previous); ts_ref.append(time.perf_counter() - t)
        f = np.array(ts_fast) * 1e3
        return np.median(f), np.percentile(f, 99), f.max(), np.median(ts_ref) * 1e3

    def realistic(n):
        out = []
        while len(out) < n:
            out += list(episode(rng, KINDS[len(out) % 4]))
        return out[:n]

    def ikbench(n):  # /tmp/ikbench.py: noise around the encoded state of a fixed pose, chained seed
        q = np.zeros(14); q[[2, 9]] = np.deg2rad(20); q[[3, 10]] = np.deg2rad(-20)
        st = k.encode(q).astype(np.float32).astype(np.float64)
        seed, prev, out = q.copy(), None, []
        for _ in range(n):
            c = np.repeat(st[None], 5, 0) + rng.normal(0, 0.003, (5, 20)); c[:, [9, 19]] = np.clip(c[:, [9, 19]], 0, 1)
            out.append((c, st, seed, prev))
            rows, _ = k.plan(c, st, seed, prev); prev, seed = seed, rows[-1]
        return out

    for name, gen in (('realistic', realistic), ('ikbench', ikbench)):
        p50, p99, mx, ref = bench(gen, 600)
        print(f'{name:9s}: fast p50 {p50:.3f} ms  p99 {p99:.3f} ms  max {mx:.3f} ms | mink p50 {ref:.1f} ms ({ref / p50:.0f}x)')

    # GIL-free: N threads, one YamKinematics each (asyncio.to_thread in act_server / shard workers)
    data = ikbench(200)
    for n in (1, 4, 8):
        ks = [YamKinematics() for _ in range(n)]

        def work(kk):
            for args in data:
                kk.plan(*args)
        th = [threading.Thread(target=work, args=(kk,)) for kk in ks]
        t = time.perf_counter()
        for x in th:
            x.start()
        for x in th:
            x.join()
        dt = time.perf_counter() - t
        print(f'{n} threads: {n * len(data) / dt:.0f} chunks/s total ({dt / len(data) * 1e3:.2f} ms per chunk per thread)')


if __name__ == '__main__':
    stats = run_parity()
    for kind, s in stats.items():
        print(f"{kind:10s}: {s['chunks']} chunks, {s['solves']} arm-solves: {s['solves'] - s['ties']} identical "
              f"(same iterate selected, max {s['exact_max']:.2g}), {s['ties']} best-cost roundoff ties (max {s['tie_max']:.2g}); "
              f"chained plan() max |diff| {s['chunk_max']:.2g}; stationary flags {sorted(s['flags'])}")
    print(f"every iterate before selection: max |dq| {NOISE['iterate']:.2g} rad, objective roundoff {NOISE['cost']:.2g} (residual units)")
    _timing()
