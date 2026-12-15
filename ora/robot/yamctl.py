"""yamctl: the YAM robot control path in C (yamctl.c), loaded with ctypes. Calls release the GIL and every object owns
its own state, so any number of robots (stations, real arms, RL envs) run in one process and across threads.

- FastIK: VirtualLeaderEefController._track / YamKinematics.plan (~40x mink). The QP goes through the very daqp binary
  mink uses; FK is MuJoCo's arithmetic on the site chain (checked against mj_kinematics/mj_jacSite at init, MuJoCo
  itself is called on any mismatch). An error code returns None and the caller reruns mink, which raises the original
  exception. ulp-level vs mink (summation order).
- LinearChunkPlayback / FixedTargetPlayback: the FOH chunk player and the bounded quintic ramp, one C call per physics
  tick, bitwise the numpy implementation (tests/robot/control_ref.py), including numpy's own cube kernel.
- EefStateEncoder: the 20D float32 proprio, MuJoCo's kinematics on the station model, bitwise mj_forward's.

Built once per source hash with gcc (cached in YAMCTL_BUILD, else .yamctl_build next to this file, else
~/.cache/yamctl).
"""
from __future__ import annotations

import ctypes as C
import glob
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

_SRC = Path(__file__).with_name('yamctl.c')
_MAXV = _MAXB = 16
_D, _I, _P = C.c_double, C.c_int, C.c_void_p
NJ, MAXR, MAXEV = 14, 64, 1024


class _Arm(C.Structure):
    _fields_ = [('m', _P), ('d', _P), ('qpos', _P), ('sxpos', _P), ('sxmat', _P), ('site', _I),
                ('base_q', _D * _MAXV), ('qidx', _I * 6), ('lo', _D * 6), ('hi', _D * 6),
                ('use_mj', _I), ('nb', _I), ('nj', _I), ('ssame', _I), ('bworld', _I * _MAXB), ('bj0', _I * _MAXB),
                ('bjn', _I * _MAXB), ('jtype', _I * _MAXV), ('jqadr', _I * _MAXV), ('jdof', _I * _MAXV),
                ('bpos', (_D * 3) * _MAXB), ('bquat', (_D * 4) * _MAXB), ('jaxis', (_D * 3) * _MAXV),
                ('jpos', (_D * 3) * _MAXV), ('jq0', _D * _MAXV), ('spos', _D * 3), ('squat', _D * 4),
                ('xaxis', (_D * 3) * _MAXV), ('xanchor', (_D * 3) * _MAXV), ('site_xpos', _D * 3), ('site_xmat', _D * 9)]


class _Ctx(C.Structure):
    _fields_ = [('nv', _I), ('arm', _Arm * 2),
                ('nlim', _I), ('lim_idx', _I * _MAXV), ('lim_lo', _D * _MAXV), ('lim_hi', _D * _MAXV), ('lim_gain', _D),
                ('nchk', _I), ('chk_adr', _I * _MAXV), ('chk_lo', _D * _MAXV), ('chk_hi', _D * _MAXV),
                ('fcost', _D * 6), ('fgain', _D), ('flm', _D),
                ('ccost', _D * _MAXV), ('cgain', _D), ('clm', _D), ('acost', _D * _MAXV), ('again', _D), ('alm', _D),
                ('use_acc', _I), ('damping', _D), ('max_eval', _I), ('qp_shortcut', _I), ('origin', (_D * 3) * 2),
                ('kin', _P), ('compos', _P), ('jac', _P), ('m2q', _P), ('qp', _P)]


class _Ramp(C.Structure):
    _fields_ = [('start', _D * NJ), ('target', _D * NJ), ('speed', _D), ('start_time', _D), ('duration', _D)]


class _Stop(C.Structure):
    _fields_ = [('start', _D * 6), ('velocity', _D * 6), ('bounds', (_D * 2) * 6), ('target', _D * 6), ('jd', _D * 6),
                ('start_time', _D), ('duration', _D)]


class _Chunk(C.Structure):
    _fields_ = [('identity', _D), ('ready', _D), ('n', _I), ('arms', _I * 2), ('t', (_D * NJ) * MAXR)]


class _Event(C.Structure):
    _fields_ = [('identity', _D), ('row', _I), ('count', _I), ('time', _D)]


class _Pb(C.Structure):
    _fields_ = [('period', _D), ('speed', _D), ('bounds', (_D * 2) * NJ), ('position', _D * NJ),
                ('nq', _I), ('has_active', _I), ('has_ramp', _I), ('has_deadline', _I), ('has_seg', _I), ('has_rec', _I),
                ('stop_on', _I * 2), ('queue', _Chunk * 2), ('active', _Chunk), ('ramp', _Ramp), ('stops', _Stop * 2),
                ('row', _I), ('extrapolating', _I), ('connected', _I), ('underflows', _I), ('started_once', _I),
                ('paused', _I), ('nev', _I), ('deadline', _D), ('seg_a', _D * NJ), ('seg_b', _D * NJ), ('seg_t', _D),
                ('seg_end', _D), ('last_identity', _D), ('last_time', _D), ('rec_a', _D * NJ), ('rec_b', _D * NJ),
                ('rec_t', _D), ('ev', _Event * MAXEV)]


class _Enc(C.Structure):
    _fields_ = [('m', _P), ('d', _P), ('qpos', _P), ('sxpos', _P * 2), ('sxmat', _P * 2), ('kin', _P),
                ('adr', _I * NJ), ('radr', _I * 2), ('gmax', _D)]


_LIB = None


def _library():
    global _LIB
    if _LIB is not None:
        return _LIB
    src = _SRC.read_bytes()
    flags = ['-O2', '-fPIC', '-shared', '-ffp-contract=off', '-fno-fast-math']
    tag = hashlib.sha256(src + ' '.join(flags).encode()).hexdigest()[:16]
    env = os.environ.get('YAMCTL_BUILD')
    dirs = [Path(env)] if env else [_SRC.with_name('.yamctl_build'), Path.home() / '.cache/yamctl']
    so = next((d / f'yamctl_{tag}.so' for d in dirs if (d / f'yamctl_{tag}.so').exists()), None)
    if so is None:
        build = next((d for d in dirs if os.access(d if d.exists() else d.parent, os.W_OK)), dirs[-1])
        so = build / f'yamctl_{tag}.so'
        build.mkdir(parents=True, exist_ok=True)
        (build / '.gitignore').write_text('*\n')
        fd, tmp = tempfile.mkstemp(suffix='.so', dir=build)
        os.close(fd)
        try:
            out = subprocess.run(['gcc', *flags, '-o', tmp, str(_SRC), '-lm'], capture_output=True, text=True)
            if out.returncode:
                raise RuntimeError(f'yamctl build failed:\n{out.stderr}')
            os.replace(tmp, so)  # atomic: concurrent workers may race the first build
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
    lib = C.CDLL(str(so))
    for name, struct in (('fik_ctx_size', _Ctx), ('yc_pb_size', _Pb), ('yc_enc_size', _Enc)):
        getattr(lib, name).restype = _I
        if getattr(lib, name)() != C.sizeof(struct):
            raise RuntimeError(f'yamctl.c {struct.__name__} layout does not match the ctypes mirror')
    for name, args in (('fik_plan', [_P, _P, _I, _P, _P, _P, _D, _D, _P, _P, _P]), ('fik_track', [_P] * 7),
                       ('fik_fk', [_P, _I, _P, _P]), ('yc_ramp_init', [_P, _P, _P, _D, _D, _D]),
                       ('yc_ramp_sample', [_P, _D, _P]), ('yc_pb_init', [_P, _D, _P, _P, _D, _I, _D]),
                       ('yc_pb_resume', [_P, _D]), ('yc_pb_enqueue', [_P, _D, _P, _I, _D, _I, _I]),
                       ('yc_pb_sample', [_P, _D, _P]), ('yc_pb_gate', [_P, _D]), ('yc_encode', [_P, _P, _P]),
                       ('yc_cube', [_I, _P, _P, _I])):
        f = getattr(lib, name)
        f.restype, f.argtypes = _I, args
    lib.fik_set_trace.argtypes = [_P]
    lib.yc_pb_pause.argtypes = [_P]
    lib.yc_set_svml_pow8.argtypes = [_P]
    lib.yc_use_svml.argtypes = [_I]
    lib.yc_svml.restype = _I
    _select_cube(lib)
    _LIB = lib
    return lib


def _select_cube(lib) -> None:
    """Match numpy's float64 array cube (StationaryTargetPlayback's ``remaining**3``): numpy runs its SVML pow8 kernel
    on AVX-512 hosts and libm pow elsewhere. Probe both against numpy on edge and random values; use the one that
    matches bitwise (else libm: the settle differs from numpy by an ulp)."""
    x = np.concatenate([np.random.default_rng(1).uniform(0, 1, 4096), [0.0, 1.0, 0.5, 1e-300, 1 - 1e-16]])
    ref, got = x ** 3, np.empty_like(x)

    def matches(svml: int) -> bool:
        for k in range(0, len(x), 6):
            n = min(6, len(x) - k)
            if lib.yc_cube(svml, x[k:k + n].ctypes.data, got[k:k + n].ctypes.data, n):
                return False
        return np.array_equal(got, ref)

    if matches(0):
        return
    try:
        from numpy._core import _multiarray_umath as um
    except ImportError:  # numpy 1
        from numpy.core import _multiarray_umath as um
    umath = C.CDLL(um.__file__)
    for name in ('__svml_pow8', '__svml_pow8_ha'):
        fn = getattr(umath, name, None)
        if fn is not None:
            lib.yc_set_svml_pow8(C.cast(fn, _P))
            if matches(1):
                lib.yc_use_svml(1)
                return
    import logging
    logging.getLogger(__name__).warning('yamctl: numpy cube kernel not matched; stationary settle is ulp-level')


def _fn(lib, name: str) -> int:
    return C.cast(getattr(lib, name), _P).value


def _mujoco_lib():
    import mujoco
    libs = sorted(glob.glob(os.path.join(os.path.dirname(mujoco.__file__), 'libmujoco.so*')))
    if not libs:
        raise RuntimeError('libmujoco not found next to the mujoco package')
    return C.CDLL(libs[0])  # already loaded by the import: same handle


def _native_fns() -> dict[str, int]:
    import daqp
    mj, qp = _mujoco_lib(), C.CDLL(daqp.__file__)
    return dict(kin=_fn(mj, 'mj_kinematics'), compos=_fn(mj, 'mj_comPos'), jac=_fn(mj, 'mj_jacSite'),
                m2q=_fn(mj, 'mju_mat2Quat'), qp=_fn(qp, 'daqp_quadprog'))


class FastIK:
    """plan() of YamKinematics for a VirtualLeaderEefController, reading every constant from the controller."""

    def __init__(self, controller) -> None:
        import mujoco
        from importlib.metadata import version
        if (version('mink'), version('daqp')) != ('1.3.0', '0.12.0'):
            raise RuntimeError(f'fast_ik mirrors mink 1.3.0 + daqp 0.12.0, found {version("mink")} + {version("daqp")}')
        lib, ctl = _library(), controller
        self._lib, self._controller = lib, ctl
        ctx = self._ctx = _Ctx()
        self._datas = []
        m0 = ctl.models[0]
        nv = ctx.nv = int(m0.nv)
        if m0.nq != nv or nv > _MAXV or any(t not in (2, 3) for t in m0.jnt_type) or any(m0.jnt_qposadr != m0.jnt_dofadr):
            raise RuntimeError('fast_ik supports hinge/slide-only arm models')
        for arm in range(2):
            model, task = ctl.models[arm], ctl._frame_tasks[arm]
            if model.nv != nv or task.frame_type != 'site':
                raise RuntimeError('fast_ik needs identical site-tracked arm models')
            data = mujoco.MjData(model)
            self._datas.append(data)
            site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, task.frame_name)
            a = ctx.arm[arm]
            a.m, a.d, a.site = model._address, data._address, site
            a.qpos = data.qpos.ctypes.data
            a.sxpos, a.sxmat = data.site_xpos[site].ctypes.data, data.site_xmat[site].ctypes.data
            a.base_q[:nv] = ctl._base_qs[arm]
            a.qidx[:] = [int(i) for i in ctl._qpos_indices[arm]]
            if list(ctl._qpos_indices[arm]) != list(ctl._dof_indices[arm]):
                raise RuntimeError('fast_ik assumes qpos == dof indices')
            a.lo[:], a.hi[:] = ctl._joint_bounds[arm][:, 0], ctl._joint_bounds[arm][:, 1]
            self._chain(model, site, a)
            ctx.origin[arm][:] = ctl._ik_frame_origins[arm]
        tasks = ctl._task_stacks[0]
        frame, cont = tasks[0], tasks[1]
        ctx.fcost[:], ctx.fgain, ctx.flm = frame.cost, frame.gain, frame.lm_damping
        ctx.ccost[:nv], ctx.cgain, ctx.clm = cont.cost, cont.gain, cont.lm_damping
        ctx.use_acc = int(len(tasks) == 3)
        if ctx.use_acc:
            acc = tasks[2]
            ctx.acost[:nv], ctx.again, ctx.alm = acc.cost, acc.gain, acc.lm_damping
        for t in tasks[1:]:
            if t._v_ids is not None:
                raise RuntimeError('fast_ik does not model free joints')
        (limit,) = ctl._limit_stacks[0]
        if len(limit._ball_qposadr) or limit.projection_matrix is None:
            raise RuntimeError('fast_ik expects hinge/slide ConfigurationLimit rows only')
        ctx.nlim = len(limit.indices)
        ctx.lim_idx[:ctx.nlim] = [int(i) for i in limit.indices]
        ctx.lim_lo[:nv], ctx.lim_hi[:nv], ctx.lim_gain = limit.lower, limit.upper, limit.gain
        config = ctl._configurations[0]
        if len(config._limited_ball_jnt_ids):
            raise RuntimeError('fast_ik does not model ball-joint limits')
        ctx.nchk = len(config._limited_qposadr)
        ctx.chk_adr[:ctx.nchk] = [int(i) for i in config._limited_qposadr]
        ctx.chk_lo[:ctx.nchk], ctx.chk_hi[:ctx.nchk] = config._limited_range[:, 0], config._limited_range[:, 1]
        ctx.damping, ctx.max_eval = 1e-12, int(ctl.max_evaluations)  # mink.solve_ik default damping
        ctx.qp_shortcut = int(os.environ.get('OMNI_FAST_IK_QP_SHORTCUT', '1') != '0')
        for k, v in _native_fns().items():
            setattr(ctx, k, v)
        self._ctx_p = C.addressof(ctx)
        self.last_solve = None
        self.fk_max_diff = self._verify_chain(force_mj=os.environ.get('OMNI_FAST_IK_MJ', '0') == '1')

    @staticmethod
    def _chain(model, site: int, a) -> None:
        """Copy the world->site body chain for the analytic FK (mj_kinematics on just those bodies)."""
        chain, b = [], int(model.site_bodyid[site])
        while b:
            chain.append(b)
            b = int(model.body_parentid[b])
        chain.reverse()
        a.use_mj = int(len(chain) > _MAXB or int(model.site_sameframe[site]) not in (0, 1, 3)
                       or any(model.body_mocapid[b] >= 0 for b in chain))
        a.nb, nj = min(len(chain), _MAXB), 0
        for k, b in enumerate(chain[:_MAXB]):
            a.bworld[k] = int(model.body_parentid[b] == 0)
            a.bpos[k][:], a.bquat[k][:] = model.body_pos[b], model.body_quat[b]
            a.bj0[k], a.bjn[k] = nj, int(model.body_jntnum[b])
            for jid in range(int(model.body_jntadr[b]), int(model.body_jntadr[b] + model.body_jntnum[b])):
                a.jtype[nj], a.jqadr[nj], a.jdof[nj] = int(model.jnt_type[jid]), int(model.jnt_qposadr[jid]), int(model.jnt_dofadr[jid])
                a.jaxis[nj][:], a.jpos[nj][:] = model.jnt_axis[jid], model.jnt_pos[jid]
                a.jq0[nj] = model.qpos0[model.jnt_qposadr[jid]]
                nj += 1
        a.nj = nj
        a.spos[:], a.squat[:], a.ssame = model.site_pos[site], model.site_quat[site], int(model.site_sameframe[site])

    def _verify_chain(self, force_mj: bool) -> float:
        """Analytic FK/Jacobian vs MuJoCo on random in-range poses; any mismatch above 1e-12 -> MuJoCo calls."""
        nv, worst = self._ctx.nv, 0.0
        lo, hi = self._controller.models[0].jnt_range.T
        qs = np.random.default_rng(0).uniform(lo, hi, (64, nv))
        for arm in range(2):
            a = self._ctx.arm[arm]
            own = (C.addressof(a) + _Arm.site_xpos.offset, C.addressof(a) + _Arm.site_xmat.offset)
            mj = (self._datas[arm].site_xpos[a.site].ctypes.data, self._datas[arm].site_xmat[a.site].ctypes.data)
            use_mj = bool(a.use_mj) or force_mj
            if not use_mj:
                outs = []
                for flag, (p, m) in ((1, mj), (0, own)):
                    a.use_mj, a.sxpos, a.sxmat = flag, p, m
                    out = np.empty((len(qs), 12 + 6 * nv))
                    for q, row in zip(qs, out):
                        self._lib.fik_fk(self._ctx_p, arm, np.ascontiguousarray(q).ctypes.data, row.ctypes.data)
                    outs.append(out)
                diff = float(np.abs(outs[0] - outs[1]).max())
                worst, use_mj = max(worst, diff), diff > 1e-12
            a.use_mj, (a.sxpos, a.sxmat) = int(use_mj), (mj if use_mj else own)
        return worst

    def track(self, action, anchor, seed, previous=None):
        """One compute_joint_targets row -> (14 targets, (2, 6) diagnostics) or None (see plan)."""
        args = [np.ascontiguousarray(x, dtype=np.float64) for x in (action, anchor, seed)]
        if [x.shape for x in args] != [(20,), (20,), (14,)]:
            return None
        prev = None if previous is None else np.ascontiguousarray(previous, dtype=np.float64)
        if prev is not None and prev.shape != (14,):
            return None
        out, diag = np.empty(14), np.empty((2, 6))
        status = self._lib.fik_track(self._ctx_p, *(x.ctypes.data for x in args), None if prev is None else prev.ctypes.data,
                                     out.ctypes.data, diag.ctypes.data)
        return None if status else (out, diag)

    def plan(self, chunk, anchor, seed, previous, *, position_threshold: float, rotation_threshold: float):
        """Same (rows, stationary) as YamKinematics.plan, or None if the Python path must handle (or raise)."""
        chunk = np.ascontiguousarray(chunk, dtype=np.float64)
        anchor = np.ascontiguousarray(anchor, dtype=np.float64)
        seed = np.ascontiguousarray(seed, dtype=np.float64)
        if chunk.shape != (5, 20) or anchor.shape != (20,) or seed.shape != (14,):
            return None
        prev_p = None
        if previous is not None:
            previous = np.ascontiguousarray(previous, dtype=np.float64)
            if previous.shape != (14,):
                return None
            prev_p = previous.ctypes.data
        rows, diag, stationary = np.empty((5, 14)), np.empty((5, 2, 6)), np.zeros(2, dtype=np.intc)
        status = self._lib.fik_plan(self._ctx_p, chunk.ctypes.data, 5, anchor.ctypes.data, seed.ctypes.data, prev_p,
                                    position_threshold, rotation_threshold, stationary.ctypes.data, rows.ctypes.data,
                                    diag.ctypes.data)
        if status:
            return None
        self.last_solve = [dict(pose_error=float(d[0]), position_error_m=float(d[1]), orientation_error_rad=float(d[2]),
                                evaluations=int(d[3]), converged=bool(d[4])) for d in diag[-1]]
        self.last_diag = diag  # per row/arm, incl. the selected iterate (column 5)
        return list(rows), (bool(stationary[0]), bool(stationary[1]))


# playback ------------------------------------------------------------------------------------------------------------
_ERRORS = {10: 'FOH sampling time must be monotonic', 11: 'FOH chunk identities must increase',
           12: 'FOH requires finite (horizon, 14) joint targets', 13: 'FOH readiness time must be finite',
           14: 'FOH endpoint outside joint limits', 15: 'FOH lookahead queue overflow',
           16: 'stationary_arms must contain two booleans with at most one held arm',
           17: 'Playback speed must be between 0.25 and 1.0', 18: 'Stationary playback state is invalid',
           19: 'FOH event buffer overflow'}


def _check(status: int, what: str | None = None) -> None:
    if status:
        raise ValueError(what or _ERRORS.get(status, f'yamctl error {status}'))


def _f64(x, shape=None) -> np.ndarray:
    a = np.ascontiguousarray(x, dtype=np.float64)
    if shape is not None and a.shape != shape:
        raise ValueError(f'expected shape {shape}, got {a.shape}')
    return a


class FixedTargetPlayback:
    """Quintic joint interpolation with wall-time velocity/acceleration bounds (one fixed endpoint per row)."""

    def __init__(self, start, target, control_dt, speed, start_time):
        self._lib, self._r = _library(), _Ramp()
        a, b = np.asarray(start, np.float64), np.asarray(target, np.float64)
        if a.shape != (NJ,) or b.shape != (NJ,):
            raise ValueError('Playback needs two 14-dimensional absolute joint targets')
        a, b = _f64(a), _f64(b)  # named: a temporary's buffer would be freed before the call reads it
        st = self._lib.yc_ramp_init(C.byref(self._r), a.ctypes.data, b.ctypes.data, float(control_dt),
                                    float(speed), float(start_time))
        _check(st, {12: 'Playback targets must be finite', 10: 'Playback needs positive control_dt and finite start_time'}.get(st))
        self.speed, self.start_time, self.duration = self._r.speed, self._r.start_time, self._r.duration
        self.start, self.target = np.array(self._r.start), np.array(self._r.target)

    def sample(self, now):
        """``(absolute_target, finished)`` at a monotonic time."""
        out = np.empty(NJ)
        st = self._lib.yc_ramp_sample(C.byref(self._r), float(now), out.ctypes.data)
        if st < 0:
            raise ValueError('Playback sample time must be finite')
        return out, bool(st)


# Home and Zero Joint use the same return-to-rest ramp in simulation and on the real station.
# >= 3 s, arm peak 6 rad/s and 30 rad/s^2, grippers 2/s
REST_MIN_S, REST_SPEED = 3.0, 1.0


def rest_ramp(start, target, now) -> FixedTargetPlayback:
    return FixedTargetPlayback(start, target, REST_MIN_S, REST_SPEED, now)


class _Events:
    """The chunk-progress events since the last clear: (identity, row, count, time)."""

    def __init__(self, pb):
        self._pb = pb

    def __iter__(self):
        ev = self._pb.ev
        return iter([(ev[k].identity, ev[k].row, ev[k].count, ev[k].time) for k in range(self._pb.nev)])

    def __len__(self):
        return self._pb.nev

    def __bool__(self):
        return self._pb.nev > 0

    def clear(self):
        self._pb.nev = 0


def _chunk(c):
    return (c.identity, np.ctypeslib.as_array(c.t)[:c.n].copy(), c.ready, np.array(c.arms, bool))


class LinearChunkPlayback:
    """The fixed-time FOH chunk player (seamless successor, one-interval underflow extrapolation, recovery blend,
    stationary-arm holds, pause/resume). sample(now) is one C call; the state lives in a C struct."""

    def __init__(self, period, bounds, start, now, *, recovery=False, speed=1.0):
        self._lib, self._p = _library(), _Pb()
        self._ptr = C.addressof(self._p)
        b, a = np.asarray(bounds, dtype=float), np.asarray(start, dtype=float)
        if b.shape != (NJ, 2):
            raise ValueError('FOH bounds must have ordered shape (14, 2)')
        if a.shape != (NJ,):
            raise ValueError('FOH initial state and time must be finite')
        b, a = _f64(b), _f64(a)  # named: a temporary's buffer would be freed before the call reads it
        st = self._lib.yc_pb_init(self._ptr, float(period), b.ctypes.data, a.ctypes.data, float(now),
                                  int(bool(recovery)), float(speed))
        _check(st, {17: 'FOH speed must be between 0.25 and 1', 10: 'FOH period must be finite and positive',
                    14: 'FOH bounds must have ordered shape (14, 2)', 12: 'FOH initial state and time must be finite'}.get(st))
        self.period, self.speed, self.bounds = self._p.period, self._p.speed, b.copy()
        self.events, self._out = _Events(self._p), np.empty(NJ)

    def pause(self):
        """Freeze at the last sampled command, including an unfinished segment."""
        self._lib.yc_pb_pause(self._ptr)

    def resume(self, now):
        """Shift the playback clock so the first resumed sample is unchanged."""
        _check(self._lib.yc_pb_resume(self._ptr, float(now)), 'FOH resume time must be monotonic')

    def enqueue(self, identity, targets, ready_at, *, stationary_arms=(False, False)):
        t = np.array(targets, dtype=float, copy=True)
        if t.ndim != 2 or t.shape[1] != NJ or len(t) < 2 or len(t) > MAXR:
            raise ValueError('FOH requires finite (horizon, 14) joint targets')
        arms = np.asarray(stationary_arms)
        if arms.shape != (2,) or arms.dtype != np.bool_:
            raise ValueError(_ERRORS[16])
        _check(self._lib.yc_pb_enqueue(self._ptr, float(identity), t.ctypes.data, len(t), float(ready_at),
                                       int(arms[0]), int(arms[1])))

    def sample(self, now):
        _check(self._lib.yc_pb_sample(self._ptr, float(now), self._out.ctypes.data))
        return self._out.copy()

    def gate(self, now) -> int:
        """Lockstep world gate: 0 step, 1 idle, 2 stall (the active chunk's last interval needs a successor)."""
        return self._lib.yc_pb_gate(self._ptr, float(now))

    # read-only views of the C state (same names as the numpy implementation)
    position = property(lambda s: np.array(s._p.position))
    queue = property(lambda s: [_chunk(s._p.queue[k]) for k in range(s._p.nq)])
    active = property(lambda s: _chunk(s._p.active) if s._p.has_active else None)
    deadline = property(lambda s: s._p.deadline if s._p.has_deadline else None)
    row = property(lambda s: s._p.row)
    underflows = property(lambda s: s._p.underflows)
    started_once = property(lambda s: bool(s._p.started_once))
    last_time = property(lambda s: s._p.last_time)
    last_identity = property(lambda s: s._p.last_identity)
    extrapolating = property(lambda s: bool(s._p.extrapolating))
    connected = property(lambda s: bool(s._p.connected))
    paused = property(lambda s: bool(s._p.paused))
    nq = property(lambda s: s._p.nq)
    active_rows = property(lambda s: s._p.active.n if s._p.has_active else 0)
    active_identity = property(lambda s: s._p.active.identity if s._p.has_active else None)


# proprio -------------------------------------------------------------------------------------------------------------
JOINT_NAMES = tuple(name for arm in ('left', 'right') for name in (*[f'{arm}_joint{i}' for i in range(1, 7)], f'{arm}_left_finger'))


class EefStateEncoder:
    """Measured 14 joints (canonical grippers) -> 20D float32 proprio: per arm grasp_site xpos, rot6d = xmat[:, :2].T,
    gripper. The station model's corrected TCP sites, as the simulator and the viewer."""

    def __init__(self, mjcf_path, gripper_ctrl_max=0.0475):
        import mujoco

        self.model = mujoco.MjModel.from_xml_path(str(mjcf_path))
        self.data = mujoco.MjData(self.model)
        lib, e = _library(), _Enc()
        self._lib, self._e = lib, e
        e.m, e.d, e.qpos, e.gmax = self.model._address, self.data._address, self.data.qpos.ctypes.data, gripper_ctrl_max
        e.kin = _fn(_mujoco_lib(), 'mj_kinematics')
        for i, name in enumerate(JOINT_NAMES):
            e.adr[i] = int(self.model.jnt_qposadr[self.model.joint(name).id])
        for k, arm in enumerate(('left', 'right')):
            e.radr[k] = int(self.model.jnt_qposadr[self.model.joint(f'{arm}_right_finger').id])
            site = self.model.site(f'{arm}_grasp_site').id
            e.sxpos[k], e.sxmat[k] = self.data.site_xpos[site].ctypes.data, self.data.site_xmat[site].ctypes.data
        self._ptr = C.addressof(e)

    def encode(self, measured):
        m = np.ascontiguousarray(measured, dtype=np.float64)
        if m.shape != (NJ,) or not np.isfinite(m).all():
            raise ValueError('Expected 14 finite measured joint positions')
        out = np.empty(20, np.float32)
        self._lib.yc_encode(self._ptr, m.ctypes.data, out.ctypes.data)
        return out
