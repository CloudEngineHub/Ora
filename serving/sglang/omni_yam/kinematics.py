from __future__ import annotations
import logging
import os
from pathlib import Path
import numpy as np
GRIPPER_INDICES = (6, 13)
ARM_JOINTS = 6
IK_FRAME_ORIGINS = ((0.2525, 0.31, 0.75), (0.2525, -0.31, 0.75))
STATION_MJCF = 'data/mujoco/yam/yam_station_visual.xml'
ARM_MJCF = 'data/mujoco/yam/assets/i2rt_yam/yam.xml'
STATIONARY_POSITION_M = 0.002
STATIONARY_ROTATION_RAD = float(np.deg2rad(1.0))

def station_files(mount_height_m: float, directory: Path, root: Path | None=None) -> tuple[Path, Path]:
    root = package_root() if root is None else Path(root)
    yam = root / 'data/mujoco/yam'
    arms = (yam / 'yam_mink_minimal.xml').read_text()
    for side, y in (('left_arm', 0.31), ('right_arm', -0.31)):
        old = f'<body name="{side}" pos="0.2525 {y:g} 0.75"'
        if old not in arms:
            raise ValueError(f'unexpected {side} mounting in yam_mink_minimal.xml')
        arms = arms.replace(old, f'<body name="{side}" pos="0.2525 {y:g} {mount_height_m:g}"')
    arms = arms.replace('meshdir="assets"', f'''meshdir="{yam / 'assets'}"''').replace('texturedir="assets"', f'''texturedir="{yam / 'assets'}"''')
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'yam_mink_mounted.xml').write_text(arms)
    station = (yam / 'yam_station_visual.xml').read_text().replace('yam_mink_minimal.xml', 'yam_mink_mounted.xml')
    station_path = directory / 'yam_station_mounted.xml'
    station_path.write_text(station)
    return (station_path, directory / 'yam_mink_mounted.xml')

def package_root() -> Path:
    return Path(__file__).resolve().parent  # the YAM MJCF ships with this package (data/mujoco/yam)

def canonical_from_open_grippers(joints: np.ndarray) -> np.ndarray:
    measured = np.asarray(joints, dtype=np.float64).reshape(-1).copy()
    if measured.shape != (14,):
        raise ValueError(f'expected 14 joint values, got {measured.shape[0]}')
    if not np.isfinite(measured).all():
        raise ValueError('measured joints must be finite')
    measured[list(GRIPPER_INDICES)] = 1.0 - np.clip(measured[list(GRIPPER_INDICES)], 0.0, 1.0)
    return measured

def open_grippers_from_canonical(target: np.ndarray) -> np.ndarray:
    command = np.asarray(target, dtype=np.float64).reshape(-1).copy()
    command[list(GRIPPER_INDICES)] = np.clip(1.0 - command[list(GRIPPER_INDICES)], 0.0, 1.0)
    return command

class YamKinematics:

    def __init__(self, *, control_dt: float=1.0 / 30.0, root: Path | None=None, mount_height_m: float | None=None, station_dir: Path | None=None) -> None:
        import tempfile
        from ora.robot.controllers import EefPoseController, VirtualLeaderEefController
        from ora.robot.yamctl import EefStateEncoder
        root = package_root() if root is None else Path(root)
        station = root / STATION_MJCF
        origins = IK_FRAME_ORIGINS
        if mount_height_m is not None:
            directory = Path(tempfile.mkdtemp(prefix='yam-station-')) if station_dir is None else Path(station_dir)
            station, _ = station_files(mount_height_m, directory, root)
            origins = tuple(((x, y, float(mount_height_m)) for x, y, _ in IK_FRAME_ORIGINS))
        self.station_mjcf = station
        self.ik_frame_origins = origins
        self.encoder = EefStateEncoder(str(station))
        self.controller = VirtualLeaderEefController(model=str(root / ARM_MJCF), arm_joint_names=[f'joint{index}' for index in range(1, 7)] * 2, eef_site_names=['grasp_site', 'grasp_site'], ik_frame_origins=origins, continuity_cost=0.3 / (30.0 * control_dt), acceleration_cost=0.0)
        self._stationary_arm_mask = EefPoseController.stationary_arm_mask
        self._fast, self.mink_fallbacks = None, 0  # fallbacks: chunks the C IK handed back to mink
        if os.environ.get('OMNI_FAST_IK', '1') != '0':  # compiled mirror of the loop below (ora/robot/yamctl.py)
            try:
                from ora.robot.yamctl import FastIK
                self._fast = FastIK(self.controller)
            except Exception as error:  # e.g. no gcc: keep serving on the Python solver
                logging.getLogger(__name__).warning('OMNI_FAST_IK unavailable, using mink: %s', error)

    def encode(self, measured: np.ndarray) -> np.ndarray:
        return self.encoder.encode(np.asarray(measured, dtype=np.float64))

    def reset(self) -> None:
        self.controller.reset_motion_history()

    def plan(self, chunk: np.ndarray, anchor: np.ndarray, seed: np.ndarray, previous: np.ndarray | None) -> tuple[list[np.ndarray], tuple[bool, bool]]:
        if self._fast is not None:
            out = self._fast.plan(chunk, anchor, seed, previous, position_threshold=STATIONARY_POSITION_M, rotation_threshold=STATIONARY_ROTATION_RAD)
            if out is not None:
                self.controller.last_solve = self._fast.last_solve
                return out
            self.mink_fallbacks += 1
        return self.plan_mink(chunk, anchor, seed, previous)  # also raises the original errors for invalid input

    def plan_mink(self, chunk: np.ndarray, anchor: np.ndarray, seed: np.ndarray, previous: np.ndarray | None) -> tuple[list[np.ndarray], tuple[bool, bool]]:
        chunk = np.asarray(chunk, dtype=np.float64)
        anchor = np.asarray(anchor, dtype=np.float64)
        stationary = self._stationary_arm_mask(chunk, position_threshold=STATIONARY_POSITION_M, rotation_threshold=STATIONARY_ROTATION_RAD)
        rows: list[np.ndarray] = []
        seed = np.asarray(seed, dtype=np.float64).copy()
        for action in chunk:
            target = self.controller.compute_joint_targets(seed, action, anchor, previous_seed_state=previous)
            rows.append(np.asarray(target, dtype=np.float64).copy())
            previous, seed = (seed, rows[-1].copy())
        return (rows, (bool(stationary[0]), bool(stationary[1])))


_KIN = None


def _kin_init(kwargs) -> None:
    import os
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    global _KIN
    _KIN = YamKinematics(**kwargs)


def _kin_call(name, *args):
    return getattr(_KIN, name)(*args)


class ProcessKinematics:
    """One robot's YamKinematics in its own process: the ~35 ms mink IK per chunk (OMNI_FAST_IK=0) runs outside the server's GIL,
    so concurrent robots plan in parallel instead of serializing. Same interface/state semantics as YamKinematics."""

    def __init__(self, **kwargs) -> None:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        self._local = YamKinematics(**kwargs)  # encode is stateless and 0.1 ms: keep it in-process
        self.station_mjcf, self.ik_frame_origins = self._local.station_mjcf, self._local.ik_frame_origins
        self._pool = ProcessPoolExecutor(1, mp_context=mp.get_context("spawn"), initializer=_kin_init, initargs=(kwargs,))
        self._ready = self._pool.submit(_kin_call, "reset")  # all robots' workers start in parallel

    def encode(self, measured):
        return self._local.encode(measured)

    def reset(self) -> None:
        self._pool.submit(_kin_call, "reset").result()

    def plan(self, chunk, anchor, seed, previous):
        return self._pool.submit(_kin_call, "plan", chunk, anchor, seed, previous).result()
