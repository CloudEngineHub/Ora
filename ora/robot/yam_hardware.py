"""Real YAM arms and RealSense cameras for the playground station.

Canonical joints are 14 = (6 arm + gripper) x 2 with grippers 1 = closed; i2rt reports 1 = open (flipped here).
i2rt, pyrealsense2, cv2 and python-can are imported lazily (envs/yam-hardware)."""

from __future__ import annotations

import dataclasses
import fcntl
import logging
import os
import threading
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ora.robot import gripper_mode as gm
from ora.robot.cameras import resize_camera_rgb

GRIPPERS = [6, 13]
ARM_INDICES = np.array([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12])
JOINT_NAMES = tuple([f"left_joint{i}" for i in range(1, 7)] + ["left_gripper"] +
                    [f"right_joint{i}" for i in range(1, 7)] + ["right_gripper"])
log = logging.getLogger("yam_hardware")


@dataclass(frozen=True)
class Rig:
    """Rig camera settings, planner and gains. with_devices() reads the station's device serials from playground.env."""
    shapes: tuple  # model frames (h, w): head, left wrist, right wrist
    capture: tuple = (640, 480, 30)  # RealSense width, height, fps
    top_alignment: str = "center"  # head crop to the frame aspect: "top" keeps rows from 0
    head_capture: tuple | None = None  # head (width, height) when it differs from capture
    head_center_crop: bool = False  # head: center crop to its frame size instead of resizing
    station_mjcf: str = "data/mujoco/yam/yam_station_visual.xml"  # omni_yam data: proprio FK model
    ik_frame_origins: tuple = ((0.2525, 0.31, 0.75), (0.2525, -0.31, 0.75))
    continuity: float = 0.3  # VirtualLeaderEefController continuity_cost * (30 * control_dt)
    kp: tuple = (80, 80, 80, 10, 10, 10, 20)
    kd: tuple = (5, 5, 5, 1.5, 1.5, 1.5, 0.5)
    gripper_modes: bool = False  # support MIT and FORCE_POS drive control
    camera_serials: tuple = ()  # head, left wrist, right wrist (with_devices)
    can_serials: tuple = ()  # left arm, right arm (with_devices)
    camera_exposures_us: tuple = (None, None, None)  # per camera: fixed exposure (µs), None = auto (with_devices)


RIGS = {
    # The YAM head camera uses rows 0:400 for its 320x512 output.
    "yam": Rig(((320, 512), (200, 320), (200, 320)), top_alignment="top"),
    # The YAM box uses D405 modules and its own arm-base transforms.
    "yam_box": Rig(((720, 1280),) * 3, capture=(1280, 720, 30), head_capture=(1280, 720), head_center_crop=True,
                   station_mjcf="data/mujoco/yam/yam_box_visual.xml",
                   ik_frame_origins=((0.2525, 0.31, 0.780), (0.2525, -0.31, 0.780)), continuity=0.2, gripper_modes=True),
}

CAMERA_ROLES, CAN_ROLES = ("top", "left", "right"), ("left", "right")  # head + wrists, arms
CAMERA_KEYS = {r: f"YAM_CAMERA_{r.upper()}" for r in CAMERA_ROLES}  # playground.env: RealSense serials
CAN_KEYS = {r: f"YAM_CAN_{r.upper()}" for r in CAN_ROLES}  # ... CAN adapter USB serials
EXPOSURE_KEYS = {r: f"YAM_EXPOSURE_{r.upper()}_US" for r in CAMERA_ROLES}  # ... a camera's fixed exposure (µs), unset = auto


def env_path() -> Path:
    """The station's gitignored playground.env (PLAYGROUND_ENV selects another): every station has its own devices."""
    return Path(os.environ.get("PLAYGROUND_ENV") or Path(__file__).resolve().parents[2] / "playground.env")


def read_env(path=None) -> dict:
    """KEY=VALUE lines of playground.env (quotes stripped, comments skipped); {} without the file."""
    path, out = Path(path or env_path()), {}
    for line in path.read_text().splitlines() if path.exists() else ():
        key, sep, value = line.strip().partition("=")
        if sep and key and not key.startswith("#"):
            out[key.removeprefix("export ").strip()] = value.split(" #")[0].strip().strip("'\"")
    return out


def read_devices(path=None) -> dict:
    """{"cameras": {role: serial}, "cans": {role: serial}, "exposures_us": {role: µs}} from the environment, else
    playground.env (ora.robot.devices writes it), checked."""
    env = {**read_env(path), **{k: v for k, v in os.environ.items() if k.startswith("YAM_")}}
    d = {"cameras": {r: env.get(k, "") for r, k in CAMERA_KEYS.items()}, "cans": {r: env.get(k, "") for r, k in CAN_KEYS.items()}}
    for key in ("cameras", "cans"):
        got = list(d[key].values())
        if not all(got) or len(set(got)) != len(got):
            raise RuntimeError(f"{path or env_path()}: this station's {key} are not all set ({d[key]}): pick its 2 CAN adapters and 3 "
                               "cameras with scripts/playground_setup.sh --real (or envs/yam-hardware/.venv/bin/python -m ora.robot.devices)")
    d["exposures_us"] = {}
    for r, k in EXPOSURE_KEYS.items():
        if env.get(k):
            if not env[k].isdigit() or not 1 <= int(env[k]) <= 165000:
                raise RuntimeError(f"{k}={env[k]}: a fixed exposure is 1-165000 µs (unset = auto)")
            d["exposures_us"][r] = int(env[k])
    return d


def with_devices(rig: Rig, path=None) -> Rig:
    """The rig with this station's serials and exposures (read_devices)."""
    d = read_devices(path)
    return dataclasses.replace(rig, camera_serials=tuple(d["cameras"][r] for r in CAMERA_ROLES),
                               can_serials=tuple(d["cans"][r] for r in CAN_ROLES),
                               camera_exposures_us=tuple(d["exposures_us"].get(r) for r in CAMERA_ROLES))


def resolve_can_serial(serial):
    """The CAN interface of a USB adapter serial, independent of kernel enumeration order."""
    matches = []
    for interface in Path("/sys/class/net").glob("can*"):
        device = (interface / "device").resolve()
        for parent in (device, *device.parents):
            identity = parent / "serial"
            if identity.exists() and identity.read_text().strip() == serial:
                matches.append(interface.name)
                break
    if len(matches) != 1:
        raise RuntimeError(f"Expected one CAN adapter with serial {serial}, found {matches}")
    return matches[0]


def center_crop_camera_rgb(image, size):
    h, w = image.shape[:2]
    oh, ow = size
    if oh > h or ow > w:
        raise ValueError(f"Center crop {size} exceeds capture dimensions {(h, w)}")
    y, x = (h - oh) // 2, (w - ow) // 2
    return np.ascontiguousarray(image[y : y + oh, x : x + ow])


class CanBusLock:
    """flock per CAN interface: two controllers on one bus fight over setpoints. Same lock files as the reference controller,
    so a playground station and a running reference controller exclude each other."""

    def __init__(self, *interfaces):
        self.interfaces, self.handles = interfaces, []

    def acquire(self):
        try:
            for interface in self.interfaces:
                path = Path(os.environ.get("XDG_RUNTIME_DIR") or "/tmp") / f"deploy_anything.canbus.{interface}.lock"
                handle = open(path, "a+")  # noqa: SIM115 - held for the process lifetime
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    handle.seek(0)
                    holder = handle.read().strip() or "(unknown process)"
                    handle.close()
                    raise RuntimeError(f"another process already drives {interface}: {holder}") from None
                handle.seek(0)
                handle.truncate()
                handle.write(f"pid {os.getpid()}: {' '.join(Path(f'/proc/{os.getpid()}/cmdline').read_bytes().decode(errors='replace').split(chr(0))).strip()}")
                handle.flush()
                self.handles.append(handle)
        except Exception:
            self.release()
            raise

    def release(self):
        while self.handles:
            handle = self.handles.pop()
            fcntl.flock(handle, fcntl.LOCK_UN)
            handle.close()


class Cameras:
    """Drain each RealSense on its own thread so capture never blocks the control loop; frames are cropped/resized to
    the model sizes as they arrive. latest() = per camera (image, capture_ns, received_ns, timestamp_valid). A read
    error is tracked per camera until
    the next good frame, and the station holds (fail safe) while a camera errors or its frame is late. A stream that
    stays dead for REOPEN_S is reopened by its reader (a USB reset of that camera from the second try), forever."""

    REOPEN_S = 2.0

    def __init__(self, rig: Rig):
        import pyrealsense2 as rs

        self.rs, self.rig, self.lock, self.stop = rs, rig, threading.Lock(), threading.Event()
        self.frames, self.errors, self.pipes, self.threads = [None] * 3, [None] * 3, [None] * 3, []
        self.fps, self.started_ns = rig.capture[2], [None] * 3  # per camera: its stream start (the first frame's reference)
        self.reopened, self.sensors = [0] * 3, [None] * 3  # sensors: each camera's exposure control
        try:
            for index, size in enumerate(rig.shapes):
                self._open(index)
                thread = threading.Thread(target=self._read, args=(index, size), daemon=True)
                self.threads.append(thread)
                thread.start()
        except BaseException:
            self.close()
            raise

    def _open(self, index):
        rs, rig = self.rs, self.rig
        width, height, fps = rig.capture
        pipe, cfg = rs.pipeline(), rs.config()
        cfg.enable_device(rig.camera_serials[index])
        w, h = rig.head_capture if index == 0 and rig.head_capture is not None else (width, height)
        cfg.enable_stream(rs.stream.color, w, h, rs.format.rgb8, fps)
        profile = pipe.start(cfg)
        self.pipes[index], self.started_ns[index] = pipe, self.started_ns[index] or time.monotonic_ns()
        exposure = rig.camera_exposures_us[index]
        for sensor in profile.get_device().sensors:
            self.sensors[index] = sensor
            if sensor.supports(rs.option.global_time_enabled):
                sensor.set_option(rs.option.global_time_enabled, 1)
            if exposure is not None and sensor.supports(rs.option.exposure):  # D405 firmwares differ in auto-exposure
                sensor.set_option(rs.option.enable_auto_exposure, 0)
                sensor.set_option(rs.option.exposure, float(exposure))

    def _reopen(self, index, tries):
        """Restart one dead stream in its reader thread; the camera's error stays up (the station holds) meanwhile."""
        serial = self.rig.camera_serials[index]
        print(f"[cameras] {serial}: stream dead, reopening (try {tries + 1})", flush=True)
        pipe, self.pipes[index] = self.pipes[index], None
        try:
            if pipe is not None:
                pipe.stop()
        except Exception:  # an already dead pipeline
            pass
        try:
            if tries:  # a plain restart did not bring it back: reset the camera on its USB port, wait for it to return
                for device in self.rs.context().query_devices():
                    if device.get_info(self.rs.camera_info.serial_number) == serial:
                        device.hardware_reset()
                self.stop.wait(4.0)
            if not self.stop.is_set():
                self._open(index)
                self.reopened[index] += 1
        except Exception as exc:
            with self.lock:
                self.errors[index] = f"reconnecting (try {tries + 1}): {type(exc).__name__}: {exc}"

    def _read(self, index, size):
        good, tries = time.monotonic(), 0
        while not self.stop.is_set():
            try:
                pipe = self.pipes[index]
                if pipe is None:
                    raise RuntimeError("camera not open")
                frame = pipe.wait_for_frames(1000).get_color_frame()
                if not frame:
                    continue
                received_ns = time.monotonic_ns()
                # SDK global/system timestamps are Unix ms: convert to the monotonic clock. Preview may use the receive
                # time while global time converges; an observation capture refuses that approximation.
                valid = frame.get_frame_timestamp_domain() in (self.rs.timestamp_domain.system_time, self.rs.timestamp_domain.global_time)
                capture_ns = int(frame.get_timestamp() * 1e6) + received_ns - time.time_ns() if valid else received_ns
                image = np.asanyarray(frame.get_data())
                if index == 0 and self.rig.head_center_crop:
                    image = center_crop_camera_rgb(image, size)
                else:
                    image = resize_camera_rgb(image, size, self.rig.top_alignment if index == 0 else "center")
                with self.lock:
                    self.frames[index], self.errors[index] = (image, min(capture_ns, received_ns), received_ns, valid), None
                good, tries = time.monotonic(), 0
            except Exception as exc:  # keep reading: a timeout or a USB hiccup is a fault to hold on, not an exit
                if self.stop.is_set():
                    return
                with self.lock:
                    if not str(self.errors[index] or "").startswith("reconnecting"):
                        self.errors[index] = f"{type(exc).__name__}: {exc}"
                if time.monotonic() - good > self.REOPEN_S:
                    self._reopen(index, tries)
                    good, tries = time.monotonic(), tries + 1
                self.stop.wait(0.05)

    def tune(self, index, fine, steps=6) -> bool:
        """One exposure pass for a washed-out camera: fixed exposure, halved until ``fine(image)`` (False: it never was).
        The new value lasts until the station restarts (the saved one is the device picker's)."""
        rs = self.rs
        try:
            sensor = self.sensors[index]
            us, low = sensor.get_option(rs.option.exposure), sensor.get_option_range(rs.option.exposure).min
            sensor.set_option(rs.option.enable_auto_exposure, 0)
            for _ in range(steps):
                us = max(us / 2, low)
                sensor.set_option(rs.option.exposure, us)
                self.stop.wait(0.5)  # frames with the new exposure
                frame = self.latest()[index]
                if frame is not None and fine(frame[0]):
                    print(f"[cameras] {self.rig.camera_serials[index]}: overexposed, exposure lowered to {us:.0f} us", flush=True)
                    return True
        except Exception as exc:
            print(f"[cameras] {self.rig.camera_serials[index]}: exposure adjustment failed: {type(exc).__name__}: {exc}", flush=True)
        return False

    def latest(self):
        with self.lock:
            return tuple(self.frames)

    def health(self):
        """(frames, per-camera read error or None), one consistent snapshot."""
        with self.lock:
            return tuple(self.frames), tuple(self.errors)

    def close(self):
        self.stop.set()
        for thread in self.threads:
            thread.join(timeout=6.0)  # a reader may be inside a reopen
        if any(thread.is_alive() for thread in self.threads):
            raise RuntimeError("Camera reader did not stop before device close")
        for pipe in self.pipes:
            if pipe is not None:
                pipe.stop()


class MotionFault(str):
    pass


class MeasuredMotionMonitor:
    """Latch measured overspeed, gross leader/follower separation, or stale/invalid feedback (feedback only, never
    command derivatives; acceleration is a diagnostic estimate)."""

    def __init__(self, arm_velocity=6.0, gripper_velocity=None, arm_separation=1.0, velocity_dwell_s=0.02,
                 separation_dwell_s=0.05, stale_s=0.1):
        self.velocity_limit = np.full(14, arm_velocity, dtype=float)
        self.velocity_limit[GRIPPERS] = np.inf if gripper_velocity is None else gripper_velocity
        self.separation_limit = arm_separation
        self.velocity_dwell_s, self.separation_dwell_s, self.stale_s = velocity_dwell_s, separation_dwell_s, stale_s
        self.velocity_since, self.separation_since = np.full(14, np.nan), np.full(14, np.nan)
        self.acceleration, self.previous, self.fault = np.zeros(14), None, None

    def _trip(self, code, index, value, threshold, units):
        self.fault = MotionFault(f"{code}: {JOINT_NAMES[index]}={float(value):.6g} {units}, threshold={float(threshold):.6g}")
        return self.fault

    def evaluate(self, q, velocity, effort, feedback_time, command, *, now, wall_time):
        if self.fault is not None:
            return self.fault
        q, velocity, effort, feedback_time = [np.asarray(x, dtype=float) for x in (q, velocity, effort, feedback_time)]
        for name, value in (("position", q), ("velocity", velocity), ("effort", effort), ("feedback_time", feedback_time)):
            if value.shape != (14,) or not np.isfinite(value).all():
                bad = np.flatnonzero(~np.isfinite(value)) if value.shape == (14,) else [0]
                return self._trip("invalid_" + name, int(bad[0]), np.nan, 0, "invalid")
        age = wall_time - feedback_time
        stale = np.flatnonzero((age > self.stale_s) | (age < -self.stale_s))
        if len(stale):
            return self._trip("stale_feedback", int(stale[0]), age[stale[0]], self.stale_s, "s")
        if self.previous is not None:
            old_time, old_velocity = self.previous
            dt = feedback_time - old_time
            if np.any(dt < 0):
                return self._trip("feedback_clock_regressed", int(np.argmin(dt)), dt.min(), 0, "s")
            fresh = dt > 0
            self.acceleration[fresh] = 0.2 * (velocity[fresh] - old_velocity[fresh]) / dt[fresh] + 0.8 * self.acceleration[fresh]
        self.previous = feedback_time.copy(), velocity.copy()
        excess = np.abs(velocity) > self.velocity_limit
        self.velocity_since[~excess] = np.nan
        self.velocity_since[excess & np.isnan(self.velocity_since)] = now
        tripped = np.flatnonzero(excess & (now - self.velocity_since >= self.velocity_dwell_s))
        if len(tripped):
            i = int(tripped[0])
            return self._trip("measured_overspeed", i, abs(velocity[i]), self.velocity_limit[i], "normalized/s" if i in GRIPPERS else "rad/s")
        if command is None:
            self.separation_since[:] = np.nan
            return None
        command = np.asarray(command)
        if command.shape != (14,) or not np.isfinite(command).all():
            return self._trip("invalid_command", 0, np.nan, 0, "invalid")
        gap = np.abs(command - q)
        excess = np.zeros(14, dtype=bool)
        excess[ARM_INDICES] = gap[ARM_INDICES] > self.separation_limit
        self.separation_since[~excess] = np.nan
        self.separation_since[excess & np.isnan(self.separation_since)] = now
        tripped = np.flatnonzero(excess & (now - self.separation_since >= self.separation_dwell_s))
        if len(tripped):
            i = int(tripped[0])
            return self._trip("leader_follower_separation", i, gap[i], self.separation_limit, "rad")
        return None


def guard_arm(arm):
    """Keep control active during CAN errors, motor errors and joint-limit violations.
    The chain loop keeps resending the last command (the hold, with the last gravity torque) and records the
    fault and the last good feedback time for YamArms.arm_faults; the server keeps computing gravity compensation.
    No automatic re-enable: i2rt's motor_on retries clean_error without a bound."""
    chain = arm.motor_chain
    send, update = chain._set_commands, arm.update
    chain.fault, chain.feedback_time, arm.server_fault, arm.limit_fault = None, time.monotonic(), None, None

    def set_commands(commands):
        try:
            feedback = send(commands)
            bad = [f"motor {i + 1} error {m.error_code}" for i, m in enumerate(feedback) if m.error_code != "0x1"]
        except Exception as exc:
            bad = [f"{type(exc).__name__}: {exc}"]
        if bad:  # the last good feedback: the SDK loop neither recovers nor stops
            chain.fault = "; ".join(bad)[:300]
            return chain.state
        chain.fault, chain.feedback_time = None, time.monotonic()
        return feedback

    def check_limits(buffer_rad=0.1):  # i2rt's check stops the chain; record instead
        lim, q = arm._joint_limits, arm._joint_state.pos
        out = np.flatnonzero((q[: len(lim)] < lim[:, 0] - buffer_rad) | (q[: len(lim)] > lim[:, 1] + buffer_rad))
        arm.limit_fault = f"joint {out[0] + 1} outside its limits: {q[out[0]]:.3f} rad" if len(out) else None

    def guarded_update():
        try:
            update()
            arm.server_fault = arm.limit_fault
        except Exception as exc:
            arm.server_fault = f"SDK server: {type(exc).__name__}: {exc}"[:300]

    chain._set_commands, arm._check_current_qpos_in_joint_limits, arm.update = set_commands, check_limits, guarded_update


# shutdown (utils/yam_shutdown.py): the pinned i2rt close() only closes sockets; motor-off acks are checked here ----
def disable_motors(channel):
    from i2rt.motor_drivers.dm_driver import DMSingleMotorCanInterface
    from i2rt.motor_drivers.utils import MotorErrorCode

    class Checked(DMSingleMotorCanInterface):
        def _send_message_get_response(self, frame_id, motor_id, data, *args, **kwargs):
            response = super()._send_message_get_response(frame_id, motor_id, data, *args, **kwargs)
            if data == [0xFF] * 7 + [0xFD] and (len(response.data) != 8 or response.data[0] >> 4 != MotorErrorCode.disabled):
                raise RuntimeError(f"{channel} motor {motor_id}: disable not acknowledged")
            return response

    interface, errors = Checked(channel=channel), []
    try:
        for motor_id in range(1, 8):
            try:
                interface.motor_off(motor_id)
            except Exception as exc:
                errors.append(f"motor {motor_id}: {exc}")
    finally:
        interface.close()
    if errors:
        raise RuntimeError(f"{channel} shutdown incomplete: {'; '.join(errors)}")


def _stop_chain(chain, timeout_s):
    errors, deadline = [], time.monotonic() + timeout_s
    chain.running = False
    for thread in threading.enumerate():
        if getattr(getattr(thread, "_target", None), "__self__", None) is chain:
            thread.join(max(0.0, deadline - time.monotonic()))
            if thread.is_alive():
                errors.append("SDK motor control thread did not stop")
    try:  # closing the old bus also stops a timed-out producer while the disable connection owns the bus
        chain.close()
    except Exception as exc:
        errors.append(f"SDK bus close: {exc}")
    return errors


def shutdown_arm(arm, channel, timeout_s=2.0):
    errors = []
    try:
        arm._stop_event.set()
        arm._server_thread.join(timeout_s)
        if arm._server_thread.is_alive():
            errors.append("SDK robot server did not stop")
    except Exception as exc:
        errors.append(f"SDK server shutdown: {exc}")
    errors.extend(_stop_chain(arm.motor_chain, timeout_s))
    try:
        disable_motors(channel)
    except Exception as exc:
        errors.append(str(exc))
    if errors:
        raise RuntimeError(f"{channel} shutdown incomplete: {'; '.join(errors)}")


def shutdown_partial_startup(channel, timeout_s=2.0):
    """A chain get_yam_robot started before calibration raised (the SDK starts it before returning the arm)."""
    chains = {}
    for thread in threading.enumerate():
        owner = getattr(getattr(thread, "_target", None), "__self__", None)
        interface = getattr(owner, "motor_interface", None)
        if interface is not None and interface.channel == channel:
            chains[id(owner)] = owner
    errors = [e for chain in chains.values() for e in _stop_chain(chain, timeout_s)]
    try:
        disable_motors(channel)
    except Exception as exc:
        errors.append(str(exc))
    if errors:
        raise RuntimeError(f"{channel} startup cleanup incomplete: {'; '.join(errors)}")


class YamArms:
    """Both arms and the cameras. All calls come from one control thread,
    except the motion monitor's own thread, which shares ``command_lock`` with every position-command writer.
    Faults never stop, relax or disable anything here: they are reported (arm_faults, ``fault``) and the station
    holds the last command."""

    def __init__(self, rig: Rig, control_dt=1 / 30, gripper_modes=True, monitor=True, gripper_speed_limit=None,
                 gripper_start=gm.FORCE_POS):
        self.rig, self.control_dt, self.gripper_modes, self.gripper_start = rig, control_dt, gripper_modes, gripper_start
        self.monitor = MeasuredMotionMonitor() if monitor else None
        self.gripper_speed_limit = gripper_speed_limit
        self.command_lock, self.fault, self.last_command, self.quiet = threading.Lock(), None, None, False
        self.write_errors = [None, None]  # per arm: the last command write's error, cleared by a good write
        self.relaxed = [True, True]  # per arm: gravity compensation (the SDK starts in zero-gravity mode), else holding
        self.monitor_stop, self.monitor_thread, self.logged = threading.Event(), None, None
        self.hold_target = self.gripper_command = self.gripper_command_time = None
        self.arms, self.drives, self.cameras, self.owner, self.startup_channel = [], [], None, None, None
        self.left = self.right = None
        self.feedback_time = None

    def open(self):
        from i2rt.robots.get_robot import get_yam_robot
        from i2rt.robots.utils import GripperType

        try:
            if len(self.rig.can_serials) != 2 or len(self.rig.camera_serials) != 3:
                raise RuntimeError("the rig has no devices bound (with_devices)")
            channels = [resolve_can_serial(s) for s in self.rig.can_serials]
            self.owner = CanBusLock(*channels)
            self.owner.acquire()
            self.cameras = Cameras(self.rig)  # RealSense startup can stall Python threads: before the motors start
            kp, kd = np.asarray(self.rig.kp, np.float64), np.asarray(self.rig.kd, np.float64)
            for channel in channels:
                self.startup_channel = channel  # the SDK gripper owns calibration; never reuse old encoder limits
                if self.gripper_modes:
                    from i2rt.motor_drivers.dm_driver import DMSingleMotorCanInterface

                    bus = DMSingleMotorCanInterface(channel=channel)
                    try:
                        gm.prepare_calibration(bus)
                    finally:
                        bus.close()
                arm = get_yam_robot(channel=channel, zero_gravity_mode=True, gripper_type=GripperType("linear_4310"))
                guard_arm(arm)
                self.arms.append((channel, arm))
                self.startup_channel = None
                if self.gripper_modes:
                    self.drives.append(gm.GripperMode(arm.motor_chain, self.gripper_start))
                limits = np.asarray(arm._gripper_limits, dtype=np.float64)
                if limits.shape != (2,) or not np.isfinite(limits).all() or abs(limits[1] - limits[0]) < 1e-6:
                    raise RuntimeError(f"{channel}: invalid calibrated gripper limits {limits}")
                arm.update_kp_kd(kp.copy(), kd.copy())
                if self.gripper_modes and arm._gripper_force_limiter is not None:
                    with arm._state_lock:
                        arm._gripper_force_limiter = gm.ModeGatedLimiter(arm._gripper_force_limiter, self.drives[-1])
                log.info("%s gains kp=%s kd=%s gripper limits %s", channel, kp.tolist(), kd.tolist(), limits.tolist())
            self.left, self.right = (arm for _, arm in self.arms)
            self.gc_kd = tuple(np.asarray(arm._grav_comp_kd) for arm in (self.left, self.right))
            if self.monitor is not None:
                self.monitor_thread = threading.Thread(target=self._monitor, name="yam-feedback-monitor", daemon=True)
                self.monitor_thread.start()
        except BaseException:
            self.close()
            raise

    # feedback -----------------------------------------------------------------------------------------------------
    def snapshot(self):
        """Coherent SDK feedback cycles (canonical q, velocity, effort, per-joint source wall time); the last state
        if an SDK thread stopped (arm_faults reports that)."""
        q, v, e, t = [], [], [], []
        for arm in (self.left, self.right):
            with arm._state_lock:
                state = arm._joint_state
                aq, av, ae, stamp = state.pos.copy(), state.vel.copy(), state.eff.copy(), float(state.timestamp)
            aq[6] = 1 - aq[6]
            av[6] *= -1
            q.extend(aq), v.extend(av), e.extend(ae), t.extend([stamp] * 7)
        return tuple(np.asarray(x, dtype=float) for x in (q, v, e, t))

    def read(self):
        """Measured canonical q14 (and velocity, effort)."""
        if self.monitor is not None:
            q, v, effort, stamps = self.snapshot()
            self.feedback_time = time.monotonic() - (time.time() - float(stamps.min()))  # SDK wall clock -> monotonic age
            return q, v, effort
        q, v, effort = [], [], []
        for arm in (self.left, self.right):
            obs = arm.get_observations()
            q.extend([*obs["joint_pos"], 1 - float(obs["gripper_pos"][0])])
            v.extend([*obs["joint_vel"], -float(obs["gripper_vel"][0])])
            effort.extend([*obs["joint_eff"], float(obs["gripper_eff"][0])])
        return np.asarray(q, dtype=np.float64), np.asarray(v), np.asarray(effort)  # nonfinite q: arm_faults

    def arm_faults(self, beat):
        """{"left arm" / "right arm": why} for an arm without control: a failed command write, a CAN / motor error,
        no good feedback for more than ``beat`` seconds, a stopped SDK thread, a joint-limit violation, nonfinite joints."""
        out, now = {}, time.monotonic()
        for name, arm, write in (("left arm", self.left, self.write_errors[0]), ("right arm", self.right, self.write_errors[1])):
            chain, age = arm.motor_chain, now - arm.motor_chain.feedback_time
            why = write or chain.fault or arm.server_fault or (
                f"no control feedback for {age * 1e3:.0f} ms (limit {beat * 1e3:.0f} ms)" if age > beat else None) or (
                None if chain.running and arm._server_thread.is_alive() else "SDK control thread stopped") or (
                None if np.isfinite(arm._joint_state.pos).all() else "nonfinite joint feedback")
            if why:
                out[name] = why
        return out

    def _monitor(self):  # never exits: a trip is reported (``fault``) until reset_monitor()
        while not self.monitor_stop.wait(0.002):
            try:
                q, v, effort, stamps = self.snapshot()
                with self.command_lock:
                    command = None if self.last_command is None else self.last_command.copy()
                fault = self.monitor.evaluate(q, v, effort, stamps, command, now=time.monotonic(), wall_time=time.time())
            except Exception as exc:
                fault = f"feedback_monitor_error: {type(exc).__name__}: {exc}"
            if fault is not None and self.fault is None:
                self.latch_fault(str(fault))

    def latch_fault(self, reason):
        """Record a measured-motion trip so the station holds the arms at their current pose."""
        self.fault, key, now = reason, reason.split("=", 1)[0], time.monotonic()
        if (key, int(now)) != self.logged and not self.quiet:  # re-armed every tick while held: one log line per trip kind per second
            self.logged = (key, int(now))
            log.error("Measured-motion trip; holding: %s", reason)

    def reset_monitor(self):
        """Re-arm the monitor with fresh state (the station keeps the fault latched until the operator resumes)."""
        self.monitor, self.fault = MeasuredMotionMonitor(), None

    # commands -----------------------------------------------------------------------------------------------------
    def command(self, target, measured, arms=(0, 1)):
        """Publish an absolute canonical setpoint to ``arms`` (a faulted arm can be skipped: it keeps its own last
        command); True if the requested endpoint itself was sent."""
        target = np.asarray(target, dtype=np.float64)
        if target.shape != (14,) or not np.isfinite(target).all():
            raise ValueError("Expected a finite absolute 14-dimensional hardware target")
        with self.command_lock:
            commanded = self._limit_gripper(target, measured, time.monotonic())
            hardware = commanded.copy()
            hardware[GRIPPERS] = 1.0 - hardware[GRIPPERS]
            if self.hold_target is None:
                self.hold_target = commanded.copy()
            for i in arms:  # one arm's write error never skips the other arm (arm_faults reports it)
                try:
                    (self.left, self.right)[i].command_joint_pos(hardware[7 * i : 7 * i + 7])
                    self.write_errors[i] = None
                except Exception as exc:
                    self.write_errors[i] = f"command write failed: {type(exc).__name__}: {exc}"[:300]
                self.relaxed[i], self.hold_target[7 * i : 7 * i + 7] = False, commanded[7 * i : 7 * i + 7]
            self.last_command = None if any(self.relaxed) else self.hold_target.copy()  # separation: both arms held
            return np.array_equal(commanded, target)

    def _limit_gripper(self, target, measured, now):
        if self.gripper_speed_limit is None:
            return target
        target = target.copy()
        if self.gripper_command is None:
            self.gripper_command, self.gripper_command_time = np.asarray(measured)[GRIPPERS].copy(), now
        elapsed = now - self.gripper_command_time
        if not np.isfinite(elapsed) or elapsed < 0:
            raise ValueError("Gripper command clock must be finite and monotonic")
        step = self.gripper_speed_limit * min(elapsed, self.control_dt)  # idle time earns no larger jump
        self.gripper_command = np.clip(target[GRIPPERS], self.gripper_command - step, self.gripper_command + step)
        self.gripper_command_time, target[GRIPPERS] = now, self.gripper_command
        return target

    def set_hold(self, measured, arms=(0, 1)):
        self.gripper_command = self.gripper_command_time = None
        self.command(measured, measured, arms)

    def holding(self):
        return [i for i in (0, 1) if not self.relaxed[i]]

    def relax(self, arms=(0, 1)):
        """Gravity compensation: a zero-kp command with the SDK's idle damping (stopping commands would stay stiff)."""
        with self.command_lock:
            self.last_command = self.gripper_command = self.gripper_command_time = None
            for i in arms:
                arm, kd = (self.left, self.right)[i], self.gc_kd[i]
                self.relaxed[i] = True
                try:
                    pos = np.asarray(arm.get_joint_pos(), dtype=float)
                    arm.command_joint_state({"pos": pos, "vel": np.zeros_like(pos), "kp": np.zeros_like(pos), "kd": kd})
                    self.write_errors[i] = None
                except Exception as exc:
                    self.write_errors[i] = f"command write failed: {type(exc).__name__}: {exc}"[:300]
            if all(self.relaxed):
                self.hold_target = None

    # gripper modes (_control_once / _update_gripper_velocity) -------------------------------------------------------
    def _relaxed_locks(self, stack):
        for drive in self.drives:
            stack.enter_context(drive.chain.command_lock)
        return all(d.chain.commands[-1].kp == 0 for d in self.drives)

    def select_gripper_mode(self, mode, torque_cap_nm, hold):
        """Both drives, only relaxed (gravity compensation, SDK kp 0 on both chains, held through the switch)."""
        if hold or mode not in (gm.MIT, gm.FORCE_POS) or not 0 <= torque_cap_nm <= gm.TORQUE_NM or not self.drives:
            return False
        with ExitStack() as stack:
            if not self._relaxed_locks(stack):
                return False
            for drive in self.drives:
                if not drive.select(int(mode), float(torque_cap_nm)):
                    raise RuntimeError("Gripper lost relaxed state while switching")
        log.info("Grippers in %s; SDK clog limiter %s", *(("FORCE_POS", "bypassed") if mode == gm.FORCE_POS else ("MIT", "enabled, fresh state")))
        return True

    def set_gripper_velocity(self, value, hold):
        if hold or not np.isfinite(value) or not 0.1 <= value <= gm.VELOCITY_RAD_S or not self.drives \
                or not all(d.mode == gm.FORCE_POS for d in self.drives):
            return False
        with ExitStack() as stack:
            if not self._relaxed_locks(stack):
                return False
            for drive in self.drives:
                if not drive.set_velocity_limit(value):
                    raise RuntimeError("Gripper lost relaxed FORCE_POS state during velocity update")
        return True

    def gripper_status(self):
        return {"modes": [gm.NAMES.get(d.mode, "unknown") for d in self.drives],
                "torque_cap_nm": [d.torque_cap_nm for d in self.drives],
                "velocity_limit_rad_s": [d.velocity_limit_rad_s for d in self.drives],
                "clog_limiter": ["enabled" if d.mode == gm.MIT else "bypassed" for d in self.drives]}

    def close(self):
        errors = []
        if self.monitor_thread is not None:
            self.monitor_stop.set()
            self.monitor_thread.join(timeout=1.0)
            if self.monitor_thread.is_alive():
                raise RuntimeError("Feedback monitor did not stop; refusing concurrent motor cleanup")
            self.monitor_thread = None
        if self.cameras is not None:
            try:
                self.cameras.close()
            except Exception as exc:
                errors.append(f"cameras: {exc}")
            self.cameras = None
        for channel, arm in self.arms:
            try:
                shutdown_arm(arm, channel)
            except Exception as exc:
                errors.append(str(exc))
        self.arms.clear()
        if self.startup_channel is not None:
            try:
                shutdown_partial_startup(self.startup_channel)
            except Exception as exc:
                errors.append(str(exc))
            self.startup_channel = None
        self.left = self.right = None
        if self.owner is not None:
            self.owner.release()
            self.owner = None
        if errors:
            raise RuntimeError(f"Hardware shutdown incomplete: {'; '.join(errors)}")

