"""Fake YAM hardware for CPU tests and the headless station smoke: i2rt arms (servo-exact joint tracking, DM4310
gripper mode register on a fake CAN bus), CAN adapter enumeration, and RealSense cameras (deterministic synthetic
RGB frames at the requested size, 30 fps, global timestamps). install() puts them in sys.modules before
ora.robot.yam_hardware opens anything.

Faults (test_real_failsafe.py), shaped as i2rt's: a chain thread that resends chain.commands every 4 ms and, on any
error, sets running = False and exits (Chain.fail: "can" = CAN timeout, "motor" = motor error, "stall" = 0.3 s bus
stalls); a robot server that rebuilds the joint state from the chain feedback and exits once the chain stops;
Arm.write_fail (command_joint_pos raises); PIPES[serial].delay / .drop (a late / failing camera). OFF records every
motor disable (motor_off, 0xFD power off).

  python ora/tests/robot/fake_yam.py --port 8990 --adapter yam_real   # a fake station_server
"""

from __future__ import annotations

import struct
import sys
import threading
import time
import types

import numpy as np

COMMANDS: dict[str, list] = {}  # channel -> [(monotonic, hardware q7)] every command_joint_pos
ARMS: dict[str, "Arm"] = {}
BUSES: dict[str, "Bus"] = {}
PIPES: dict[str, "Pipeline"] = {}  # camera serial -> its pipeline
DEVICES = {"cameras": {"top": "100000000101", "left": "100000000202", "right": "100000000303"},
           "cans": {"left": "FAKECAN0LEFT", "right": "FAKECAN1RIGHT"}}  # what install() sets as the station devices
OFF: list = []  # (channel, motor id) per disable sent
DISABLED = 0  # MotorErrorCode.disabled


class Bus:  # DM4310 gripper at ID 7: mode register reads / writes, power on / off acknowledgments
    def __init__(self, mode=1):
        self.mode, self.sent, self.queue = mode, [], []

    def send(self, msg):
        d = bytes(msg.data)
        self.sent.append((msg.arbitration_id, d))
        if msg.arbitration_id == 7 and d[7] == 0xFD:
            OFF.append(("bus", 7))
        if msg.arbitration_id == 0x7FF and d[2] == 0x55:
            self.mode = struct.unpack_from("<I", d, 4)[0]
            self.queue.append(d)
        elif msg.arbitration_id == 0x7FF and d[2] == 0x33:
            self.queue.append(d[:4] + struct.pack("<I", self.mode))
        elif msg.arbitration_id == 7:
            self.queue.append(bytes((((d[7] == 0xFC) << 4) | 7, 1, 2, 3, 4, 5, 6, 7)))

    def recv(self, timeout):
        return types.SimpleNamespace(arbitration_id=0x17, data=self.queue.pop(0)) if self.queue else None


class DMInterface:  # i2rt DMSingleMotorCanInterface
    def __init__(self, channel="can0", **_):
        self.channel, self.bus = channel, BUSES.setdefault(channel, Bus())
        self.receive_mode = types.SimpleNamespace(get_receive_id=lambda i: 0x10 + i)
        self.set_control = lambda *a: None

    def _send_message_get_response(self, frame_id, motor_id, data, *args, **kwargs):
        off = list(data) == [0xFF] * 7 + [0xFD]
        return types.SimpleNamespace(data=bytes(((DISABLED if off else 1) << 4 | motor_id, 0, 0, 0, 0, 0, 0, 0)))

    def parse_recv_message(self, reply, motor_type):
        return reply

    def motor_off(self, motor_id):
        OFF.append((self.channel, motor_id))
        return self._send_message_get_response(motor_id, motor_id, [0xFF] * 7 + [0xFD])

    def close(self):
        pass


class Chain:
    """i2rt DMChainCanInterface: the control thread sends chain.commands (here the last one) and keeps the feedback."""

    def __init__(self, channel, q0):
        from i2rt.motor_drivers.utils import MotorType

        self.motor_list = [(i, MotorType.DM4340) for i in range(1, 7)] + [(7, MotorType.DM4310)]
        self.motor_interface, self.command_lock, self.running = DMInterface(channel), threading.RLock(), True  # i2rt: an RLock
        self.commands, self.fail, self.sent = [types.SimpleNamespace(kp=0.0, pos=np.asarray(q0, float).copy())], None, []
        self.state = self._set_commands(self.commands)
        threading.Thread(target=self._set_torques_and_update_state, daemon=True).start()

    def _set_commands(self, commands):  # one CAN round: each motor's frame -> its feedback
        if self.fail == "stall":
            time.sleep(0.3)
        elif self.fail == "can":
            raise AssertionError("fail to communicate with the motor 3 on the bus")
        elif self.fail == "motor":
            raise RuntimeError("Motor error detected: motor 5 error code 0x8 (over-temperature)")
        pos = commands[-1].pos.copy()
        self.sent = self.sent[-500:] + [pos]
        return [types.SimpleNamespace(error_code="0x1", position=x) for x in pos]

    def _set_torques_and_update_state(self):
        while self.running:
            try:
                with self.command_lock:
                    feedback = self._set_commands(self.commands)
                self.state = feedback
            except Exception:  # i2rt: running = False, raise -> the motors get no further frames
                self.running = False
                return
            time.sleep(0.004)

    def close(self):
        self.running = False


class Arm:
    """Servo-exact (the chain feedback is the last position command); the server rebuilds the joint state at 250 Hz
    and, as i2rt's, stops once the chain stops."""

    def __init__(self, channel, q0):
        self.channel, self.motor_chain = channel, Chain(channel, q0)
        self._gripper_limits, self._gripper_force_limiter = np.array([0.0, 1.0]), None
        self._joint_limits = np.array([[-3.0, 3.0]] * 6)
        self._kp, self._kd, self._grav_comp_kd = np.zeros(7), np.full(7, 0.5), np.full(7, 0.5)
        self._state_lock, self._stop_event, self.write_fail = threading.Lock(), threading.Event(), False
        self._command_lock, self._commands = threading.Lock(), types.SimpleNamespace(kp=0.0, pos=np.asarray(q0, float).copy())
        self._joint_state = types.SimpleNamespace(pos=np.asarray(q0, float).copy(), vel=np.zeros(7), eff=np.zeros(7), timestamp=time.time())
        self._server_thread = threading.Thread(target=self._serve, daemon=True)
        self._server_thread.start()

    def _serve(self):
        while not self._stop_event.wait(0.004):
            self.update()
            if not self.motor_chain.running:
                return  # i2rt: raise RuntimeError("... motor chain is not running, exiting the robot server")

    def update(self):  # i2rt: the robot's command -> chain.set_commands (blocks on the chain lock) -> joint state
        with self._command_lock:
            command = self._commands
        with self.motor_chain.command_lock:
            self.motor_chain.commands = [command]
        pos = np.array([m.position for m in self.motor_chain.state])
        with self._state_lock:
            s = self._joint_state
            s.vel, s.pos, s.timestamp = (pos - s.pos) / 0.004, pos, time.time()
        self._check_current_qpos_in_joint_limits()

    def _check_current_qpos_in_joint_limits(self):
        q = self._joint_state.pos[:6]
        if np.any((q < self._joint_limits[:, 0] - 0.1) | (q > self._joint_limits[:, 1] + 0.1)):
            self.motor_chain.running = False
            raise RuntimeError("Joint limit violation detected")

    def update_kp_kd(self, kp, kd):
        self._kp, self._kd = np.asarray(kp, float), np.asarray(kd, float)

    def _command(self, q, kp):
        if self.write_fail:
            raise RuntimeError("fake command write failure")
        with self._command_lock:  # i2rt: the robot's own command lock, never the chain's
            self._commands = types.SimpleNamespace(kp=kp, pos=np.asarray(q, float).copy())

    def command_joint_pos(self, q):
        self._command(q, float(self._kp.max()))
        COMMANDS.setdefault(self.channel, []).append((time.monotonic(), np.asarray(q, float).copy()))

    def command_joint_state(self, s):
        self._command(s["pos"], float(np.max(s["kp"])))

    @property
    def target(self):
        return self._commands.pos

    def get_joint_pos(self):
        with self._state_lock:
            return self._joint_state.pos.copy()

    def get_observations(self):
        with self._state_lock:
            s = self._joint_state
            return {"joint_pos": s.pos[:6].copy(), "joint_vel": s.vel[:6].copy(), "joint_eff": s.eff[:6].copy(),
                    "gripper_pos": s.pos[6:].copy(), "gripper_vel": s.vel[6:].copy(), "gripper_eff": s.eff[6:].copy()}


HOME = np.array([0.0, 0.9, 0.9, 0.0, 0.0, 0.0, 1.0])  # hardware convention: gripper open


def get_yam_robot(channel, zero_gravity_mode=True, gripper_type=None):
    ARMS[channel] = arm = Arm(channel, HOME)
    return arm


# RealSense ----------------------------------------------------------------------------------------------------------
def frame_for(serial, w, h, k=0):
    """Deterministic synthetic RGB: a per-serial gradient + noise pattern, k cycles 4 variants."""
    rng = np.random.default_rng(int(serial[-6:]) * 4 + k % 4)
    y, x = np.mgrid[0:h, 0:w]
    base = np.stack(((x * 255 // max(1, w - 1)), (y * 255 // max(1, h - 1)), ((x + y) % 256)), -1)
    return ((base + rng.integers(0, 40, (h, w, 3))) % 256).astype(np.uint8)


class Frame:
    def __init__(self, image, domain):
        self.image, self.domain, self.stamp = image, domain, time.time() * 1e3

    def __bool__(self):
        return True

    def get_color_frame(self):
        return self

    def get_frame_timestamp_domain(self):
        return self.domain

    def get_timestamp(self):
        return self.stamp

    def get_data(self):
        return self.image


class Pipeline:
    def __init__(self):
        self.k, self.next, self.frames, self.delay, self.drop = 0, time.monotonic(), None, 0.0, False

    def start(self, cfg):
        self.serial, (w, h, _) = cfg.serial, cfg.stream
        PIPES[self.serial] = self
        self.frames = [frame_for(self.serial, w, h, k) for k in range(4)]
        sensor = types.SimpleNamespace(supports=lambda o: True, set_option=lambda o, v: None)
        return types.SimpleNamespace(get_device=lambda: types.SimpleNamespace(sensors=[sensor]))

    def wait_for_frames(self, timeout_ms=1000):
        if self.drop:  # a camera gone: the SDK waits out its timeout, then raises
            time.sleep(0.2)
            raise RuntimeError("Frame didn't arrive within 1000")
        if self.delay:  # one late frame
            time.sleep(self.delay)
            self.delay, self.next = 0.0, time.monotonic()
        self.next = max(self.next + 1 / 30, time.monotonic() - 1 / 30)
        time.sleep(max(0.0, self.next - time.monotonic()))
        self.k += 1
        return Frame(self.frames[self.k % 4], rs.timestamp_domain.global_time)

    def stop(self):
        pass


class Config:
    def enable_device(self, serial):
        self.serial = serial

    def enable_stream(self, stream, w, h, fmt, fps):
        self.stream = (w, h, fps)


rs = types.ModuleType("pyrealsense2")
rs.pipeline, rs.config = Pipeline, Config
rs.stream = types.SimpleNamespace(color="color")
rs.format = types.SimpleNamespace(rgb8="rgb8")
rs.option = types.SimpleNamespace(global_time_enabled="global_time_enabled")
rs.timestamp_domain = types.SimpleNamespace(system_time="system_time", global_time="global_time", hardware_clock="hw")


def install():
    """Fake i2rt / can / pyrealsense2 modules and CAN enumeration (adapter serial -> can0 / can1)."""
    import os
    import tempfile

    can = types.ModuleType("can")
    can.Message = lambda arbitration_id, is_extended_id, data: types.SimpleNamespace(arbitration_id=arbitration_id, data=bytes(data))
    utils = types.ModuleType("i2rt.motor_drivers.utils")

    class MotorType:
        DM4310, DM4340 = "DM4310", "DM4340"
        get_motor_constants = staticmethod(lambda t: types.SimpleNamespace(TORQUE_MAX=10.0))

    utils.MotorType, utils.MotorErrorCode = MotorType, types.SimpleNamespace(disabled=DISABLED)
    dm = types.ModuleType("i2rt.motor_drivers.dm_driver")
    dm.DMSingleMotorCanInterface = DMInterface
    getr = types.ModuleType("i2rt.robots.get_robot")
    getr.get_yam_robot = get_yam_robot
    rutils = types.ModuleType("i2rt.robots.utils")
    rutils.GripperType = lambda name: name
    mods = {"can": can, "pyrealsense2": rs, "i2rt": types.ModuleType("i2rt"), "i2rt.motor_drivers": types.ModuleType("i2rt.motor_drivers"),
            "i2rt.motor_drivers.utils": utils, "i2rt.motor_drivers.dm_driver": dm, "i2rt.robots": types.ModuleType("i2rt.robots"),
            "i2rt.robots.get_robot": getr, "i2rt.robots.utils": rutils}
    sys.modules.update(mods)
    os.environ.setdefault("XDG_RUNTIME_DIR", tempfile.mkdtemp(prefix="fake-yam-"))  # CAN bus lock files
    from ora.robot import yam_hardware

    names = {}
    yam_hardware.resolve_can_serial = lambda serial: names.setdefault(serial, f"fakecan{len(names)}")
    for role, serial in DEVICES["cameras"].items():  # this station's devices (as playground.env would set them)
        os.environ[yam_hardware.CAMERA_KEYS[role]] = serial
    for role, serial in DEVICES["cans"].items():
        os.environ[yam_hardware.CAN_KEYS[role]] = serial


def control(path):
    """Fault injection for a fake station process (the smoke): JSON lines appended to ``path``, e.g.
    {"camera": serial, "delay": 0.3} / {"camera": serial, "drop": true} / {"arm": 0, "fail": "can" | null}."""
    import json
    import os

    seen = 0
    while True:
        time.sleep(0.02)
        if not os.path.exists(path):
            continue
        lines = open(path).read().splitlines()
        for line in lines[seen:]:
            m = json.loads(line)
            if "camera" in m:
                pipe = PIPES[m["camera"]]
                pipe.delay, pipe.drop = m.get("delay", pipe.delay), m.get("drop", pipe.drop)
            else:
                ARMS[sorted(ARMS)[m["arm"]]].motor_chain.fail = m["fail"]
        seen = len(lines)


if __name__ == "__main__":
    import os

    install()
    if os.environ.get("FAKE_YAM_CTL"):
        threading.Thread(target=control, args=(os.environ["FAKE_YAM_CTL"],), daemon=True).start()
    from ora.playground import station_server

    station_server.main()
