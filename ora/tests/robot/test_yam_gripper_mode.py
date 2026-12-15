"""ora.robot.gripper_mode / yam_hardware on a fake DM4310 CAN bus + chain (no hardware): mode-switch frames,
the MIT-only clog limiter, FORCE_POS frame bytes, velocity / torque guards and measured-motion faults."""

import struct
import sys
import types
from threading import Lock

import numpy as np
import pytest

can = types.ModuleType("can")
can.Message = lambda arbitration_id, is_extended_id, data: types.SimpleNamespace(arbitration_id=arbitration_id, data=bytes(data))
motor_utils = types.ModuleType("i2rt.motor_drivers.utils")


class MotorType:
    DM4310, DM4340 = "DM4310", "DM4340"
    get_motor_constants = staticmethod(lambda t: types.SimpleNamespace(TORQUE_MAX=10.0))


motor_utils.MotorType = MotorType
for name, module in {"can": can, "i2rt": types.ModuleType("i2rt"), "i2rt.motor_drivers": types.ModuleType("i2rt.motor_drivers"),
                     "i2rt.motor_drivers.utils": motor_utils}.items():
    sys.modules.setdefault(name, module)

from ora.robot import gripper_mode as gm  # noqa: E402
from ora.robot import yam_hardware  # noqa: E402

class Bus:  # the DM4310 at ID 7: mode register reads / writes, power on/off, feedback replies
    def __init__(self, mode):
        self.mode, self.sent, self.queue = mode, [], []

    def send(self, msg):
        self.sent.append((msg.arbitration_id, msg.data))
        d = msg.data
        if msg.arbitration_id == 0x7FF and d[2] == 0x55:
            self.mode = struct.unpack_from("<I", d, 4)[0]
            self.queue.append(d)
        elif msg.arbitration_id == 0x7FF and d[2] == 0x33:
            self.queue.append(d[:4] + struct.pack("<I", self.mode))
        elif msg.arbitration_id == 7:
            self.queue.append(bytes((((d[7] == 0xFC) << 4) | 7, 1, 2, 3, 4, 5, 6, 7)))

    def recv(self, timeout):
        return types.SimpleNamespace(arbitration_id=0x17, data=self.queue.pop(0)) if self.queue else None


class Interface:
    def __init__(self, mode):
        self.bus, self.receive_mode = Bus(mode), types.SimpleNamespace(get_receive_id=lambda i: 0x10 + i)
        self.direct = []
        self.set_control = lambda *a: self.direct.append(a) or "mit"

    def _send_message_get_response(self, frame_id, motor_id, data):
        self.bus.sent.append((frame_id, bytes(data)))
        return b"reply"

    def parse_recv_message(self, reply, motor_type):
        return ("parsed", reply)


class Chain:
    def __init__(self, mode=gm.MIT, kp=0.0):
        self.motor_list = [(i, MotorType.DM4340) for i in range(1, 7)] + [(7, MotorType.DM4310)]
        self.motor_interface, self.command_lock, self.running = Interface(mode), Lock(), True
        self.commands = [types.SimpleNamespace(kp=kp)]


def test_startup_enters_force_pos():
    chain = Chain()
    drive = gm.GripperMode(chain)
    bus = chain.motor_interface.bus
    assert drive.mode == gm.FORCE_POS and bus.mode == gm.FORCE_POS
    assert [(i, d.hex()) for i, d in bus.sent] == [
        (0x7FF, "0700330a00000000"), (7, "fffffffffffffffd"), (0x7FF, "0700550a04000000"), (0x7FF, "0700330a00000000"),
        (7, "fffffffffffffffc")]


def test_force_pos_frame_bytes():
    chain = Chain()
    drive = gm.GripperMode(chain)
    drive.set_velocity_limit(12.34)
    drive.torque_cap_nm = 1.5
    bus = chain.motor_interface.bus
    bus.sent.clear()
    assert chain.motor_interface.set_control(7, MotorType.DM4310, 0.25, 0, 20.0, 0.5, 0) == ("parsed", b"reply")
    chain.motor_interface.set_control(7, MotorType.DM4310, 0.25, 0, 0.0, 0.5, 0)  # relax: zero current
    assert bus.sent == [(0x307, struct.pack("<fHH", 0.25, 1234, 1500)), (0x307, struct.pack("<fHH", 0.25, 1234, 0))]
    chain.motor_interface.set_control(3, MotorType.DM4340, 0.1, 0, 80, 5, 0)  # arm joints stay on the SDK's MIT path
    assert chain.motor_interface.direct == [(3, MotorType.DM4340, 0.1, 0, 80, 5, 0)]
    with pytest.raises(ValueError):
        chain.motor_interface.set_control(7, MotorType.DM4310, float("nan"), 0, 20.0, 0.5, 0)


def test_guards():
    chain = Chain()
    drive = gm.GripperMode(chain)
    for bad in (0.05, 30.5, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            drive.set_velocity_limit(bad)
    for bad in (-0.1, 3.01):
        with pytest.raises(ValueError):
            drive.select(gm.MIT, bad)
    with pytest.raises(ValueError):
        drive.select(2)
    chain.commands[-1].kp = 10.0  # held: no mode or limit changes
    assert drive.select(gm.MIT) is False and drive.set_velocity_limit(5.0) is False and drive.mode == gm.FORCE_POS
    chain.commands[-1].kp = 0.0
    assert drive.select(gm.FORCE_POS, 2.0) is True and drive.torque_cap_nm == 2.0  # same mode: cap only, no frames
    assert drive.select(gm.MIT) is True and drive.mode == gm.MIT and chain.motor_interface.bus.mode == gm.MIT
    assert drive.set_velocity_limit(5.0) is False  # velocity only in FORCE_POS
    chain.motor_interface.bus.mode = 9  # register disagrees: refuse and stop the chain
    with pytest.raises(RuntimeError):
        drive.select(gm.FORCE_POS)
    assert chain.running is False


def test_prepare_calibration():
    interface = Interface(gm.FORCE_POS)
    gm.prepare_calibration(interface)
    assert interface.bus.mode == gm.MIT
    with pytest.raises(RuntimeError):
        gm.prepare_calibration(Interface(7))


class Limiter:
    def __init__(self):
        self.calls, self._is_clogged, self._gripper_adjusted_qpos = 0, True, 0.3
        self._past_gripper_effort_buffer = types.SimpleNamespace(timestamps=np.ones(4), write_idx=3)

    def update(self, state):
        self.calls += 1
        return state["target_qpos"] * 0.5


def test_limiter_only_in_mit_and_reset_on_mode_change():
    drive, limiter = types.SimpleNamespace(mode=gm.MIT), Limiter()
    gated = gm.ModeGatedLimiter(limiter, drive)
    assert gated.update({"target_qpos": 1.0}) == 0.5 and limiter.calls == 1
    assert limiter._is_clogged is False and limiter._gripper_adjusted_qpos is None
    assert not limiter._past_gripper_effort_buffer.timestamps.any() and limiter._past_gripper_effort_buffer.write_idx == 0
    limiter._is_clogged = True
    gated.update({"target_qpos": 1.0})
    assert limiter._is_clogged is True  # same mode: state kept
    drive.mode = gm.FORCE_POS
    assert gated.update({"target_qpos": 1.0}) == 1.0 and limiter.calls == 2 and limiter._is_clogged is False
    assert gated.calls == 2  # attribute passthrough


def test_measured_motion_trips():
    m = yam_hardware.MeasuredMotionMonitor()
    z = np.zeros(14)
    assert m.evaluate(z, z, z, z, None, now=0.0, wall_time=0.0) is None
    assert str(m.evaluate(z, z, z, z, None, now=1.0, wall_time=1.0)).startswith("stale_feedback")
    m = yam_hardware.MeasuredMotionMonitor()
    fast = z.copy(); fast[2] = 7.0  # noqa: E702
    assert m.evaluate(z, fast, z, z, None, now=0.0, wall_time=0.0) is None  # dwell 0.02 s
    assert str(m.evaluate(z, fast, z, z + 0.03, None, now=0.03, wall_time=0.03)).startswith("measured_overspeed: left_joint3")
    gripper = z.copy(); gripper[6] = 50.0  # noqa: E702
    m = yam_hardware.MeasuredMotionMonitor()
    assert m.evaluate(z, gripper, z, z, None, now=0.0, wall_time=0.0) is None
    assert m.evaluate(z, gripper, z, z + 0.05, None, now=0.05, wall_time=0.05) is None  # grippers unlimited
