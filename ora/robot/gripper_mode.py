"""DM4310 gripper modes on the YAM's two CAN buses include MIT (the SDK's position PD + its clog limiter) or FORCE_POS (the drive's own position loop with
a motor velocity limit and a current cap). The clog limiter runs only in MIT: it models torque as kp * (target - pos),
which FORCE_POS does not obey, so pressing on the open stop would latch a false clog that never clears."""

import math
import struct
import time

MIT, FORCE_POS = 1, 4
NAMES = {MIT: "MIT", FORCE_POS: "FORCE_POS"}
GRIPPER_ID, MODE_REGISTER = 7, 10
VELOCITY_RAD_S, TORQUE_NM = 30.0, 3.0  # FORCE_POS maxima (motor rad/s, N·m)


def exchange(interface, frame_id, data, matches):
    import can

    expected_id = interface.receive_mode.get_receive_id(GRIPPER_ID)
    interface.bus.send(can.Message(arbitration_id=frame_id, is_extended_id=False, data=data))
    deadline = time.monotonic() + 0.012
    while (remaining := deadline - time.monotonic()) > 0:
        reply = interface.bus.recv(remaining)
        if reply is None:
            break
        if reply.arbitration_id == expected_id and len(reply.data) == 8 and matches(reply.data):
            return reply.data
    raise RuntimeError("Timed out waiting for a matching gripper acknowledgment")


def mode_register(interface):
    header = bytes((GRIPPER_ID, 0, 0x33, MODE_REGISTER))
    reply = exchange(interface, 0x7ff, header + bytes(4), lambda data: data[:4] == header)
    return struct.unpack_from("<I", reply, 4)[0]


def power(interface, enabled):
    data = [0xff] * 7 + [0xfc if enabled else 0xfd]
    status = (int(enabled) << 4) | GRIPPER_ID
    # Register replies also begin with ID 7. Power acknowledgments are motor feedback.
    exchange(interface, GRIPPER_ID, data, lambda r: r[0] == status and r[1:4] not in
             (bytes((0, 0x33, MODE_REGISTER)), bytes((0, 0x55, MODE_REGISTER))))


def set_disabled_mode(interface, mode):
    import can

    header = bytes((GRIPPER_ID, 0, 0x55, MODE_REGISTER))
    interface.bus.send(can.Message(arbitration_id=0x7ff, is_extended_id=False, data=header + struct.pack("<I", mode)))
    for _ in range(5):  # writes update RAM: verify a fresh register read, allowing for a pending write ACK
        time.sleep(0.004)
        try:
            if mode_register(interface) == mode:
                return
        except RuntimeError:
            continue
    raise RuntimeError("Gripper mode register readback failed")


def prepare_calibration(interface):
    """Recover an interrupted FORCE_POS session before the SDK's MIT calibration."""
    current = mode_register(interface)
    if current == FORCE_POS:
        power(interface, False)
        set_disabled_mode(interface, MIT)
    elif current != MIT:
        raise RuntimeError(f"Unexpected DM4310 calibration mode {current}")


class ModeGatedLimiter:
    """The SDK clog limiter only in MIT, fresh after every mode change (one compare per servo tick, no I/O)."""

    def __init__(self, limiter, drive):
        self.limiter, self.drive, self.mode = limiter, drive, None

    def update(self, gripper_state):
        if self.drive.mode != self.mode:
            self.mode = self.drive.mode
            limiter, history = self.limiter, self.limiter._past_gripper_effort_buffer
            limiter._is_clogged = False
            limiter._gripper_adjusted_qpos = None
            history.timestamps.fill(0.0)  # outside every averaging window
            history.write_idx = 0
        if self.mode == FORCE_POS:
            return gripper_state["target_qpos"]
        return self.limiter.update(gripper_state)

    def __getattr__(self, name):
        return getattr(self.limiter, name)


class GripperMode:
    """One arm's gripper drive. Starts (after the SDK's MIT calibration) in verified FORCE_POS or stays
    in MIT when requested with ``initial=MIT``."""

    def __init__(self, chain, initial=FORCE_POS):
        from i2rt.motor_drivers.utils import MotorType

        if tuple(chain.motor_list[-1]) != (GRIPPER_ID, MotorType.DM4310):
            raise ValueError("Gripper mode control requires a DM4310 at CAN ID 7")
        self.chain, self.interface = chain, chain.motor_interface
        self.original_control = self.interface.set_control
        self.max_torque = MotorType.get_motor_constants(MotorType.DM4310).TORQUE_MAX
        self.torque_cap_nm, self.velocity_limit_rad_s, self.mode = TORQUE_NM, VELOCITY_RAD_S, MIT
        with chain.command_lock:
            self.interface.set_control = self.send
        if initial == MIT:
            with chain.command_lock:
                if mode_register(self.interface) != MIT:
                    raise RuntimeError("Gripper is not in MIT after calibration")
        elif not self.select(FORCE_POS):
            raise RuntimeError("Gripper must be relaxed to enter FORCE_POS after calibration")

    def select(self, mode, torque_cap_nm=TORQUE_NM):
        if not 0 <= torque_cap_nm <= TORQUE_NM:
            raise ValueError("Invalid FORCE_POS torque cap")
        if mode not in (MIT, FORCE_POS):
            raise ValueError("Unsupported gripper mode")
        with self.chain.command_lock:
            if self.chain.commands[-1].kp != 0:
                return False
            if self.mode == mode:
                self.torque_cap_nm = torque_cap_nm
                return True
            try:
                if mode_register(self.interface) != self.mode:
                    raise RuntimeError("Gripper mode differs from manager state")
                power(self.interface, False)
                set_disabled_mode(self.interface, mode)
                power(self.interface, True)
            except Exception:
                self.chain.running = False
                raise
            self.torque_cap_nm, self.mode = torque_cap_nm, mode
            return True

    def set_velocity_limit(self, velocity_rad_s):
        if not math.isfinite(velocity_rad_s) or not 0.1 <= velocity_rad_s <= VELOCITY_RAD_S:
            raise ValueError("Invalid FORCE_POS velocity limit")
        with self.chain.command_lock:
            if self.mode != FORCE_POS or self.chain.commands[-1].kp != 0:
                return False
            self.velocity_limit_rad_s = float(velocity_rad_s)
            return True

    def send(self, motor_id, motor_type, pos, vel, kp, kd, torque):
        if motor_id != GRIPPER_ID or self.mode == MIT:
            return self.original_control(motor_id, motor_type, pos, vel, kp, kd, torque)
        if not math.isfinite(pos) or not math.isfinite(kp):
            raise ValueError("Nonfinite FORCE_POS command")
        # SDK relax/fault commands use zero kp. Keep their gripper torque at zero.
        current_limit = int(10000 * self.torque_cap_nm / self.max_torque) if kp > 0 else 0
        data = struct.pack("<fHH", pos, int(round(100 * self.velocity_limit_rad_s)), current_limit)
        reply = self.interface._send_message_get_response(0x300 + motor_id, motor_id, data)
        return self.interface.parse_recv_message(reply, motor_type)
