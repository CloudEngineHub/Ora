# Real YAM station alignment

Simulation and the real station share the YAM inverse kinematics, 20D end-effector state encoder and joint playback. The `real` preset supplies the camera pipeline, decoding settings and timing for the default `yam_box` rig. The alternate `yam` rig uses its own camera geometry. Device serial numbers and any USB hubs that need to stay awake are configured on each station. [Setup and operator instructions](workflows/hardware-deployment.md)

## Hardware and control

| Setting | `yam_box` | `yam` |
|---|---|---|
| RGB capture | Three 1280 × 720 cameras at 30 Hz | Three 640 × 480 cameras at 30 Hz |
| Model inputs, height × width | Head 540 × 960, each wrist 360 × 640 | Head 320 × 512, each wrist 200 × 320 |
| Camera pipeline | Head crop 960 × 540 at (160, 180), wrists at half size | Head crops from the top, wrists from the center |
| Arm-base height for IK | 0.780 m | 0.750 m |
| IK continuity cost | `0.2 / (30 × control_dt)` | `0.3 / (30 × control_dt)` |
| Default gripper control | FORCE_POS following calibration, with MIT selectable | SDK MIT with clog limiter |

Both rigs use position gains `[80, 80, 80, 10, 10, 10, 20]` and damping gains `[5, 5, 5, 1.5, 1.5, 1.5, 0.5]`. The controller prepares five-row chunks at 30 Hz, holds a stationary arm within 2 mm and 1°, and uses the tail of the prepared plan to seed the next chunk. The historical comparison against mink measured a maximum absolute joint difference of `3.7e-9`. The compiled path uses MuJoCo 4.0.1, mink 1.3.0 and daqp 0.12.0. The station checks availability on startup and reports `mink_fallbacks`.

The real preset sends quality-85 JPEG frames, samples text at temperature 0.1 and top-k 10, and samples actions at temperature 0.6 and top-k 25. Default playback speed is 1.0. The first action following grounded chat can reuse the chat observation. The UI shows the camera frames used by the model and the measured robot pose. The optional exported 3D scene changes the robot drawn in the UI. [Playground controls and recording](playground.md)

## Fault handling and shutdown

The station latches a hold on a device or control fault. Each controllable arm keeps its last safe command or measured pose. Gravity compensation stays active on a relaxed arm. Healthy cameras continue streaming. The station suspends new chunks and observations until the operator presses **Resume** and the faults have cleared.

| Fault | Detector |
|---|---|
| Late camera frame | Age exceeds 250 ms, with a 1 s allowance for the first frame |
| Camera stream or timestamp failure | Reader reports a per-camera error, or sensor timestamps are unavailable during capture for 2 s |
| Arm feedback stale, invalid or absent | Age exceeds 100 ms, joint feedback is nonfinite, or the CAN chain reports a motor error |
| Measured arm overspeed | Above 6 rad/s for 20 ms |
| Leader/follower separation | Above 1 rad for 50 ms |
| Joint-limit, command-write or control-loop error | Logged by the SDK guard or station control tick |

At startup, arms stay in gravity compensation until all devices have been healthy for one continuous second. Home moves to the shared simulation rest pose. Zero Joint moves to zero joint angles with open grippers. Both use a return ramp of at least three seconds and report any arm that lacks control. A disconnected client returns the station to gravity compensation. A deliberate station shutdown runs the checked motor-disable sequence. [Station service and shutdown](../envs/yam-hardware/station/README.md)

## Historical model-link measurements

A five-row chunk leaves 133 ms for successor delivery at speed 1.0. The station measures the model server’s own time and the additional network delay. Three consecutive network-late chunks stop playback and offer a slower speed. The operator accepts the speed change.

| Model link | Ping | Round trip p50 / p90 | Model time |
|---|---|---|---|
| Direct through an authenticated gateway | 67 ms | 153 / 165 ms | 69 ms |
| Via an SSH hop on a third machine | 111 ms | 232 / 337 ms | 67 ms |

Near the model server the round trip measured about 100 ms at speed 1.0. The remote station needed about 0.6 or lower.

## Tests

The gripper and measured-motion tests exercise a simulated DM4310 bus. Playback tests compare the compiled controller with the bundled NumPy reference on generated inputs, including late chunks and alternating held arms. These tests run without connecting a physical rig.

```bash
env -u UV_PROJECT_ENVIRONMENT -u VIRTUAL_ENV uv sync --project envs/yam-hardware --locked
uv pip install --python envs/yam-hardware/.venv/bin/python pytest
PYTHONPATH=. envs/yam-hardware/.venv/bin/python -m pytest ora/tests/robot
```
