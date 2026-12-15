# YAM Box station

From the Ora checkout, run `scripts/playground_setup.sh --real` and assign the three RealSense cameras
and two CAN adapters to their roles. The station reads these serials from its local `playground.env`.
Put the model's WebSocket URL in `~/.config/ora/station.env`. For a model forwarded to local port 18371, use `ONE_MODEL_URL=ws://127.0.0.1:18371`. The UI service below reads this file at startup.

The station disables both arms' motors on its first stop signal (SIGINT / SIGTERM) and when a UI client disconnects
it returns to gravity compensation. Install the shutdown configuration before starting the services.

```bash
station_dir="$PWD/envs/yam-hardware/station"
install -Dm644 "$station_dir/yam-box-manager.service.d/shutdown.conf" \
  "$HOME/.config/systemd/user/yam-box-station.service.d/shutdown.conf"
systemctl --user daemon-reload
systemd-run --user --collect --unit=yam-box-station /usr/bin/python3 "$station_dir/launch.py" station
systemd-run --user --collect --unit=yam-box-ui /usr/bin/python3 "$station_dir/launch.py" ui   # 127.0.0.1:8080
```

If a camera's USB hub needs to stay awake during capture, append `--usb-hub DEVICE` to the
`launch.py station` command for each upstream hub, in parent-to-child order. Use the device names from
`/sys/bus/usb/devices` on that station.

Startup calibrates both grippers and selects FORCE_POS for the `real` preset. Support the arms and clear the jaws before startup or
shutdown. Stop the UI first, then the station; check its journal for disable acknowledgments from all seven motors
on each arm. A failed acknowledgment requires physical verification before the next launch. The UI takes the
`real` preset from the station; Settings › Gripper switches MIT / FORCE_POS and sets the FORCE_POS velocity and torque limits (with
gravity compensation on).
