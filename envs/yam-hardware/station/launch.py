#!/usr/bin/env python3
"""Start the YAM Box playground station (the real arms + cameras) or its web UI. The station uses
ora/playground/station_server.py --adapter yam_real with the yam_box rig config, rest pose and
gripper modes; the "real" preset (presets.py) carries the box's camera pipeline, decode, playback speed and gripper
start mode. The station also serves its 3D view (robot + box frame, live joints, chunk lines) on --port + 1."""

import argparse
import os
import time
from pathlib import Path

station = Path(__file__).resolve().parent
repo = station.parents[2]
python = str(repo / "envs/yam-hardware/.venv/bin/python")
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("component", choices=("station", "ui"))
parser.add_argument("--port", type=int, default=8790, help="station WebSocket (loopback)")
parser.add_argument("--ui-port", type=int, default=8080)
parser.add_argument("--usb-hub", action="append", default=[], metavar="DEVICE",
                    help="Linux USB hub name to keep awake for camera capture; repeat for each hub")
args = parser.parse_args()
os.chdir(repo)
os.environ["PYTHONPATH"] = str(repo)
if args.component == "station":
    # Hold the upstream USB hub awake while capturing from the head camera; Linux releases the handles on exit.
    for name in args.usb_hub:
        if not name or "/" in name or name in (".", ".."):
            parser.error("--usb-hub expects a device name under /sys/bus/usb/devices")
        device = Path("/sys/bus/usb/devices") / name
        for attempt in range(30):  # waking the parent hub can briefly re-enumerate its child
            try:
                bus, address = int((device / "busnum").read_text()), int((device / "devnum").read_text())
                fd = os.open(f"/dev/bus/usb/{bus:03}/{address:03}", os.O_RDONLY)
                break
            except OSError:
                if attempt == 29:
                    raise
                time.sleep(0.2)
        os.set_inheritable(fd, True)
    command = ["ora/playground/station_server.py", "--adapter", "yam_real", "--rig", "yam_box", "--preset", "real",
               "--rest-pose", str(station / "home.json"), "--port", str(args.port), "--view-port", str(args.port + 1)]
else:  # the model: ONE_MODEL_URL (a ws:// URL the UI may connect to), from the environment or ONE_MODEL_ENV_FILE
    default_env = Path.home() / ".config/ora/station.env"
    if not default_env.exists():
        default_env = Path.home() / ".config/one-model/station.env"
    env = Path(os.environ.get("ONE_MODEL_ENV_FILE", default_env))
    for line in env.read_text().splitlines() if env.exists() else ():
        key, sep, value = line.partition("=")
        if sep and key == "ONE_MODEL_URL" and key not in os.environ:
            os.environ[key] = value.strip().strip("'\042")
    command = ["ora/playground/server.py", "--host", "127.0.0.1", "--port", str(args.ui_port),
               "--station", f"ws://127.0.0.1:{args.port}", "--view-port", str(args.port + 1)]
    if os.environ.get("ONE_MODEL_URL"):
        command += ["--model", os.environ["ONE_MODEL_URL"]]
os.execv(python, [python, "-u", *command])
