"""Pick this station's devices: which CAN adapter drives each arm and which RealSense is the head / each wrist camera.
A window lists what is plugged in (cameras with a live picture, CAN adapters with their interface names), one role
each; Save writes them into the station's gitignored playground.env (YAM_CAMERA_*, YAM_CAN_*, YAM_EXPOSURE_*_US; the
repo never names a serial), which the real station reads at start (yam_hardware.with_devices). No display: the same
choice in the terminal.

  envs/yam-hardware/.venv/bin/python -m ora.robot.devices [--text] [--out FILE]
  ... --top S --left S --right S --left-can S --right-can S [--exposure ROLE=US ...]   (no questions)
A camera whose auto-exposure is off (D405 firmwares differ: 5.16 overexposes next to 5.12) takes a fixed exposure in
µs (the window's Exposure box; blank = auto); the station applies it at start."""

from __future__ import annotations

import argparse
import os
import sys
import threading
from pathlib import Path

from ora.robot.yam_hardware import CAMERA_KEYS, CAMERA_ROLES, CAN_KEYS, CAN_ROLES, EXPOSURE_KEYS, env_path, read_env

CAMERA_LABELS = {"top": "Top (head)", "left": "Left wrist", "right": "Right wrist"}
CAN_LABELS = {"left": "Left arm", "right": "Right arm"}
NONE = "—"


def find_cans() -> list[dict]:
    """CAN interfaces with their USB adapter's serial (what resolve_can_serial matches)."""
    out = []
    for iface in sorted(Path("/sys/class/net").glob("can*")):
        dev = (iface / "device").resolve()
        serial = next(((p / "serial").read_text().strip() for p in (dev, *dev.parents) if (p / "serial").is_file()), None)
        state = (iface / "operstate").read_text().strip() if (iface / "operstate").exists() else "?"
        if serial:
            out.append({"serial": serial, "name": iface.name, "info": f"{iface.name} · {state}"})
    return out


def find_cameras() -> list[dict]:
    import pyrealsense2 as rs

    out = []
    for d in rs.context().query_devices():
        info = lambda k: d.get_info(k) if d.supports(k) else "?"  # noqa: E731
        out.append({"serial": info(rs.camera_info.serial_number), "name": info(rs.camera_info.name).replace("Intel RealSense ", ""),
                    "info": f"{info(rs.camera_info.name).replace('Intel RealSense ', '')} · fw {info(rs.camera_info.firmware_version)}"})
    return out


def current(path: Path) -> dict:  # the last pick, from playground.env
    env = read_env(path)
    return {"cameras": {r: env[k] for r, k in CAMERA_KEYS.items() if env.get(k)}, "cans": {r: env[k] for r, k in CAN_KEYS.items() if env.get(k)},
            "exposures_us": {r: int(env[k]) for r, k in EXPOSURE_KEYS.items() if env.get(k, "").isdigit()}}


def guess_can(name: str) -> str | None:  # an interface named for its arm (can_left, can_follow_r, ...)
    tail = name.lower().replace("-", "_").split("_")[-1]
    return "left" if tail in ("l", "left") else "right" if tail in ("r", "right") else None


def check(cams: dict, cans: dict) -> str | None:
    """cams / cans: role -> serial; None when every role has its own device."""
    for roles, got, what in ((CAMERA_ROLES, cams, "camera"), (CAN_ROLES, cans, "CAN adapter")):
        missing = [r for r in roles if not got.get(r)]
        if missing:
            return f"Pick a {what} for: {', '.join(missing)}"
        if len({got[r] for r in roles}) != len(roles):
            return f"Each {what} can have one role only"
    return None


def save(path: Path, cams: dict, cans: dict, found: dict, exposures: dict | None = None) -> None:
    """The pick into playground.env: its YAM_* device lines replaced, every other line kept."""
    names = {d["serial"]: d["info"] for d in found.get("cameras", []) + found.get("cans", [])}
    values = {**{CAMERA_KEYS[r]: cams[r] for r in CAMERA_ROLES}, **{CAN_KEYS[r]: cans[r] for r in CAN_ROLES},
              **{EXPOSURE_KEYS[r]: (exposures or {}).get(r) for r in CAMERA_ROLES}}
    lines = path.read_text().splitlines() if path.exists() else []
    head = "# This station's devices (ora.robot.devices): RealSense serials, CAN adapter serials, fixed exposures (µs)"
    keep = [x for x in lines if x.strip() != head and x.partition("=")[0].strip().removeprefix("export ").strip() not in values]
    block = [head] + [f"{k}={v}" + (f"  # {names[v]}" if v in names else "") for k, v in values.items() if v]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("\n".join([*keep, *([""] if keep and keep[-1].strip() else []), *block]) + "\n")
    os.replace(tmp, path)
    print(f"saved {path}: " + " ".join(f"{k}={v}" for k, v in values.items() if v))


class Previews:
    """A small live picture per camera (its own thread each), so the operator sees which one is the head."""

    def __init__(self, serials):
        import numpy as np
        import pyrealsense2 as rs

        self.frames, self.stop, self.pipes, self.sensors, self.rs = {}, threading.Event(), [], {}, rs
        for serial in serials:
            threading.Thread(target=self._run, args=(rs, np, serial), daemon=True).start()

    def _run(self, rs, np, serial):
        pipe = rs.pipeline()
        try:
            cfg = rs.config()
            cfg.enable_device(serial)
            cfg.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 15)
            profile = pipe.start(cfg)
            self.pipes.append(pipe)
            self.sensors[serial] = [x for x in profile.get_device().sensors if x.supports(rs.option.exposure)]
            while not self.stop.is_set():
                f = pipe.wait_for_frames(2000).get_color_frame()
                if f:
                    self.frames[serial] = np.asanyarray(f.get_data())[::2, ::2].copy()
        except Exception as exc:  # noqa: BLE001 - a preview only: the choice still works
            self.frames[serial] = f"no picture: {exc}"

    def exposure(self, serial, us):  # None: auto
        for x in self.sensors.get(serial, []):
            try:
                x.set_option(self.rs.option.enable_auto_exposure, 0 if us else 1)
                if us:
                    x.set_option(self.rs.option.exposure, float(us))
            except Exception:  # noqa: BLE001 - a preview only
                pass

    def close(self):
        self.stop.set()
        for pipe in self.pipes:
            try:
                pipe.stop()
            except Exception:  # noqa: BLE001
                pass


def window(path: Path, found: dict) -> bool:
    import tkinter as tk
    from tkinter import ttk

    from PIL import Image, ImageTk

    old = current(path)
    root = tk.Tk()
    root.title("YAM station devices")
    ttk.Label(root, text=f"Pick a role for each device, once each. Saved to {path}", padding=8).grid(row=0, column=0, columnspan=4, sticky="w")
    box = ttk.LabelFrame(root, text="Cameras", padding=8)
    box.grid(row=1, column=0, columnspan=4, sticky="ew", padx=8)
    cam_vars, pics, exp_vars = {}, {}, {}
    was = {v: k for k, v in old.get("cameras", {}).items()}
    for i, d in enumerate(found["cameras"]):
        pics[d["serial"]] = ttk.Label(box, text="starting…", width=40, anchor="center")
        pics[d["serial"]].grid(row=0, column=i, padx=6)
        ttk.Label(box, text=f"{d['serial']}\n{d['info']}", justify="center").grid(row=1, column=i)
        cam_vars[d["serial"]] = tk.StringVar(value=CAMERA_LABELS.get(was.get(d["serial"]), NONE))
        ttk.Combobox(box, textvariable=cam_vars[d["serial"]], values=[NONE, *CAMERA_LABELS.values()], state="readonly", width=14).grid(row=2, column=i, pady=4)
        row = ttk.Frame(box)
        row.grid(row=3, column=i)
        ttk.Label(row, text="Exposure µs (blank = auto)").pack(side="left")
        exp_vars[d["serial"]] = tk.StringVar(value=str((old.get("exposures_us") or {}).get(was.get(d["serial"])) or ""))
        ttk.Entry(row, textvariable=exp_vars[d["serial"]], width=8).pack(side="left", padx=4)
    if not found["cameras"]:
        ttk.Label(box, text="No RealSense camera found (plugged in? another program using it?)").grid(row=0, column=0)
    canbox = ttk.LabelFrame(root, text="CAN adapters", padding=8)
    canbox.grid(row=2, column=0, columnspan=4, sticky="ew", padx=8, pady=8)
    can_vars = {}
    was = {v: k for k, v in old.get("cans", {}).items()}
    for i, d in enumerate(found["cans"]):
        ttk.Label(canbox, text=f"{d['info']}    {d['serial']}").grid(row=i, column=0, sticky="w", padx=4)
        can_vars[d["serial"]] = tk.StringVar(value=CAN_LABELS.get(was.get(d["serial"]) or guess_can(d["name"]), NONE))
        ttk.Combobox(canbox, textvariable=can_vars[d["serial"]], values=[NONE, *CAN_LABELS.values()], state="readonly", width=12).grid(row=i, column=1, padx=6, pady=2)
    if not found["cans"]:
        ttk.Label(canbox, text="No CAN adapter found (plugged in? interface up?)").grid(row=0, column=0)
    status = ttk.Label(root, foreground="#b03030", padding=(8, 0))
    status.grid(row=3, column=0, columnspan=2, sticky="w")
    saved = [False]

    def picked():
        back = lambda labels, vars_: {r: s for s, v in vars_.items() for r, lab in labels.items() if v.get() == lab}  # noqa: E731
        return back(CAMERA_LABELS, cam_vars), back(CAN_LABELS, can_vars)

    def exposures():
        cams = picked()[0]
        out = {}
        for r, serial in cams.items():
            v = exp_vars[serial].get().strip()
            out[r] = int(v) if v.isdigit() and 1 <= int(v) <= 165000 else None
        return out

    def update(*_):
        bad = [s for s, v in exp_vars.items() if v.get().strip() and not (v.get().strip().isdigit() and 1 <= int(v.get()) <= 165000)]
        err = check(*picked()) or ("Exposure: a whole number of µs, 1-165000, or blank" if bad else None)
        status.config(text=err or "")
        ok.config(state="disabled" if err else "normal")

    def done(store):
        if store:
            save(path, *picked(), found, exposures())
            saved[0] = True
        root.destroy()

    ok = ttk.Button(root, text="Save", command=lambda: done(True))
    ok.grid(row=3, column=3, sticky="e", padx=8, pady=8)
    ttk.Button(root, text="Cancel", command=lambda: done(False)).grid(row=3, column=2, sticky="e", pady=8)
    for v in [*cam_vars.values(), *can_vars.values(), *exp_vars.values()]:
        v.trace_add("write", update)
    update()
    previews = Previews([d["serial"] for d in found["cameras"]])
    for serial, v in exp_vars.items():  # the picture follows the box
        v.trace_add("write", lambda *_, s=serial, v=v: previews.exposure(s, int(v.get()) if v.get().strip().isdigit() else None))
        root.after(1500, lambda s=serial, v=v: previews.exposure(s, int(v.get()) if v.get().strip().isdigit() else None))

    def tick():
        for serial, label in pics.items():
            f = previews.frames.get(serial)
            if isinstance(f, str):
                label.config(text=f, image="")
            elif f is not None:
                label.image = ImageTk.PhotoImage(Image.fromarray(f).resize((320, 240)))
                label.config(image=label.image, text="", width=0)
        root.after(100, tick)

    tick()
    try:
        root.mainloop()
    finally:
        previews.close()
    return saved[0]


def terminal(path: Path, found: dict) -> bool:
    old, picks = current(path), {}
    for key, roles, labels in (("cameras", CAMERA_ROLES, CAMERA_LABELS), ("cans", CAN_ROLES, CAN_LABELS)):
        devs = found[key]
        print(f"\n{key}:")
        for i, d in enumerate(devs, 1):
            print(f"  {i}. {d['serial']}  {d['info']}")
        picks[key] = {}
        for r in roles:
            default = next((i for i, d in enumerate(devs, 1) if d["serial"] == old.get(key, {}).get(r)), None)
            if default is None and key == "cans":
                default = next((i for i, d in enumerate(devs, 1) if guess_can(d["name"]) == r), None)
            a = input(f"{labels[r]} [1-{len(devs)}]{f' ({default})' if default else ''}: ").strip() or str(default or "")
            if not a.isdigit() or not 1 <= int(a) <= len(devs):
                print("not saved")
                return False
            picks[key][r] = devs[int(a) - 1]["serial"]
    err = check(picks["cameras"], picks["cans"])
    if err:
        print(f"not saved: {err}")
        return False
    save(path, picks["cameras"], picks["cans"], found, old.get("exposures_us"))
    return True


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=None, help="the env file (default: PLAYGROUND_ENV or the checkout's playground.env)")
    p.add_argument("--text", action="store_true", help="ask in the terminal, not in a window")
    for r in CAMERA_ROLES:
        p.add_argument(f"--{r}", help=f"{CAMERA_LABELS[r]} camera serial")
    for r in CAN_ROLES:
        p.add_argument(f"--{r}-can", help=f"{CAN_LABELS[r]} CAN adapter serial")
    p.add_argument("--exposure", action="append", default=[], metavar="ROLE=US", help="fixed exposure of the top / left / right camera")
    a = p.parse_args(argv)
    path = a.out or env_path()
    given = ({r: getattr(a, r) for r in CAMERA_ROLES}, {r: getattr(a, f"{r}_can") for r in CAN_ROLES})
    if any(v for g in given for v in g.values()):
        err = check(*given)
        if err:
            p.error(err)
        exposures = {}
        for e in a.exposure:
            role, _, us = e.partition("=")
            if role not in CAMERA_ROLES or not us.isdigit() or not 1 <= int(us) <= 165000:
                p.error(f"--exposure {e}: ROLE (top / left / right)=1-165000")
            exposures[role] = int(us)
        save(path, *given, {}, exposures)
        return 0
    found = {"cans": find_cans(), "cameras": []}
    try:
        found["cameras"] = find_cameras()
    except Exception as exc:  # noqa: BLE001
        print(f"cameras: {type(exc).__name__}: {exc}", file=sys.stderr)
    if not a.text and os.environ.get("DISPLAY"):
        try:
            return 0 if window(path, found) else 1
        except ImportError as exc:
            print(f"no window ({exc}): asking here", file=sys.stderr)
    return 0 if terminal(path, found) else 1


if __name__ == "__main__":
    sys.exit(main())
