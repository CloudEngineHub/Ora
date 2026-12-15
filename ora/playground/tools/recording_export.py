"""Export one episode recording (station .mcap, plus the sim's .mjb / .simstate.npz when present) to plain files.

  python ora/playground/tools/recording_export.py EPISODE.mcap OUT_DIR [--fps 30]

OUT_DIR gets:
- <camera>.mp4: each camera's model frames (H.264 decoded and re-encoded, crf 18), one frame per policy capture;
- events.jsonl: every JSON topic in log order (episode start / end, the model protocol events: routes, text, chats,
  reasoning, done, errors; observations and actions without images);
- state.csv: per tick, sim time + measured and commanded joints (/state, /action_intp);
- body_poses.npz (sim only): per sample time, every body's world position and wxyz quaternion, from the saved scene
  and state (mj_kinematics), with body names: what a renderer such as Blender needs to replay the episode.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mcap")
    p.add_argument("out")
    p.add_argument("--fps", type=float, default=30.0)
    a = p.parse_args()
    import av
    from mcap.reader import make_reader
    from mcap_protobuf.decoder import DecoderFactory

    src, out = Path(a.mcap), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    enc, events, ticks = {}, open(out / "events.jsonl", "w"), {}
    pb, decoders = DecoderFactory(), {}
    with open(src, "rb") as f:
        for schema, channel, message in make_reader(f).iter_messages(log_time_order=True):
            topic, t = channel.topic, message.log_time
            if channel.message_encoding == "json":
                events.write(json.dumps({"topic": topic, "log_time_ns": t, **json.loads(message.data)}) + "\n")
                continue
            if channel.id not in decoders:
                decoders[channel.id] = pb.decoder_for(channel.message_encoding, schema)
            proto = decoders[channel.id](message.data)
            if schema.name == "foxglove.CompressedVideo":
                cam = topic.rsplit("/", 1)[-1]
                if cam not in enc:
                    dec = av.CodecContext.create("h264", "r")
                    box = av.open(str(out / f"{cam}.mp4"), "w")
                    enc[cam] = [dec, box, None]
                dec, box, st = enc[cam]
                for frame in dec.decode(av.Packet(proto.data)):
                    if st is None:
                        st = enc[cam][2] = box.add_stream("libx264", rate=int(a.fps))
                        st.width, st.height, st.pix_fmt, st.options = frame.width, frame.height, "yuv420p", {"crf": "18"}
                    for pkt in st.encode(frame.reformat(format="yuv420p")):
                        box.mux(pkt)
            elif schema.name == "foxglove.JointStates" and topic in ("/state", "/action_intp"):
                row = ticks.setdefault(t, {})
                for j in proto.joints:
                    row[f"{topic[1:]}.{j.name}"] = j.position
    events.close()
    for dec, box, st in enc.values():
        if st is not None:
            for pkt in st.encode():
                box.mux(pkt)
        box.close()
    if ticks:
        cols = sorted({k for r in ticks.values() for k in r})
        with open(out / "state.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["log_time_ns", *cols])
            for t in sorted(ticks):
                w.writerow([t, *(ticks[t].get(c, "") for c in cols)])
    stem = str(src)[: -len(".mcap")]
    if Path(stem + ".mjb").exists() and Path(stem + ".simstate.npz").exists():
        import mujoco

        m = mujoco.MjModel.from_binary_path(stem + ".mjb")
        d, s = mujoco.MjData(m), np.load(stem + ".simstate.npz")
        xpos = np.empty((len(s["time"]), m.nbody, 3))
        xquat = np.empty((len(s["time"]), m.nbody, 4))
        for i in range(len(s["time"])):
            d.qpos[:], d.mocap_pos[:], d.mocap_quat[:] = s["qpos"][i], s["mocap_pos"][i], s["mocap_quat"][i]
            mujoco.mj_kinematics(m, d)
            xpos[i], xquat[i] = d.xpos, d.xquat
        np.savez(out / "body_poses.npz", time=s["time"], xpos=xpos, xquat=xquat, body=np.array([m.body(b).name for b in range(m.nbody)]))
    print(json.dumps({"out": str(out), "videos": sorted(enc), "ticks": len(ticks), "body_poses": (out / "body_poses.npz").exists()}))


if __name__ == "__main__":
    main()
