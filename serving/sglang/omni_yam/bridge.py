"""One robot's YAM /act HTTP bridge (own process), backed by the engine over a Unix socket."""
import argparse
import logging

from omni_yam.act_server import AsyncChunkServer, serve
from omni_yam.remote import RemoteBackend

EMBODIMENT = "xdof_bimanual_chunk_rel_eef_rot6d_measured_anchor"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format=f"%(asctime)s yam-{args.port} %(levelname)s: %(message)s")
    bridge = AsyncChunkServer(RemoteBackend(args.socket), embodiment_id=EMBODIMENT, horizon=5, start_offset_steps=5,
                              mount_height_m=None)
    httpd = serve(bridge, args.host, args.port)
    logging.info("YAM /act robot bridge on http://%s:%d", args.host, args.port)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
