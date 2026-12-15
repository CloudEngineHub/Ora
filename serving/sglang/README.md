# SGLang streaming server

One SGLang engine serves multiple robot sessions on a GPU. Each session has its own recurrent state and attention history. The server accepts the playground’s MsgPack WebSocket protocol on `--port`. Optional `--yam-ports` starts an HTTP bridge per robot. Each bridge implements `GET /health`, `POST /reset` and `POST /act`, converts observations to policy inputs and returns five 14-joint targets at 30 Hz. The bridges communicate with the engine over a Unix socket.

## Run from source

From the checkout root, install the pinned SGLang environment, streaming patch, policy and drafter, then start the model host. Choose the preset and precision that the stations will use. [Playground quickstart](../../docs/playground-quickstart.md)

```bash
scripts/playground.sh --setup --preset real --engine sglang --precision fp8 \
  --gpus 0 --stations 0 --no-prewarm
```

For standalone serving with the optional YAM HTTP ports, run the command below from the checkout root. It loads the released FP8 policy. Set `SGLANG_PYTHON` to use another compatible installation.

```bash
scripts/playground_setup.sh --server-only --sglang --precision fp8
serving/sglang/run.sh .cache/models/policy-fp8 0 18060 \
  --quantization fp8 --prefill-graph breakable --max-context-tokens 65536 \
  --yam-ports 8202-8207 --engine-json '{"enable_mixed_chunk": true}'
```

Once the server is ready, check the first bridge from a second terminal on the same host.

```bash
curl --fail http://127.0.0.1:8202/health
```

The launcher binds to `127.0.0.1` and uses a file rendezvous for torch.distributed. `--max-clients` sizes the CUDA graphs, prefill buckets and concurrent requests. `--dflash DIR` points the standalone server to a drafter in SGLang format. The playground launcher prepares this serving layout. [Drafter conversion](../../scripts/export/README.md)

## Historical H200 measurements

The following p50 latencies include HTTP, image decoding and inverse kinematics at 16k context with an FP8 policy. Five steps at 30 Hz give an action chunk a 166.7 ms budget.

| Robots per H200 | Plain decode | DFlash2 |
|---|---:|---:|
| 1 | 126 ms | 165 ms |
| 2 | 163 ms | 205 ms |
| 3 | 190 ms | |
| 4 | 224 ms | |
| 6 | 290 ms | 344 ms |

On the measured real episodes, the drafter accepted an average of 6.07 tokens and reduced median reasoning latency from 589 to 254 ms. Drafting on action turns added about 36–40 ms. Each observation comprised about 1.1k tokens. Prefill for the 24 recurrent layers took about 50–60 ms per step. An earlier implementation used an extra prefill request of about 85 ms and up to 24 ms per step for mask processing. The streaming server commits eviction on the action request and applies per-row sampling on the GPU.

## Check session isolation

Start the WebSocket server with `--deterministic`. This client compares each robot's transcript when running alone and concurrently. Use a Python environment with NumPy, Pillow, MsgPack and WebSockets installed.

```bash
PYTHONPATH="$PWD:$PWD/serving/sglang" envs/sglang/.venv/bin/python \
  serving/sglang/scripts/isolation_test.py ws://127.0.0.1:18060 --clients 4
```
