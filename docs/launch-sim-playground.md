# Launch the simulation playground

One GPU host runs everything: the model servers (SGLang), the simulated YAM stations and the web UI.

## 1. Start

```bash
scripts/playground.sh --setup --gpus 0 --stations 1     # first run: installs the environments, assets and model
```

Later starts do not need `--setup`. The default precision is `fp8`; `--precision mixed` serves the NVFP4 checkpoints
and `--precision bf16` the reference weights. To switch from the one-station example to four GPUs and 16 stations,
stop the running playground first. `--gpus` selects the model GPUs and `--station-gpus` selects the rendering GPUs.

```bash
scripts/playground.sh --stop
scripts/playground.sh --gpus 0,1,2,3 --stations 16 --station-gpus 0,1,2,3
```

## 2. Open the UI

Every listener is on `127.0.0.1`. From your computer:

```bash
ssh -N -L 18770:127.0.0.1:8770 <your-node>     # then open http://127.0.0.1:18770
```

## 3. Run a rollout

1. Open the Scene panel (right edge) and choose a task. The search box matches a task's name, id and instruction.
   Variation picks the seed of the scene. Confirm loads it.
2. The chat box holds the task's instruction. Keep it or type your own.
3. Press play. Ora's reasoning appears above the chat box, and the arms move in the 3D view and in the three camera
   feeds (top, left wrist, right wrist). The bottom-left readout shows the model's time per action chunk.
4. Pause stops the rollout where it is. Home returns the arms to the start pose. Choosing a task in the Scene panel
   loads a fresh scene.

The round button in the top bar records each episode to an MCAP file (cameras, joints, commands, model input and
output). `PLAYGROUND_TASK_DISPLAY=0` lists the tasks by id in the catalog's own order instead of the menu's display
names with the harder tasks last.

## 4. Host it for many visitors

Each visitor gets a station of their own, so `--stations` is the cap on people playing at once. The next visitor
sees a waiting page and uses no simulator or model time. Visits have no time limit or per-address cap by default.

| Variable | Effect |
|---|---|
| `PLAYGROUND_PLAY_SECONDS=300` | A visit's time at a station. After it the station is taken back and the page says "Server busy, please try again later." |
| `PLAYGROUND_COOLDOWN_SECONDS=60` | How long that address waits after a timed visit expires. Defaults to 60 seconds. |
| `PLAYGROUND_MAX_PER_IP=4` | Stations one address may hold at once. |
| `PLAYGROUND_LOCK_SETUP=1` | Cameras, preset and sim clock are fixed (read-only in the UI). |
| `PLAYGROUND_USAGE_FILE=/path/to/your/usage.json` | The web server keeps visitor, session and token totals there, with an hourly record beside it. Not shown to visitors. |
| `PLAYGROUND_ENGINE_PROFILE=fast` | Blackwell GPUs only: FlashInfer attention, FlashAttention-4 in the vision encoder, CUDA graphs and the drafter shortcuts. Unset (`reference`), the engines keep the eager reference settings. |

For a low model time under load keep about four stations per model GPU. On four RTX PRO 6000 Blackwell GPUs with
the NVFP4 policy and drafter, this serves 16 visitors at about 170 ms per action chunk (125 ms for one).
The setup step installs the mixed-precision pair on first use.

```bash
scripts/playground.sh --stop
PLAYGROUND_PLAY_SECONDS=300 PLAYGROUND_MAX_PER_IP=4 PLAYGROUND_LOCK_SETUP=1 \
PLAYGROUND_ENGINE_PROFILE=fast PLAYGROUND_ENGINE_JSON='"prefill_decode_interval": 5' \
scripts/playground.sh --setup --precision mixed --gpus 0,1,2,3 --stations 16 --station-gpus 0,1,2,3 \
  --max-clients 16 --sim-clock lockstep
```

`PLAYGROUND_ENGINE_JSON` adds SGLang engine settings and `PLAYGROUND_ENGINE_ENV` engine environment variables; both
win over the profile. With the NVFP4 drafter the fast profile leaves the drafter's tail and append CUDA graphs off,
because they fault under concurrent load.

## 5. Stop

```bash
scripts/playground.sh --stop
```

More: [quickstart](playground-quickstart.md) · [guide](playground.md) · [SGLang serving](../serving/sglang/README.md).
