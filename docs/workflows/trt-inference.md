# TensorRT inference

Run the policy server on the GPU host. The robot or simulator supplies observations and consumes the decoded actions over WebSocket. The `real` and `abc-sim` playground presets define the camera sizes, sampling parameters and serving precision.

```bash
scripts/playground_setup.sh --server-only --trt
scripts/export/serve_trt.sh --gpu 0 --preset real
```

Setup downloads the policy and matching DFlash2 drafter at their pinned Hugging Face revisions. For a simulator station, use `--preset abc-sim`. To use an existing compatible export, pass `--checkpoint /path/to/policy` and `--drafter /path/to/drafter`. The command accepts `--drafter none` for target-only decoding. [TensorRT-LLM environment](../../envs/trtllm/README.md)

The launcher binds to localhost on port 18371. In a second terminal on the GPU host, check readiness after startup warmup.

```bash
curl --fail http://127.0.0.1:18371/health
```

A robot on another host can connect through an SSH local port forward. Run the forward on the robot host and point the client at `ws://127.0.0.1:18371`.

```bash
ssh -N -L 127.0.0.1:18371:127.0.0.1:18371 <gpu-host>
```

## Policy contract

The released policy predicts five action rows for timesteps `[t+5, t+10)` from the pose measured at timestep `t`. Each arm contributes a position delta, a six-dimensional rotation delta and a gripper position. The 20-dimensional chunk lists the left arm first. The gripper entries are 9 and 19, with zero open and one closed. World-frame rotations compose as `R_goal = delta_R @ R_anchor`.

The checkpoint stores the embodiment `xdof_bimanual_chunk_rel_eef_rot6d_measured_anchor`, replan stride, delay, tokenizer and normalization settings. Its frozen FSQ codec emits five 4096-way tokens. Keep `action_config.json`, `ora_config.json`, the tokenizer files, normalization statistics and model weights together. The server validates their identities before it processes observations.

## Runtime settings

Use `scripts/export/serve_trt.sh --help` for launcher flags and `--print` to inspect the resolved checkpoint, camera sizes, context window and sampling settings. `--precision bf16` loads BF16 weights. `--precision fp8` loads the released row-scaled FP8 weights. `--precision mixed` selects the prepared NVFP4 policy and drafter on supported Blackwell GPUs.

Action turns evict transient attention history after the policy publishes the decoded chunk. Text turns retain their history. The recurrent state spans both turn types. The launcher explicitly enables fused recurrent approximation and uses fixed-capacity state padding. Policy behavior can vary with precision, sampling and camera geometry. [Hardware deployment](hardware-deployment.md)

## Historical startup and memory measurements

The first opening turn took 13–25 seconds in earlier cold-start measurements while kernels compiled, graphs captured and the allocator grew. The server now runs synthetic warmup turns before accepting the first client. On a 24 GB RTX 4090, serial loading of a 9B BF16 checkpoint used 17.87 GiB after initialization and peaked at 19.86 GiB during loading. [Environment measurements](../../envs/trtllm/README.md)
