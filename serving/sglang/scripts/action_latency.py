"""Replay recorded observations against the upstream Ora engine, as in cookbook section 4.2."""

import asyncio
import time
import uuid
from contextlib import AsyncExitStack

import numpy as np
import torch
from sglang.srt.sampling.custom_logit_processor import CustomLogitProcessor

from ora.inference.streaming.backend import StreamingObservation

CAMERAS = {"base_0_rgb": (540, 960), "left_wrist_0_rgb": (360, 640), "right_wrist_0_rgb": (360, 640)}
CLIENTS, WARMUP, STEPS = 6, 2, 16


class ActionOnlyProcessor(CustomLogitProcessor):
    """All benchmark clients and draft verification rows use the same FSQ vocabulary."""

    supports_uncommitted_output_ids = True

    def __call__(self, logits, custom_param_list):
        lo, hi = custom_param_list[0]["action_range"]
        if not 0 <= lo < hi <= logits.shape[-1]:
            raise ValueError("Serving logits do not cover the action vocabulary")
        logits[..., :lo] = -torch.inf
        logits[..., hi:] = -torch.inf
        return logits


def action_range(schedule):
    """The released FSQ tokenizer uses five identical contiguous slots."""
    if len(schedule) != 5 or not schedule[0]:
        raise ValueError("The action latency benchmark expects five nonempty slots")
    lo, hi = min(schedule[0]), max(schedule[0]) + 1
    allowed = set(range(lo, hi))
    if any(set(slot) != allowed for slot in schedule):
        raise ValueError("The benchmark requires the same contiguous action vocabulary for every slot")
    return lo, hi


def prepare_replay(policy, path):
    """Build all inputs before timing. Each client gets its own chronological camera and state sequence."""
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in (*CAMERAS, "state")}
    shape = (CLIENTS, WARMUP + STEPS)
    for key, dims in CAMERAS.items():
        if arrays[key].shape != (*shape, *dims, 3) or arrays[key].dtype != np.uint8:
            raise ValueError(f"Expected {key} as RGB uint8 with shape {(*shape, *dims, 3)}")
    state = arrays["state"]
    if state.shape != (*shape, 20) or not np.isfinite(state).all():
        raise ValueError("Expected one finite 20-dimensional state per observation")
    replay = []
    for client in range(CLIENTS):
        requests = []
        for step in range(WARMUP + STEPS):
            obs = StreamingObservation(
                observation_seq=step,
                capture_time_ns=0,
                deadline_budget_ms=166.7,
                images=tuple(arrays[key][client, step] for key in CAMERAS),
                state=state[client, step].astype(np.float32),
            )
            turn = policy.prepare_gpu(obs, None)
            ids = turn.input_ids.tolist()
            visual = ids.count(policy.image_token_id)
            if visual != 950:
                raise ValueError(f"The real camera preset needs 950 visual tokens, got {visual}")
            requests.append(
                {
                    "input_ids": ids,
                    "image_data": [
                        {
                            "format": "processor_output",
                            "input_ids": ids,
                            "pixel_values": turn.pixel_values,
                            "image_grid_thw": turn.image_grid_thw,
                        }
                    ],
                    "session_params": {
                        "evict_attention_to": 0,
                        "mrope_positions": (turn.position_ids.reshape(3, -1) + 16 * step).tolist(),
                    },
                    "sampling_params": {
                        "temperature": 0,
                        "max_new_tokens": 5,
                        "stop_token_ids": [policy.protocol.stop_token_id],
                        "stop_token_ids_only": True,
                    },
                }
            )
        replay.append(requests)
    torch.cuda.synchronize()
    return replay


async def measure(engine, replay, schedule):
    """Time engine requests including output delivery. No per-step barrier, rendering, FSQ or robot I/O."""
    from sglang.srt.managers.io_struct import CloseSessionReqInput, OpenSessionReqInput

    manager = engine.tokenizer_manager
    bounds = action_range(schedule)
    processor = ActionOnlyProcessor.to_str()
    allowed = [set(slot) for slot in schedule]
    rows = []

    async def drive(client, indices):
        for step in indices:
            request = replay[client][step]
            start = time.perf_counter()
            out = await engine.async_generate(rid=f"{ids[client]}:{step}", **request)
            end = time.perf_counter()
            meta = out["meta_info"]
            tokens = list(out["output_ids"])
            rows.append(
                {
                    "client": client,
                    "step": step,
                    "warmup": step < WARMUP,
                    "latency_ms": 1000 * (end - start),
                    "prompt_tokens": meta["prompt_tokens"],
                    "cached_tokens": meta["cached_tokens"],
                    "output_ids": tokens,
                    "finish": meta["finish_reason"]["type"],
                    "valid_action": len(tokens) == 5 and all(t in slot for t, slot in zip(tokens, allowed)),
                }
            )

    async def phase(indices):
        async with asyncio.TaskGroup() as tasks:
            for client in range(CLIENTS):
                tasks.create_task(drive(client, indices))

    ids = [uuid.uuid4().hex for _ in range(CLIENTS)]
    async with AsyncExitStack() as opened:
        for sid, requests in zip(ids, replay, strict=True):
            req = OpenSessionReqInput(
                session_id=sid, capacity_of_str_len=1 << 30, streaming=True, attention_eviction=True
            )
            if await manager.open_session(req, None) != sid:
                raise RuntimeError("SGLang rejected the benchmark session")
            opened.push_async_callback(manager.close_session, CloseSessionReqInput(session_id=sid))
            for request in requests:
                request["session_params"]["id"] = sid
                request["custom_logit_processor"] = processor
                request["sampling_params"]["custom_params"] = {"action_range": bounds}
        await phase(range(WARMUP))
        print(f"Completed {len(rows)} warmup observations", flush=True)
        start = time.perf_counter()
        await phase(range(WARMUP, WARMUP + STEPS))
        elapsed = time.perf_counter() - start

    measured = [row for row in rows if not row["warmup"]]
    ms = np.array([row["latency_ms"] for row in measured])
    return {
        "decoding": "greedy_action_only",
        "action_range": bounds,
        "clients": CLIENTS,
        "warmup_per_client": WARMUP,
        "steps": len(measured),
        "p50_ms": float(np.median(ms)),
        "p99_ms": float(np.percentile(ms, 99)),
        "fraction_within_166_7_ms": float((ms <= 166.7).mean()),
        "elapsed_s": elapsed,
        "steps_per_s": len(measured) / elapsed,
        "hz_per_client": STEPS / elapsed,
        "max_cached_tokens": max(row["cached_tokens"] for row in rows),
        "mean_prompt_tokens": float(np.mean([row["prompt_tokens"] for row in measured])),
        "errors": sum(row["finish"] not in ("stop", "length") or not row["valid_action"] for row in rows),
        "rows": rows,
    }
