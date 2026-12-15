"""Load-time pieces of a mixed NVFP4/FP8 server (SM120: RTX PRO 6000 Blackwell, RTX 5090).

The policy checkpoint holds its 64 MLP linears as packed NVFP4; every other decoder projection keeps
the FP8-row path of the plain server and the vision tower stays BF16. Here: tune TensorRT-LLM's NVFP4 GEMM for the
shapes the server runs, send single-row decode straight to the CUDA-core NVFP4 GEMV, and (optional) run the DFlash2
drafter's MLPs as NVFP4 from calibrated activation maxima.
"""

from __future__ import annotations

import copy
import json
import types
from pathlib import Path

import torch


def nvfp4_linears(model):
    return [
        (n, m)
        for n, m in model.named_modules()
        if type(getattr(m, "quant_method", None)).__name__ == "NVFP4LinearMethod"
    ]


def tune(model, rows=(1, 16, 1024)) -> None:
    """Autotune the NVFP4 GEMM once per (in, out) shape and row count, before any CUDA graph is captured."""
    from tensorrt_llm._torch.autotuner import autotune

    shapes = {}
    for _, m in nvfp4_linears(model):
        shapes.setdefault((m.in_features, m.out_features), m)
    with torch.inference_mode():
        for (k, _), m in shapes.items():
            for r in rows:
                x = torch.randn((r, k), device=m.weight.device, dtype=torch.bfloat16) * 0.1
                before = m.quant_method.apply(m, x, None)
                with autotune(tune_mode=True, skip_dynamic_tuning_buckets=True):
                    after = m.quant_method.apply(m, x, None)
                torch.cuda.synchronize()
                # a tactic may change the reduction order: equal within BF16 rounding
                torch.testing.assert_close(after, before, atol=0.03, rtol=0.03)
    print(f"NVFP4_TUNED {len(shapes) * len(rows)} (shape, rows) pairs", flush=True)


def install_direct_decode(model) -> int:
    """Single-row decode: quantize the row and call the CUDA-core NVFP4 GEMV, without the scale swizzle round trip."""
    count = 0
    for _, m in nvfp4_linears(model):
        if (m.mapping is not None and m.mapping.tp_size != 1) or m.input_scale is None or m.force_dynamic_quantization:
            continue
        method = copy.copy(m.quant_method)
        original = method.apply

        def apply(self, module, x, bias, _original=original):
            if not isinstance(x, torch.Tensor) or x.dtype != torch.bfloat16 or x.numel() != module.in_features:
                return _original(module, x, bias)
            shape = x.shape
            x = x.reshape(1, shape[-1])
            if module.pre_quant_scale is not None:
                x = x * module.pre_quant_scale
            packed, scales = torch.ops.trtllm.fp4_quantize(x, module.input_scale, 16, False, False)
            y = torch.ops.trtllm.cuda_core_nvfp4_gemm(
                packed, module.weight, scales, module.weight_scale, module.alpha, bias, module.dtype
            )
            return y.reshape(*shape[:-1], module.out_features)

        method.apply = types.MethodType(apply, method)
        m.quant_method = method
        count += 1
    print(f"NVFP4_DIRECT_DECODE {count}", flush=True)
    return count


def optimize(model) -> int:
    """Everything a loaded NVFP4 policy needs; a checkpoint without NVFP4 linears is left as it is."""
    if not nvfp4_linears(model):
        return 0
    tune(model)
    return install_direct_decode(model)


def load_mixed_draft_linears(
    model, drafter_dir: Path, calibration: Path | None, *, device="cuda"
) -> tuple[dict, list[dict]]:
    """Pack calibrated drafter MLPs once, before loading the remaining drafter weights or capturing graphs."""
    from safetensors import safe_open
    from tensorrt_llm._torch.autotuner import autotune

    config = json.loads((Path(drafter_dir) / "config.json").read_text())
    serialized = config.get("ora_precision") == "nvfp4"
    if serialized:
        if calibration is not None:
            raise ValueError("The packed drafter already includes its calibrated input scales")
        names = [
            f"layers.{i}.mlp.{p}.weight"
            for i in range(config["num_hidden_layers"])
            for p in ("gate_up_proj", "down_proj")
        ]
    else:
        maxima = json.loads(Path(calibration).read_text())["maxima"]
        names = list(maxima)
    templates = {(m.in_features, m.out_features): m for _, m in nvfp4_linears(model)}
    modules, records = {}, []
    checkpoint = Path(drafter_dir) / "model.safetensors"
    with (
        torch.inference_mode(),
        torch.random.fork_rng(devices=[device]),
        safe_open(str(checkpoint), framework="pt", device="cpu") as f,
    ):
        for name in names:
            if serialized:
                prefix = name.removesuffix(".weight")
                packed, scale, wf, af = (
                    f.get_tensor(f"{prefix}.{key}").to(device)
                    for key in ("packed_weight", "block_scale", "weight_quant", "input_quant")
                )
                n, packed_k = packed.shape
                k = 2 * packed_k
            else:
                if "gate_up" in name:
                    parts = (f.get_tensor(name.replace("gate_up", "gate")), f.get_tensor(name.replace("gate_up", "up")))
                    w = torch.cat(parts).to(device=device, dtype=torch.bfloat16)
                else:
                    w = f.get_tensor(name).to(device=device, dtype=torch.bfloat16)
                n, k = w.shape
                low, high = torch.aminmax(w)
                wf = (2688 / torch.maximum(-low, high).float().clamp_min(1e-8)).reshape(1)
                packed, scale = torch.ops.trtllm.fp4_quantize(w, wf, 16, False, True)
                del w
                af = torch.tensor([2688 / max(maxima[name], 1e-8)], device=device, dtype=torch.float32)
            module = copy.copy(templates[(k, n)])
            module._parameters = module._parameters.copy()
            module._buffers = module._buffers.copy()
            for attr, value in (
                ("weight", packed),
                ("weight_scale", scale),
                ("input_scale", af),
                ("weight_scale_2", 1 / wf),
                ("alpha", 1 / (wf * af)),
                ("inv_input_scale", af / 6),
            ):
                setattr(module, attr, torch.nn.Parameter(value, requires_grad=False))
            module.pre_quant_scale, module.force_dynamic_quantization = None, False
            x = torch.randn((16, k), device=device, dtype=torch.bfloat16) * 0.1
            with autotune(tune_mode=True, skip_dynamic_tuning_buckets=True):
                out = module.quant_method.apply(module, x, None)
            assert torch.isfinite(out).all(), name
            records.append({"name": name, "input_amax": 2688 / af.item(), "weight_bytes": packed.nbytes + scale.nbytes})
            modules[name] = module
    print(f"DRAFT_NVFP4 {len(modules)} MLP linears", flush=True)
    return modules, records


def install_mixed_draft(model, draft, drafter_dir: Path, calibration: Path) -> None:
    """Install calibrated MLPs for callers that already constructed the drafter."""
    cache = model.__dict__.setdefault("_mixed_draft_cache", {})
    key = id(draft.weights)
    if key not in cache:
        modules, _ = load_mixed_draft_linears(model, drafter_dir, calibration, device=draft.device)
        cache[key] = (draft.weights, modules)  # keeps the keyed weights alive
    _, modules = cache[key]
    draft._packed_linears.update(modules)
    for name in modules:
        draft.weights.pop(name, None)
        draft._fp8.pop(name, None)
