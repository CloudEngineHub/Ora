"""Serve the custom Qwen3.5 TRT eviction runtime over the streaming protocol."""

from __future__ import annotations

import argparse
import asyncio
import copy
import gc
import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import torch

# Cap CPU threads for single-request inference before importing ora so
# runtime components inherit the low-latency setting.
torch.set_num_threads(1)

from ora.data.norm_stats import EmbodimentNormStats, NormStatsRegistry  # noqa: E402
from ora.data.robots import RobotCfg, get_robot_config  # noqa: E402
from ora.inference.checkpoint import native_config, stored_precision  # noqa: E402
from ora.inference.streaming import StreamingInferenceServer, StreamingServerCfg  # noqa: E402
from ora.inference.streaming.startup_warmup import DEFAULT_WARMUP_PROMPT, warm_up_backend  # noqa: E402
from ora.inference.streaming.trt_backend import (  # noqa: E402
    DEFAULT_CONTEXT_TOKENS,
    Qwen35TrtBackendCfg,
    Qwen35TrtStreamingBackend,
)
from ora.inference.trtllm._runtime import (  # noqa: E402
    DenseSharedLMHeadProjector,
    Qwen35EvictionRuntime,
    install_shared_lm_head_projector,
)
from ora.inference.trtllm.mtp_artifacts import validate_mtp_checkpoint  # noqa: E402
from ora.models.base_adapter import FMVLAAdapter  # noqa: E402
from ora.models.qwen3_5_action.config import Qwen3_5ActionModelCfg  # noqa: E402
from ora.models.qwen3_5_action.sidecar import (  # noqa: E402
    action_start_offset_from_sidecar,
    validate_action_sidecar_schema,
)
from ora.models.qwen3_vl_action.action_content import action_vocab_layout  # noqa: E402
from ora.models.tokenizers import ActionTokenizerCfg  # noqa: E402
from ora.utils.class_path import canonical_class_path, resolve_class  # noqa: E402


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _checkpoint_relative_file(checkpoint_dir: Path, relative_path: str, label: str) -> Path:
    relative = Path(relative_path)
    if relative.is_absolute() or len(relative.parts) != 1:
        raise ValueError(f"{label} must reference a checkpoint-root file, got {relative_path!r}")
    candidate = checkpoint_dir / relative
    resolved = candidate.resolve(strict=True)
    checkpoint_root = checkpoint_dir.resolve(strict=True)
    if not resolved.is_relative_to(checkpoint_root) or candidate.is_symlink() or not resolved.is_file():
        raise ValueError(f"{label} must resolve to a regular checkpoint file")
    return candidate


def _validate_artifact_metadata(engine_checkpoint: Path, field: str, metadata: object) -> str:
    if not isinstance(metadata, dict) or not isinstance(metadata.get("path"), str):
        raise ValueError(f"action sidecar field {field!r} is missing artifact path metadata")
    if not isinstance(metadata.get("sha256"), str):
        raise ValueError(f"action sidecar field {field!r} is missing artifact SHA-256 metadata")
    path = metadata["path"]
    artifact = _checkpoint_relative_file(engine_checkpoint, path, f"action sidecar field {field!r}")
    if metadata["sha256"] != _sha256(artifact):
        raise ValueError(f"engine action artifact {path!r} does not match its action sidecar")
    return path


def _resolved_action_tokenizer_config(
    engine_checkpoint: Path,
    serialized: dict,
) -> tuple[dict, set[str]]:
    tokenizer = ActionTokenizerCfg.model_validate(serialized)
    resolved = tokenizer.resolve_artifacts(engine_checkpoint, serialized)
    resolved_tokenizer = ActionTokenizerCfg.model_validate(resolved)
    checkpoint_root = engine_checkpoint.resolve(strict=True)
    artifact_paths = set()
    for field, raw_value in serialized.items():
        resolved_value = resolved.get(field)
        if not isinstance(raw_value, str) or not isinstance(resolved_value, str):
            continue
        relative = Path(raw_value)
        artifact = Path(resolved_value)
        if (
            not relative.is_absolute()
            and artifact.is_absolute()
            and artifact.is_file()
            and artifact.is_relative_to(checkpoint_root)
        ):
            artifact_paths.add(relative.as_posix())
    return resolved_tokenizer.model_dump(mode="json", serialize_as_any=True), artifact_paths


def _validate_engine_action_contract(
    engine_checkpoint: Path,
    cfg: Qwen3_5ActionModelCfg,
) -> None:
    hf_config = json.loads((engine_checkpoint / "config.json").read_text())
    action_metadata = hf_config.get("ora_action_config", hf_config.get("one_model_action_config"))
    if not isinstance(action_metadata, dict) or not isinstance(action_metadata.get("path"), str):
        raise ValueError("engine checkpoint is missing one_model_action_config metadata")
    action_sidecar_path = _checkpoint_relative_file(
        engine_checkpoint,
        action_metadata["path"],
        "one_model_action_config",
    )
    sidecar = json.loads(action_sidecar_path.read_text())
    schema_version = validate_action_sidecar_schema(action_metadata, sidecar)
    serialized_action_tokenizer = sidecar.get("action_tokenizer")
    if not isinstance(serialized_action_tokenizer, dict):
        raise ValueError("engine action sidecar is missing its serialized action_tokenizer config")
    resolved_action_tokenizer, tokenizer_artifact_paths = _resolved_action_tokenizer_config(
        engine_checkpoint,
        serialized_action_tokenizer,
    )
    token_layout = sidecar.get("token_layout")
    if not isinstance(token_layout, dict):
        raise ValueError("engine action sidecar is missing its token_layout")
    controls = token_layout.get("control_tokens", [])
    control_offset = token_layout.get("control_token_offset")
    if "control_token_offset" not in token_layout and controls == []:
        control_offset = token_layout["action_token_offset"] + token_layout["action_token_count"]
    base_token_count, action_token_count = action_vocab_layout(cfg)
    expected = {
        "action_protocol": cfg.action_protocol,
        "action_tokenizer": cfg.action_tokenizer.model_dump(mode="json", serialize_as_any=True),
        "state_tokenizer": cfg.state_tokenizer.model_dump(mode="json", serialize_as_any=True),
        "trained_replan_stride": cfg.trained_replan_stride,
        "trained_action_start_offset_steps": cfg.trained_action_start_offset_steps,
        "emitted_action_horizon": cfg.emitted_action_horizon,
        "max_action_steps": cfg.max_action_steps,
        "action_norm_type": cfg.action_norm_type,
        "state_norm_type": cfg.state_norm_type,
        "control_tokens": list(getattr(cfg, "control_tokens", ())),
        "control_token_offset": base_token_count + action_token_count,
    }
    actual = {key: sidecar.get(key) for key in expected}
    actual["trained_action_start_offset_steps"] = action_start_offset_from_sidecar(schema_version, sidecar)
    actual["action_tokenizer"] = resolved_action_tokenizer
    state_tokenizer = actual["state_tokenizer"]
    if isinstance(state_tokenizer, dict) and isinstance(state_tokenizer.get("class_path"), str):
        actual["state_tokenizer"] = {
            **state_tokenizer, "class_path": canonical_class_path(state_tokenizer["class_path"])
        }
    actual["control_tokens"] = controls
    actual["control_token_offset"] = control_offset
    if actual != expected:
        raise ValueError("engine action contract does not match the native configuration checkpoint")
    norm_stats = sidecar.get("norm_stats")
    if not isinstance(norm_stats, dict) or norm_stats.get("path") != "norm_stats.json":
        raise ValueError("engine action sidecar must reference norm_stats.json")
    _validate_artifact_metadata(engine_checkpoint, "norm_stats", norm_stats)

    sidecar_artifact_paths = set()
    for field, metadata in sidecar.items():
        if field == "norm_stats" or not isinstance(metadata, dict):
            continue
        if "path" in metadata or "sha256" in metadata:
            sidecar_artifact_paths.add(_validate_artifact_metadata(engine_checkpoint, field, metadata))
    if sidecar_artifact_paths != tokenizer_artifact_paths:
        raise ValueError(
            "engine action sidecar tokenizer artifacts do not match the serialized tokenizer config: "
            f"metadata={sorted(sidecar_artifact_paths)}, config={sorted(tokenizer_artifact_paths)}"
        )


def _load_engine_cfg(engine_checkpoint: Path) -> tuple[Qwen3_5ActionModelCfg, Path]:
    hf_config = json.loads((engine_checkpoint / "config.json").read_text())
    metadata, filename = native_config(hf_config)
    if not isinstance(metadata, dict) or not isinstance(metadata.get("path"), str):
        raise ValueError("engine checkpoint is missing one_model_native_config metadata")
    if metadata["path"] != filename:
        raise ValueError(f"one_model_native_config must reference {filename}")
    config_path = _checkpoint_relative_file(
        engine_checkpoint,
        metadata["path"],
        "one_model_native_config",
    )
    if metadata.get("sha256") != _sha256(config_path):
        raise ValueError("engine native config does not match its config.json metadata")

    raw = json.loads(config_path.read_text())
    class_path = raw.get("class_path")
    if not isinstance(class_path, str):
        raise ValueError("engine native config is missing class_path")
    cfg_cls = resolve_class(class_path)
    if not issubclass(cfg_cls, Qwen3_5ActionModelCfg):
        raise TypeError(f"streaming TRT serving requires Qwen3_5ActionModelCfg, got {cfg_cls.__name__}")
    raw = cfg_cls.resolve_checkpoint_artifacts(engine_checkpoint, copy.deepcopy(raw))
    raw["pretrained"] = None
    if "pretrained_backbone" in cfg_cls.model_fields:
        raw["pretrained_backbone"] = None
    return cfg_cls.model_validate(raw), config_path


def _camera_contract(values: list[str]) -> tuple[tuple[str, ...], tuple[tuple[int, int, int], ...]]:
    keys = []
    shapes = []
    for value in values:
        try:
            key, dimensions = value.split("=", 1)
            height, width = (int(part) for part in dimensions.lower().split("x"))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"camera must use KEY=HEIGHTxWIDTH, got {value!r}") from exc
        if not key or height <= 0 or width <= 0:
            raise ValueError(f"invalid camera contract {value!r}")
        keys.append(key)
        shapes.append((height, width, 3))
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("camera contracts must contain unique non-empty keys")
    return tuple(keys), tuple(shapes)


def _validate_startup_norm_stats(
    cfg: Qwen3_5ActionModelCfg,
    robot: RobotCfg,
    norm_stats: EmbodimentNormStats,
) -> None:
    for stats_name, stats, norm_type, expected_dim in (
        ("state", norm_stats.state, cfg.state_norm_type, robot.state.dim),
        ("action", norm_stats.action, cfg.action_norm_type, robot.action.dim),
    ):
        FMVLAAdapter._validate_norm_stats_keys(stats, norm_type, stats_name)
        dimensions = {key: len(values) for key, values in stats.items()}
        mismatched = {key: dimension for key, dimension in dimensions.items() if dimension != expected_dim}
        if mismatched:
            raise ValueError(
                f"{stats_name} norm stats for embodiment {robot.embodiment_id!r} must be {expected_dim}D "
                f"to match RobotCfg; got {mismatched}"
            )

    action_tokenizer = cfg.action_tokenizer.tokenizer_cls(cfg.action_tokenizer)
    action_tokenizer.validate_action_contract(
        embodiment_id=robot.embodiment_id,
        action_space=robot.action.space,
    )
    action_tokenizer.validate_norm_stats(norm_stats.action, cfg.action_norm_type)


def _resolve_action_start_offset_steps(
    cfg: Qwen3_5ActionModelCfg,
    runtime_offset: int | None,
    *,
    allow_untrained_offset: bool = False,
) -> int:
    """Resolve an experimental runtime offset without overriding trained metadata."""
    emitted_horizon = cfg.emitted_action_horizon
    if emitted_horizon is None:
        raise ValueError("streaming TRT serving requires a fixed emitted action horizon")
    checkpoint_offset = cfg.trained_action_start_offset_steps
    offset = checkpoint_offset if runtime_offset is None else runtime_offset
    if offset < 0 or offset > emitted_horizon:
        raise ValueError(f"action-start-offset-steps must be in [0, {emitted_horizon}], got {offset}")
    if checkpoint_offset not in (0, offset):
        raise ValueError(
            "action-start-offset-steps does not match the offset-trained checkpoint: "
            f"checkpoint={checkpoint_offset}, runtime={offset}"
        )
    if checkpoint_offset == 0 and offset > 0 and not allow_untrained_offset:
        raise ValueError(
            "a nonzero runtime action offset on an offset-zero checkpoint requires --allow-untrained-action-offset"
        )
    return offset


def _resolve_single_row_gemm(*, requested: bool, decoder_weights: str, mtp: bool) -> bool:
    if decoder_weights not in ("bf16", "fp8-row", "fp8"):
        raise ValueError(f"unsupported runtime decoder weights: {decoder_weights}")
    if mtp and decoder_weights != "bf16":
        raise ValueError(
            f"MTP execution requires an unquantized BF16 target; --decoder-weights {decoder_weights} is unsupported"
        )
    enabled = requested and torch.cuda.is_available() and torch.cuda.get_device_capability() >= (9, 0)
    if decoder_weights != "bf16" and not enabled:
        raise ValueError(
            f"--decoder-weights {decoder_weights} needs the single-row decoder kernels: "
            "an SM90 or newer GPU and no --no-single-row-gemm"
        )
    return enabled


def _install_engine_optimizations(engine, *, single_row: bool, decoder_weights: str) -> dict:
    policy = {
        "schema": "one-model.qwen3_5.trtllm.optimization-policy.v1",
        "single_row_gemm_enabled": single_row,
        "small_m_gemm_enabled": single_row,
        "runtime_decoder_weights": decoder_weights,
        "decoder_linears": 0,
        "gdn_input_fusions": 0,
        "gated_mlp_fusions": 0,
        "fp8_weight_copies": 0,
        "shared_lm_head_projector": "default",
    }
    if single_row:
        from ora.inference.trtllm.single_row_gemm import install_single_row_fusions, install_single_row_gemm

        decoder = engine.model.llm.model
        policy["decoder_linears"] = install_single_row_gemm(decoder)
        policy["gdn_input_fusions"], policy["gated_mlp_fusions"] = install_single_row_fusions(decoder)
        if decoder_weights in ("fp8-row", "fp8"):
            from ora.inference.trtllm.single_row_gemm import install_single_row_fp8_weights

            policy["fp8_weight_copies"] = install_single_row_fp8_weights(decoder, all_rows=decoder_weights == "fp8")
        install_shared_lm_head_projector(engine.model.llm.lm_head, DenseSharedLMHeadProjector(single_row_gemm=True))
        policy["shared_lm_head_projector"] = "single_row_bf16"
    return policy


def _load_engine(
    checkpoint: Path,
    *,
    max_seq_len: int,
    mtp: bool = False,
    single_row_gemm: bool = True,
    decoder_weights: str = "bf16",
):
    single_row = _resolve_single_row_gemm(requested=single_row_gemm, decoder_weights=decoder_weights, mtp=mtp)
    validate_mtp_checkpoint(checkpoint, require_execution=mtp)
    Qwen35EvictionRuntime()
    from tensorrt_llm._torch.pyexecutor.model_engine import PyTorchModelEngine
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
    from tensorrt_llm.mapping import Mapping

    from ora.inference.packed_weights import trt_checkpoint_loader

    llm_args = TorchLlmArgs(
        model=str(checkpoint),
        backend="pytorch",
        checkpoint_format="HF",
        dtype="bfloat16",
        max_batch_size=1,
        max_input_len=1024,
        max_seq_len=max_seq_len,
        max_num_tokens=1024,
        encoder_max_num_tokens=2048,
        cuda_graph_config=None,
        disable_overlap_scheduler=True,
        enable_autotuner=False,
        trust_remote_code=True,
    )
    engine = PyTorchModelEngine(
        model_path=str(checkpoint),
        checkpoint_loader=trt_checkpoint_loader(checkpoint),
        llm_args=llm_args,
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
    )
    engine.one_model_optimization_policy = {
        **_install_engine_optimizations(engine, single_row=single_row, decoder_weights=decoder_weights),
        "single_row_gemm_requested": single_row_gemm,
    }
    print(f"ENGINE_OPTIMIZATIONS {json.dumps(engine.one_model_optimization_policy, sort_keys=True)}", flush=True)
    return engine


def main(*, load_draft_linears: Callable[[torch.nn.Module, Path], dict[str, torch.nn.Module]] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--engine-checkpoint", type=Path, required=True)
    parser.add_argument("--embodiment-id", required=True)
    parser.add_argument(
        "--camera",
        action="append",
        required=True,
        help="Ordered camera KEY=HEIGHTxWIDTH; repeat once per camera. With --max-image-tokens these are the "
        "recommended default sizes (warmed at startup); otherwise they are the exact contract.",
    )
    parser.add_argument(
        "--max-image-tokens",
        type=int,
        default=4096,
        help="Largest number of image tokens per observation, summed over the cameras. A client may declare other "
        "camera sizes within it when an episode starts; they are warmed before that episode. Sizes the checkpoint "
        "was not trained on are out of distribution (logged as a warning per episode). 0 keeps the exact --camera "
        "contract. Default: %(default)s (the default ABC sim cameras 450x600/240x320/240x320 use 426).",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-context-tokens", type=int, default=DEFAULT_CONTEXT_TOKENS)
    parser.add_argument(
        "--action-start-offset-steps",
        type=int,
        help=(
            "Experimental runtime override for an offset-zero checkpoint. "
            "Offset-trained checkpoints must use their serialized value."
        ),
    )
    parser.add_argument(
        "--allow-untrained-action-offset",
        action="store_true",
        help="Acknowledge that a nonzero runtime offset is not recorded in this checkpoint.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        help="Legacy shared continuation temperature; cannot be combined with route-specific values.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        help="Legacy shared continuation top-k; cannot be combined with route-specific values.",
    )
    parser.add_argument("--text-temperature", type=float)
    parser.add_argument("--text-top-k", type=int)
    parser.add_argument("--action-temperature", type=float)
    parser.add_argument("--action-top-k", type=int)
    parser.add_argument(
        "--mtp",
        action="store_true",
        help=(
            "Use the retained MTP head for greedy speculative decoding. Requires an unquantized BF16 checkpoint, "
            "--decoder-weights bf16, text/action temperatures of zero and --no-adaptive-action-temperature."
        ),
    )
    parser.add_argument(
        "--prevent-repeated-action-turns",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Prevent repeated action prefixes, starting at the final token. Each intervention moves "
            "one token earlier; each naturally different turn backs off one token."
        ),
    )
    parser.add_argument(
        "--adaptive-action-temperature",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Raise the next action temperature by 0.1 on a repeat, up to 1.0; lower it by 0.1 "
            "on a natural nonrepeat, down to the action-temperature base. Requires a base in [0, 1]."
        ),
    )
    parser.add_argument(
        "--allow-recurrent-approximation",
        action="store_true",
        help="Enable fused recurrent GDN serving despite measured stateful action-token disagreement.",
    )
    parser.add_argument(
        "--fixed-capacity-state-padding",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use one virtual-padded graph capacity for variable-width state text.",
    )
    parser.add_argument(
        "--promptless-fast-path",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "After the first observation-only turn of a session, reuse its token layout, re-tokenize only "
            "the state text, and preprocess cameras in parallel. Outputs equal the generic path's."
        ),
    )
    parser.add_argument(
        "--single-row-gemm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "On SM90, run single-row BF16 decoder linears (decode tokens and action codes) through a "
            "bandwidth-bound kernel instead of cuBLASLt split-K."
        ),
    )
    parser.add_argument(
        "--disable-runtime-gc",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Freeze startup objects and disable cyclic GC for low-latency serving.",
    )
    parser.add_argument("--max-text-tokens", type=int, default=512)
    parser.add_argument(
        "--latency-trace",
        type=Path,
        help="Append server stage timestamps to JSONL via a background logging thread.",
    )
    parser.add_argument(
        "--startup-warmup-turns",
        type=int,
        default=6,
        help="Throwaway turns run before listening so the first episode opens warm (0 disables).",
    )
    parser.add_argument(
        "--startup-warmup-prompt",
        default=DEFAULT_WARMUP_PROMPT,
        help="Opening instruction for the synthetic warmup episode only.",
    )
    parser.add_argument("--text-graph-capacity", type=int, default=DEFAULT_CONTEXT_TOKENS)
    parser.add_argument(
        "--decoder-weights",
        choices=("bf16", "fp8-row", "fp8"),
        help="BF16, per-row FP8 for short decode/verify (fp8-row), or per-row FP8 for all decoder shapes (fp8).",
    )
    parser.add_argument(
        "--drafter-weights",
        choices=("bf16", "fp8-row", "fp8", "mixed"),
        help="DFlash2 projection and proposal head weights.",
    )
    parser.add_argument(
        "--text-drafter",
        type=Path,
        default=None,
        help="DFlash drafter checkpoint directory: text turns draft blocks and verify each in one target append.",
    )
    parser.add_argument(
        "--reuse-sessions",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Start each episode on the previous one's session: K/V storage, runners and captured graphs are kept.",
    )
    parser.add_argument(
        "--allowed-input-length",
        action="append",
        type=int,
        dest="allowed_input_lengths",
    )
    parser.add_argument("--gripper-diagnostics-path", help="Optional XDOF gripper logits JSONL output")
    parser.add_argument(
        "--gripper-state-noise",
        type=float,
        default=0.0,
        help="Uniform +/- amplitude on model-only gripper state, clipped to [0,1]",
    )
    parser.add_argument(
        "--action-decoder-device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Device for the frozen action-tokenizer decoder.",
    )
    args = parser.parse_args()
    policy_precision = stored_precision(args.engine_checkpoint)
    if policy_precision in ("fp8", "nvfp4") and args.decoder_weights not in (None, "fp8"):
        parser.error(f"{policy_precision} policy requires --decoder-weights fp8")
    args.decoder_weights = args.decoder_weights or ("fp8" if policy_precision in ("fp8", "nvfp4") else "bf16")
    draft_precision = stored_precision(args.text_drafter) if args.text_drafter else None
    args.drafter_weights = args.drafter_weights or {"nvfp4": "mixed", "fp8": "fp8", "bf16": "bf16"}.get(
        draft_precision, "fp8-row"
    )
    _resolve_single_row_gemm(requested=args.single_row_gemm, decoder_weights=args.decoder_weights, mtp=args.mtp)
    if args.latency_trace is not None:
        from ora.inference.streaming.latency import configure_latency_trace

        configure_latency_trace(args.latency_trace)

    backend_config = Qwen35TrtBackendCfg(
        temperature=args.temperature,
        top_k=args.top_k,
        text_temperature=args.text_temperature,
        text_top_k=args.text_top_k,
        action_temperature=args.action_temperature,
        action_top_k=args.action_top_k,
        prevent_repeated_action_turns=args.prevent_repeated_action_turns,
        adaptive_action_temperature=args.adaptive_action_temperature,
        mtp=args.mtp,
        allow_recurrent_approximation=args.allow_recurrent_approximation,
        fixed_capacity_state_padding=args.fixed_capacity_state_padding,
        promptless_fast_path=args.promptless_fast_path,
        gripper_diagnostics_path=args.gripper_diagnostics_path,
        gripper_state_noise=args.gripper_state_noise,
        action_decoder_device=args.action_decoder_device,
        max_text_tokens=args.max_text_tokens,
        text_graph_capacity=args.text_graph_capacity,
        allowed_input_lengths=None if args.allowed_input_lengths is None else frozenset(args.allowed_input_lengths),
        text_drafter=None if args.text_drafter is None else str(args.text_drafter),
        drafter_precision=args.drafter_weights,
        reuse_sessions=args.reuse_sessions,
    )
    print(
        f"DECODE_CONFIG text_temperature={backend_config.text_temperature} "
        f"text_top_k={backend_config.text_top_k} "
        f"action_temperature={backend_config.action_temperature} "
        f"action_top_k={backend_config.action_top_k} "
        f"prevent_repeated_action_turns={backend_config.prevent_repeated_action_turns} "
        f"adaptive_action_temperature={backend_config.adaptive_action_temperature} "
        f"mtp={backend_config.mtp} "
        "opening_route=text later_routes=greedy gdn_recurrent_state_dtype=float32 "
        f"fixed_capacity_state_padding={backend_config.fixed_capacity_state_padding} "
        f"promptless_fast_path={backend_config.promptless_fast_path} "
        f"action_decoder_device={backend_config.action_decoder_device} "
        f"text_drafter={backend_config.text_drafter}",
        flush=True,
    )
    cfg, native_config_path = _load_engine_cfg(args.engine_checkpoint)
    if not cfg.eviction:
        raise ValueError("streaming TRT serving requires an eviction-trained checkpoint")
    if cfg.emitted_action_horizon != cfg.trained_replan_stride:
        raise ValueError(
            "streaming fixed-horizon serving requires emitted_action_horizon == "
            f"trained_replan_stride, got {cfg.emitted_action_horizon} and {cfg.trained_replan_stride}"
        )
    action_start_offset_steps = _resolve_action_start_offset_steps(
        cfg,
        args.action_start_offset_steps,
        allow_untrained_offset=args.allow_untrained_action_offset,
    )
    if args.max_context_tokens != backend_config.text_graph_capacity:
        raise ValueError(
            "max-context-tokens must equal text-graph-capacity so the advertised and allocated limits match"
        )
    _validate_engine_action_contract(args.engine_checkpoint, cfg)
    camera_keys, camera_shapes = _camera_contract(args.camera)
    robot = get_robot_config(args.embodiment_id)
    norm_stats = NormStatsRegistry.from_json(str(args.engine_checkpoint / "norm_stats.json")).get(args.embodiment_id)
    _validate_startup_norm_stats(cfg, robot, norm_stats)
    adapter = cfg.adapter_cls(cfg)
    engine = _load_engine(
        args.engine_checkpoint,
        max_seq_len=args.max_context_tokens,
        mtp=backend_config.mtp,
        single_row_gemm=args.single_row_gemm,
        decoder_weights=args.decoder_weights,
    )
    packed_draft_linears = None
    if load_draft_linears is not None and args.text_drafter is not None:
        packed_draft_linears = load_draft_linears(engine.model, args.text_drafter)
    backend = Qwen35TrtStreamingBackend(
        engine.model,
        adapter,
        norm_stats,
        camera_keys=camera_keys,
        embodiment_id=args.embodiment_id,
        config=backend_config,
        packed_draft_linears=packed_draft_linears,
    )
    if args.disable_runtime_gc:
        gc.collect()
        gc.freeze()
        gc.disable()

    def image_tokens(shape: tuple[int, int, int]) -> int:
        """Model tokens of one camera image: the processor's resized patch grid, merged."""
        image_processor = adapter.processor.image_processor
        return image_processor.get_number_of_image_patches(shape[0], shape[1], {}) // image_processor.merge_size**2

    async def warm_cameras(shapes: tuple[tuple[int, int, int], ...]) -> None:
        await warm_up_backend(
            backend,
            camera_shapes=shapes,
            state_dim=robot.state.dim,
            action_space_id=args.embodiment_id,
            norm_stats=norm_stats,
            turns=args.startup_warmup_turns,
            prompt=args.startup_warmup_prompt,
        )

    server = StreamingInferenceServer(
        backend,
        StreamingServerCfg(
            checkpoint_sha256=_sha256(args.engine_checkpoint / "model.safetensors"),
            config_sha256=_sha256(native_config_path),
            camera_keys=camera_keys,
            camera_shapes=camera_shapes,
            state_dim=robot.state.dim,
            action_space_id=args.embodiment_id,
            action_horizon=cfg.emitted_action_horizon,
            action_dim=robot.action.dim,
            replan_stride=cfg.trained_replan_stride,
            action_start_offset_steps=action_start_offset_steps,
            max_context_tokens=args.max_context_tokens,
            host=args.host,
            port=args.port,
            max_image_tokens=args.max_image_tokens or None,
        ),
        image_tokens=image_tokens,
        warm_cameras=warm_cameras,
    )

    async def serve() -> None:
        # Warm before binding the port: clients only connect to a server whose one-time setup is done.
        await warm_up_backend(
            backend,
            camera_shapes=camera_shapes,
            state_dim=robot.state.dim,
            action_space_id=args.embodiment_id,
            norm_stats=norm_stats,
            turns=args.startup_warmup_turns,
            prompt=args.startup_warmup_prompt,
        )
        await server.run()

    asyncio.run(serve())


if __name__ == "__main__":
    main()
