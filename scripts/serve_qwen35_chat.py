"""Serve an Ora Qwen3.5 checkpoint through the OpenAI-compatible chat API."""

from __future__ import annotations

import argparse
import logging
import os
import random
from pathlib import Path

from ora.inference.chat_video_sampling import DEFAULT_MAX_DECODED_BYTES


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("sglang", "trt"), default="sglang")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Prepared Ora policy directory.")
    parser.add_argument("--precision", choices=("bf16", "fp8", "mixed"), help="Defaults to the checkpoint's precision.")
    parser.add_argument("--allow-recurrent-approximation", action="store_true")
    parser.add_argument("--media-root", type=Path, required=True, help="Root directory for local media file URLs.")
    parser.add_argument("--model-name", default="qwen3.5")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--seed", type=int, help="Optional evaluation seed.")
    parser.add_argument("--root-path", default="")
    parser.add_argument("--max-request-bytes", type=int, default=16 * 1024**2)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument(
        "--max-input-tokens", type=int, default=65_536, help="Maximum physical prefix length, including evicted tokens."
    )
    parser.add_argument(
        "--max-context-tokens",
        type=int,
        default=16_384,
        help="Resident K/V capacity on TRT and SGLang, including the reply. Defaults to 16384.",
    )
    parser.add_argument(
        "--strict-video-token-budget",
        action="store_true",
        help="Uniformly sample each video within an exact vision-token budget.",
    )
    parser.add_argument("--video-token-budget", type=int, default=16_384)
    parser.add_argument(
        "--max-decoded-bytes", type=int, default=DEFAULT_MAX_DECODED_BYTES, help="Decoded media per request (bytes)."
    )
    args = parser.parse_args(argv)
    if args.backend == "trt" and not args.allow_recurrent_approximation:
        parser.error("--backend trt requires --allow-recurrent-approximation")
    if args.backend != "trt" and args.allow_recurrent_approximation:
        parser.error("--allow-recurrent-approximation requires --backend trt")
    if args.max_context_tokens <= args.max_new_tokens:
        parser.error("--max-context-tokens must exceed --max-new-tokens to fit the prefix")
    if args.backend == "trt":
        # A completed turn needs EOS and at least one newline token beyond the reply.
        if args.max_context_tokens <= args.max_new_tokens + 2:
            parser.error(
                "--max-context-tokens must exceed --max-new-tokens by at least 3 for the prefix and turn suffix"
            )
    if not 0 < args.port < 65_536:
        parser.error("--port must be in [1, 65535]")
    for field in ("max_request_bytes", "max_new_tokens", "max_input_tokens", "video_token_budget", "max_decoded_bytes"):
        if getattr(args, field) <= 0:
            parser.error(f"--{field.replace('_', '-')} must be positive")
    args.media_root = args.media_root.resolve(strict=True)
    if not args.media_root.is_dir():
        parser.error("--media-root must be a directory")
    return args


def load_engine(args: argparse.Namespace):
    import torch

    torch.set_num_threads(1)
    if args.seed is not None:
        import numpy as np

        os.environ["PYTHONHASHSEED"] = str(args.seed % 2**32)
        random.seed(args.seed)
        np.random.seed(args.seed % 2**32)
        torch.manual_seed(args.seed)
    if args.backend == "sglang":
        from ora.inference.qwen3_5_sglang_chat import SglangImageChat

        return SglangImageChat(
            args.checkpoint,
            device=args.device,
            max_input_tokens=args.max_input_tokens,
            max_context_tokens=args.max_context_tokens,
            seed=args.seed,
            precision=args.precision,
        )
    from ora.inference.qwen3_5_trt_chat import TrtVideoChat

    return TrtVideoChat.from_checkpoint(
        args.checkpoint,
        device=args.device,
        max_input_tokens=args.max_input_tokens,
        max_context_tokens=args.max_context_tokens,
        allow_recurrent_approximation=args.allow_recurrent_approximation,
        strict_video_token_budget=args.strict_video_token_budget,
        video_token_budget=args.video_token_budget,
        precision=args.precision,
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    engine = load_engine(args)
    import uvicorn

    from ora.inference.qwen3_5_chat_server import ChatServerCfg, create_app

    cfg = ChatServerCfg(
        media_root=args.media_root,
        model_name=args.model_name,
        root_path=args.root_path,
        max_request_bytes=args.max_request_bytes,
        max_new_tokens=args.max_new_tokens,
        max_input_tokens=args.max_input_tokens,
        max_decoded_bytes=args.max_decoded_bytes,
    )
    app = create_app(engine, cfg)
    if args.backend == "sglang":
        engine.serve(app, host=args.host, port=args.port)
    else:
        uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
