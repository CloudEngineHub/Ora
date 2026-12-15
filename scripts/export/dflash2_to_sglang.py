#!/usr/bin/env python
"""Prepare a DFlash2 serving view for SGLang.

SGLang loads DFlash2DraftModel and uses a reserved target token for masked slots.
The serving view provides Ora's learned mask embedding at that token and links the
released weights. SGLang selects candidates from the full target vocabulary.
"""

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="the DFlash2 drafter as trained (config.json, model.safetensors)")
    ap.add_argument("--dst", required=True, help="output dir (SGLang DFLASH layout)")
    ap.add_argument("--target-tokenizer", required=True, help="the policy checkpoint dir (its tokenizer.json)")
    ap.add_argument("--mask-token-id", type=int, default=248075)
    ap.add_argument("--copy-weights", action="store_true", help="copy instead of symlink model.safetensors")
    args = ap.parse_args()
    src, dst = Path(args.src).resolve(strict=True), Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((src / "config.json").read_text())
    dc = cfg["dflash_config"]
    assert dc["block_size"] == 16 and dc["conv_kernel_size"] == 2 and dc["conv_group_size"] == 16
    assert dc["selector_rank"] == 256 and dc["selector_top_k"] == 16
    assert cfg.get("ora", cfg.get("one_model", {})).get("mask_embedding") is True

    # Mask token must be a real id of the target vocab that the target never sees as input.
    tok = json.loads((Path(args.target_tokenizer) / "tokenizer.json").read_text())
    id2tok = {a["id"]: a["content"] for a in tok["added_tokens"]}
    mask_str = id2tok.get(args.mask_token_id)
    assert mask_str is not None and "action" not in mask_str, (args.mask_token_id, mask_str)
    assert args.mask_token_id < cfg["vocab_size"]

    cfg["architectures"] = ["DFlash2DraftModel"]
    cfg.pop("auto_map", None)
    dc["mask_token_id"] = args.mask_token_id
    dc["mask_token"] = mask_str  # must agree with the tokenizer id (SGLang cross-checks it)
    # num_target_layers stays 32 (top level), target_layer_ids [1,5,...,29] = outputs of those
    # layers; SGLang's Qwen3-VL/3.5 hook adds +1 to capture "before layer i+1" == same tensor.
    (dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    with safe_open(str(src / "model.safetensors"), "pt") as f:
        emb = f.get_tensor("mask_embedding").to(torch.bfloat16).contiguous()
    assert emb.shape == (cfg["hidden_size"],)
    torch.save({"embedding": emb, "mask_token_id": args.mask_token_id, "per_position": False}, dst / "mask_embedding.pt")

    w = dst / "model.safetensors"
    if w.exists() or w.is_symlink():
        w.unlink()
    if args.copy_weights:
        shutil.copy2(src / "model.safetensors", w)
    else:
        w.symlink_to(src / "model.safetensors")
    print(f"wrote {dst} (mask_token_id={args.mask_token_id} {mask_str!r})")


if __name__ == "__main__":
    main()
