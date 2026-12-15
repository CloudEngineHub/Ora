"""Convert normalized robot observations and generated action tokens to and from chat content."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from ora.data.types import Content, Message, TextContent
from ora.models.base_adapter import FMVLAAdapter

if TYPE_CHECKING:
    from ora.models.qwen3_5_action.config import Qwen3_5ActionModelCfg


def action_token_str(i: int) -> str:
    """The added-token string for action-vocab index ``i``."""
    return f"<|action_{i}|>"


ROBOT_TASK_DONE_TOKEN = "<|robot_task_done|>"
"""Control token the policy emits to assert the commanded task is complete.

Appears at the tail of an episode's closing summary (inside the final assistant
turn, before the turn terminator). In training data it is plain text; registered
as an added token it encodes to one id, so a deployment harness can detect task
completion by exact id match and bring the arms to a safe mode.
"""


def validate_control_tokens(control_tokens: tuple[str, ...]) -> None:
    """Reject empty, duplicate, and reserved action-token control declarations."""
    if any(not token for token in control_tokens):
        raise ValueError("Control tokens must be nonempty strings")
    if len(set(control_tokens)) != len(control_tokens):
        raise ValueError("Control tokens must be unique")
    if any(re.fullmatch(r"<\|action_\d+\|>", token) for token in control_tokens):
        raise ValueError("Control tokens must not collide with reserved action tokens")


def tokenizer_action_vocab_layout(
    tokenizer,
    num_action_tokens: int,
    control_tokens: tuple[str, ...] = (),
) -> tuple[int, int]:
    """Resolve a fresh tokenizer or its complete ordered action/control suffix."""
    validate_control_tokens(control_tokens)
    if num_action_tokens < 0:
        raise ValueError("Action token count must be non-negative")
    vocab = tokenizer.get_vocab()
    tokens = [action_token_str(i) for i in range(num_action_tokens)]
    unexpected_actions = {token for token in vocab if re.fullmatch(r"<\|action_\d+\|>", token)} - set(tokens)
    if unexpected_actions:
        raise ValueError("Existing action tokens exceed the configured action vocabulary")
    action_ids = [vocab.get(token) for token in tokens]
    control_ids = [vocab.get(token) for token in control_tokens]
    base_len = len(tokenizer)
    if any(token_id is not None for token_id in action_ids):
        offset = action_ids[0]
        if offset is None or action_ids != list(range(offset, offset + num_action_tokens)):
            raise ValueError("Existing action tokens must form the complete contiguous action vocabulary")
    elif any(token_id is not None for token_id in control_ids):
        if num_action_tokens:
            raise ValueError("Control tokens collide with the base vocabulary or precede the action vocabulary")
        added_vocab = tokenizer.get_added_vocab()
        structural_special_tokens = set(tokenizer.all_special_tokens)
        for token, token_id in zip(control_tokens, control_ids, strict=True):
            if token_id is not None and (
                token_id < tokenizer.vocab_size
                or added_vocab.get(token) != token_id
                or token in structural_special_tokens
            ):
                raise ValueError("Control tokens collide with the base vocabulary or structural special tokens")
        offset = control_ids[0]
        if offset is None:
            raise ValueError("Existing control tokens must form the complete contiguous control vocabulary")
    else:
        return base_len, num_action_tokens
    expected_control_ids = list(range(offset + num_action_tokens, offset + num_action_tokens + len(control_tokens)))
    if control_ids != expected_control_ids:
        raise ValueError(
            "Existing control tokens must form the complete contiguous control vocabulary after the action window"
        )
    if offset + num_action_tokens + len(control_tokens) != base_len:
        raise ValueError("Existing action/control vocabulary must occupy the tokenizer tail")
    return offset, num_action_tokens


def action_vocab_layout(cfg: Qwen3_5ActionModelCfg) -> tuple[int, int]:
    """Return ``(base_tokenizer_len, num_action_tokens)`` for this cfg.

    ``base_tokenizer_len`` is the tokenizer length BEFORE action tokens are
    added (their IDs start there); ``num_action_tokens`` is the action
    tokenizer's vocab size. The model uses this to size its embedding and the
    adapter uses it to register the tokens — both must agree, so they compute
    it the same way here. Saved tokenizers must carry the complete action
    window followed by exactly the configured ``control_tokens``.
    """
    num_action_tokens = cfg.action_tokenizer.tokenizer_cls(cfg.action_tokenizer).vocab_size
    return tokenizer_action_vocab_layout(cfg.get_tokenizer(), num_action_tokens, getattr(cfg, "control_tokens", ()))


def register_action_tokens(
    tokenizer,
    num_action_tokens: int,
    control_tokens: tuple[str, ...] = (),
    *,
    base_tokenizer_len: int | None = None,
) -> None:
    """Add the ``<|action_i|>`` tokens to ``tokenizer`` (idempotent).

    Assigns contiguous IDs starting at the current ``len(tokenizer)``. A second
    call adds nothing (the tokens already exist), so the IDs stay stable.
    Pass the configured controls to validate a saved suffix. When provided,
    ``base_tokenizer_len`` requires the processor's offset to match the model.
    """
    base_len, _ = tokenizer_action_vocab_layout(tokenizer, num_action_tokens, control_tokens)
    if base_tokenizer_len is not None and base_len != base_tokenizer_len:
        raise ValueError(f"Tokenizer action offset {base_len} does not match configured offset {base_tokenizer_len}")
    tokens = [action_token_str(i) for i in range(num_action_tokens)]
    expected_len = base_len + num_action_tokens
    if control_tokens and control_tokens[0] in tokenizer.get_vocab():
        expected_len += len(control_tokens)
    if tokens:
        tokenizer.add_tokens(tokens, special_tokens=True)
    vocab = tokenizer.get_vocab()
    action_ids = [vocab.get(token) for token in tokens]
    if action_ids != list(range(base_len, base_len + num_action_tokens)) or len(tokenizer) != expected_len:
        raise ValueError("Tokenizer assigned incorrect action token IDs or length")


def register_control_tokens(
    tokenizer,
    control_tokens: tuple[str, ...],
    *,
    num_action_tokens: int,
) -> None:
    """Register controls after the known action window and validate their exact IDs."""
    validate_control_tokens(control_tokens)
    vocab = tokenizer.get_vocab()
    existing_controls = any(token in vocab for token in control_tokens)
    base_len, _ = tokenizer_action_vocab_layout(
        tokenizer, num_action_tokens, control_tokens if existing_controls else ()
    )
    if num_action_tokens and action_token_str(0) not in vocab:
        raise ValueError("Register the complete action vocabulary before control tokens")
    if control_tokens:
        tokenizer.add_tokens(list(control_tokens), special_tokens=True)
    layout = tokenizer_action_vocab_layout(tokenizer, num_action_tokens, control_tokens)
    if layout != (base_len, num_action_tokens) or len(tokenizer) != (
        base_len + num_action_tokens + len(control_tokens)
    ):
        raise ValueError("Tokenizer assigned incorrect control token IDs or length")


def drop_trailing_assistant_turn(messages: list[Message]) -> list[Message]:
    """Drop a trailing assistant turn for the inference prefix (never mutates input).

    A discrete-action training sample ends on the assistant turn that carries the
    future-action target — the tokens the model is about to generate. At inference
    that turn must be removed and the assistant turn reopened
    (``add_generation_prompt``) so the model produces the action span rather than
    being handed it.

    Only a TRAILING assistant turn is dropped. Earlier assistant turns are the
    acted history of an interleaved rollout and must survive, or the prefix loses
    the context the model was conditioned on during training. A single-step
    observation has at most the one trailing assistant turn, so this is equivalent
    to dropping all of them there — which is why the two discrete-action families
    can share this one rule.

    Shared by ``qwen3_5_action`` and ``qwen3_vl_action`` so the rule cannot drift
    between them (it did — see the review of #717).
    """
    if messages and messages[-1]["role"] == "assistant":
        return messages[:-1]
    return messages


def convert_action_content(
    messages: list[Message],
    action_tokenizer,
    action_norm_type: str,
    embodiment_id: str | None = None,
) -> list[Message]:
    """Rewrite RobotActionContent items into action-token TextContent.

    Each ``RobotActionContent`` becomes a ``TextContent`` whose text is the
    concatenation of ``<|action_i|>`` strings the action tokenizer produces for
    the normalized action chunk. Non-action content passes through untouched.
    The rewritten messages then flow through the ordinary VLM converter /
    chat template, which lays the action tokens out in message order.

    The action chunk is normalized with the item's own ``stats`` and the
    explicit ``action_norm_type`` before tokenization (the tokenizer consumes
    normalized actions). ``action_norm_type`` must be passed, not sniffed from
    the stats dict — real stats blobs carry BOTH quantile and zscore keys, so
    key-sniffing would always pick quantile. Fails loud if a ``robot_action``
    item is missing its stats — a data-pipeline bug.
    """
    out: list[Message] = []
    pending: list[tuple[list[Content], int]] = []
    normalized_actions: list = []
    for msg in messages:
        new_content: list[Content] = []
        contains_robot_action = False
        for part in msg["content"]:
            if part["type"] != "robot_action":
                new_content.append(part)
                continue
            contains_robot_action = True
            if "stats" not in part:
                raise ValueError(
                    "RobotActionContent has no bound 'stats'; the dataset must attach the "
                    "action normalizer before the adapter tokenizes it."
                )
            action_tokenizer.validate_action_contract(
                embodiment_id=embodiment_id,
                action_space=part.get("action_space"),
                actions=part["actions"],
                action_mask=part["action_mask"],
            )
            action_tokenizer.validate_norm_stats(part["stats"], action_norm_type)
            norm = FMVLAAdapter._normalize(part["actions"].numpy(), action_norm_type, part["stats"])
            normalized_actions.append(norm)
            pending.append((new_content, len(new_content)))
            new_content.append(TextContent(type="text", text=""))
        converted: Message = {**msg, "content": new_content}
        if msg["role"] == "assistant" and contains_robot_action:
            converted["is_action_turn"] = True
        out.append(converted)
    if normalized_actions:
        encoded = action_tokenizer.encode_batch(normalized_actions)
        if len(encoded) != len(pending):
            raise ValueError(f"action tokenizer encoded {len(encoded)} chunks for {len(pending)} inputs")
        for (content, index), ids in zip(pending, encoded, strict=True):
            content[index] = TextContent(type="text", text="".join(action_token_str(i) for i in ids))
    return out


def decode_action_tokens(generated_ids, base_tokenizer_len: int, num_action_tokens: int, action_tokenizer):
    """Inverse of ``convert_action_content`` for inference.

    ``generated_ids`` are the assistant-turn vocab IDs the model produced. Action
    tokens occupy the contiguous window ``[base_tokenizer_len,
    base_tokenizer_len + num_action_tokens)`` (assigned by
    ``register_action_tokens``). Strip that base offset to recover the
    tokenizer-local ids in ``[0, vocab_size)`` and hand them to
    ``action_tokenizer.decode`` → normalized ``(chunk_len, action_dim)``.

    Fails loud if any generated id falls outside the action window — a
    non-action token in the action span means the generation went off the rails
    (bad checkpoint / prompt), and silently dropping it would fabricate an action.
    """
    import numpy as np

    ids = np.asarray(generated_ids, dtype=np.int64)
    lo, hi = base_tokenizer_len, base_tokenizer_len + num_action_tokens
    off = ids - base_tokenizer_len
    if np.any((ids < lo) | (ids >= hi)):
        bad = ids[(ids < lo) | (ids >= hi)]
        raise ValueError(
            f"generated action span contains {bad.size} non-action token id(s) (e.g. {bad[:5].tolist()}) "
            f"outside the action window [{lo}, {hi}); the model did not emit a clean action sequence."
        )
    return action_tokenizer.decode(off.tolist())


def convert_state_content(messages: list[Message], state_tokenizer, state_norm_type: str) -> list[Message]:
    """Rewrite RobotStateContent items into a discretized-state TextContent.

    Each ``RobotStateContent`` becomes a ``TextContent`` (``"State: {bins};"``)
    holding the state tokenizer's string for the normalized state. Placed where
    the state item sat, so the chat template lays it out in message order (after
    the task text, before any past-action tokens). Non-state content passes
    through. ``state_norm_type`` is explicit (not sniffed — see
    ``convert_action_content``). Fails loud if the state item is missing its
    stats.
    """
    out: list[Message] = []
    for msg in messages:
        new_content: list[Content] = []
        for part in msg["content"]:
            if part["type"] != "robot_state":
                new_content.append(part)
                continue
            if "stats" not in part:
                raise ValueError(
                    "RobotStateContent has no bound 'stats'; the dataset must attach the "
                    "state normalizer before the adapter tokenizes it."
                )
            norm = FMVLAAdapter._normalize(part["state"].numpy(), state_norm_type, part["stats"])
            state_str = state_tokenizer.encode(norm)
            new_content.append(TextContent(type="text", text=f"State: {state_str};"))
        # Preserve every message-level key (role, and per-turn ``loss`` gate) —
        # see convert_action_content.
        out.append({**msg, "content": new_content})
    return out
