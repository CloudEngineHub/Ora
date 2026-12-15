"""Compute turn lifespans, kept token sets and gapped positions for inference."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass


@dataclass(frozen=True)
class Turn:
    """Token interval for a chat turn and its attention lifetime."""

    role: str
    start: int
    end: int
    evicted: bool = False

    def __post_init__(self) -> None:
        if self.role not in ("system", "user", "assistant"):
            raise ValueError(f"Turn.role must be 'system', 'user', or 'assistant', got {self.role!r}")
        if not (0 <= self.start < self.end):
            raise ValueError(f"Turn span must satisfy 0 <= start < end, got [{self.start}, {self.end})")

    @property
    def length(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class Segment:
    """One model-independent eviction segment in the flattened token sequence.

    ``Segment`` is the mechanism-facing representation. It carries no message role or
    reasoning metadata: a producer states the step boundary explicitly
    with ``step_start``. This supports sub-message layouts such as temporal video patches
    while keeping strict message-turn validation unchanged.

    Attributes:
        start: first token index (inclusive).
        end: one-past-last token index (exclusive).
        step_start: whether this segment opens a new eviction step.
        evicted: whether this segment leaves the exact-attention kept set after its step.
    """

    start: int
    end: int
    step_start: bool
    evicted: bool = False

    def __post_init__(self) -> None:
        if not (0 <= self.start < self.end):
            raise ValueError(f"Segment span must satisfy 0 <= start < end, got [{self.start}, {self.end})")

    @property
    def length(self) -> int:
        return self.end - self.start


def validate_turn_structure(turns: list[Turn]) -> None:
    """Reject a malformed interleaved turn stream LOUDLY (structural, policy-independent).

    Both the reference policy and the mechanism assume the canonical rollout shape: strict
    user/assistant alternation, opening on a user turn and closing on an assistant reply,
    so every step is exactly one ``(user, assistant)`` pair. A malformed stream (an
    assistant before the first user, two consecutive same-role turns, a dangling final
    user turn with no reply) would otherwise be silently mis-stepped into a wrong kept-set
    that trains silently — the collator can't catch it (it treats the per-token metadata as
    opaque). This is the one place the turn STRUCTURE is enforced; eviction POLICY is a
    separate concern (see ``validate_segments`` for the layout guard).
    """
    _validate_message_roles([turn.role for turn in turns])


def _validate_message_roles(roles: Sequence[str]) -> None:
    invalid_roles = [role for role in roles if role not in ("system", "user", "assistant")]
    if invalid_roles:
        raise ValueError(f"message_roles contains unsupported roles {invalid_roles!r}")
    if not roles:
        return
    message_roles = roles
    if roles[0] == "system":
        message_roles = roles[1:]
        if not message_roles:
            raise ValueError("system turn must be followed by a user/assistant conversation")
    if message_roles[0] != "user":
        raise ValueError(f"first non-system turn must be the initial user prompt, got role={message_roles[0]!r}")
    if roles[-1] != "assistant":
        raise ValueError(
            "turn stream must end on an assistant reply (a dangling final user turn has no "
            f"reply for the pairwise policy rule), got role={roles[-1]!r}"
        )
    for i, role in enumerate(roles[1:], start=1):
        if role == "system":
            raise ValueError(f"system turn is allowed only at index 0, found at index {i}")
    offset = len(roles) - len(message_roles)
    for i in range(1, len(message_roles)):
        if message_roles[i] == message_roles[i - 1]:
            raise ValueError(
                f"turns must strictly alternate user/assistant; found two consecutive "
                f"{message_roles[i]!r} turns at index {offset + i - 1}->{offset + i}"
            )


def turns_to_segments(turns: Sequence[Turn]) -> list[Segment]:
    """Lower strict message turns to model-independent eviction segments.

    Message roles are interpreted only at this boundary: each user turn starts a step
    and its assistant reply remains in that step. The returned frozen segments contain
    only token spans, explicit step boundaries, and the resolved eviction decision.
    """
    turn_list = list(turns)
    validate_turn_structure(turn_list)
    return [
        Segment(
            start=turn.start,
            end=turn.end,
            step_start=turn.role in ("system", "user"),
            evicted=turn.evicted,
        )
        for turn in turn_list
    ]


def apply_video_patch_keep_last(
    turns: Sequence[Turn],
    patch_intervals_by_message: Mapping[int, Sequence[tuple[int, int]]],
) -> list[Segment]:
    """Split selected user turns into persistent prefix and temporal-patch steps.

    ``patch_intervals_by_message`` maps a message index to complete temporal-patch
    token intervals. Every selected turn must be persistent at message level.
    Non-final patches are transient; the final patch extends through the user
    turn's trailing text and remains persistent. The following assistant turn
    retains ``step_start=False`` and therefore attaches to that final patch.
    """
    turn_list = list(turns)
    validate_turn_structure(turn_list)
    unknown = set(patch_intervals_by_message) - set(range(len(turn_list)))
    if unknown:
        raise ValueError(f"video patch policy references unknown message indices {sorted(unknown)}")

    segments: list[Segment] = []
    for message_index, turn in enumerate(turn_list):
        intervals = tuple(patch_intervals_by_message.get(message_index, ()))
        if not intervals:
            segments.append(
                Segment(
                    start=turn.start,
                    end=turn.end,
                    step_start=turn.role in ("system", "user"),
                    evicted=turn.evicted,
                )
            )
            continue
        if turn.role != "user":
            raise ValueError(f"video-patch eviction is supported only on user messages, got message {message_index}")
        if turn.evicted:
            raise ValueError(
                f"message {message_index} combines finite attention_lifespan with video-patch eviction; "
                "the policies cannot be composed"
            )

        previous_end = turn.start
        for patch_index, (start, end) in enumerate(intervals):
            if not (turn.start < start < end <= turn.end):
                raise ValueError(
                    f"message {message_index} patch {patch_index} interval [{start}, {end}) "
                    f"is outside user turn [{turn.start}, {turn.end})"
                )
            if start < previous_end:
                raise ValueError(
                    f"message {message_index} patch intervals overlap or are out of order at [{start}, {end})"
                )
            previous_end = end

        first_start = intervals[0][0]
        segments.append(Segment(turn.start, first_start, step_start=True, evicted=False))
        for patch_index, (start, _end) in enumerate(intervals):
            segment_end = intervals[patch_index + 1][0] if patch_index + 1 < len(intervals) else turn.end
            if patch_index + 1 < len(intervals) and intervals[patch_index][1] != segment_end:
                raise ValueError(
                    f"message {message_index} patch {patch_index} interval must end where "
                    f"patch {patch_index + 1} starts; got {intervals[patch_index][1]} != {segment_end}"
                )
            segments.append(
                Segment(
                    start=start,
                    end=segment_end,
                    step_start=True,
                    evicted=patch_index + 1 < len(intervals),
                )
            )

    validate_segments(segments)
    return segments


def _as_segments(layout: Sequence[Turn] | Sequence[Segment]) -> list[Segment]:
    if not layout:
        return []
    if isinstance(layout[0], Turn):
        if not all(isinstance(item, Turn) for item in layout):
            raise TypeError("eviction layout must contain only Turn objects or only Segment objects")
        return turns_to_segments(layout)
    if isinstance(layout[0], Segment):
        if not all(isinstance(item, Segment) for item in layout):
            raise TypeError("eviction layout must contain only Turn objects or only Segment objects")
        return list(layout)
    raise TypeError("eviction layout must contain Turn or Segment objects")


def _validate_segment_tiling(segments: Sequence[Segment]) -> None:
    if not segments:
        return
    if segments[0].start != 0:
        raise ValueError(f"segments must tile [0, T) from 0; first segment starts at {segments[0].start}")
    if not segments[0].step_start:
        raise ValueError("first segment must start a step (step_start=True)")

    prev_end = 0
    for i, segment in enumerate(segments):
        if segment.end <= segment.start:
            raise ValueError(f"segment {i} must have a positive token span, got [{segment.start}, {segment.end})")
        if segment.start != prev_end:
            raise ValueError(
                f"segments must be contiguous with no gaps in token space; gap before [{segment.start}, {segment.end})"
            )
        prev_end = segment.end


def _validate_segment_position_safety(segments: Sequence[Segment]) -> None:
    step = -1
    first_evicted: Segment | None = None
    for segment in segments:
        if segment.step_start:
            step += 1
            first_evicted = None
        if segment.evicted:
            first_evicted = first_evicted or segment
        elif first_evicted is not None:
            raise ValueError(
                f"position-unsafe eviction: kept segment [{segment.start},{segment.end}) follows "
                f"evicted segment [{first_evicted.start},{first_evicted.end}) within step {step}. "
                "Kept segments must be a prefix of each step (else gapped positions open a RoPE "
                "hole). Evict the later segment too, or keep the earlier segment."
            )


def validate_segments(segments: Sequence[Segment], spans: Sequence[int] | None = None) -> None:
    """Validate a model-independent eviction layout.

    Segments must tile token space from zero, the first segment must explicitly start a
    step, at least one segment must remain in the kept set, and kept segments must form
    a prefix within every step. When position ``spans`` are supplied, there must be
    exactly one positive cursor advance per segment.
    """
    if spans is not None:
        if len(spans) != len(segments):
            raise ValueError(f"spans has {len(spans)} values but the layout contains {len(segments)} segments")
        for i, span in enumerate(spans):
            if isinstance(span, bool) or not isinstance(span, int) or span <= 0:
                raise ValueError(f"position span at segment {i} must be a positive integer, got {span!r}")

    _validate_segment_tiling(segments)
    if segments and all(segment.evicted for segment in segments):
        raise ValueError(
            "every turn is evicted (every segment is evicted) — the eviction kept-set is empty, "
            "so each step would attend only itself. At least one segment must be preserved."
        )
    _validate_segment_position_safety(segments)


def validate_message_lifespans(lifespans: Sequence[int | None]) -> None:
    """Validate the public message-level lifespan value domain.

    ``None`` is persistent. Finite values are non-negative integer counts of
    subsequent messages. ``bool`` is rejected even though it subclasses
    ``int`` because accepting it would make JSON/config mistakes look valid.
    """
    for i, lifespan in enumerate(lifespans):
        if lifespan is None:
            continue
        if isinstance(lifespan, bool) or not isinstance(lifespan, int) or lifespan < 0:
            raise ValueError(
                f"attention_lifespan at message {i} must be None or a non-negative integer, got {lifespan!r}"
            )


def validate_message_lifespan_layout(roles: Sequence[str], lifespans: Sequence[int | None]) -> None:
    """Validate the supported role/lifespan layout without constructing token spans.

    The public contract is general: a key in message ``i`` remains visible to a
    query in message ``j`` when ``j <= i + lifespan_i`` (or forever for
    ``None``), in addition to causality. The current kept-set metadata and
    gapped MRoPE allocator support the subset used by interleaved rollouts:

    - ``(None, None)`` for a persistent user/assistant pair.
    - ``(1, 0)`` for a transient observation/action pair. Both messages remain
      visible through the assistant action and are evicted before the next user
      message.

    Other finite layouts require a generalized expiry representation and
    position allocator and are unsupported.
    """
    if len(roles) != len(lifespans):
        raise ValueError(
            f"attention_lifespans has {len(lifespans)} values but the tokenized stream "
            f"contains {len(roles)} message spans"
        )
    validate_message_lifespans(lifespans)
    _validate_message_roles(roles)

    start = 0
    if roles and roles[0] == "system":
        if lifespans[0] is not None:
            raise NotImplementedError("Qwen3.5 eviction requires a persistent leading system message")
        start = 1
    for i in range(start, len(roles), 2):
        pair = (lifespans[i], lifespans[i + 1])
        if pair not in ((None, None), (1, 0)):
            raise NotImplementedError(
                f"Qwen3.5 eviction does not support attention_lifespan pair {pair!r} "
                f"at messages {i}/{i + 1}; supported pairs are (None, None) and (1, 0)"
            )


def apply_message_lifespans(turns: list[Turn], lifespans: Sequence[int | None]) -> list[Turn]:
    """Compile validated message lifespans into the current eviction layout."""
    validate_message_lifespan_layout([turn.role for turn in turns], lifespans)
    return [replace(turn, evicted=lifespan is not None) for turn, lifespan in zip(turns, lifespans, strict=True)]


def step_ids(layout: Sequence[Turn] | Sequence[Segment]) -> list[int]:
    """Assign a step id to each turn or segment.

    Message turns are lowered so each user turn opens a step and its assistant reply
    attaches to it. Native segments state the boundary with ``step_start``. The per-query
    kept-set is defined in terms of these steps:

        query in step S attends key k  iff  (k PRESERVED and step(k) <= S) or step(k) == S

    which is exactly "all preserved thinking/text so far + the current step's own turns".
    """
    segments = _as_segments(layout)
    _validate_segment_tiling(segments)
    ids: list[int] = []
    s = -1
    for segment in segments:
        if segment.step_start:
            s += 1
        ids.append(s)
    return ids


def token_step_preserved(layout: Sequence[Turn] | Sequence[Segment]) -> tuple[list[int], list[bool]]:
    """Per-token ``(step_id, is_preserved)`` — the two signals the kept-set rule needs.

    Pure MECHANISM: reads explicit segment boundaries and eviction decisions, never a
    policy or message role. ``Turn`` inputs are lowered through ``turns_to_segments``;
    native ``Segment`` inputs can split a message into arbitrary model-level units.
    ``step_id[i]`` is the segment's step broadcast per token and ``is_preserved[i]`` is
    ``not segment.evicted``. Both the dense reference (``build_kept_set_mask``) and the
    FlexAttention ``mask_mod`` (``make_eviction_mask_mod``) are derived from EXACTLY
    these, so they cannot drift. ``validate_segments`` guards every producer path.
    """
    segments = _as_segments(layout)
    validate_segments(segments)
    total = segments[-1].end if segments else 0
    steps = step_ids(segments)
    tok_step = [0] * total
    tok_preserved = [False] * total
    for segment, st in zip(segments, steps, strict=True):
        for i in range(segment.start, segment.end):
            tok_step[i] = st
            tok_preserved[i] = not segment.evicted
    return tok_step, tok_preserved


PAD_DOC_ID = -1  # sentinel doc_id for padded tokens: never equals a real doc_id, so the
# ``same_doc`` term masks pad out of every real query's attention (and vice versa).


def gapped_turn_starts(layout: Sequence[Turn] | Sequence[Segment], spans: Sequence[int]) -> list[int]:
    """Reuse transient positions after each step and advance the cursor for preserved segments."""
    segments = _as_segments(layout)
    validate_segments(segments, spans)
    starts: list[int] = []
    preserved_end = 0
    cursor = 0
    for segment, span in zip(segments, spans, strict=True):
        if segment.step_start:
            cursor = preserved_end  # new step: transient window restarts after the preserved prefix
        starts.append(cursor)
        cursor += span
        if not segment.evicted:
            preserved_end = cursor  # preserved prefix now extends through this segment
    return starts
