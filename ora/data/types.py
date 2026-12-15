"""Structured text, vision and robot inputs and policy actions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, NotRequired, TypedDict

from torch import Tensor

if TYPE_CHECKING:
    from PIL import Image

    from ora.data.robots import ActionSpace


class DegenerateSampleError(Exception):
    """The processor cannot represent the supplied text or media."""


# ---------------------------------------------------------------------------
# Multi-modal message types (issue #97, #112)
# ---------------------------------------------------------------------------


class TextContent(TypedDict):
    """A text segment within a chat message."""

    type: Literal["text"]
    text: str


class ImageContent(TypedDict):
    """An image within a message — carries the PIL image itself.

    The image lives at its message position: there is no side array to keep in
    sync. ``key`` names the camera (drives the dataloader's per-camera
    augmentation filtering; optional for VLM-only samples). ``mask`` is the
    per-image validity bool (absent ⇒ valid; set False for a black/missing
    hardware frame the adapter should strip before the processor sees it).
    """

    type: Literal["image"]
    image: Image.Image
    key: NotRequired[str | None]
    mask: NotRequired[bool]


class VideoContent(TypedDict):
    """A clip window with sampled uint8 frames and timestamps relative to the window start.

    The frame tensor has shape (T, 3, H, W). The processor consumes the frame
    timestamps to align its temporal-patch labels with the decoded media.
    """

    type: Literal["video"]
    window: tuple[float, float]
    url: NotRequired[str]
    frames: NotRequired[Tensor]
    timestamps: NotRequired[Tensor]
    fps: NotRequired[float]
    key: NotRequired[str | None]


class BboxContent(TypedDict):
    """Bounding box annotation within a message.

    Coordinates are normalized to [0, 1000] by convention — the reader is
    responsible for emitting [0, 1000] (normalizing per-source pixel/[0,1]
    coords); adapters render verbatim and do not re-scale. This is not enforced
    at runtime: out-of-range values pass through (and surface as wrong
    predictions) rather than being clamped. The model adapter converts this to
    model-specific syntax (e.g., Qwen3-VL's ``{"bbox_2d": [...], "label": ...}``
    JSON). ``label`` is the referring expression / class name for the box; it
    feeds the ``label`` field of the rendered JSON. Omitted (None) when the
    source has no per-box label.
    """

    type: Literal["bbox"]
    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2)
    label: NotRequired[str | None]
    # The assistant sub-span the coordinate was authored in ("reasoning" /
    # "tool_call" / "tool_output"), or absent for the plain answer. A grounding is
    # lowered to text IN PLACE, so the adapter renders it inside the same sub-span
    # it came from; without this the lowering cannot tell a reasoning-span
    # coordinate from an answer coordinate that merely follows one (both parse to
    # the same part list) and would relocate it across the reasoning/answer
    # boundary. Set by the reader, which knows the span at parse time.
    span: NotRequired[str | None]
    # The camera view the coordinate was measured in (the current observation's
    # camera key, e.g. "base_0_rgb"). A single-image readout document has exactly
    # one view, so this is absent there; an interleaved (§10) observation carries
    # several views, and a coordinate whose view is unknown is genuinely ambiguous.
    # The reader carries it through from the datum; the adapter renders it inside
    # the grounding object
    # (``{..., "camera": "base_0_rgb"}``), and the interleaved expander labels each
    # observation image by the same key, so the coordinate resolves to its view.
    camera: NotRequired[str | None]
    # Surface form: True ⇒ the coordinate was authored INLINE in a sentence, so the
    # adapter renders one single-backtick JSON span per object (```{...}```) spliced
    # into the prose; absent/False ⇒ a standalone fenced ```json array. Almost every
    # real grounding is mid-sentence, where a fenced block would mangle the clause.
    inline: NotRequired[bool]


class PointContent(TypedDict):
    """Point annotation within a message.

    Coordinates are normalized to [0, 1000] by convention (see
    ``BboxContent`` — reader's responsibility, unenforced). The model
    adapter converts this to model-specific syntax (e.g., Qwen3-VL's
    ``{"point_2d": [...], "label": ...}`` JSON). ``label`` is the queried
    entity for the point; omitted (None) when the source has no per-point label.
    """

    type: Literal["point"]
    point: tuple[float, float]  # (x, y)
    label: NotRequired[str | None]
    # See :class:`BboxContent` — the assistant sub-span this coordinate was
    # authored in, so the adapter renders it in place rather than relocating it.
    span: NotRequired[str | None]
    # See :class:`BboxContent` — the camera view the coordinate was measured in.
    camera: NotRequired[str | None]
    # See :class:`BboxContent` — True ⇒ render inline in prose (bare JSON array),
    # absent/False ⇒ standalone fenced ```json block.
    inline: NotRequired[bool]


class PathContent(TypedDict):
    """Path annotation within a message.

    ``path`` is an ordered sequence of points normalized to [0, 1000] by
    convention. The model adapter renders it as a ``path_2d`` JSON object.
    Optional metadata and surface-form fields have the same semantics as
    ``PointContent``.
    """

    type: Literal["path"]
    path: tuple[tuple[float, float], ...]
    label: NotRequired[str | None]
    span: NotRequired[str | None]
    camera: NotRequired[str | None]
    inline: NotRequired[bool]


class ReasoningContent(TypedDict):
    """Assistant reasoning / thinking trace within a message.

    Kept separate from the answer ``TextContent`` so the model adapter can
    decide how to render it (e.g. Qwen-style ``<think>...</think>`` and the
    "drop reasoning from non-final assistant turns" rule). Produced by the
    reader from ``BEGIN_OF_REASONING`` / ``END_OF_REASONING`` spans.
    """

    type: Literal["reasoning"]
    text: str


class ToolCallContent(TypedDict):
    """Assistant tool-call request within a message.

    ``text`` is the raw tool-call payload as stored in the MMIL datum. Adapters
    accept an OpenAI-style JSON array or newline-separated
    ``function_name(keyword=value)`` calls and reformat them to model-specific
    syntax. Produced by the reader from ``BEGIN_OF_TOOL_USE`` /
    ``END_OF_TOOL_USE`` spans.
    """

    type: Literal["tool_call"]
    text: str


class ToolOutputContent(TypedDict):
    """Tool / environment observation within a message.

    The result returned by a tool the assistant called. The model conditions
    on it but is not trained to reproduce it (loss is masked off). Produced by
    the reader from ``BEGIN_OF_TOOL_OUTPUT`` / ``END_OF_TOOL_OUTPUT`` spans.
    """

    type: Literal["tool_output"]
    text: str


class RobotStateContent(TypedDict):
    """Proprioceptive robot state within a message — carries the state itself.

    Like ``ImageContent``, the raw observation lives at its message
    position rather than in a side field on the observation. A single-step VLA
    sample carries exactly one, placed in the last user turn after the images.
    A multi-turn VLA observation
    instead carries one per acted step, each in its own user turn; those are read
    per-message by the AR adapter's lowering pass, not through
    [robot_state][ora.data.types.BaseObservation.robot_state] (which is single-state by contract).

    ``state`` is the raw proprioceptive vector in physical units, ``(state_dim,)``.
    ``stats`` is the per-embodiment state normalizer (``mean``/``std`` for zscore
    or ``q01``/``q99`` for quantile) that the adapter applies before feeding the
    model. The adapter consumes this two ways depending on the model:
    discretized to a 256-bin string spliced into the prompt text (PI0.5 /
    ``discrete_state_input``), or projected as a raw tensor (original PI0,
    ``pi05=False``).

    ``stats`` is bound by whoever holds the normalizer: the dataset at
    construction (training), or ``AdapterPolicy`` before generation (inference,
    where the wire format carries the state but not its stats). It is
    ``NotRequired`` so the item can exist briefly before stats are bound; the
    adapter reads it through [robot_state][ora.data.types.BaseObservation.robot_state] and fails loud
    if it is still absent.
    """

    type: Literal["robot_state"]
    state: Tensor
    stats: NotRequired[dict]


class RobotActionContent(TypedDict):
    """A robot action chunk within a message — carries the actions themselves.

    Like ``RobotStateContent``, the raw actions live at their message
    position. Used by the discrete-action-token VLM family in two roles:

    - In a **user** turn: the past ``M`` executed steps, as conditioning context.
    - In an **assistant** turn: the future ``N`` steps the model is trained to
      predict (the same content [BaseAction][ora.data.types.BaseAction] carries; the two coexist
      while ``BaseAction`` is phased out).

    ``actions`` is the raw action chunk in physical units, ``(chunk_len, action_dim)``.
    ``action_mask`` marks valid positions, same shape. Every ROW is valid. Ordinary
    forward chunks edge-pad past the episode by repeating the last real action.
    Reverse rollout chunks use an action-space-correct terminal hold (zero relative
    pose motion plus the restored absolute gripper command). In either case no row
    is masked for padding. The mask exists for the adapter's unused-action-DIM
    handling (a ``real_ad``-dim action padded out to the model's ``action_dim``
    masks the extra columns).
    ``action_space`` records the
    representation the dataset chose (e.g. ``REL_EEF_ROT6D``). ``stats`` is the
    per-embodiment action normalizer: ``mean``/``std`` for z-score,
    ``q01``/``q99`` for quantile, or ``q01``/``q99`` plus ``offset`` and
    ``gripper_mask`` for quantile regularization. The field is ``NotRequired``
    so the item can exist before stats are bound (mirrors
    ``RobotStateContent``).
    """

    type: Literal["robot_action"]
    actions: Tensor
    action_mask: Tensor
    action_space: NotRequired[ActionSpace | None]
    stats: NotRequired[dict]


Content = (
    TextContent
    | ImageContent
    | VideoContent
    | BboxContent
    | PointContent
    | PathContent
    | ReasoningContent
    | ToolCallContent
    | ToolOutputContent
    | RobotStateContent
    | RobotActionContent
)


# Discriminator on BaseObservation. Datasets declare which kind they yield,
# and the model adapter dispatches on this field. Keep the alias public so
# downstream code (datasets, adapters, tests) can annotate with it directly.
ObservationKind = Literal["vla", "vlm"]


class Message(TypedDict):
    """One chat turn with structured content and optional attention lifetime."""

    role: str
    content: list[Content]
    attention_lifespan: NotRequired[int | None]
    is_action_turn: NotRequired[bool]


@dataclass
class BaseObservation:
    """A structured language or robot observation with optional embodiment and chat metadata."""

    kind: ObservationKind
    messages: list[Message] = field(default_factory=list)
    embodiment_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        # Fail loud on typos / missing kind. Required field has no default
        # so the dataclass machinery already enforces presence; this catches
        # bad string values.
        if self.kind not in ("vla", "vlm"):
            raise ValueError(f"BaseObservation.kind must be 'vla' or 'vlm', got {self.kind!r}")

    @classmethod
    def from_vla_prompt(
        cls,
        images: list[Image.Image],
        prompt: str,
        image_keys: list[str] | None = None,
        proprios: Tensor | None = None,
        embodiment_id: str | None = None,
        state_stats: dict | None = None,
        image_masks: list[bool] | None = None,
        past_actions: RobotActionContent | None = None,
        future_actions: RobotActionContent | None = None,
    ) -> BaseObservation:
        """Construct an observation from a flat VLA prompt.

        Convenience method for VLA datasets that produce one sample at a time.
        Wraps the prompt and images into the structured messages format:
        a single user message with image references followed by the text, and
        (when ``proprios`` is given) a RobotStateContent item after the text.

        The discrete-action-token VLM family additionally conditions on the
        recent past and predicts the near future as message content:

        - ``past_actions`` is appended to the user turn (after the state) as
          conditioning context.
        - ``future_actions`` becomes a following **assistant** turn — the target
          the model is trained to generate. This is the only path that produces
          a two-turn (user + assistant) observation; omit it for the plain
          single-turn VLA sample.

        Args:
            images: Per-camera PIL Images.
            prompt: Flat language instruction string.
            image_keys: Per-camera keys parallel to ``images``. Required for
                VLA datasets that feed the dataloader's key-based
                augmentation filtering; optional otherwise.
            proprios: Proprioceptive state, (state_dim,) or None. When given,
                becomes a RobotStateContent item.
            embodiment_id: Robot embodiment identifier.
            state_stats: State normalization stats bound onto the state item.
                May be None at construction (e.g. the inference wire path defers
                it — ``AdapterPolicy`` binds it before generation); the adapter
                fails loud if it is still unbound at consume time. Ignored when
                ``proprios`` is None.
            image_masks: Per-camera validity bools.
            past_actions: Past executed action chunk as context, or None.
            future_actions: Future action chunk to predict, placed in an
                assistant turn, or None.
        """
        content: list[Content] = []
        for i, img in enumerate(images):
            item = ImageContent(type="image", image=img)
            if image_keys is not None:
                item["key"] = image_keys[i]
            if image_masks is not None:
                item["mask"] = image_masks[i]
            content.append(item)
        content.append(TextContent(type="text", text=prompt))
        if proprios is not None:
            state_item = RobotStateContent(type="robot_state", state=proprios)
            if state_stats is not None:
                state_item["stats"] = state_stats
            content.append(state_item)
        if past_actions is not None:
            content.append(past_actions)
        messages: list[Message] = [Message(role="user", content=content)]
        if future_actions is not None:
            messages.append(Message(role="assistant", content=[future_actions]))
        return cls(
            kind="vla",
            messages=messages,
            embodiment_id=embodiment_id,
        )

    def image_contents(self) -> list[ImageContent]:
        """Return the ImageContent items across all messages, in order.

        Message order is the canonical image order — the same order a
        processor sees the image placeholders in the rendered prompt.
        """
        return [part for msg in self.messages for part in msg["content"] if part["type"] == "image"]

    def video_contents(self) -> list[VideoContent]:
        """Return the VideoContent items across all messages, in order.

        Message order is the canonical video order — the same order a processor
        sees the video placeholders in the rendered prompt (parallel to
        [image_contents][ora.data.types.BaseObservation.image_contents]).
        """
        return [part for msg in self.messages for part in msg["content"] if part["type"] == "video"]

    def collect_videos(self) -> list[Tensor]:
        """Return the decoded ``(T, 3, H, W)`` uint8 frame tensors, in order.

        Raises if any video item is an unbound placeholder (no ``frames`` set) —
        e.g. a video doc parsed before the loader decoded its window. Loud by
        design; frames must be bound before an observation reaches a model
        adapter (parallel to
        [collect_images][ora.data.types.BaseObservation.collect_images]).
        """
        contents = self.video_contents()
        for i, part in enumerate(contents):
            if "frames" not in part:
                raise ValueError(
                    f"video item {i} is an unbound placeholder (no 'frames' set); "
                    f"frames must be bound before collect_videos()."
                )
        return [part["frames"] for part in contents]

    def robot_state(self) -> RobotStateContent | None:
        """Return the RobotStateContent item, or None if the sample has no state.

        A single-step VLA sample carries at most one. Raises if more than one is
        present — that is a construction bug for the single-step path (base
        adapter / policy / MoT adapters read state through here). Interleaved
        multi-turn VLA observations (expanded rollouts) carry one state per acted
        step and MUST NOT be read through this accessor — their per-turn states
        are lowered directly by the AR adapter's ``convert_state_content`` pass.
        """
        items = [part for msg in self.messages for part in msg["content"] if part["type"] == "robot_state"]
        if len(items) > 1:
            raise ValueError(f"expected at most one RobotStateContent per observation, got {len(items)}")
        return items[0] if items else None

    def robot_actions(self) -> list[RobotActionContent]:
        """Return the RobotActionContent items across all messages, in order.

        At inference a VLA observation carries at most a past-action history item
        (in the user turn); training samples may also carry a future-action
        target. Returns all of them in message order — callers that need to bind
        the action normalizer onto the past-action context iterate this.
        """
        return [part for msg in self.messages for part in msg["content"] if part["type"] == "robot_action"]

    def collect_images(self) -> list[Image.Image]:
        """Return the PIL images across all messages, in order.

        Raises if any image item is an unbound placeholder (no ``image`` set) —
        e.g. an image doc parsed with images disabled. This is loud by design;
        the images must be bound before an observation reaches a model adapter.
        """
        contents = self.image_contents()
        for i, part in enumerate(contents):
            if "image" not in part:
                raise ValueError(
                    f"image item {i} is an unbound placeholder (no 'image' set); "
                    f"images must be bound before collect_images()."
                )
        return [part["image"] for part in contents]

    def get_prompt_text(self) -> str:
        """Extract flat prompt text from messages.

        Concatenates all TextContent entries across all messages (ignoring
        roles and image/spatial placeholders). Useful for adapters that only
        need the text (e.g., PI0/PaliGemma).

        Returns:
            Concatenated text from all messages.
        """
        parts = []
        for msg in self.messages:
            for part in msg["content"]:
                if part["type"] == "text":
                    parts.append(part["text"])
        return " ".join(parts)


@dataclass
class BaseAction:
    """Model-agnostic action contract.

    Actions are in physical units (unnormalized). The adapter handles
    normalization for training and denormalization for inference.

    Single-sample (unbatched). Batching is handled by the collator.

    Attributes:
        actions: Target actions in physical units. (AH, max_action_dim).
        action_mask: Bool mask, (AH, max_action_dim). True = valid. Every ROW is
            valid — a short end-of-episode chunk edge-pads with a repeated last
            action (a supervised "hold"), so rows are never masked for padding.
            False only marks unused action DIMS (columns), when a ``real_ad``-dim
            action is padded out to the model's ``max_action_dim``.
        action_stats: Action normalization stats for this sample's embodiment.
            Dict with ``mean``/``std`` (zscore) or ``q01``/``q99`` (quantile).
            Quantile regularization additionally requires ``offset`` and
            ``gripper_mask``.
            Populated by the dataset at construction for training. None on the
            action a policy *returns* from generation (already denormalized),
            and on VLM-only or stats-less samples.
    """

    actions: Tensor
    action_mask: Tensor
    action_space: ActionSpace | None = None
    action_stats: dict | None = None
