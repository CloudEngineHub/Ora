"""Action tokenizers: normalized action chunk → discrete token IDs.

The default (``FASTActionTokenizer``) wraps Physical Intelligence's FAST
processor (DCT + BPE), producing a variable-length list of token IDs in
``[0, vocab_size)``. The adapter offsets these past the base language vocab and
places them in an assistant turn, where next-token-prediction supervises them.

Tokenizers return model-agnostic IDs — the base-vocab offset, span wrapping,
and loss masking all live in the adapter. Inputs are already normalized (the
adapter owns normalization).

Inference-time detokenization (``decode``) is wired for RVQ and FSQ action
tokenizers (the discrete-action generative path decodes ids → normalized
chunk). ``FASTActionTokenizer`` remains a training-only target; its inherited
``decode`` raises until a FAST inference path lands.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from pydantic import ConfigDict, model_validator

from ora.models.base_module import NormType
from ora.utils.class_path import ClassPathDispatchMixin, UnsetClsVar

if TYPE_CHECKING:
    import torch

    from ora.data.robots import ActionSpace


@dataclass(frozen=True)
class GenerationSchedule:
    """How an ``ActionTokenizer``'s ids are laid out for constrained AR decode.

    The tokenizer declares its slot schedule and stop rule, keeping the
    generation loop tokenizer-agnostic.

    Attributes:
        allowed_ids_per_slot: Per-decode-slot allowed vocab-id lists, ALREADY
            base-vocab-offset. If ``cyclic``, the loop cycles this list with
            ``slot % len`` (a period — e.g. RVQ's per-step stages). If not
            ``cyclic``, it is the FULL fixed-length schedule for the whole chunk
            (e.g. HorizonRVQ's shared prefix followed by the per-step body).
        cyclic: Whether ``allowed_ids_per_slot`` is a repeating period (True) or
            the complete per-chunk schedule (False).
        max_new_tokens: Token budget for generation. For a learned-horizon
            (cyclic) tokenizer this is a runaway cap above the trained horizon;
            for a fixed-horizon tokenizer it is exactly ``n_tokens``.
        emits_stop: Whether the model is expected to emit a learned stop token
            (``<|im_end|>``) to end the chunk (True, RVQ) or the chunk length is
            fixed and no stop is emitted (False, HorizonRVQ).
        period: Tokens per step for a cyclic schedule (for validation/logging);
            ``None`` for a fixed schedule.
    """

    allowed_ids_per_slot: list[list[int]]
    cyclic: bool
    max_new_tokens: int
    emits_stop: bool
    period: int | None = None


class ActionTokenizerCfg(ClassPathDispatchMixin):
    """Base cfg for action tokenizers.

    Concrete subclasses override the ``tokenizer_cls`` ClassVar with the
    ``ActionTokenizer`` they construct. Dispatch is ``cfg.tokenizer_cls(cfg)``.
    """

    model_config = ConfigDict(extra="forbid", strict=True, arbitrary_types_allowed=True, validate_assignment=True)

    @property
    def emitted_action_horizon(self) -> int | None:
        """Fixed number of decoded action rows, or ``None`` for learned horizons."""
        return None

    def resolve_artifacts(self, checkpoint_dir: Path, config: dict[str, Any]) -> dict[str, Any]:
        """Resolve tokenizer-owned checkpoint paths before cfg validation.

        The default is a no-op for tokenizers without local artifacts.
        """
        return config

    tokenizer_cls: ClassVar[type] = UnsetClsVar("tokenizer_cls")  # type: ignore[assignment]


class ActionTokenizer(ABC):
    """Turn a normalized action chunk into discrete token IDs, and back.

    Must be picklable across DataLoader workers. Implementations that hold a
    heavy backend (downloaded processor, learned codebook) should lazy-load it
    and drop it in ``__getstate__`` so workers re-init from a warm cache.
    """

    def __init__(self, cfg: ActionTokenizerCfg) -> None:
        self.cfg = cfg

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        """Number of distinct action token IDs — rows the model reserves in its
        embedding / lm_head beyond the base language vocabulary."""
        ...

    @abstractmethod
    def encode(self, norm_actions: np.ndarray) -> list[int]:
        """Tokenize a normalized action chunk.

        Args:
            norm_actions: Normalized actions, ``(chunk_len, action_dim)``.

        Returns:
            Token IDs in ``[0, vocab_size)`` (no base-vocab offset applied).
        """
        ...

    def encode_batch(self, norm_actions: list[np.ndarray]) -> list[list[int]]:
        """Encode several normalized chunks.

        Tokenizers with a batched backend override this. The default preserves
        existing behavior for variable-length action chunks.
        """
        return [self.encode(actions) for actions in norm_actions]

    def prepare(self) -> None:
        """Prepare process-shared runtime state before DataLoader workers fork."""

    def configure_decode_device(self, device: torch.device | str) -> None:
        """Select the device used by inference-time detokenization.

        Tokenizers with array-based decoders remain CPU-only. Learned codecs
        override this hook when they support accelerator execution.
        """
        resolved = torch.device(device)
        if resolved.type != "cpu":
            raise ValueError(f"{type(self).__name__} supports action decoding only on CPU, got {resolved}")

    def decode(self, token_ids: list[int]) -> np.ndarray:
        """Detokenize IDs (in ``[0, vocab_size)``) back to a normalized chunk.

        Not yet implemented — the generative action path is deferred; FAST is a
        training-only target today. Override once inference lands.
        """
        raise NotImplementedError(
            f"{type(self).__name__}.decode is not implemented yet — action detokenization "
            "is deferred until the generative inference path is built."
        )

    def validate_norm_stats(self, stats: Mapping[str, object], norm_type: NormType) -> None:
        """Validate runtime normalization stats required by this tokenizer.

        Most tokenizers operate only on normalized coordinates and need no
        dataset-stat identity check. Tokenizers whose artifacts embed a
        normalization-dependent transform override this hook.
        """

    def validate_action_contract(
        self,
        *,
        embodiment_id: str | None,
        action_space: ActionSpace | None,
        actions: torch.Tensor | None = None,
        action_mask: torch.Tensor | None = None,
    ) -> None:
        """Validate action semantics required by this tokenizer.

        Most tokenizers are reusable across embodiments and impose no additional
        semantic contract. Tokenizers trained for one exact robot action
        convention override this hook.
        """

    def generation_schedule(self, base_len: int, im_end_id: int, max_action_steps: int) -> GenerationSchedule:
        """Constrained-decode schedule for AR generation (see ``GenerationSchedule``).

        The generation loop consumes this declared token layout. A new tokenizer
        changes decode by overriding this with no ``if/elif`` in the caller.
        Default raises: only tokenizers with a live inference path implement it.

        Args:
            base_len: Base-vocab length action ids are offset by.
            im_end_id: The model's ``<|im_end|>`` id, allowed at step boundaries so
                a learned-horizon tokenizer can stop.
            max_action_steps: Runaway cap (in steps) for a learned-horizon
                tokenizer; ignored by a fixed-horizon tokenizer.
        """
        raise NotImplementedError(
            f"{type(self).__name__}.generation_schedule is not implemented — AR generation "
            "with this tokenizer is not supported yet."
        )


class FASTActionTokenizerCfg(ActionTokenizerCfg):
    """Physical Intelligence FAST tokenizer (DCT + BPE).

    Attributes:
        tokenizer_path: HF repo id for the FAST processor snapshot.
        num_tokens: Distinct FAST token IDs; the model reserves this many
            embedding / lm_head rows beyond the base vocab. ``vocab_size``.
        max_tokens: Per-chunk cap on emitted tokens. FAST orders tokens by
            frequency, so a tail clip is safe; ``0`` disables clipping.
    """

    tokenizer_path: str = "physical-intelligence/fast"
    num_tokens: int = 2048
    max_tokens: int = 0


class FASTActionTokenizer(ActionTokenizer):
    """FAST action tokenizer.

    Loads the remote-code FAST processor lazily (once per process) and calls it
    on normalized actions to get frequency-ordered token IDs. Optionally clips
    to ``cfg.max_tokens`` (safe tail clip). Validates IDs fall within
    ``num_tokens`` so a mis-sized vocab fails loud.
    """

    cfg: FASTActionTokenizerCfg

    def __init__(self, cfg: FASTActionTokenizerCfg) -> None:
        super().__init__(cfg)
        self._processor = None

    @property
    def vocab_size(self) -> int:
        return self.cfg.num_tokens

    @property
    def processor(self):
        if self._processor is None:
            # Under transformers v5, AutoProcessor.from_pretrained no longer
            # threads the tokenizer file through to the remote-code processor
            # constructor. Load the BPE tokenizer separately and instantiate via
            # the snapshot-shipped loader (mirrors the MoT FAST path).
            import json

            from huggingface_hub import snapshot_download
            from transformers import AutoTokenizer
            from transformers.dynamic_module_utils import get_class_from_dynamic_module

            snapshot = snapshot_download(self.cfg.tokenizer_path)
            with open(f"{snapshot}/processor_config.json") as f:
                proc_cfg = json.load(f)
            cls = get_class_from_dynamic_module(proc_cfg["auto_map"]["AutoProcessor"], snapshot)
            bpe = AutoTokenizer.from_pretrained(snapshot)
            # Bracket lookup makes a renamed or missing key fail immediately.
            self._processor = cls(
                bpe_tokenizer=bpe,
                scale=proc_cfg["scale"],
                vocab_size=proc_cfg["vocab_size"],
                min_token=proc_cfg["min_token"],
            )
        return self._processor

    def __getstate__(self):
        """Drop the lazily-loaded processor so workers re-init from warm cache."""
        state = self.__dict__.copy()
        state["_processor"] = None
        return state

    def encode(self, norm_actions: np.ndarray) -> list[int]:
        ids = self.processor(norm_actions)[0]
        if len(ids) == 0:
            raise RuntimeError("FAST processor returned an empty token list.")
        if self.cfg.max_tokens and len(ids) > self.cfg.max_tokens:
            ids = ids[: self.cfg.max_tokens]  # frequency-ordered → tail clip is safe
        if max(ids) >= self.cfg.num_tokens:
            raise ValueError(
                f"FAST produced token id {max(ids)} >= num_tokens {self.cfg.num_tokens}; "
                "raise num_tokens to cover the FAST vocabulary."
            )
        return ids


FASTActionTokenizerCfg.tokenizer_cls = FASTActionTokenizer  # type: ignore[misc]


# ---------------------------------------------------------------------------
# RVQ (residual vector quantization) action tokenizer
# ---------------------------------------------------------------------------


def _mu_law_encode(y: np.ndarray, mu: float) -> np.ndarray:
    """μ-law companding on real-valued ``y`` using the normalized G.711 form.

    ``F(y) = sign(y)·ln(1+μ|y|)/ln(1+μ)``. The signed-log warp makes the
    quantization step in original units grow ∝ |y|, so small actions get many
    effective codebook levels — constant *relative* accuracy across magnitude.
    Inputs in ``[-1, 1]`` map to ``[-1, 1]``; larger magnitudes remain valid and
    map beyond those bounds.
    Stateless (a fixed function of ``y`` and ``mu``); it touches no dataset
    statistics, so it is a legal in-tokenizer transform.
    """
    return np.sign(y) * np.log1p(mu * np.abs(y)) / np.log1p(mu)


def _mu_law_decode(w: np.ndarray, mu: float) -> np.ndarray:
    """Inverse the normalized μ-law transform for any real-valued ``w``."""
    return np.sign(w) * np.expm1(np.abs(w) * np.log1p(mu)) / mu


class _RVQArtifactActionTokenizerCfg(ActionTokenizerCfg):
    """Shared portable-artifact contract for RVQ tokenizer configs."""

    codebook_path: str
    action_codebook_filename: ClassVar[str] = "action_codebook.safetensors"

    def resolve_artifacts(self, checkpoint_dir: Path, config: dict[str, Any]) -> dict[str, Any]:
        """Resolve and confine an exported RVQ codebook path."""
        codebook_path = config.get("codebook_path")
        if not isinstance(codebook_path, str):
            return config
        relative = Path(codebook_path)
        expected = Path(self.action_codebook_filename)
        if relative != expected:
            raise ValueError(
                f"Native checkpoint action codebook must reference {self.action_codebook_filename!r}; "
                f"re-export the checkpoint instead of referencing {codebook_path!r}"
            )
        checkpoint_root = checkpoint_dir.resolve(strict=True)
        artifact_path = checkpoint_root / relative
        resolved = artifact_path.resolve(strict=True)
        if not resolved.is_relative_to(checkpoint_root):
            raise ValueError(f"Native checkpoint action codebook resolves outside the checkpoint: {codebook_path!r}")
        if artifact_path.is_symlink() or not resolved.is_file():
            raise ValueError("Native checkpoint action codebook must be a regular checkpoint file")
        resolved_config = dict(config)
        resolved_config["codebook_path"] = str(resolved)
        return resolved_config


class RVQActionTokenizerCfg(_RVQArtifactActionTokenizerCfg):
    """Residual-VQ action tokenizer over a per-step normalized action.

    Quantizes each timestep's normalized action vector with a cascade of
    residual codebooks (greedy nearest-neighbor per stage), fit offline in the
    adapter-normalized space and
    shipped as a safetensors artifact. Heterogeneous stages are supported: the
    continuous "pose" dims share a K-stage residual codebook, and any remaining
    "extra" dims (e.g. the bimodal gripper) get their own single-stage codebook,
    since a Laplacian-fit codebook wastes resolution on a bimodal channel.

    IDs are laid out in one contiguous space via per-stage offsets, so
    ``vocab_size = Σ_s codebook_size_s`` and every emitted id is in
    ``[0, vocab_size)``.

    Attributes:
        codebook_path: Path to the safetensors codebook artifact. Contains one
            ``cb_{s}`` tensor per stage ``(codebook_size_s, dim_s)`` plus a
            ``__meta__`` header (stage dims/sizes, μ, action_dim) mirrored below.
        pose_dims: Indices of the continuous dims quantized by the shared
            K-stage residual codebook (e.g. ``[0,1,2,3,4,5]`` for EEF pose).
        extra_dims: Indices quantized by their own single-stage codebook(s),
            in artifact stage order after the pose stages (e.g. ``[6]`` gripper).
        pose_stages: Number of residual stages over ``pose_dims`` (K, e.g. 3).
        mu: μ-law companding constant applied in normalized space before
            quantizing (``0`` disables). The codebook must have been fit with
            the same ``mu``; a mismatch fails loud on load.
        norm_type: The normalization the codebook was fit in — must equal the
            model's ``action_norm_type`` at train/inference time, since the
            codebook lives in that normalized space. The tokenizer itself never
            normalizes (the adapter does); this field only lets the codebook's
            recorded ``norm_type`` be validated on load. A mismatched codebook
            fails immediately.
    """

    pose_dims: list[int]
    extra_dims: list[int] = []
    pose_stages: int = 3
    mu: float = 100.0
    norm_type: NormType = "quantile"


class RVQActionTokenizer(ActionTokenizer):
    """Residual-VQ action tokenizer.

    Encodes a normalized ``(chunk_len, action_dim)`` chunk by quantizing each
    timestep independently: μ-law warp → greedy residual-VQ over the pose dims
    (``pose_stages`` codes) → single-stage VQ over each extra dim. Per-timestep
    codes are concatenated, and stage-``s`` code ``i`` maps to the flat id
    ``offset[s] + i``. ``decode`` inverts this exactly (sum chosen centroids →
    inverse μ-law), so it is the first inference-ready action detokenizer.

    The codebook (numpy arrays) is lazy-loaded behind ``codebook`` and
    dropped in ``__getstate__`` so DataLoader workers re-init from the warm file
    cache — the FAST pickling pattern.
    """

    cfg: RVQActionTokenizerCfg

    def __init__(self, cfg: RVQActionTokenizerCfg) -> None:
        super().__init__(cfg)
        self._codebook = None  # list[np.ndarray], one (size_s, dim_s) per stage
        self._action_dim = None  # full action width from the artifact meta (set on load)

    # -- artifact --------------------------------------------------------

    @property
    def codebook(self) -> list[np.ndarray]:
        """Lazily load the per-stage centroid arrays from the safetensors file.

        Stage order is the ``pose_stages`` shared-pose stages first, then one
        stage per ``extra_dims`` entry. Validates the artifact's μ and dim
        layout against the cfg so a mismatched codebook fails loud, not silent.
        """
        if self._codebook is None:
            import json

            from safetensors.numpy import load_file

            tensors = load_file(self.cfg.codebook_path)
            meta = json.loads(tensors.pop("__meta__").tobytes().decode())
            if meta["mu"] != self.cfg.mu:
                raise ValueError(
                    f"codebook μ={meta['mu']} != cfg.mu={self.cfg.mu}; the codebook was fit with a "
                    "different companding and would be misread."
                )
            if meta["norm_type"] != self.cfg.norm_type:
                raise ValueError(
                    f"codebook norm_type={meta['norm_type']!r} != cfg.norm_type={self.cfg.norm_type!r}; the "
                    "codebook was fit in a different normalization than the model uses and would be misread. "
                    "cfg.norm_type must match the model's action_norm_type."
                )
            if meta["pose_dims"] != list(self.cfg.pose_dims) or meta["extra_dims"] != list(self.cfg.extra_dims):
                raise ValueError(
                    f"codebook dim layout {meta['pose_dims']}/{meta['extra_dims']} != cfg "
                    f"{self.cfg.pose_dims}/{self.cfg.extra_dims}."
                )
            if meta["pose_stages"] != self.cfg.pose_stages:
                raise ValueError(
                    f"codebook pose_stages={meta['pose_stages']} != cfg.pose_stages={self.cfg.pose_stages}; "
                    "the artifact has a different number of residual stages and would be misread."
                )
            n_stages = self.cfg.pose_stages + len(self.cfg.extra_dims)
            # decode reconstructs to the artifact's full action width (incl. any
            # trailing dims not tokenized), so decode(encode(x)) preserves width.
            self._action_dim = int(meta["action_dim"])
            self._codebook = [tensors[f"cb_{s}"] for s in range(n_stages)]
        return self._codebook

    @property
    def _sizes(self) -> list[int]:
        """Per-stage codebook sizes (rows of each centroid array)."""
        return [cb.shape[0] for cb in self.codebook]

    @property
    def _offsets(self) -> list[int]:
        """Flat-id start offset of each stage: ``offset[s] = Σ_{j<s} size_j``."""
        off, acc = [], 0
        for sz in self._sizes:
            off.append(acc)
            acc += sz
        return off

    @property
    def vocab_size(self) -> int:
        return int(sum(self._sizes))

    def __getstate__(self):
        """Drop the lazily-loaded codebook so workers re-init from warm cache."""
        state = self.__dict__.copy()
        state["_codebook"] = None
        state["_action_dim"] = None  # re-derived from the artifact meta on reload
        return state

    # -- per-stage quantization -----------------------------------------

    def encode(self, norm_actions: np.ndarray) -> list[int]:
        """Tokenize a normalized ``(chunk_len, action_dim)`` chunk → flat ids.

        Per timestep: μ-law warp, then greedy residual-VQ over the pose dims and
        single-stage VQ over each extra dim; codes are flattened to global ids.
        """
        x = np.asarray(norm_actions, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError(f"expected (chunk_len, action_dim), got shape {x.shape}.")
        cb, offs = self.codebook, self._offsets
        pose = list(self.cfg.pose_dims)
        mu = self.cfg.mu
        ids: list[int] = []
        for step in x:
            w = _mu_law_encode(step, mu) if mu else step
            # shared K-stage residual VQ over the pose dims
            residual = w[pose].copy()
            for s in range(self.cfg.pose_stages):
                i = int(np.argmin(((cb[s] - residual) ** 2).sum(axis=1)))
                ids.append(offs[s] + i)
                residual = residual - cb[s][i]
            # single-stage VQ over each extra dim (gripper etc.)
            for e, dim in enumerate(self.cfg.extra_dims):
                s = self.cfg.pose_stages + e
                i = int(np.argmin((cb[s][:, 0] - w[dim]) ** 2))
                ids.append(offs[s] + i)
        if ids and (max(ids) >= self.vocab_size or min(ids) < 0):
            raise ValueError(f"RVQ produced id outside [0, {self.vocab_size}); codebook/offsets are inconsistent.")
        return ids

    def decode(self, token_ids: list[int]) -> np.ndarray:
        """Detokenize flat ids back to a normalized ``(chunk_len, action_dim)``.

        Inverts ``encode``: strip per-stage offsets, sum the chosen pose
        centroids and place each extra centroid, then invert the μ-law warp.
        Round-trips to within the RVQ quantization error.
        """
        cb, offs, sizes = self.codebook, self._offsets, self._sizes  # loads → sets self._action_dim
        n_stages = len(cb)
        if len(token_ids) % n_stages != 0:
            raise ValueError(f"{len(token_ids)} ids not divisible by {n_stages} stages/step.")
        # Reconstruct to the artifact's full action width (from meta), so any
        # trailing dims not tokenized are preserved (as zeros) and decode(encode(x))
        # keeps the input width the adapter denormalizes against.
        action_dim = self._action_dim
        pose = list(self.cfg.pose_dims)
        mu = self.cfg.mu
        steps = []
        for t in range(0, len(token_ids), n_stages):
            w = np.zeros(action_dim, dtype=np.float64)
            for s in range(self.cfg.pose_stages):
                i = token_ids[t + s] - offs[s]
                if not (0 <= i < sizes[s]):
                    raise ValueError(f"id {token_ids[t + s]} out of range for stage {s}.")
                w[pose] += cb[s][i]
            for e, dim in enumerate(self.cfg.extra_dims):
                s = self.cfg.pose_stages + e
                i = token_ids[t + s] - offs[s]
                if not (0 <= i < sizes[s]):
                    raise ValueError(f"id {token_ids[t + s]} out of range for stage {s}.")
                w[dim] = cb[s][i, 0]
            steps.append(_mu_law_decode(w, mu) if mu else w)
        return np.stack(steps).astype(np.float32)

    def generation_schedule(self, base_len: int, im_end_id: int, max_action_steps: int) -> GenerationSchedule:
        """Per-step cyclic schedule: each step is ``n_stages`` slots (pose stages,
        then extras), each drawing from its own flat-id window. ``<|im_end|>`` is
        allowed only at slot 0 (a step boundary), so the model ends its turn cleanly
        on an ``n_stages`` multiple. Horizon is LEARNED (emits_stop), capped at
        ``max_action_steps`` steps."""
        offs, sizes = self._offsets, self._sizes
        n_stages = self.cfg.pose_stages + len(self.cfg.extra_dims)
        per_slot: list[list[int]] = []
        for s in range(n_stages):
            window = [base_len + offs[s] + i for i in range(sizes[s])]
            per_slot.append(window + [im_end_id] if s == 0 else window)
        return GenerationSchedule(
            allowed_ids_per_slot=per_slot,
            cyclic=True,
            max_new_tokens=max_action_steps * n_stages,
            emits_stop=True,
            period=n_stages,
        )


RVQActionTokenizerCfg.tokenizer_cls = RVQActionTokenizer  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Horizon-wise RVQ: per-chunk SHARED codes + per-step residual codes
# ---------------------------------------------------------------------------


class HorizonRVQActionTokenizerCfg(_RVQArtifactActionTokenizerCfg):
    """Horizon-wise residual-VQ action tokenizer over a FIXED-length action chunk.

    Emits a small number of SHARED codes that describe the whole ``action_horizon``-
    step chunk at once, then refines each step with per-step residual codes. The
    shared codes capture the chunk's coarse shape (a code emitted once and applied to
    all steps); the per-step codes clean up the residual. Arm (pose) and gripper are
    quantized on separate code cascades.

    Token layout per chunk (arm_shared_stages=2, grip_shared=1, arm_perstep=2,
    grip_perstep=1, H=action_horizon)::

        [arm_sh_0, arm_sh_1, grip_sh,                       # H-independent PREFIX (3 codes)
         arm_res0_t0, arm_res1_t0, grip_res_t0,             # step 0 body   (period = arm_perstep + grip_perstep)
         arm_res0_t1, arm_res1_t1, grip_res_t1, ...]        # step 1 ... t_{H-1}

    So ``n_tokens = (arm_shared_stages + grip_shared) + emit_steps * (arm_perstep + grip_perstep)``
    — a fixed count (e.g. 3 + 20*3 = 63 at H=20, ``emit_steps=None``). The horizon is
    FIXED: the shared codes are fit for a specific chunk length (they quantize the
    flattened ``H*6`` arm chunk and the ``H``-dim gripper trajectory) and are only
    meaningful at that length, so ``encode`` always ingests exactly ``action_horizon``
    steps and generation emits exactly ``n_tokens`` codes (no learned stop token).
    Because every input chunk must be exactly ``action_horizon`` steps, this tokenizer
    cannot encode a past-action history of a different length — a config using it
    should carry no past-action tokens (``past_action_steps=None``) unless that
    history is also exactly ``action_horizon`` steps.

    ``emit_steps`` (see below) optionally shortens the EMITTED body to the leading
    ``emit_steps`` steps: the shared codes still see the whole horizon, but only the
    first ``emit_steps`` per-step residual blocks are emitted/decoded. This is
    bit-identical to slicing the full-horizon reconstruction (per-step residuals are
    independent). Setting it to the rollout stride removes the overlapping,
    unexecuted chunk tail from context.

    Reconstruction: the shared arm code sum (a full ``H*6`` trajectory) is subtracted
    from the warped chunk before the per-step arm residual VQ, then added back; the
    shared gripper code (a full ``H``-dim trajectory) likewise. Inverting the μ-law
    warp yields the normalized chunk.

    IDs are laid out in one contiguous space via per-stage offsets, so
    ``vocab_size = Σ_s codebook_size_s`` over the 6 stages
    (arm_shared×2, grip_shared, arm_perstep×2, grip_perstep) and every id is in
    ``[0, vocab_size)``.

    Attributes:
        codebook_path: safetensors artifact with one ``cb_{s}`` per stage plus a
            ``__meta__`` header (stage dims/sizes, μ, layout, action_dim, action_horizon).
        pose_dims: arm/pose dim indices (e.g. ``[0,1,2,3,4,5]``).
        gripper_dim: the single gripper dim index (e.g. ``6``).
        action_horizon: fixed chunk length H the shared codes were fit for.
        arm_shared_stages: number of shared arm residual stages (per chunk).
        arm_perstep_stages: number of per-step arm residual stages.
        grip_shared: number of shared gripper stages (per chunk; typically 1).
        grip_perstep_stages: number of per-step gripper residual stages (typically 1).
        emit_steps: number of LEADING per-step blocks to emit/decode (``None`` →
            full ``action_horizon``, i.e. unchanged behavior). ``encode`` still
            takes the full ``action_horizon``-step chunk and fits the shared codes
            over the whole horizon, but returns only the shared prefix plus the
            first ``emit_steps`` per-step residual blocks; ``decode`` reconstructs
            exactly those ``emit_steps`` steps. Because the per-step residuals are
            independent per step and the shared prefix is always emitted in full,
            ``decode(encode(x))`` here is bit-identical to the first ``emit_steps``
            rows of the full-horizon reconstruction. Set to the rollout stride so
            every emitted token represents an executed, observation-grounded
            decision. Must be in ``[1, action_horizon]``.
        mu: μ-law constant (0 disables); must match the codebook's fit μ.
        norm_type: normalization the codebook was fit in; must match the model's.
    """

    pose_dims: list[int]
    gripper_dim: int
    action_horizon: int
    arm_shared_stages: int = 2
    arm_perstep_stages: int = 2
    grip_shared: int = 1
    grip_perstep_stages: int = 1
    emit_steps: int | None = None

    @property
    def emitted_action_horizon(self) -> int:
        """Number of leading action rows decoded from each fixed token span."""
        return self.emit_steps if self.emit_steps is not None else self.action_horizon

    mu: float = 100.0
    norm_type: NormType = "quantile"

    @model_validator(mode="after")
    def _check_emit_steps(self) -> HorizonRVQActionTokenizerCfg:
        if self.emit_steps is not None and not (1 <= self.emit_steps <= self.action_horizon):
            raise ValueError(f"emit_steps={self.emit_steps} must be in [1, action_horizon={self.action_horizon}].")
        return self


class HorizonRVQActionTokenizer(ActionTokenizer):
    """Horizon-wise RVQ action tokenizer (shared prefix + per-step residuals).

    Encodes a normalized ``(action_horizon, action_dim)`` chunk: μ-law warp, then
    quantize the whole chunk's arm dims with ``arm_shared_stages`` shared residual
    codebooks (over the flattened ``H*6`` vector) and the gripper trajectory with
    ``grip_shared`` shared codebooks (over the ``H`` vector); subtract those shared
    reconstructions; then quantize the per-step arm residual with
    ``arm_perstep_stages`` codebooks and the per-step gripper residual with
    ``grip_perstep_stages`` codebooks. ``decode`` inverts this exactly.

    The codebook is lazy-loaded and dropped in ``__getstate__`` so DataLoader
    workers re-init from the warm file cache.

    Stage order in the artifact (and in ``self.codebook``):
    ``arm_shared[0..], grip_shared[0..], arm_perstep[0..], grip_perstep[0..]``.
    """

    cfg: HorizonRVQActionTokenizerCfg

    def __init__(self, cfg: HorizonRVQActionTokenizerCfg) -> None:
        super().__init__(cfg)
        self._codebook = None  # list[np.ndarray], one (size_s, dim_s) per stage
        self._action_dim = None  # full action width from the artifact meta

    # -- stage bookkeeping ----------------------------------------------

    @property
    def _n_arm_shared(self) -> int:
        return self.cfg.arm_shared_stages

    @property
    def _n_grip_shared(self) -> int:
        return self.cfg.grip_shared

    @property
    def _n_arm_perstep(self) -> int:
        return self.cfg.arm_perstep_stages

    @property
    def _n_grip_perstep(self) -> int:
        return self.cfg.grip_perstep_stages

    @property
    def _n_stages(self) -> int:
        """Total codebooks: shared arm + shared gripper + per-step arm + per-step gripper."""
        return self._n_arm_shared + self._n_grip_shared + self._n_arm_perstep + self._n_grip_perstep

    @property
    def _prefix_len(self) -> int:
        """Codes emitted once per chunk (the shared prefix)."""
        return self._n_arm_shared + self._n_grip_shared

    @property
    def _period(self) -> int:
        """Codes emitted per step in the body."""
        return self._n_arm_perstep + self._n_grip_perstep

    @property
    def _emit_steps(self) -> int:
        """Number of leading per-step blocks emitted/decoded (``cfg.emit_steps``
        or the full ``action_horizon``). The shared codes are always fit over the
        full horizon; only the per-step body is truncated to this many steps."""
        return self.cfg.emit_steps if self.cfg.emit_steps is not None else self.cfg.action_horizon

    @property
    def n_tokens(self) -> int:
        """Fixed token count per chunk: prefix + emit_steps * period."""
        return self._prefix_len + self._emit_steps * self._period

    # -- artifact --------------------------------------------------------

    @property
    def codebook(self) -> list[np.ndarray]:
        """Lazily load per-stage centroids; validate μ / norm / layout against cfg.

        Stage order: arm_shared, grip_shared, arm_perstep, grip_perstep. Arm-shared
        stage ``s`` is ``(size, H*len(pose_dims))``; grip-shared is ``(size, H)``;
        arm-perstep is ``(size, len(pose_dims))``; grip-perstep is ``(size, 1)``.
        """
        if self._codebook is None:
            import json

            from safetensors.numpy import load_file

            tensors = load_file(self.cfg.codebook_path)
            meta = json.loads(tensors.pop("__meta__").tobytes().decode())
            if meta["mu"] != self.cfg.mu:
                raise ValueError(
                    f"codebook μ={meta['mu']} != cfg.mu={self.cfg.mu}; the codebook was fit with a "
                    "different companding and would be misread."
                )
            if meta["norm_type"] != self.cfg.norm_type:
                raise ValueError(
                    f"codebook norm_type={meta['norm_type']!r} != cfg.norm_type={self.cfg.norm_type!r}; the "
                    "codebook was fit in a different normalization than the model uses and would be misread."
                )
            if meta["pose_dims"] != list(self.cfg.pose_dims) or meta["gripper_dim"] != self.cfg.gripper_dim:
                raise ValueError(
                    f"codebook dim layout pose={meta['pose_dims']} grip={meta['gripper_dim']} != cfg "
                    f"pose={self.cfg.pose_dims} grip={self.cfg.gripper_dim}."
                )
            if meta["action_horizon"] != self.cfg.action_horizon:
                raise ValueError(
                    f"codebook action_horizon={meta['action_horizon']} != cfg.action_horizon="
                    f"{self.cfg.action_horizon}; the shared codes were fit for a different chunk length."
                )
            layout = (
                meta["arm_shared_stages"],
                meta["grip_shared"],
                meta["arm_perstep_stages"],
                meta["grip_perstep_stages"],
            )
            cfg_layout = (self._n_arm_shared, self._n_grip_shared, self._n_arm_perstep, self._n_grip_perstep)
            if layout != cfg_layout:
                raise ValueError(
                    f"codebook stage layout (arm_sh, grip_sh, arm_ps, grip_ps)={layout} != cfg {cfg_layout}."
                )
            self._action_dim = int(meta["action_dim"])
            self._codebook = [tensors[f"cb_{s}"] for s in range(self._n_stages)]
        return self._codebook

    @property
    def _sizes(self) -> list[int]:
        return [cb.shape[0] for cb in self.codebook]

    @property
    def _offsets(self) -> list[int]:
        """Flat-id start offset of each stage: ``offset[s] = Σ_{j<s} size_j``."""
        off, acc = [], 0
        for sz in self._sizes:
            off.append(acc)
            acc += sz
        return off

    @property
    def vocab_size(self) -> int:
        return int(sum(self._sizes))

    def __getstate__(self):
        """Drop the lazily-loaded codebook so workers re-init from warm cache."""
        state = self.__dict__.copy()
        state["_codebook"] = None
        state["_action_dim"] = None
        return state

    # -- stage index helpers (into self.codebook / self._offsets) --------

    def _arm_shared_idx(self, s: int) -> int:
        return s

    def _grip_shared_idx(self, s: int) -> int:
        return self._n_arm_shared + s

    def _arm_perstep_idx(self, s: int) -> int:
        return self._n_arm_shared + self._n_grip_shared + s

    def _grip_perstep_idx(self, s: int) -> int:
        return self._n_arm_shared + self._n_grip_shared + self._n_arm_perstep + s

    # -- encode / decode -------------------------------------------------

    def encode(self, norm_actions: np.ndarray) -> list[int]:
        """Tokenize a normalized ``(action_horizon, action_dim)`` chunk → flat ids.

        Emits the shared prefix (arm-shared, grip-shared) once, then per step the
        arm-residual and gripper-residual codes. Requires exactly ``action_horizon``
        steps — the shared codes are fit for that fixed length. Only the first
        ``_emit_steps`` per-step blocks are emitted (the shared codes always see the
        full horizon); with ``cfg.emit_steps=None`` that is all ``action_horizon``.
        """
        x = np.asarray(norm_actions, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError(f"expected (action_horizon, action_dim), got shape {x.shape}.")
        H = self.cfg.action_horizon
        if x.shape[0] != H:
            raise ValueError(
                f"HorizonRVQ requires exactly action_horizon={H} steps (shared codes are fit for that "
                f"fixed length); got {x.shape[0]}."
            )
        cb, offs = self.codebook, self._offsets
        pose = list(self.cfg.pose_dims)
        gd = self.cfg.gripper_dim
        mu = self.cfg.mu
        w = _mu_law_encode(x, mu) if mu else x  # (H, action_dim)

        ids: list[int] = []
        # --- shared arm: quantize the flattened (H*len(pose)) chunk ---
        arm_flat = w[:, pose].reshape(-1)  # (H*P,)
        arm_shared_rec = np.zeros_like(arm_flat)
        residual = arm_flat.copy()
        for s in range(self._n_arm_shared):
            k = self._arm_shared_idx(s)
            i = int(np.argmin(((cb[k] - residual) ** 2).sum(axis=1)))
            ids.append(offs[k] + i)
            arm_shared_rec = arm_shared_rec + cb[k][i]
            residual = residual - cb[k][i]
        # --- shared gripper: quantize the (H,) gripper trajectory ---
        grip_traj = w[:, gd]  # (H,)
        grip_shared_rec = np.zeros_like(grip_traj)
        gresidual = grip_traj.copy()
        for s in range(self._n_grip_shared):
            k = self._grip_shared_idx(s)
            i = int(np.argmin(((cb[k] - gresidual) ** 2).sum(axis=1)))
            ids.append(offs[k] + i)
            grip_shared_rec = grip_shared_rec + cb[k][i]
            gresidual = gresidual - cb[k][i]

        # per-step residuals after removing the shared reconstructions. Only the
        # first _emit_steps blocks are emitted; the shared codes above still saw
        # the full H, so these blocks are identical to the full-horizon encode's.
        P = len(pose)
        arm_res = w[:, pose] - arm_shared_rec.reshape(H, P)  # (H, P)
        grip_res = grip_traj - grip_shared_rec  # (H,)
        for t in range(self._emit_steps):
            r = arm_res[t].copy()
            for s in range(self._n_arm_perstep):
                k = self._arm_perstep_idx(s)
                i = int(np.argmin(((cb[k] - r) ** 2).sum(axis=1)))
                ids.append(offs[k] + i)
                r = r - cb[k][i]
            gr = float(grip_res[t])
            for s in range(self._n_grip_perstep):
                k = self._grip_perstep_idx(s)
                i = int(np.argmin((cb[k][:, 0] - gr) ** 2))
                ids.append(offs[k] + i)
                gr = gr - cb[k][i, 0]
        if ids and (max(ids) >= self.vocab_size or min(ids) < 0):
            raise ValueError(f"HorizonRVQ produced id outside [0, {self.vocab_size}); codebook/offsets inconsistent.")
        return ids

    def decode(self, token_ids: list[int]) -> np.ndarray:
        """Detokenize flat ids back to a normalized ``(emit_steps, action_dim)``.

        Inverts ``encode``: read the shared prefix, then per-step residuals; sum the
        shared + per-step arm centroids and the shared + per-step gripper centroids,
        then invert the μ-law warp. Requires exactly ``n_tokens`` ids (prefix +
        ``emit_steps`` * period). The shared reconstruction is always full-horizon;
        only its first ``emit_steps`` rows are used, so with ``cfg.emit_steps`` set
        this returns exactly the leading ``emit_steps`` steps — bit-identical to the
        first ``emit_steps`` rows of the full-horizon decode.
        """
        cb, offs, sizes = self.codebook, self._offsets, self._sizes  # loads → sets _action_dim
        H = self.cfg.action_horizon
        emit_steps = self._emit_steps
        if len(token_ids) != self.n_tokens:
            raise ValueError(
                f"HorizonRVQ.decode expected {self.n_tokens} ids (prefix {self._prefix_len} + "
                f"emit_steps={emit_steps} * period {self._period}); got {len(token_ids)}."
            )
        pose = list(self.cfg.pose_dims)
        P = len(pose)
        gd = self.cfg.gripper_dim
        mu = self.cfg.mu

        def _take(k: int, tid: int) -> int:
            """Strip stage-k offset from a flat id and range-check it."""
            i = tid - offs[k]
            if not (0 <= i < sizes[k]):
                raise ValueError(f"id {tid} out of range for stage {k}.")
            return i

        p = 0
        # shared arm reconstruction (H*P flat)
        arm_shared_rec = np.zeros(H * P, dtype=np.float64)
        for s in range(self._n_arm_shared):
            k = self._arm_shared_idx(s)
            arm_shared_rec += cb[k][_take(k, token_ids[p])]
            p += 1
        arm_shared_rec = arm_shared_rec.reshape(H, P)
        # shared gripper reconstruction (H,)
        grip_shared_rec = np.zeros(H, dtype=np.float64)
        for s in range(self._n_grip_shared):
            k = self._grip_shared_idx(s)
            grip_shared_rec += cb[k][_take(k, token_ids[p])]
            p += 1

        w = np.zeros((emit_steps, self._action_dim), dtype=np.float64)
        for t in range(emit_steps):
            arm = arm_shared_rec[t].copy()
            for s in range(self._n_arm_perstep):
                k = self._arm_perstep_idx(s)
                arm = arm + cb[k][_take(k, token_ids[p])]
                p += 1
            g = grip_shared_rec[t]
            for s in range(self._n_grip_perstep):
                k = self._grip_perstep_idx(s)
                g = g + cb[k][_take(k, token_ids[p]), 0]
                p += 1
            w[t, pose] = arm
            w[t, gd] = g
        return (_mu_law_decode(w, mu) if mu else w).astype(np.float32)

    def generation_schedule(self, base_len: int, im_end_id: int, max_action_steps: int) -> GenerationSchedule:
        """Fixed full-length schedule: the shared prefix (arm-shared, grip-shared)
        then the per-step body (arm-perstep, grip-perstep) × emit_steps, each slot
        drawing from its own stage window. Horizon is FIXED (no learned stop — the
        shared codes only exist at this H), so the schedule is the complete
        ``n_tokens`` list and ``max_new_tokens = n_tokens``. ``max_action_steps`` is
        unused."""
        offs, sizes = self._offsets, self._sizes

        def window(k: int) -> list[int]:
            return [base_len + offs[k] + i for i in range(sizes[k])]

        per_slot: list[list[int]] = []
        for s in range(self._n_arm_shared):
            per_slot.append(window(self._arm_shared_idx(s)))
        for s in range(self._n_grip_shared):
            per_slot.append(window(self._grip_shared_idx(s)))
        for _ in range(self._emit_steps):
            for s in range(self._n_arm_perstep):
                per_slot.append(window(self._arm_perstep_idx(s)))
            for s in range(self._n_grip_perstep):
                per_slot.append(window(self._grip_perstep_idx(s)))
        assert len(per_slot) == self.n_tokens  # prefix + emit_steps*period
        return GenerationSchedule(
            allowed_ids_per_slot=per_slot,
            cyclic=False,
            max_new_tokens=self.n_tokens,
            emits_stop=False,
            period=self._period,
        )


HorizonRVQActionTokenizerCfg.tokenizer_cls = HorizonRVQActionTokenizer  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Fixed-chunk bimanual RVQ: split-arm trajectories + affine zero centering
# ---------------------------------------------------------------------------


class BimanualRVQChunkActionTokenizerCfg(_RVQArtifactActionTokenizerCfg):
    """Fixed-chunk RVQ tokenizer for 14-DoF bimanual xDoF actions.

    Input actions use quantile normalization. The tokenizer subtracts the
    artifact's quantile-space coordinate of physical rest, then applies μ-law
    centered on zero pose motion. Gripper rest is the midpoint of its quantile
    interval.

    Attributes:
        codebook_path: Path to the bimanual RVQ safetensors artifact.
        action_horizon: Fixed action chunk length. The production artifact uses 5.
        beam_width: Number of residual paths retained independently for each arm.
        mu: μ-law constant used to fit the artifact.
        norm_type: Adapter normalization consumed by this tokenizer. Must remain
            ``"quantile"``; affine centering is private to the tokenizer.
    """

    action_horizon: int = 5
    beam_width: int = 32
    mu: float = 10.0
    norm_type: NormType = "quantile"

    @property
    def emitted_action_horizon(self) -> int:
        """Number of action rows decoded from the fixed token span."""
        return self.action_horizon

    @model_validator(mode="after")
    def _check_contract(self) -> BimanualRVQChunkActionTokenizerCfg:
        if self.action_horizon != 5:
            raise ValueError("BimanualRVQChunkActionTokenizer v1 requires action_horizon=5.")
        if self.beam_width != 32:
            raise ValueError("BimanualRVQChunkActionTokenizer v1 requires beam_width=32.")
        if self.mu != 10.0:
            raise ValueError("BimanualRVQChunkActionTokenizer v1 requires mu=10.")
        if self.norm_type != "quantile":
            raise ValueError(
                "BimanualRVQChunkActionTokenizer consumes ordinary quantile-normalized actions; "
                "norm_type must be 'quantile'."
            )
        return self


class BimanualRVQChunkActionTokenizer(ActionTokenizer):
    """Affine-centered, fixed-horizon bimanual RVQ tokenizer.

    The supported artifact has six trajectory-level residual stages per arm,
    interleaved left/right, followed by one trajectory code for each gripper.
    For ``H=5`` this emits 14 tokens total from a flat vocabulary of 13,312
    entries. Arm codes are selected with deterministic residual beam search;
    grippers each have one stage.

    Inputs and outputs remain in the adapter's ordinary quantile-normalized
    coordinates. Before encoding, those coordinates are clipped to the artifact
    quantile rails, shifted so physical rest is zero, and μ-law warped. Decode
    applies the exact inverse shift. The centered and warped coordinates are not
    clipped because asymmetric physical ranges can legitimately exceed one after
    affine centering.
    """

    cfg: BimanualRVQChunkActionTokenizerCfg

    _ACTION_DIM = 14
    _LEFT_POSE = tuple(range(6))
    _RIGHT_POSE = tuple(range(7, 13))
    _GRIPPER_DIMS = (6, 13)
    _POSE_STAGES = 12
    _GRIPPER_STAGES = 2
    _STAGE_NAMES = tuple(
        name for index in range(6) for name in (f"pose_left_shared_{index}", f"pose_right_shared_{index}")
    ) + ("gripper_left_shared_0", "gripper_right_shared_0")
    _FORMAT = "bimanual_rvq_chunk_action_tokenizer_v1"

    def __init__(self, cfg: BimanualRVQChunkActionTokenizerCfg) -> None:
        super().__init__(cfg)
        self._codebook = None
        self._center_offset = None
        self._norm_lower = None
        self._norm_upper = None
        self._artifact_q01 = None
        self._artifact_q99 = None

    @property
    def n_tokens(self) -> int:
        """Fixed number of token slots emitted for one complete chunk."""
        return self._POSE_STAGES + self._GRIPPER_STAGES

    @property
    def codebook(self) -> list[np.ndarray]:
        """Load and strictly validate the production bimanual artifact."""
        if self._codebook is None:
            import json

            from safetensors.numpy import load_file

            tensors = load_file(self.cfg.codebook_path)
            meta = json.loads(tensors.pop("__meta__").tobytes().decode())

            if meta["format"] != self._FORMAT:
                raise ValueError(f"unsupported bimanual codebook format {meta['format']!r}.")
            if meta["action_layout"] != "L[dpos3,drotvec3,grip],R[dpos3,drotvec3,grip]":
                raise ValueError(f"unsupported bimanual action layout {meta['action_layout']!r}.")
            if meta["action_horizon"] != self.cfg.action_horizon:
                raise ValueError(
                    f"codebook action_horizon={meta['action_horizon']} != cfg.action_horizon={self.cfg.action_horizon}."
                )
            if meta["mu"] != self.cfg.mu:
                raise ValueError(
                    f"codebook μ={meta['mu']} != cfg.mu={self.cfg.mu}; the artifact uses different companding."
                )
            if meta["norm_type"] != "affine_zero_centered_quantile":
                raise ValueError(
                    "bimanual codebook must use the tokenizer-local "
                    f"'affine_zero_centered_quantile' transform, got {meta['norm_type']!r}."
                )
            if meta["pose_dims"] != [*self._LEFT_POSE, *self._RIGHT_POSE]:
                raise ValueError(f"unsupported bimanual pose dims {meta['pose_dims']}.")
            if meta["gripper_dims"] != list(self._GRIPPER_DIMS):
                raise ValueError(f"unsupported bimanual gripper dims {meta['gripper_dims']}.")
            if meta["stage_names"] != list(self._STAGE_NAMES):
                raise ValueError("codebook stage names do not match the fixed interleaved bimanual schedule.")

            expected_layout = {
                "pose_shared_layout": "split_arms_interleaved",
                "pose_shared_stages": self._POSE_STAGES,
                "pose_shared_codebook": 1024,
                "pose_perstep_stages": 0,
                "gripper_shared_layout": "split_arms",
                "gripper_shared_stages": self._GRIPPER_STAGES,
                "gripper_shared_codebook": 512,
                "gripper_perstep_stages": 0,
                "pose_distance": "euclidean",
                "beam_width": 32,
            }
            for key, expected in expected_layout.items():
                if meta[key] != expected:
                    raise ValueError(f"codebook {key}={meta[key]!r}, expected {expected!r}.")

            expected_tensor_names = {
                *(f"cb_{stage}" for stage in range(self.n_tokens)),
                "norm_q01",
                "norm_q99",
                "norm_center",
            }
            if set(tensors) != expected_tensor_names:
                missing = sorted(expected_tensor_names - set(tensors))
                extra = sorted(set(tensors) - expected_tensor_names)
                raise ValueError(f"codebook tensor set mismatch; missing={missing}, extra={extra}.")

            for name in sorted(expected_tensor_names):
                if tensors[name].dtype != np.float32:
                    raise ValueError(f"codebook tensor {name} has dtype {tensors[name].dtype}, expected float32.")
            books = [np.asarray(tensors[f"cb_{stage}"], dtype=np.float32) for stage in range(self.n_tokens)]
            pose_shape = (1024, self.cfg.action_horizon * len(self._LEFT_POSE))
            grip_shape = (512, self.cfg.action_horizon)
            for stage, book in enumerate(books):
                expected = pose_shape if stage < self._POSE_STAGES else grip_shape
                if book.shape != expected:
                    raise ValueError(f"codebook cb_{stage} has shape {book.shape}, expected {expected}.")
                if not np.isfinite(book).all():
                    raise ValueError(f"codebook cb_{stage} contains non-finite centroids.")

            q01 = np.asarray(tensors["norm_q01"], dtype=np.float32)
            q99 = np.asarray(tensors["norm_q99"], dtype=np.float32)
            center = np.asarray(tensors["norm_center"], dtype=np.float32)
            expected_stats_shape = (self._ACTION_DIM,)
            if q01.shape != expected_stats_shape or q99.shape != expected_stats_shape:
                raise ValueError(
                    f"normalization rails must have shape {expected_stats_shape}, got {q01.shape}/{q99.shape}."
                )
            if center.shape != expected_stats_shape:
                raise ValueError(f"normalization center must have shape {expected_stats_shape}, got {center.shape}.")
            if not np.isfinite(q01).all() or not np.isfinite(q99).all() or not np.isfinite(center).all():
                raise ValueError("normalization tensors contain non-finite values.")
            if np.any(q99 <= q01):
                raise ValueError("norm_q99 must exceed norm_q01 in every action dimension.")

            expected_center = np.zeros(self._ACTION_DIM, dtype=np.float32)
            expected_center[list(self._GRIPPER_DIMS)] = (
                q01[list(self._GRIPPER_DIMS)] + q99[list(self._GRIPPER_DIMS)]
            ) / 2.0
            if not np.array_equal(center, expected_center):
                raise ValueError("norm_center must be physical zero for pose and the quantile midpoint for grippers.")
            if np.any(center <= q01) or np.any(center >= q99):
                raise ValueError("norm_center must lie strictly inside every quantile interval.")

            scale = q99 - q01 + np.float32(1e-6)
            self._center_offset = (center - q01) / scale * np.float32(2.0) - np.float32(1.0)
            self._norm_lower = np.full(self._ACTION_DIM, -1.0, dtype=np.float32)
            self._norm_upper = (q99 - q01) / scale * np.float32(2.0) - np.float32(1.0)
            self._artifact_q01 = q01
            self._artifact_q99 = q99
            self._codebook = books
        return self._codebook

    @property
    def _sizes(self) -> list[int]:
        return [book.shape[0] for book in self.codebook]

    @property
    def _offsets(self) -> list[int]:
        offsets: list[int] = []
        total = 0
        for size in self._sizes:
            offsets.append(total)
            total += size
        return offsets

    @property
    def vocab_size(self) -> int:
        return int(sum(self._sizes))

    def __getstate__(self):
        """Drop artifact arrays so DataLoader workers reload from the file cache."""
        state = self.__dict__.copy()
        state["_codebook"] = None
        state["_center_offset"] = None
        state["_norm_lower"] = None
        state["_norm_upper"] = None
        state["_artifact_q01"] = None
        state["_artifact_q99"] = None
        return state

    def validate_norm_stats(self, stats: Mapping[str, object], norm_type: NormType) -> None:
        """Require runtime quantile rails to match those used to fit the artifact."""
        if norm_type != self.cfg.norm_type:
            raise ValueError(
                f"runtime action_norm_type={norm_type!r} does not match "
                f"BimanualRVQChunkActionTokenizer norm_type={self.cfg.norm_type!r}."
            )
        _ = self.codebook
        q01 = np.asarray(stats["q01"], dtype=np.float32)
        q99 = np.asarray(stats["q99"], dtype=np.float32)
        artifact_q01 = np.asarray(self._artifact_q01, dtype=np.float32)
        artifact_q99 = np.asarray(self._artifact_q99, dtype=np.float32)
        if not np.array_equal(q01, artifact_q01) or not np.array_equal(q99, artifact_q99):
            raise ValueError(
                "runtime action q01/q99 do not match the bimanual RVQ artifact; "
                "use the norm-stats blob that fitted this codebook."
            )

    def _beam_quantize(self, values: np.ndarray, stages: tuple[int, ...]) -> list[int]:
        """Return local RVQ codes for one arm using residual beam search."""
        books = self.codebook
        width = self.cfg.beam_width
        if width > min(len(books[stage]) for stage in stages):
            raise ValueError(f"beam_width={width} exceeds the smallest arm codebook in stages {stages}.")

        residuals = np.asarray(values, dtype=np.float32)[None, :]
        paths = np.empty((1, 0), dtype=np.int64)
        for stage in stages:
            candidates = residuals[:, None, :] - books[stage][None, :, :]
            scores = np.square(candidates).sum(axis=-1).reshape(-1)
            retained = min(width, scores.size)
            indices = np.arange(scores.size, dtype=np.float64)
            score_step = np.nextafter(scores, np.float32(np.inf)) - scores
            ranked_scores = scores.astype(np.float64) + score_step.astype(np.float64) * (indices / (2.0 * scores.size))
            selected = np.argpartition(ranked_scores, retained - 1)[:retained]
            selected = selected[np.argsort(ranked_scores[selected], kind="stable")]
            parents, codes = np.divmod(selected, len(books[stage]))
            residuals = candidates[parents, codes]
            paths = np.concatenate((paths[parents], codes[:, None]), axis=1)
        best = int(np.argmin(np.square(residuals).sum(axis=-1)))
        return paths[best].tolist()

    def encode(self, norm_actions: np.ndarray) -> list[int]:
        """Encode one normalized ``(action_horizon, 14)`` bimanual chunk."""
        x = np.asarray(norm_actions, dtype=np.float32)
        expected_shape = (self.cfg.action_horizon, self._ACTION_DIM)
        if x.shape != expected_shape:
            raise ValueError(f"expected normalized bimanual chunk shape {expected_shape}, got {x.shape}.")
        if not np.isfinite(x).all():
            raise ValueError("normalized bimanual chunk contains non-finite values.")

        books = self.codebook
        centered = np.clip(x, self._norm_lower, self._norm_upper) - self._center_offset
        warped = np.asarray(_mu_law_encode(centered, self.cfg.mu) if self.cfg.mu else centered, dtype=np.float32)

        left_codes = self._beam_quantize(warped[:, self._LEFT_POSE].reshape(-1), tuple(range(0, 12, 2)))
        right_codes = self._beam_quantize(warped[:, self._RIGHT_POSE].reshape(-1), tuple(range(1, 12, 2)))

        local_codes: list[int] = []
        for left, right in zip(left_codes, right_codes, strict=True):
            local_codes.extend((left, right))
        for stage, dim in zip((12, 13), self._GRIPPER_DIMS, strict=True):
            trajectory = warped[:, dim]
            local_codes.append(int(np.argmin(np.square(books[stage] - trajectory).sum(axis=1))))

        ids = [offset + code for offset, code in zip(self._offsets, local_codes, strict=True)]
        if len(ids) != self.n_tokens:
            raise ValueError(f"bimanual RVQ emitted {len(ids)} ids, expected {self.n_tokens}.")
        return ids

    def decode(self, token_ids: list[int]) -> np.ndarray:
        """Decode exactly 14 stage-windowed IDs to ordinary quantile coordinates."""
        books, offsets, sizes = self.codebook, self._offsets, self._sizes
        if len(token_ids) != self.n_tokens:
            raise ValueError(f"bimanual RVQ decode expected {self.n_tokens} ids, got {len(token_ids)}.")

        local_codes: list[int] = []
        for stage, token_id in enumerate(token_ids):
            code = token_id - offsets[stage]
            if not (0 <= code < sizes[stage]):
                raise ValueError(f"id {token_id} out of range for stage {stage}.")
            local_codes.append(code)

        warped = np.zeros((self.cfg.action_horizon, self._ACTION_DIM), dtype=np.float32)
        left = np.zeros(self.cfg.action_horizon * len(self._LEFT_POSE), dtype=np.float32)
        right = np.zeros(self.cfg.action_horizon * len(self._RIGHT_POSE), dtype=np.float32)
        for stage in range(0, 12, 2):
            left += books[stage][local_codes[stage]]
            right += books[stage + 1][local_codes[stage + 1]]
        warped[:, self._LEFT_POSE] = left.reshape(self.cfg.action_horizon, -1)
        warped[:, self._RIGHT_POSE] = right.reshape(self.cfg.action_horizon, -1)
        warped[:, 6] = books[12][local_codes[12]]
        warped[:, 13] = books[13][local_codes[13]]

        centered = _mu_law_decode(warped, self.cfg.mu) if self.cfg.mu else warped
        normalized = centered + self._center_offset
        return np.clip(normalized, self._norm_lower, self._norm_upper).astype(np.float32)

    def generation_schedule(self, base_len: int, im_end_id: int, max_action_steps: int) -> GenerationSchedule:
        """Return the complete fixed 14-slot stage schedule."""
        per_slot = [
            [base_len + offset + code for code in range(size)]
            for offset, size in zip(self._offsets, self._sizes, strict=True)
        ]
        return GenerationSchedule(
            allowed_ids_per_slot=per_slot,
            cyclic=False,
            max_new_tokens=self.n_tokens,
            emits_stop=False,
            period=None,
        )


BimanualRVQChunkActionTokenizerCfg.tokenizer_cls = BimanualRVQChunkActionTokenizer  # type: ignore[misc]
