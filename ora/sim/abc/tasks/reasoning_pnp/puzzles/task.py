"""Scene sampling, independent read-only scoring, and native puzzle registrations."""

from typing import Any, ClassVar

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationState
from abc_sim.task_eval.base import TaskEvalResult
from abc_sim.task_registry import SceneTaskSpec
from abc_sim.task_specs import SimTaskSpec

from ora.sim.abc.tasks.reasoning_pnp._common import GroupTask
from ora.sim.abc.tasks.reasoning_pnp.progress import PUZZLE_REWARD_VERSION
from ora.sim.abc.tasks.reasoning_pnp.protocol import ReasoningSceneRandomizer, Region, scatter_objects

from .number_visuals import STYLES
from .rules import RULES, PuzzleCfg, episode_for
from .runtime import (
    ACTIVE,
    FAILURE,
    FAILURES,
    INITIALIZED,
    INTERACTED,
    MISTAKES,
    MOVED_DISTRACTORS,
    PEAK_LOAD,
    PHASE,
    PHASE_NAMES,
    SEMANTIC_MISTAKES,
    STAGE,
    SUCCESS,
    TOKEN_CELLS,
    WRONG_SUBMISSIONS,
    PuzzleRuntime,
)
from .scene import CENTER, apply_episode_visuals, number_style, xml_path


def _equation_supply(model, data, seed, episode, center):
    operators = [token for token, value in enumerate(episode.values) if value >= 10]
    states = {}
    for index, token in enumerate(operators):
        pose = {
            "pos": [float(center[0]) - 0.10, float(center[1]) + 0.15 - 0.10 * index, 0.768],
            "quat": [1.0, 0.0, 0.0, 0.0],
        }
        data.joint(f"puzzle_token_{token}_joint").qpos[:] = pose["pos"] + pose["quat"]
        states[f"puzzle_token_{token}_joint"] = pose
    mujoco.mj_forward(model, data)
    states |= scatter_objects(
        model,
        data,
        seed=seed,
        joints=tuple(f"puzzle_token_{i}_joint" for i, value in enumerate(episode.values) if value < 10),
        bounds=(0.47, 0.535, -0.30, 0.30),
        regions=(),
        clearance_m=0.03,
        min_span_xy=(0.0, 0.2),
        yaw_range=(0, 0),
    )
    return states


class Randomizer(ReasoningSceneRandomizer):
    """Generate the same logical and visible instance from the episode seed."""

    def __init__(self, cfg: PuzzleCfg):
        super().__init__()
        self.cfg = cfg
        if cfg.rules.glyphs:
            self.model_state_fields = (*self.model_state_fields, "mat_texid")

    def clone(self):
        return type(self)(self.cfg)

    def randomize(self, model, data, *, seed: int | None = None, request: Any = None):
        if PuzzleCfg.from_model(model) != self.cfg:
            raise ValueError("Puzzle randomizer configuration does not match the compiled scene")
        seed = 0 if seed is None else seed
        rules, episode = self.cfg.rules, episode_for(self.cfg.rule_index, seed)
        center = np.array(CENTER) + np.random.default_rng(seed).uniform(-0.006, 0.006, 2)
        model.body("puzzle_board").pos[:2] = center
        apply_episode_visuals(model, self.cfg, seed)
        mujoco.mj_forward(model, data)
        if rules.slug == "equation_completion":
            states = _equation_supply(model, data, seed, episode, center)
        else:
            states = scatter_objects(
                model,
                data,
                seed=seed,
                joints=tuple(f"puzzle_token_{i}_joint" for i in range(rules.count)),
                bounds=(0.40, 0.66, -0.32, 0.32),
                regions=(Region(tuple(center), (0.16, 0.185)),),
                clearance_m=0.012,
                min_span_xy=(0.08, 0.34),
                yaw_range=(0, 0),
            )
        state = self.finalize_state(
            model,
            RandomizationState(
                seed,
                states,
                metadata={
                    "prompt": episode.prompt,
                    "puzzle_config": self.cfg.model_dump(),
                    **({"number_style": number_style(seed)} if rules.glyphs else {}),
                },
            ),
        )
        self._apply_states(model, data, states)
        mujoco.mj_forward(model, data)
        return state


class Evaluator:
    """Read current verified progress, task completion, and placement quality."""

    def __init__(self, *, model, spec):
        self.cfg = PuzzleCfg.from_model(model)
        if spec.name != self.cfg.name:
            raise ValueError("Puzzle evaluator task identity does not match the compiled scene")
        self.runtime = self.cfg.module_cls(self.cfg)

    def reset(self, *, nworld=1):
        if nworld != 1:
            raise NotImplementedError("Puzzle tasks require independent native MjData histories per world")

    def evaluate_qpos_batch(self, qpos_batch):
        raise NotImplementedError("Puzzle scoring requires task history; use evaluate_model_data")

    @staticmethod
    def _phase_metrics(data, success):
        runtime_phase = int(data.userdata[PHASE])
        phase = (SUCCESS if success else ACTIVE) if runtime_phase in (ACTIVE, SUCCESS) else runtime_phase
        return {"phase": PHASE_NAMES[phase], "runtime_phase": PHASE_NAMES[runtime_phase]}

    def evaluate_model_data(self, model, data):
        if data.userdata[INITIALIZED] != 1:
            raise RuntimeError("Reset the registered puzzle runtime before evaluating")
        self.runtime.bind(model, data)
        runtime, u = self.runtime, data.userdata
        if runtime.placement_scoring:
            return self._placement_score(data)
        history = runtime.history(data)
        history_valid = runtime.rules.valid_history(runtime.episode, history)
        eligible = bool(u[PHASE] in (ACTIVE, SUCCESS) and history_valid)
        evidence = runtime.progress_evidence(data)
        contributions = evidence.contributions & eligible
        total = len(runtime.episode.goals)
        completed = int(np.sum(contributions))
        fraction = completed / total
        success = bool(eligible and runtime.completion_valid(data, evidence=evidence))
        medium_count = fine_count = 0
        if runtime.rules.covers:
            components = {"progress": 0.9 * fraction, "completion": 0.1 * success}
        else:
            medium_count = int(
                np.sum(runtime.progress_precision(data, self.cfg.medium_tolerance, evidence=evidence) & contributions)
            )
            fine_count = int(
                np.sum(runtime.progress_precision(data, self.cfg.fine_tolerance, evidence=evidence) & contributions)
            )
            components = {
                "progress": 0.75 * fraction,
                "completion": 0.15 * success,
                "medium_precision": 0.05 * medium_count / total,
                "fine_precision": 0.05 * fine_count / total,
            }
        reward = sum(components.values())
        return TaskEvalResult(
            reward=np.array([reward]),
            success=np.array([success]),
            metrics={
                "progress_reward_version": PUZZLE_REWARD_VERSION,
                "training_reward": reward,
                "reward_components": components,
                "benchmark_reward": float(success),
                "progress": fraction,
                "progress_steps": completed,
                "progress_total": total,
                "progress_quality": 1.0,
                "progress_eligible": eligible,
                "precision_medium_steps": medium_count,
                "precision_fine_steps": fine_count,
                "supply_valid": evidence.supply_valid,
                "mistakes": int(u[MISTAKES]),
                "semantic_mistakes": int(u[SEMANTIC_MISTAKES]),
                "mistake_penalty": 0.0,
                "first_attempt_success": bool(success and u[SEMANTIC_MISTAKES] == 0),
                "recovered_success": bool(success and u[SEMANTIC_MISTAKES] > 0),
                **self._phase_metrics(data, success),
                "committed_actions": int(u[STAGE]),
                "failure_reason": FAILURES[int(u[FAILURE])],
                "task": self.cfg.name,
            },
        )

    def _placement_score(self, data):
        runtime, u = self.runtime, data.userdata
        cells = runtime.verified_cells(data)
        eligible = bool(u[PHASE] in (ACTIVE, SUCCESS))
        placed = (cells >= 0) & (cells == u[TOKEN_CELLS][: runtime.rules.count]) & eligible
        gentle = u[PEAK_LOAD][: runtime.rules.count] <= self.cfg.gentle_force_n
        interacted = u[INTERACTED][: runtime.rules.count].astype(bool)
        count = int(np.sum(placed))
        distractor_count = wrong_submissions = 0
        distractor_penalty = submission_penalty = numeric = maximum = 0.0
        if self.cfg.rule_index == 0:
            targets = np.array(
                [runtime.rules.accepts(runtime.episode, (), token, 0) for token in range(runtime.rules.count)]
            )
            placed &= targets
            count = int(np.sum(placed))
            placement = 0.8 * count
            gentle_credit = 0.2 * count * bool(np.all(gentle | ~interacted))
            distractor_count = int(np.sum(u[MOVED_DISTRACTORS][: runtime.rules.count]))
            wrong_submissions = int(u[WRONG_SUBMISSIONS])
            distractor_penalty = self.cfg.irrelevant_manipulation_cost * distractor_count
            submission_penalty = self.cfg.wrong_submission_cost * wrong_submissions
            success = count == 1
        else:
            placement = 0.06 * count
            gentle_credit = 0.04 * int(np.sum(placed & gentle))
            if count == 4:
                digits = [runtime.episode.values[token] for token in np.argsort(cells)]

                def number(values):
                    return sum(digit * 10 ** (3 - i) for i, digit in enumerate(values))

                value = number(digits)
                low, high = number(sorted(digits)), number(sorted(digits, reverse=True))
                numeric = 0.4 * (1.0 if high == low else (value - low) / (high - low))
                maximum = 0.2 * (value == high)
            success = maximum > 0
        penalty = distractor_penalty + submission_penalty
        unclipped = placement + gentle_credit + numeric + maximum - penalty
        reward = max(0.0, unclipped)
        components = {
            "placement": placement,
            "gentle": gentle_credit,
            "numeric": numeric,
            "maximum": maximum,
            "irrelevant_manipulation": -distractor_penalty,
            "wrong_submission": -submission_penalty,
            "floor_adjustment": reward - unclipped,
        }
        return TaskEvalResult(
            reward=np.array([reward]),
            success=np.array([success]),
            metrics={
                "progress_reward_version": "reasoning_pnp_equation_number_v2",
                "training_reward": reward,
                "unclipped_reward": unclipped,
                "reward_components": components,
                "benchmark_reward": float(success),
                "progress": count / len(runtime.episode.goals),
                "progress_steps": count,
                "progress_total": len(runtime.episode.goals),
                "progress_quality": 1.0,
                "progress_eligible": eligible,
                "placement_credit": placement,
                "gentle_credit": gentle_credit,
                "numeric_credit": numeric,
                "maximum_credit": maximum,
                "mistakes": int(u[MISTAKES]),
                "wrong_submissions": wrong_submissions,
                "manipulated_irrelevant_cubes": distractor_count,
                "mistake_penalty": penalty,
                "wrong_submission_penalty": submission_penalty,
                "irrelevant_manipulation_penalty": distractor_penalty,
                "manipulated_cubes": int(np.sum(interacted)),
                "roughly_handled_cubes": int(np.sum(interacted & ~gentle)),
                "gentle_scope": "all_manipulated_cubes" if self.cfg.rule_index == 0 else "placed_cubes",
                "peak_contact_load_n": u[PEAK_LOAD][: runtime.rules.count].tolist(),
                **self._phase_metrics(data, success),
                "committed_actions": int(u[STAGE]),
                "task": self.cfg.name,
            },
        )


class EquationRuntime(PuzzleRuntime):
    rule_index: ClassVar[int] = 0

    def observation_prompt(self):
        return self.episode.prompt

class NumberRuntime(PuzzleRuntime):
    rule_index: ClassVar[int] = 1


class CountRuntime(PuzzleRuntime):
    rule_index: ClassVar[int] = 2


class CoverRuntime(PuzzleRuntime):
    rule_index: ClassVar[int] = 3


class SequenceRuntime(PuzzleRuntime):
    rule_index: ClassVar[int] = 4


class MatchRuntime(PuzzleRuntime):
    rule_index: ClassVar[int] = 5


class OrderRuntime(PuzzleRuntime):
    rule_index: ClassVar[int] = 6


class CategoryRuntime(PuzzleRuntime):
    rule_index: ClassVar[int] = 7


class TransferRuntime(PuzzleRuntime):
    rule_index: ClassVar[int] = 8


RUNTIMES = (
    EquationRuntime,
    NumberRuntime,
    CountRuntime,
    CoverRuntime,
    SequenceRuntime,
    MatchRuntime,
    OrderRuntime,
    CategoryRuntime,
    TransferRuntime,
)


def make_task(index):
    cfg = PuzzleCfg(rule_index=index)
    rules = cfg.rules
    return GroupTask(
        sim_task_spec=SimTaskSpec(
            name=cfg.name,
            env_task=cfg.name,
            prompt=episode_for(index, 0).prompt,
            max_chunks=768,
            description=rules.title,
            evaluator_name=cfg.name,
        ),
        scene_task_spec=SceneTaskSpec(name=cfg.name, scene_xml=xml_path(cfg)),
        evaluator_cls=Evaluator,
        randomizer=Randomizer(cfg),
        asset_packages=("i2rt_yam",),
        runtime_cls=RUNTIMES[index],
        manifest={
            "task_id": cfg.name,
            "suite": "puzzles_v1",
            "assets": ["i2rt_yam"],
            "success_definition": (
                "Release a mathematically valid answer on the answer pad."
                if index == 0
                else "Release all four digits in an arrangement attaining the largest possible number."
                if index == 1
                else "Complete the required event sequence and current physical and supply obligations."
            ),
            "reward_definition": (
                "Correct released placement earns 0.8 plus 0.2 when every manipulated cube is handled gently. "
                f"Each distinct actively manipulated irrelevant cube costs {cfg.irrelevant_manipulation_cost:g}; "
                f"each verified wrong answer submission costs {cfg.wrong_submission_cost:g}. "
                "The two costs are separate, and the final score is floored at zero."
                if index == 0
                else "Each of four unique released placements earns 0.06 plus 0.04 gentle bonus. All four valid "
                "placements unlock 0.4 normalized number quality and 0.2 for the global maximum."
                if index == 1
                else "Current verified cover/reveal progress earns up to 0.9; full completion earns 0.1. "
                "All six events count. Recovery can earn full reward; recorded mistakes have no deduction."
                if rules.covers
                else "Current verified event progress earns up to 0.75; full completion earns 0.15. "
                f"Precision within {1000 * cfg.medium_tolerance:g} mm and {1000 * cfg.fine_tolerance:g} mm each earns "
                "up to 0.05. Recovery can earn full reward; recorded mistakes have no deduction."
            ),
            "reward_consumption": "Read final state score once per rollout or use signed adjacent-state differences.",
            "puzzle_config": cfg.model_dump(),
            "seed_params": (
                "Equation and missing symbol, operator line order, digit scatter, block colors, "
                f"{len(STYLES)} numeral/surface styles, "
                "block-to-pad assignment, and pad row shift, yaw, and spacing."
                if index == 0
                else (
                    "Supply scatter, board translation, digits, block colors, "
                    f"and {len(STYLES)} numeral/surface styles."
                )
                if rules.glyphs
                else "Supply scatter, board translation, and task-specific symbols, mappings, or order."
            ),
            "randomization_protocol": {
                "seeds": list(range(20)),
                "fixed_axes": {
                    "topology": "Fixed object pool and goal pads preserve control and replay dimensions.",
                    "supply_orientation": "Upright aligned symbols and lids preserve readability and graspability.",
                },
            },
            "asset_provenance": (
                "Original procedural MJCF board and blocks; bundled Twemoji 14.0.2 object images (CC BY 4.0)."
                if rules.semantic_objects
                else "Original procedural MJCF wood tabletop, round pads, blocks, and printed numeral textures."
                if index == 0
                else "Original procedural MJCF boards and blocks with printed numeral textures."
                if rules.glyphs
                else "Original procedural MJCF boards, tokens, glyphs, and lids."
            ),
            "execution": "Native CPU TaskRuntime with history; qpos-only batched scoring is unsupported.",
        },
    )


GROUP_TASKS = [make_task(index) for index in range(len(RULES))]
