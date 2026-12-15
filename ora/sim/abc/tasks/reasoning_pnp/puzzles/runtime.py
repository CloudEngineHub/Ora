"""Physical placement events, replayable task history, and visual memory cues."""

from dataclasses import dataclass
from itertools import count
from typing import Any, ClassVar

import mujoco
import numpy as np

from .placement import PuzzlePlacement
from .rules import PuzzleCfg, episode_for
from .scene import CENTER, USERDATA_SIZE, apply_episode_visuals

INITIALIZED, SEED, PHASE, STAGE = range(4)
STARTED, FAILURE = 7, 8
MISTAKES, DEMO_MISTAKE = 9, 10
SCHEMA_VERSION, CONFIG_ID, RULE_ID, WRONG_SUBMISSIONS, SEMANTIC_MISTAKES = range(11, 16)
TOKEN_CELLS = slice(16, 24)
PREVIEW_REFERENCE_VERSION = 66
PREVIEW_RESTARTS, PREVIEW_GENERATION, PREVIEW_PACED, PREVIEW_INDEX, PREVIEW_ACK = range(79, 84)
HISTORY = slice(90, 106)
CANDIDATE_CELLS = slice(106, 114)
CANDIDATE_SINCE = slice(114, 122)
CANDIDATE_ANCHORS = slice(128, 152)
REJECTED_CELLS = slice(152, 160)
DISTURBED = slice(160, 168)
VERIFIED_CELLS = slice(176, 184)
VERIFIED_ANCHORS = slice(184, 208)
REJECTED_ANCHORS = slice(272, 296)
# Schema 3 stores eight-token pose and handling buffers at the tail of userdata.
PREVIEW_POSES = slice(296, 352)
INTERACTION_POSES = slice(352, 408)
PEAK_LOAD = slice(408, 416)
INTERACTED = slice(416, 424)
MOVED_DISTRACTORS = slice(424, 432)
ACTIVE, PREVIEW, SUCCESS, INVALID = range(4)
PHASE_NAMES = ("ready", "watch demonstration", "success", "invalid episode")
FAILURES = (
    "",
    "A committed object moved",
    "Incorrect object, target, or action order",
    "Simultaneous ordered placements have no unique event order",
    "Restore the objects to restart the demonstration",
    "Incorrect reveal order",
    "The physical count or an earlier placement is not ready for confirmation",
)
_PREVIEW_GENERATIONS = count(1)
_STABILITY_DISTANCE = 0.003


@dataclass(frozen=True)
class ProgressEvidence:
    """Read-only progress inputs for one evaluation of unchanged MjData."""

    contributions: np.ndarray
    center_errors: np.ndarray
    supply_valid: bool


class PuzzleRuntime:
    """Advance task rules in physics callbacks and keep episode state in MjData."""

    rule_index: ClassVar[int]

    def __init__(self, cfg: PuzzleCfg | None = None):
        self._explicit_cfg = cfg
        self.cfg = PuzzleCfg(rule_index=self.rule_index) if cfg is None else cfg
        self._expected_rule_index = self.cfg.rule_index
        self.rules = self.cfg.rules
        self.placement_scoring = self.rules.placement_scoring
        self.model = None

    def bind(self, model, data):
        if self.rules.count * 7 > PREVIEW_POSES.stop - PREVIEW_POSES.start:
            raise ValueError("Puzzle inventory exceeds persistent placement-reward userdata capacity")
        cfg = PuzzleCfg.from_model(model)
        if cfg.rule_index != self._expected_rule_index:
            raise ValueError("Puzzle runtime and scene have different task identities")
        if self._explicit_cfg is not None and cfg != self._explicit_cfg:
            raise ValueError("Puzzle runtime configuration does not match the scene specification")
        if model.nuserdata != USERDATA_SIZE:
            raise ValueError("Puzzle scene has an incompatible userdata layout")
        if self.model is not model or self.cfg != cfg:
            self.cfg, self.rules = cfg, cfg.rules
            self.placement_scoring = self.rules.placement_scoring
            self.model = model
            self.physical = PuzzlePlacement(model, cfg)
            self.bodies, self.sites, self.joints = self.physical.bodies, self.physical.sites, self.physical.joints
            self.arms = [model.body(f"{side}_arm").id for side in ("left", "right")]
            self.grasp_sites = [model.site(f"{side}_grasp_site").id for side in ("left", "right")]
            self.cues = [model.body(f"cue_{i}").mocapid[0] for i in range(6)]
        self.data = data
        if data.userdata[INITIALIZED]:
            self._validate_state(data)

    def _validate_state(self, data):
        u = data.userdata
        if u[INITIALIZED] != 1:
            raise RuntimeError("Reset the puzzle before stepping or evaluating")
        if (
            u[SCHEMA_VERSION] != self.cfg.schema_version
            or u[CONFIG_ID] != self.cfg.fingerprint
            or u[RULE_ID] != self.cfg.rule_index
        ):
            raise RuntimeError("Reset the puzzle: snapshot task, configuration or runtime schema is incompatible")

    @property
    def episode(self):
        return episode_for(self.cfg.rule_index, int(self.data.userdata[SEED]))

    def after_reset(self, model, data, *, randomization: Any = None):
        data.userdata[:] = 0
        self.bind(model, data)
        u = data.userdata
        u[SEED] = 0 if randomization is None else randomization.seed
        if randomization is None:
            model.body("puzzle_board").pos[:2] = CENTER
            apply_episode_visuals(model, self.cfg, 0)
            mujoco.mj_forward(model, data)
        u[INITIALIZED] = 1
        u[SCHEMA_VERSION], u[CONFIG_ID], u[RULE_ID] = (
            self.cfg.schema_version,
            self.cfg.fingerprint,
            self.cfg.rule_index,
        )
        u[PHASE] = PREVIEW if self.rules.preview else ACTIVE
        for slot in (TOKEN_CELLS, CANDIDATE_CELLS, CANDIDATE_SINCE, REJECTED_CELLS, VERIFIED_CELLS):
            u[slot] = -1
        poses = np.concatenate([data.joint(joint).qpos for joint in self.joints])
        u[PREVIEW_POSES][: len(poses)] = poses
        u[INTERACTION_POSES][: len(poses)] = poses
        u[PREVIEW_REFERENCE_VERSION] = 1
        u[PREVIEW_PACED] = 1
        self._restart_preview(data)
        self._update_cues(data)

    def history(self, data):
        return tuple(divmod(int(value) - 1, 10) for value in data.userdata[HISTORY][: int(data.userdata[STAGE])])

    def _restart_preview(self, data):
        u = data.userdata
        u[STARTED] = data.time
        u[PREVIEW_INDEX] = u[PREVIEW_ACK] = 0
        u[PREVIEW_GENERATION] = next(_PREVIEW_GENERATIONS)

    def start_observation_phase(self, data, *, paced=True):
        """Choose policy-acknowledged or timed human playback for a pending preview."""
        self._validate_state(data)
        if self.rules.preview and data.userdata[PHASE] == PREVIEW:
            data.userdata[PREVIEW_PACED] = paced
            self._restart_preview(data)
            self._update_cues(data)

    def observation_token(self, data):
        """Identify a visible preview frame without exposing its visual answer."""
        u = data.userdata
        if (
            not self.rules.preview
            or u[PHASE] != PREVIEW
            or not u[PREVIEW_PACED]
            or u[DEMO_MISTAKE]
            or data.time < u[STARTED]
        ):
            return None
        return int(u[PREVIEW_GENERATION]), int(u[PREVIEW_INDEX])

    def acknowledge_observation(self, data, token):
        """Acknowledge a selected policy frame; obsolete and duplicate frames do not advance playback."""
        expected = self.observation_token(data)
        if expected is None or tuple(token) != expected or data.userdata[PREVIEW_ACK]:
            return False
        data.userdata[PREVIEW_ACK] = 1
        return True

    def _update_cues(self, data):
        u = data.userdata
        positions = np.array([[-2, i * 0.1, -2] for i in range(6)], dtype=float)
        if u[PHASE] == PREVIEW and not u[DEMO_MISTAKE]:
            elapsed = data.time - u[STARTED]
            if u[PREVIEW_PACED]:
                index = int(u[PREVIEW_INDEX])
                if u[PREVIEW_ACK] and elapsed >= 0.8:
                    index += 1
                    u[PREVIEW_INDEX], u[PREVIEW_ACK] = index, 0
                    u[STARTED] = data.time + 0.3
                    elapsed = -0.3
                visible = elapsed >= 0
            else:
                index = int(elapsed / 1.1)
                visible = elapsed % 1.1 < 0.8
            if index >= len(self.episode.goals):
                u[PHASE] = ACTIVE
            elif visible:
                positions[self.episode.goals[index]] = [*self.model.body("puzzle_board").pos[:2], 0.88]
        if not np.array_equal(data.mocap_pos[self.cues], positions):
            data.mocap_pos[self.cues] = positions
            mujoco.mj_forward(self.model, data)

    def before_step(self, model, data):
        pass

    def touching(self, data, token):
        return bool(self.physical.contact_facts(data).touched[token])

    def contained(self, data, token, cell):
        return self.physical.contained(data, token, cell)

    def stationary(self, data, token):
        return self.physical.stationary(data, token)

    def released(self, data, token):
        return self.stationary(data, token) and not self.touching(data, token)

    def placement_contacts(self, data, *, measure_force=False):
        facts = self.physical.contact_facts(data, measure_force=measure_force)
        return facts.supported, facts.touched, facts.stacked | facts.penetrating, facts.loads

    def placement_cells(self, data):
        return self.physical.placement_cells(data)

    def preview_objects_untouched(self, data):
        """Require the demonstration arrangement to remain unmanipulated."""
        if data.userdata[PREVIEW_REFERENCE_VERSION] != 1:
            raise RuntimeError("Reset the puzzle: this snapshot lacks demonstration reference poses")
        initial = data.userdata[PREVIEW_POSES][: self.rules.count * 7].reshape(-1, 7)
        poses = np.array([data.joint(joint).qpos for joint in self.joints])
        position_ok = np.all(np.linalg.norm(poses[:, :3] - initial[:, :3], axis=1) < 0.003)
        rotation_ok = np.all(np.abs(np.sum(poses[:, 3:] * initial[:, 3:], axis=1)) > np.cos(np.deg2rad(3) / 2))
        touched = self.physical.contact_facts(data).touched
        return bool(
            position_ok
            and rotation_ok
            and not np.any(touched)
            and all(self.stationary(data, token) for token in range(self.rules.count))
        )

    def supply_valid(self, data, facts=None):
        """Require unused distractors to remain supported and released in supply."""
        tokens = self.rules.supply_tokens(self.episode)
        if not tokens:
            return True
        facts = self.physical.contact_facts(data) if facts is None else facts
        center = self.model.body("puzzle_board").pos[:2]
        for token in tokens:
            pos = data.xpos[self.bodies[token]]
            rotation = data.xmat[self.bodies[token]].reshape(3, 3)
            extent = np.abs(rotation[:2]) @ np.full(3, 0.018)
            inside = np.all(pos[:2] - extent >= [0.40, -0.32]) and np.all(pos[:2] + extent <= [0.66, 0.32])
            outside = np.any(np.abs(pos[:2] - center) - extent >= [0.16, 0.185])
            valid = (
                facts.table_supported[token]
                and not facts.touched[token]
                and not facts.stacked[token]
                and not facts.penetrating[token]
                and rotation[2, 2] > 0.97
                and self.stationary(data, token)
            )
            if not (inside and outside and valid):
                return False
        return True

    def fail(self, data, code, *, semantic=False):
        """Record a recoverable failure independently of task-specific reward costs."""
        data.userdata[MISTAKES] += 1
        data.userdata[SEMANTIC_MISTAKES] += semantic
        data.userdata[FAILURE] = code

    def moved_distractors(self, data):
        """Read the persistent distinct irrelevant-manipulation flags."""
        return data.userdata[MOVED_DISTRACTORS][: self.rules.count].copy()

    def _record_handling(self, data, facts):
        u, n = data.userdata, self.rules.count
        previous = u[INTERACTED][:n].astype(bool)
        interacted = previous | facts.touched
        for _ in range(n):
            before = interacted.copy()
            for first, second in facts.object_pairs:
                if interacted[first] or interacted[second]:
                    interacted[first] = interacted[second] = True
            if np.array_equal(before, interacted):
                break
        poses = np.array([data.joint(joint).qpos for joint in self.joints])
        anchors = u[INTERACTION_POSES][: n * 7].reshape(-1, 7)
        anchors[interacted & ~previous] = poses[interacted & ~previous]
        u[INTERACTED][:n] = interacted
        u[PEAK_LOAD][:n] = np.maximum(u[PEAK_LOAD][:n], facts.loads * interacted)
        if self.cfg.rule_index == 0:
            moved = (np.linalg.norm(poses[:, :3] - anchors[:, :3], axis=1) >= 0.003) | (
                np.abs(np.sum(poses[:, 3:] * anchors[:, 3:], axis=1)) <= np.cos(np.deg2rad(3) / 2)
            )
            relevant = np.array([self.rules.accepts(self.episode, (), token, 0) for token in range(n)])
            u[MOVED_DISTRACTORS][:n] = np.maximum(u[MOVED_DISTRACTORS][:n], moved & interacted & ~relevant)

    def _advance_stability(self, data, cells):
        u = data.userdata
        candidates, since, verified = u[CANDIDATE_CELLS], u[CANDIDATE_SINCE], u[VERIFIED_CELLS]
        anchors, accepted = u[CANDIDATE_ANCHORS].reshape(-1, 3), u[VERIFIED_ANCHORS].reshape(-1, 3)
        rejected_anchors = u[REJECTED_ANCHORS].reshape(-1, 3)
        for token, cell in enumerate(cells):
            rejected = int(u[REJECTED_CELLS][token])
            pos = data.xpos[self.bodies[token]]
            if rejected >= 0 and np.linalg.norm(pos - rejected_anchors[token]) > _STABILITY_DISTANCE:
                u[REJECTED_CELLS][token] = -1
            if cell < 0:
                candidates[token] = since[token] = verified[token] = -1
                continue
            if candidates[token] != cell or np.linalg.norm(pos - anchors[token]) > _STABILITY_DISTANCE:
                candidates[token], since[token], verified[token] = cell, data.time, -1
                anchors[token] = pos
            if data.time >= since[token] + self.cfg.dwell_seconds:
                verified[token] = cell
                accepted[token] = anchors[token]

    def verified_cells(self, data, cells=None):
        """Read current physical placements that still satisfy their completed dwell."""
        cells = self.placement_cells(data) if cells is None else cells
        verified = data.userdata[VERIFIED_CELLS][: self.rules.count].astype(int)
        anchors = data.userdata[VERIFIED_ANCHORS].reshape(-1, 3)[: self.rules.count]
        drift = np.linalg.norm(data.xpos[self.bodies] - anchors, axis=1) <= _STABILITY_DISTANCE
        return np.where((verified == cells) & drift, cells, -1)

    def _step_scored_placements(self, data, cells):
        u, n = data.userdata, self.rules.count
        verified = self.verified_cells(data, cells)
        u[TOKEN_CELLS] = -1
        for token, cell in enumerate(verified):
            if cell < 0:
                continue
            if self.rules.accepts(self.episode, (), token, int(cell)):
                u[TOKEN_CELLS][token] = cell
            elif u[REJECTED_CELLS][token] != cell:
                self.fail(data, 2, semantic=True)
                u[WRONG_SUBMISSIONS] += 1
                u[REJECTED_CELLS][token] = cell
                u[REJECTED_ANCHORS].reshape(-1, 3)[token] = data.xpos[self.bodies[token]]
        placed = tuple((token, int(cell)) for token, cell in enumerate(u[TOKEN_CELLS][:n]) if cell >= 0)
        u[HISTORY] = 0
        u[HISTORY][: len(placed)] = [token * 10 + cell + 1 for token, cell in placed]
        u[STAGE] = len(placed)
        u[PHASE] = SUCCESS if self.rules.complete(self.episode, placed) else ACTIVE

    def _authorized_reveal(self, history, cell):
        return (
            self.rules.covers and 3 <= len(history) < 6 and cell < 3 and self.episode.params[cell] == len(history) - 3
        )

    def _record_disturbances(self, data, cells):
        u, history = data.userdata, self.history(data)
        for token, cell in enumerate(u[TOKEN_CELLS][: self.rules.count].astype(int)):
            if cell < 0 or cells[token] == cell or self._authorized_reveal(history, cell):
                continue
            if not u[DISTURBED][token]:
                wrong_reveal = self.rules.covers and 3 <= len(history) < 6 and cell < 3
                self.fail(data, 5 if wrong_reveal else 1, semantic=wrong_reveal)
                u[DISTURBED][token] = 1

    def _inventory_matches(self, data, history, zone, verified):
        expected = {token for token, cell in history if cell in zone}
        board = self.model.geom("puzzle_board_geom").id
        center = data.geom_xpos[board]
        half = self.model.geom_size[board, :2]
        actual = set()
        for token in self.rules.counted_tokens(self.episode):
            pos = data.xpos[self.bodies[token]]
            if np.all(np.abs(pos[:2] - center[:2]) <= half):
                nearest = int(np.argmin(np.linalg.norm(data.site_xpos[self.sites, :2] - pos[:2], axis=1)))
                if nearest in zone:
                    actual.add(token)
        recorded = dict(history)
        return actual == expected and all(verified[token] == recorded[token] for token in expected)

    def progress_evidence(self, data):
        """Gather physical evidence once for the current progress evaluation."""
        self._validate_state(data)
        history = self.history(data)
        if data.userdata[PHASE] in (ACTIVE, SUCCESS) and self.rules.valid_history(self.episode, history):
            facts = self.physical.contact_facts(data)
            cells = self.physical.placement_cells(data, facts)
            contributions = self.progress_contributions(data, cells=cells)
            supply_valid = self.supply_valid(data, facts)
        else:
            contributions = np.zeros(len(history), dtype=bool)
            supply_valid = self.supply_valid(data)
        return ProgressEvidence(contributions, self._progress_center_errors(data), supply_valid)

    def _progress_center_errors(self, data):
        return np.array(
            [
                np.linalg.norm(data.xpos[self.bodies[token], :2] - data.site_xpos[self.sites[cell], :2])
                for token, cell in self.history(data)
            ]
        )

    def progress_contributions(self, data, *, cells=None, evidence: ProgressEvidence | None = None):
        """Return current verification of each historically accepted semantic event."""
        self._validate_state(data)
        if evidence is not None:
            return evidence.contributions.copy()
        history = self.history(data)
        result = np.zeros(len(history), dtype=bool)
        if data.userdata[PHASE] not in (ACTIVE, SUCCESS) or not self.rules.valid_history(self.episode, history):
            return result
        verified = self.verified_cells(data, cells)
        current = dict(history)
        for index, (token, target) in enumerate(history):
            cell = current[token]
            authorized = self._authorized_reveal(history, cell) and not data.userdata[DISTURBED][token]
            result[index] = authorized or (verified[token] == cell and not data.userdata[DISTURBED][token])
            zone = self.rules.confirmation_zone(self.episode, target)
            if zone:
                result[index] &= self._inventory_matches(data, history[:index], zone, verified)
        return result

    def progress_precision(self, data, tolerance, *, evidence: ProgressEvidence | None = None):
        """Measure precision only for events whose current placement remains verified."""
        verified = self.progress_contributions(data, evidence=evidence)
        errors = self._progress_center_errors(data) if evidence is None else evidence.center_errors
        return verified & (errors <= tolerance + 1e-9)

    def progress_physical_valid(self, data, *, evidence: ProgressEvidence | None = None):
        return bool(np.all(self.progress_contributions(data, evidence=evidence)))

    def completion_valid(self, data, *, cells=None, facts=None, evidence: ProgressEvidence | None = None):
        history = self.history(data)
        return bool(
            data.userdata[PHASE] in (ACTIVE, SUCCESS)
            and self.rules.valid_history(self.episode, history)
            and self.rules.complete(self.episode, history)
            and np.all(self.progress_contributions(data, cells=cells, evidence=evidence))
            and (self.supply_valid(data, facts) if evidence is None else evidence.supply_valid)
            and np.all(data.userdata[REJECTED_CELLS] < 0)
        )

    def _confirmation_valid(self, data, history, target, cells):
        zone = self.rules.confirmation_zone(self.episode, target)
        if not zone:
            return True
        return bool(
            np.all(self.progress_contributions(data, cells=cells))
            and self._inventory_matches(data, history, zone, self.verified_cells(data, cells))
        )

    def _commit_ready(self, data, cells):
        u, history = data.userdata, self.history(data)
        verified = self.verified_cells(data, cells)
        ready = []
        for token, cell in enumerate(verified):
            if cell < 0 or u[REJECTED_CELLS][token] == cell:
                continue
            recorded = int(u[TOKEN_CELLS][token])
            if recorded == cell and not u[DISTURBED][token]:
                continue
            repairing = recorded == cell and bool(u[DISTURBED][token])
            ready.append((float(u[CANDIDATE_SINCE][token]), token, int(cell), repairing))
        ready.sort()
        semantic_times = [since for since, _, _, repairing in ready if not repairing]
        group_since, group_history = -float("inf"), history
        for since, token, cell, repairing in ready:
            if since - group_since > 1e-9:
                group_since, group_history = since, history
            ambiguous = (
                self.rules.ordered_events
                and not repairing
                and sum(abs(since - other) < 1e-9 for other in semantic_times) > 1
            )
            admitted = (
                not ambiguous
                and not u[DISTURBED][token]
                and token in self.rules.available(history)
                and not self.rules.complete(self.episode, history)
                and cell not in u[TOKEN_CELLS]
                # Tied releases share their prerequisite history. Live history
                # still enforces capacity as independent placements commit.
                and self.rules.accepts(self.episode, group_history, token, cell)
                and self.rules.accepts(self.episode, history, token, cell)
            )
            confirmation = self._confirmation_valid(data, history, cell, cells) if admitted else True
            if repairing:
                u[DISTURBED][token] = 0
                u[FAILURE] = 0
            elif admitted and confirmation:
                u[HISTORY][len(history)] = token * 10 + cell + 1
                u[STAGE] += 1
                u[TOKEN_CELLS][token] = cell
                u[FAILURE] = 0
                history = self.history(data)
            else:
                if not u[DISTURBED][token]:
                    self.fail(data, 3 if ambiguous else 6 if not confirmation else 2, semantic=True)
                u[REJECTED_CELLS][token] = cell
                u[REJECTED_ANCHORS].reshape(-1, 3)[token] = data.xpos[self.bodies[token]]

    def after_step(self, model, data):
        self._validate_state(data)
        u = data.userdata
        if u[PHASE] == INVALID:
            return
        if u[PHASE] == PREVIEW:
            untouched = self.preview_objects_untouched(data)
            if not untouched:
                if not u[DEMO_MISTAKE]:
                    self.fail(data, 4)
                    u[PREVIEW_RESTARTS] += 1
                    self._restart_preview(data)
                u[DEMO_MISTAKE] = 1
            elif u[DEMO_MISTAKE]:
                u[DEMO_MISTAKE] = 0
                u[FAILURE] = 0
                self._restart_preview(data)
            self._update_cues(data)
            return
        facts = self.physical.contact_facts(data, measure_force=self.placement_scoring)
        if self.placement_scoring:
            self._record_handling(data, facts)
        cells = self.physical.placement_cells(data, facts)
        self._advance_stability(data, cells)
        if self.placement_scoring:
            self._step_scored_placements(data, cells)
            return
        self._record_disturbances(data, cells)
        self._commit_ready(data, cells)
        u[PHASE] = SUCCESS if self.completion_valid(data, cells=cells, facts=facts) else ACTIVE

    def observation_prompt(self):
        u = self.data.userdata
        if self.placement_scoring:
            reward = (
                f"Correct released placement earns 0.8 plus 0.2 when every manipulated block was handled gently. "
                f"Each distinct manipulated irrelevant candidate costs {self.cfg.irrelevant_manipulation_cost:g}; "
                f"each released wrong answer submission costs {self.cfg.wrong_submission_cost:g}."
                if self.cfg.rule_index == 0
                else "Each released pad earns 0.06 plus 0.04 for gentle handling. Fill all four pads to earn up to "
                "0.4 for the number and 0.2 for its global maximum. You may rearrange blocks."
            )
            return (
                f"{self.episode.prompt}\n\n{PHASE_NAMES[int(u[PHASE])]}. "
                f"Placed blocks: {int(u[STAGE])}/{len(self.episode.goals)}. {reward} "
                "The final reward is bounded between zero and one."
            )
        reward = (
            "Verified cover/reveal progress earns up to 0.9, plus 0.1 for completion."
            if self.rules.covers
            else "Verified placement progress earns up to 0.75, completion 0.15, and placement precision up to 0.10."
        )
        return (
            f"{self.episode.prompt}\n\n{PHASE_NAMES[int(u[PHASE])]}. "
            f"Committed actions: {int(u[STAGE])}/{len(self.episode.goals)}. {reward} "
            f"Mistakes: {int(u[MISTAKES])}. Correct a rejected placement or return it to supply. "
            "Recovery can earn full reward. You may refine a committed object on its recorded pad. "
            f"{FAILURES[int(u[FAILURE])]}"
        )

    def debug_state(self):
        return {
            "phase": PHASE_NAMES[int(self.data.userdata[PHASE])],
            "committed_actions": int(self.data.userdata[STAGE]),
            "mistakes": int(self.data.userdata[MISTAKES]),
            "semantic_mistakes": int(self.data.userdata[SEMANTIC_MISTAKES]),
            "history": self.history(self.data),
        }


PuzzleCfg.module_cls = PuzzleRuntime
