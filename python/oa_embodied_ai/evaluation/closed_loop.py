"""Closed-loop evaluation (RC2-AG07): run any `Policy` on a stored scenario set, judge every episode with the Gym's checks, and
report the gate verdict. The one evaluator for policies in simulation; other loops call `evaluate`.

The backend and the policy are passed in, so this module imports no simulator and no learning framework. It renders whatever the
backend renders: a policy that uses images (ACT) needs them.
"""

from __future__ import annotations

import csv
import json
import pathlib
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

from oa_embodied_ai.evaluation.gate import Verdict, judge
from oa_embodied_ai.evaluation.trained_policy import TrainedOn, check_trained_on
from oa_embodied_ai.gym.gate import Gate
from oa_embodied_ai.gym.interfaces import Backend, Observation, Policy, SimulationError, StepRecord
from oa_embodied_ai.gym.manifest import build_manifest, load_scene
from oa_embodied_ai.gym.rollout import run_episode
from oa_embodied_ai.gym.scenarios import Scenario, ScenarioSet
from oa_embodied_ai.gym.spec import JointLayout
from oa_embodied_ai.gym.splits import TEST, VAL
from oa_embodied_ai.gym.task import EpisodeOutcome, TaskSpec, evaluate_episode, grasping_hands

REPORT_VERSION = 1
# The scenarios of every split come from the same sampler (the task's start region in task.yaml), so a test result says nothing
# about other layouts.
DISTRIBUTION = {TEST: "in-distribution held-out", VAL: "in-distribution validation (used during development)"}
# How far the product and the hand rose (lift_measures), after the judged fields: a reader that goes by position still finds those.
LIFT_FIELDS = ("grasp_hand", "grasp_time_s", "hand_rise_m", "object_rise_max_m", "object_rise_end_m", "lift_time_s")
EPISODE_FIELDS = ("scenario", "seed", "valid", "success", "failure", "collisions", "limit_violations", "steps_to_success", "duration_s",
                  "clipped_actions", "invalid", *LIFT_FIELDS)
HANDS = ("left", "right")   # the sides of `grasping_hands` and of `eef_pose_<side>` in Observation.privileged


@dataclass
class EpisodeRow:
    """One scenario's result. An invalid episode (SimulationError) has no outcome and is not judged."""

    scenario: str
    seed: int
    outcome: Optional[EpisodeOutcome] = None
    invalid: str = ""
    lift: Dict[str, Any] = field(default_factory=dict)   # lift_measures; empty for an invalid episode

    def as_csv(self) -> Dict[str, Any]:
        row = dict.fromkeys(EPISODE_FIELDS, "")
        row.update(scenario=self.scenario, seed=self.seed, valid=self.outcome is not None, invalid=self.invalid)
        if self.outcome is not None:
            o = self.outcome
            row.update(success=o.success, failure=o.failure or "", collisions=len(o.prohibited_collisions),
                       limit_violations=len(o.joint_limit_violations), steps_to_success=o.steps_to_success or "",
                       duration_s=round(o.duration_s, 3), clipped_actions=o.clipped_actions)
            row.update({k: "" if v is None else v for k, v in self.lift.items()})
        return row


class _HandHeights:
    """The backend, passed through, keeping each hand's height (z of `eef_pose_<side>`, the simulator truth in
    Observation.privileged) from every observation step() returns: one entry per step, as the episode's records. It only reads, so
    the episode is the same as without it."""

    def __init__(self, backend: Backend) -> None:
        self._backend = backend
        self.heights: List[Dict[str, float]] = []

    def reset(self, scenario: Scenario) -> Observation:
        self.heights = []
        return self._backend.reset(scenario)

    def step(self, action: np.ndarray) -> Observation:
        observation = self._backend.step(action)
        heights = {}
        for side in HANDS:
            try:
                heights[side] = float(observation.privileged[f"eef_pose_{side}"][2])
            except (KeyError, IndexError, TypeError, ValueError):   # no hand pose: no hand_rise_m, never a lost episode
                pass
        self.heights.append(heights)
        return observation

    def __getattr__(self, name: str) -> Any:
        return getattr(self._backend, name)


def lift_measures(records: Sequence[StepRecord], hand_heights: Sequence[Mapping[str, float]], task: TaskSpec,
                  rate_hz: float) -> Dict[str, Any]:
    """How far the product and the grasping hand rose, to tell a slow lift (both still rising at the time limit) from a grasp that
    slips (the hand rose, the product did not follow).

    The product's rise is the task's own measure (`gym.task.is_lifted`): its lowest point above where it was at reset, at its highest
    (`object_rise_max_m`) and at the last step (`object_rise_end_m`). `lift_time_s` is when it first rose `task.lift_height_m`.
    The grasping hand is the first whose both fingers touch the product (`gym.task.grasping_hands`; `left` if both do at once), from
    `grasp_time_s`; `hand_rise_m` is its height at the last step above its height then. Times count steps from reset, as
    `duration_s` does. None where it does not apply: no grasp, never lifted, or no hand heights (a backend without `eef_pose_<side>`).
    """
    obj = task.object_body
    rise = [r.task.bodies[obj].lowest_z_m - r.task.at_reset[obj].lowest_z_m for r in records]
    lifted = next((i for i, value in enumerate(rise) if value >= task.lift_height_m), None)
    grasp = None   # (step index, hand)
    for i, record in enumerate(records):
        hands = grasping_hands(record.contacts, task)
        if hands:
            grasp = (i, hands[0])
            break
    hand_rise = None
    if grasp is not None and len(hand_heights) == len(records):
        start, end = hand_heights[grasp[0]].get(grasp[1]), hand_heights[-1].get(grasp[1])
        hand_rise = None if start is None or end is None else round(end - start, 4)
    return {"grasp_hand": None if grasp is None else grasp[1],
            "grasp_time_s": None if grasp is None else round((grasp[0] + 1) / rate_hz, 3),
            "hand_rise_m": hand_rise,
            "object_rise_max_m": round(max(rise), 4) if rise else None,
            "object_rise_end_m": round(rise[-1], 4) if rise else None,
            "lift_time_s": None if lifted is None else round((lifted + 1) / rate_hz, 3)}


@dataclass
class Report:
    label: str
    scenario_set: str
    distribution: str
    verdict: Verdict
    episodes: List[EpisodeRow]
    manifest: Dict[str, Any] = field(default_factory=dict)

    def summary(self) -> Dict[str, Any]:
        judged = [e for e in self.episodes if e.outcome is not None]
        v = self.verdict
        return {
            "report_version": REPORT_VERSION,
            "label": self.label,
            "scenario_set": self.scenario_set,
            "distribution": self.distribution,
            "verdict": v.result,
            "reasons": list(v.reasons),
            "episodes": len(self.episodes),
            "judged": v.episodes,
            "successes": sum(e.outcome.success for e in judged),
            "success_rate": v.success_rate,
            "success_interval_95": list(v.success_interval_95),
            "failures": dict(v.failures),
            "prohibited_collisions": {"total": v.prohibited_collisions,
                                      "scenarios": [e.scenario for e in judged if e.outcome.prohibited_collisions],
                                      "pairs": {e.scenario: sorted({f"{c.body_a} / {c.body_b}" for c in e.outcome.prohibited_collisions})
                                                for e in judged if e.outcome.prohibited_collisions}},
            "joint_limit_violations": {"total": v.joint_limit_violations,
                                       "scenarios": [e.scenario for e in judged if e.outcome.joint_limit_violations],
                                       "joints": {e.scenario: sorted({x.joint for x in e.outcome.joint_limit_violations})
                                                  for e in judged if e.outcome.joint_limit_violations}},
            "invalid": {e.scenario: e.invalid for e in self.episodes if e.outcome is None},
            "clipped_actions": {"total": sum(e.outcome.clipped_actions for e in judged),
                                "episodes_with_any": sum(e.outcome.clipped_actions > 0 for e in judged)},
        }

    def write(self, folder: pathlib.Path) -> None:
        """report.json (the summary and the manifest) and episodes.csv (one row per scenario, in file order)."""
        folder = pathlib.Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "report.json").write_text(json.dumps({**self.summary(), "manifest": self.manifest}, indent=2) + "\n")
        with open(folder / "episodes.csv", "w", newline="") as file:
            writer = csv.DictWriter(file, EPISODE_FIELDS)
            writer.writeheader()
            writer.writerows(e.as_csv() for e in self.episodes)


def evaluate(backend: Backend, make_policy: Callable[[], Policy], scenario_set: ScenarioSet, task: TaskSpec, layout: JointLayout,
             gate: Gate, label: str, policy_settings: Optional[Mapping[str, Any]] = None,
             extra_stand_ins: Sequence[str] = (), scenarios: Optional[Sequence] = None,
             on_episode: Optional[Callable[[EpisodeRow], None]] = None, policy_rate_hz: Optional[float] = None,
             trained_on: Optional[TrainedOn] = None,
             on_step_for: Optional[Callable[[Scenario], Optional[Callable[[Observation, np.ndarray], None]]]] = None) -> Report:
    """Run one episode per scenario, in file order, and judge them against `gate`.

    `make_policy` is called once per episode, so no state can carry over; if loading is costly it may return the same object, whose
    `reset(seed)` then has to clear it. `label` names the policy in the report; `policy_settings` (a checkpoint and its sha256, a
    config) and `extra_stand_ins` go into the manifest. `scenarios` runs only some of the set (a quick check): the verdict is then
    INCOMPLETE. A SimulationError makes that episode invalid: it is reported with its message, never counted as a success or a failure,
    and the verdict stays INCOMPLETE.

    Refused before any episode runs (ValueError): a scenario set of another task or made in another scene than `task.scene`, and a
    `policy_rate_hz` (the rate the policy was trained at, e.g. `fps` in a LeRobot dataset's `info.json`) other than `layout.rate_hz`:
    the policy would act at a rate it never saw. A trained policy passes `trained_on`, its dataset: refused if its camera keys or image
    shapes, joint names and order, units or rate differ from this backend's, or if it was recorded on the split being evaluated
    (`trained_policy.check_trained_on`); its rate is then
    the policy's rate, and the dataset and the model it was recorded on go into the manifest.
    The backend's describe() goes into the manifest and to `judge`, which gives INCOMPLETE if it doesn't say which robot and scene ran.
    `on_step_for(scenario)`, called before each episode, may return a function that sees every observation the policy acts on, with
    the action chosen for it (`rollout.run_episode`'s `on_step`); tools/evaluate.py uses it to keep the frames of the video episodes.
    """
    if scenario_set.task != task.name:
        raise ValueError(f"scenario set {scenario_set.name} is for task {scenario_set.task!r}, not {task.name!r}")
    if trained_on is not None:
        check_trained_on(trained_on, layout, backend.cameras, scenario_set.split)
        policy_rate_hz = trained_on.info["fps"] if policy_rate_hz is None else policy_rate_hz
    if policy_rate_hz is not None and float(policy_rate_hz) != float(layout.rate_hz):
        raise ValueError(f"the policy was trained at {policy_rate_hz} Hz, the backend steps at {layout.rate_hz} Hz")
    chosen = list(scenario_set.scenarios if scenarios is None else scenarios)
    for scenario in chosen:
        if scenario_set.by_id(scenario.id) != scenario:
            raise ValueError(f"scenario {scenario.id} differs from {scenario_set.name}")
    if len({s.id for s in chosen}) != len(chosen):
        raise ValueError("duplicate scenarios in evaluation")
    # Read before the run, so an edit to the checkout during a long run can't end up in the manifest. build_manifest refuses a set
    # made in another scene. describe() gives camera poses at the current state, so the backend is first reset to the start state
    # of the first usable scenario. A failed reset is already an invalid episode. Never retry it or describe a broken state.
    invalid_resets = {}
    backend_info = {}
    for scenario in chosen:
        try:
            backend.reset(scenario)
            backend_info = backend.describe()
            break
        except SimulationError as error:
            invalid_resets[scenario.id] = str(error) or type(error).__name__
    manifest = build_manifest(load_scene(task.scene), layout, backend.cameras, task, gate, backend=type(backend).__name__,
                              scenario_sets=[scenario_set], backend_info=backend_info, extra_stand_ins=list(extra_stand_ins))
    manifest.update(policy={"label": label, "settings": dict(policy_settings or {}), "rate_hz": policy_rate_hz}, policy_seed=0,
                    scenarios_run=len(chosen))
    if trained_on is not None:
        summary = trained_on.summary()
        # A policy trained on one model and run on another is allowed (that is a result too), but the report says so.
        model = backend_info.get("model_sha256")
        summary["same_model_as_backend"] = (None if summary["model_sha256"] is None or not model
                                            else summary["model_sha256"] == model)
        manifest["trained_on"] = summary
    rows = []
    for scenario in chosen:
        row = EpisodeRow(scenario.id, scenario.seed, invalid=invalid_resets.get(scenario.id, ""))
        try:
            if not row.invalid:
                on_step = None if on_step_for is None else on_step_for(scenario)
                watched = _HandHeights(backend)
                records = run_episode(watched, make_policy(), scenario, task, on_step=on_step).records
                row.outcome = evaluate_episode(records, layout, task, scenario)
                row.lift = lift_measures(records, watched.heights, task, layout.rate_hz)
        except SimulationError as error:
            row.invalid = str(error) or type(error).__name__
        rows.append(row)
        if on_episode is not None:
            on_episode(row)
    verdict = judge([r.outcome for r in rows if r.outcome is not None], gate, scenario_set, backend_info=backend_info)
    if any(r.outcome is None for r in rows):
        verdict.reasons.append(f"{sum(r.outcome is None for r in rows)} invalid episodes (simulation error), not judged")
    return Report(label, scenario_set.name, DISTRIBUTION.get(scenario_set.split, scenario_set.split), verdict, rows, manifest)

