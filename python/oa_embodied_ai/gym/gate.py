"""The evaluation gate of a task (config/tasks/<name>/gate.yaml) and the verdict on a set of held-out outcomes. A missed gate is reported, not hidden."""

from __future__ import annotations

import pathlib
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

from oa_embodied_ai.gym.scenarios import ScenarioSet
from oa_embodied_ai.gym.spec import PICK_LIFT, TASKS_DIR, load_yaml, task_dir
from oa_embodied_ai.gym.splits import TEST
from oa_embodied_ai.gym.task import EpisodeOutcome

PASS = "PASS"
FAIL = "FAIL"
INCOMPLETE = "INCOMPLETE"


@dataclass(frozen=True)
class Gate:
    heldout_episodes: int
    min_success_rate: float
    max_prohibited_collisions: int
    max_joint_limit_violations: int
    status: str = "proposed"
    source: str = ""


def load_gate(task: str = PICK_LIFT, directory: pathlib.Path = TASKS_DIR) -> Gate:
    """The pass mark of the task called `task`, from `directory/<task>/gate.yaml`."""
    path = task_dir(task, directory) / "gate.yaml"
    if not path.is_file():
        raise ValueError(f"task {task!r} has no gate: {path} does not exist")
    data = load_yaml(path)
    return Gate(heldout_episodes=int(data["heldout_episodes"]), min_success_rate=float(data["min_success_rate"]),
                max_prohibited_collisions=int(data["max_prohibited_collisions"]),
                max_joint_limit_violations=int(data["max_joint_limit_violations"]),
                status=data.get("status", ""), source=data.get("source", ""))


@dataclass
class Verdict:
    result: str
    episodes: int
    success_rate: float
    prohibited_collisions: int
    joint_limit_violations: int
    failures: Dict[str, int]
    reasons: List[str] = field(default_factory=list)


PROVENANCE_KEYS = ("expansion_sha256", "model_sha256")   # with upperbody_sw.commit: which robot and scene the episodes ran on


def provenance_problems(backend_info: Optional[Mapping[str, Any]]) -> List[str]:
    """What is missing from a backend's describe() to say which robot and scene a result comes from."""
    info = backend_info or {}
    missing = [key for key in PROVENANCE_KEYS if not info.get(key)]
    if not (info.get("upperbody_sw") or {}).get("commit"):
        missing.append("upperbody_sw.commit")
    return [f"backend facts lack {', '.join(missing)}"] if missing else []


def judge(outcomes: Sequence[EpisodeOutcome], gate: Gate, scenario_set: ScenarioSet,
          backend_info: Optional[Mapping[str, Any]] = None) -> Verdict:
    """PASS, FAIL or INCOMPLETE. Every unmet condition is listed in `reasons`.

    A PASS or FAIL needs one outcome for every scenario of a test set that is at least as large as the gate asks for. Anything else is
    INCOMPLETE, so an invalid episode can't be left out and val results can't pass. So is a result whose `backend_info` (the backend's
    describe()) does not say which robot and scene it ran on. An outcome that is repeated or not from the set is a mistake in the
    caller and raises ValueError.
    """
    _check_membership(outcomes, scenario_set)
    count = len(outcomes)
    successes = sum(o.success for o in outcomes)
    rate = successes / count if count else 0.0
    collisions = sum(len(o.prohibited_collisions) for o in outcomes)
    limits = sum(len(o.joint_limit_violations) for o in outcomes)
    failures = dict(Counter(o.failure for o in outcomes if o.failure))

    reasons = []
    if rate < gate.min_success_rate:
        reasons.append(f"success rate {rate:.2%} < {gate.min_success_rate:.0%}")
    if collisions > gate.max_prohibited_collisions:
        reasons.append(f"{collisions} prohibited collisions > {gate.max_prohibited_collisions}")
    if limits > gate.max_joint_limit_violations:
        reasons.append(f"{limits} joint-limit violations > {gate.max_joint_limit_violations}")
    result = FAIL if reasons else PASS
    required = max(gate.heldout_episodes, len(scenario_set.scenarios))
    if count < required:
        reasons.append(f"{count} episodes < {required} required")
        result = INCOMPLETE
    if scenario_set.split != TEST:
        reasons.append(f"{scenario_set.name} is not a test set")
        result = INCOMPLETE
    missing = provenance_problems(backend_info)
    if missing:
        reasons += missing
        result = INCOMPLETE
    return Verdict(result, count, rate, collisions, limits, failures, reasons)


def _check_membership(outcomes: Sequence[EpisodeOutcome], scenario_set: ScenarioSet) -> None:
    known = {s.id: s for s in scenario_set.scenarios}
    seen = set()
    for outcome in outcomes:
        scenario = outcome.scenario
        if scenario is None or known.get(scenario.id) != scenario:
            raise ValueError(f"an outcome is not from {scenario_set.name}: {scenario.id if scenario else 'no scenario'}")
        if scenario.id in seen:
            raise ValueError(f"scenario {scenario.id} is judged twice")
        seen.add(scenario.id)
