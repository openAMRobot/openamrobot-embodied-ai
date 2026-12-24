"""How far the product and the grasping hand rose, per episode (closed_loop.lift_measures), and its columns in episodes.csv. The
measure tests use made-up records and need no robot; the evaluator tests use FakeBackend and skip without the pinned robot."""

import csv
import functools
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from oa_embodied_ai.evaluation.closed_loop import LIFT_FIELDS, evaluate, lift_measures
from oa_embodied_ai.gym import splits as s
from oa_embodied_ai.gym.fake import LIFT_M, FakeBackend
from oa_embodied_ai.gym.gate import load_gate
from oa_embodied_ai.gym.interfaces import BodyState, Contact, StepRecord, TaskState
from oa_embodied_ai.gym.rollout import run_episode
from oa_embodied_ai.gym.scenarios import load_scenarios, scenario_path
from oa_embodied_ai.gym.spec import PICK_LIFT, RobotModelMissing
from oa_embodied_ai.gym.task import evaluate_episode, load_task
from _robot import robot_missing

# What lift_measures reads of a task: the product, the lift height and each hand's fingers.
TASK = SimpleNamespace(object_body="product", lift_height_m=0.03, left_fingers=("l1", "l2"), right_fingers=("r1", "r2"))
RATE_HZ = 10.0
START_Z = 0.9
LEFT_GRASP = (Contact("l1", "product"), Contact("product", "l2"))


def _records(rises, contacts):
    """One record per step: the product's lowest point `rises[i]` above its start, and the contacts of that step."""
    start = BodyState(pose=(0.0, 0.0, START_Z, 1.0, 0.0, 0.0, 0.0), lowest_z_m=START_Z)
    return [StepRecord(time_s=i / RATE_HZ, state=np.zeros(1), action=np.zeros(1), contacts=tuple(c),
                       task=TaskState(bodies={"product": replace(start, lowest_z_m=START_Z + r)}, at_reset={"product": start}))
            for i, (r, c) in enumerate(zip(rises, contacts))]


def test_a_slow_lift_shows_the_hand_and_the_product_rising_together():
    rises = [0.0, 0.0, 0.01, 0.02, 0.031, 0.034]
    contacts = [(), *[LEFT_GRASP] * 5]
    hands = [{"left": 1.0 + r, "right": 1.2} for r in [0.0, 0.0, 0.01, 0.02, 0.031, 0.035]]
    got = lift_measures(_records(rises, contacts), hands, TASK, RATE_HZ)
    assert got == {"grasp_hand": "left", "grasp_time_s": 0.2, "hand_rise_m": 0.035, "object_rise_max_m": 0.034,
                   "object_rise_end_m": 0.034, "lift_time_s": 0.5}
    assert set(got) == set(LIFT_FIELDS)


def test_a_slipping_grasp_shows_the_hand_rising_without_the_product():
    rises = [0.0, 0.0, 0.004, 0.006, 0.005]
    contacts = [(), *[LEFT_GRASP] * 4]
    hands = [{"left": z} for z in [1.0, 1.0, 1.02, 1.04, 1.05]]
    got = lift_measures(_records(rises, contacts), hands, TASK, RATE_HZ)
    assert (got["hand_rise_m"], got["object_rise_max_m"], got["object_rise_end_m"], got["lift_time_s"]) == (0.05, 0.006, 0.005, None)


def test_no_grasp_and_no_hand_heights_leave_the_hand_fields_empty():
    rises = [0.0, 0.0, 0.0]
    no_grasp = lift_measures(_records(rises, [(), (), ()]), [{"left": 1.0}] * 3, TASK, RATE_HZ)
    assert (no_grasp["grasp_hand"], no_grasp["grasp_time_s"], no_grasp["hand_rise_m"]) == (None, None, None)
    one_finger = lift_measures(_records(rises, [(Contact("l1", "product"),)] * 3), [{"left": 1.0}] * 3, TASK, RATE_HZ)
    assert one_finger["grasp_hand"] is None   # both fingers of one hand make a grasp, as in the task
    grasped = _records(rises, [LEFT_GRASP] * 3)
    assert lift_measures(grasped, [], TASK, RATE_HZ)["hand_rise_m"] is None                 # a backend with no hand poses
    assert lift_measures(grasped, [{"right": 1.0}] * 3, TASK, RATE_HZ)["hand_rise_m"] is None   # not the grasping hand's
    assert lift_measures(grasped, [{"left": 1.0}] * 3, TASK, RATE_HZ)["hand_rise_m"] == 0.0


# --- in the evaluator, on FakeBackend ---


@functools.lru_cache(maxsize=None)
def _setup():
    task = replace(load_task(PICK_LIFT), max_episode_s=4.0)   # the fake succeeds in about 2 s
    return task, load_scenarios(scenario_path(task.name, s.VAL))


@pytest.fixture
def val():
    try:
        return _setup()
    except RobotModelMissing as missing:
        robot_missing(str(missing))


class Scripted:
    """Reach, close (unless `skip_close`), lift, as the fake's toy physics needs (the same as in test_evaluation.py)."""

    def __init__(self, layout, skip_close=False):
        self.index = {n: i for i, n in enumerate(layout.names)}
        self.skip_close = skip_close

    def reset(self, seed):
        self.t = 0

    def act(self, observation):
        self.t += 1
        target = np.asarray(observation.state).copy()
        target[self.index["openarm_right_joint4"]] = 1.5
        if self.t > 20 and not self.skip_close:
            target[self.index["openarm_right_finger_joint1"]] = 0.0
        if self.t > 40:
            target[self.index["openarm_right_joint2"]] = 1.5
        return target


def test_episodes_csv_has_the_lift_columns_and_the_episodes_are_unchanged(val, tmp_path):
    task, val_set = val
    backend = FakeBackend(task=task)
    chosen = val_set.scenarios[:2]
    policies = iter([Scripted(backend.layout), Scripted(backend.layout, skip_close=True)])
    report = evaluate(backend, lambda: next(policies), val_set, task, backend.layout, load_gate(task.name), "scripted",
                      scenarios=chosen)
    report.write(tmp_path)
    with open(tmp_path / "episodes.csv") as file:
        rows = list(csv.DictReader(file))
    assert list(rows[0])[-len(LIFT_FIELDS):] == list(LIFT_FIELDS)
    lifted, missed = rows
    assert lifted["success"] == "True" and lifted["grasp_hand"] == "right"
    assert float(lifted["object_rise_max_m"]) == LIFT_M and float(lifted["hand_rise_m"]) == 0.0   # the fake's hands keep z = 1
    assert 0 < float(lifted["grasp_time_s"]) < float(lifted["lift_time_s"]) <= float(lifted["duration_s"])
    assert (missed["failure"], missed["grasp_hand"], missed["hand_rise_m"], missed["lift_time_s"]) == ("missed_grasp", "", "", "")
    # Watching the hands changes nothing: the same outcomes as the episode loop on the backend itself.
    for scenario, policy, row in zip(chosen, [Scripted(backend.layout), Scripted(backend.layout, skip_close=True)], report.episodes):
        outcome = evaluate_episode(run_episode(backend, policy, scenario, task).records, backend.layout, task, scenario)
        assert outcome == row.outcome
