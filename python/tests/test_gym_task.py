"""AG00 outcome checks: when an episode ends, success, prohibited collisions, joint-limit violations, and failure categories."""

from dataclasses import replace

import numpy as np
import pytest

from oa_embodied_ai.gym.spec import PICK_LIFT
from oa_embodied_ai.gym.interfaces import BodyState, Contact, StepRecord, TaskState
from oa_embodied_ai.gym.spec import RobotModelMissing, load_joint_layout
from _robot import robot_missing
from oa_embodied_ai.gym import task as t

try:
    LAYOUT = load_joint_layout()
except RobotModelMissing as missing:
    robot_missing(str(missing), module=True)
TASK = t.load_task(PICK_LIFT)
RATE = LAYOUT.rate_hz
FINGERS = [Contact(f, TASK.object_body) for f in TASK.right_fingers]


def _task_state(lowest_z_m):
    pose = (0.75, 0.16, lowest_z_m + 0.1, 1.0, 0.0, 0.0, 0.0)
    return TaskState(bodies={TASK.object_body: BodyState(pose=pose, lowest_z_m=lowest_z_m)},
                     at_reset={TASK.object_body: BodyState(pose=(0.75, 0.16, 1.1, 1.0, 0.0, 0.0, 0.0), lowest_z_m=1.0)})


def records(n, lifted_from=None, grasped_from=None, drop_at=None, contacts=(), state=None):
    """n steps; the object is grasped from step grasped_from and lifted from lifted_from, until drop_at."""
    out = []
    for i in range(n):
        dropped = drop_at is not None and i >= drop_at
        grasped = grasped_from is not None and i >= grasped_from and not dropped
        lifted = lifted_from is not None and i >= lifted_from and not dropped
        out.append(StepRecord(
            time_s=(i + 1) / RATE, state=np.zeros(16) if state is None else state, action=np.zeros(16),
            contacts=tuple(contacts) + (tuple(FINGERS) if grasped else ()),
            task=_task_state(1.0 + (0.05 if lifted else 0.0))))
    return out


@pytest.mark.parametrize("a, b, prohibited", [
    ("openarm_right_ee_link1", "target_product", False),   # finger on the product
    ("openarm_left_ee_link1", "openarm_left_ee_link2", False),  # fingers of one hand
    ("left_wheel_link", "world", False),                    # wheel on the floor
    ("fl_caster_link", "world", False),
    ("openarm_right_link4", "world", True),                 # arm into shelf or floor
    ("openarm_right_link6", "target_product", True),        # wrist pushes the product
    ("openarm_left_ee_link1", "openarm_right_ee_link1", True),  # the two hands touch
    ("openarm_left_link3", "lift_carriage_link", True),     # self-collision
    ("openarm_right_ee_link2", "tote", True),
    ("us_front_left", "world", True),                       # sensors are part of the robot
    ("tof_front", "tote", True),
    ("target_product", "world", False),                     # product on the shelf: no robot involved
])
def test_collision_rules(a, b, prohibited):
    assert TASK.collisions.is_prohibited(Contact(a, b)) is prohibited
    assert TASK.collisions.is_prohibited(Contact(b, a)) is prohibited


def test_grasping_hands_needs_both_fingers():
    assert t.grasping_hands(FINGERS, TASK) == ("right",)
    assert t.grasping_hands(FINGERS[:1], TASK) == ()


def test_success_when_lifted_and_held_long_enough():
    hold_steps = int(TASK.hold_s * RATE)
    outcome = t.evaluate_episode(records(100, grasped_from=10, lifted_from=20), LAYOUT, TASK)
    assert outcome.success and outcome.failure is None
    assert outcome.lifted_held_s == TASK.hold_s and outcome.steps_to_success == 20 + hold_steps
    short = t.evaluate_episode(records(20 + hold_steps // 2, grasped_from=10, lifted_from=20), LAYOUT, TASK)
    assert short.failure == t.NOT_HELD


@pytest.mark.parametrize("kwargs, failure", [
    (dict(), t.MISSED_GRASP),
    (dict(grasped_from=10), t.NOT_LIFTED),
    (dict(grasped_from=10, lifted_from=20, drop_at=40), t.DROPPED),
])
def test_failure_categories(kwargs, failure):
    assert t.evaluate_episode(records(100, **kwargs), LAYOUT, TASK).failure == failure


def test_collision_fails_an_otherwise_successful_episode_and_counts_once_per_pair():
    bump = [Contact("openarm_right_link4", "world")]
    outcome = t.evaluate_episode(records(100, grasped_from=10, lifted_from=20, contacts=bump), LAYOUT, TASK)
    assert not outcome.success and outcome.failure == t.PROHIBITED_COLLISION
    assert len(outcome.prohibited_collisions) == 1 and outcome.prohibited_collisions[0].step == 0


def test_a_touch_shorter_than_one_step_is_a_prohibited_collision():
    # The shelf was touched between two control steps: not in contacts at the end of any step, only in touched.
    steps = records(100, grasped_from=10, lifted_from=20)
    steps[5] = replace(steps[5], touched=(Contact("openarm_right_link4", "world"),))
    outcome = t.evaluate_episode(steps, LAYOUT, TASK)
    assert not outcome.success and outcome.failure == t.PROHIBITED_COLLISION
    assert [(e.step, e.body_a, e.body_b) for e in outcome.prohibited_collisions] == [(5, "openarm_right_link4", "world")]


def test_joint_limit_violation_is_found_and_fails_the_episode():
    state = np.zeros(16)
    state[LAYOUT.names.index("openarm_left_joint4")] = -0.1  # lower limit is 0
    outcome = t.evaluate_episode(records(100, grasped_from=10, lifted_from=20, state=state), LAYOUT, TASK)
    assert outcome.failure == t.JOINT_LIMIT
    assert outcome.joint_limit_violations[0].joint == "openarm_left_joint4"
    within_tolerance = np.zeros(16)
    within_tolerance[LAYOUT.names.index("openarm_left_joint4")] = -0.0005
    assert not t.joint_limit_violations(records(3, state=within_tolerance), LAYOUT)


def test_exactly_hold_s_is_enough_and_one_step_less_is_not():
    n = int(TASK.hold_s * RATE)
    assert t.evaluate_episode(records(20 + n, grasped_from=10, lifted_from=20), LAYOUT, TASK).success
    short = t.evaluate_episode(records(19 + n, grasped_from=10, lifted_from=20), LAYOUT, TASK)
    assert not short.success and short.lifted_held_s == pytest.approx((n - 1) / RATE)


@pytest.mark.parametrize("support", ["tote", "world"])
def test_a_product_that_rests_on_something_is_not_held(support):
    resting = records(100, grasped_from=0, lifted_from=0, contacts=[Contact(support, TASK.object_body)])
    assert not t.evaluate_episode(resting, LAYOUT, TASK).success


def test_a_lift_after_the_time_limit_does_not_count():
    limit = TASK.max_steps(LAYOUT)
    hold = TASK.hold_steps(LAYOUT)
    assert t.evaluate_episode(records(limit + 100, grasped_from=0, lifted_from=limit - hold), LAYOUT, TASK).success
    late = t.evaluate_episode(records(limit + 100, grasped_from=0, lifted_from=limit - hold + 1), LAYOUT, TASK)
    assert not late.success and late.duration_s == TASK.max_episode_s


def test_a_non_finite_state_is_outside_the_limits():
    assert t.evaluate_episode(records(100, grasped_from=0, lifted_from=0, state=np.full(16, np.nan)), LAYOUT, TASK).failure == t.JOINT_LIMIT


def test_an_interrupted_hold_starts_again():
    n = int(TASK.hold_s * RATE)
    steps = records(2 * n - 1, grasped_from=0, lifted_from=0)
    steps[n - 1] = replace(steps[n - 1], contacts=())
    assert t.evaluate_episode(steps, LAYOUT, TASK).steps_to_success is None
    assert t.evaluate_episode(steps + steps[-1:], LAYOUT, TASK).failure is None


def test_what_happens_after_the_episode_ends_is_ignored():
    good = records(100, grasped_from=10, lifted_from=20)
    bump = replace(good[-1], contacts=(Contact("openarm_right_link4", "world"),))
    assert t.evaluate_episode(good + [bump], LAYOUT, TASK).success
    failed = t.evaluate_episode([bump] + good, LAYOUT, TASK)
    assert failed.failure == t.PROHIBITED_COLLISION and failed.duration_s == pytest.approx(1 / RATE)


def test_a_failure_wins_over_a_success_on_the_same_step():
    n = int(TASK.hold_s * RATE)
    steps = records(n, grasped_from=0, lifted_from=0)
    assert t.step_outcome(steps, LAYOUT, TASK) == t.StepOutcome(True, False, None)
    steps[-1] = replace(steps[-1], contacts=steps[-1].contacts + (Contact("openarm_right_link4", "world"),))
    assert t.step_outcome(steps, LAYOUT, TASK) == t.StepOutcome(False, True, t.PROHIBITED_COLLISION)


def test_joint_limit_tolerance_is_configurable_per_joint():
    state = np.zeros(16)
    state[LAYOUT.names.index("openarm_left_joint4")] = -0.01
    steps = records(1, state=state)
    assert t.step_outcome(steps, LAYOUT, TASK).failure == t.JOINT_LIMIT
    assert not t.step_outcome(steps, LAYOUT, replace(TASK, limit_tolerance_by_joint={"openarm_left_joint4": 0.02})).fail
    with pytest.raises(ValueError):
        replace(TASK, limit_tolerance_by_joint={"no_such_joint": 0.02}).limit_tolerances(LAYOUT)
