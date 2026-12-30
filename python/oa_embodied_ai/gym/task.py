"""Task definition (config/tasks/<name>/task.yaml) and the episode outcome checks.

task.yaml holds the rules in roles (product, fingers, world, ...). load_task() binds each role to bodies of the task's scene and its
robot, read from their models and sources (scene.yaml and robot.yaml `reads`), and adds the scene's choices (collision probe,
joint-limit tolerance). TaskSpec holds the result.

The same checks score the scripted expert and every policy, so the gate numbers mean the same thing for both:
success (lifted and held), prohibited collisions and joint-limit violations. Backends only measure; everything is judged here.
"""

from __future__ import annotations

import fnmatch
import math
import pathlib
from dataclasses import dataclass, field
from typing import List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from oa_embodied_ai.gym.interfaces import Contact, StepRecord
from oa_embodied_ai.gym.scenarios import Scenario
from oa_embodied_ai.gym.spec import (DEFAULT_SCENE, TASKS_DIR, JointLayout, choice, load_robot_bodies, load_scene_bodies, load_yaml,
                                     robot_pin, scene_path, task_config_path)

# Failure categories, in the order they are reported when several apply.
PROHIBITED_COLLISION = "prohibited_collision"
JOINT_LIMIT = "joint_limit_violation"
MISSED_GRASP = "missed_grasp"
NOT_LIFTED = "not_lifted"
DROPPED = "dropped"
NOT_HELD = "not_held_long_enough"


@dataclass(frozen=True)
class CollisionRules:
    environment: Tuple[str, ...]
    object: Tuple[str, ...]
    allowed: Tuple[Tuple[str, str], ...]

    def is_robot(self, body: str) -> bool:
        return not _matches(body, self.environment + self.object)

    def is_prohibited(self, contact: Contact) -> bool:
        if not (self.is_robot(contact.body_a) or self.is_robot(contact.body_b)):
            return False
        for first, second in self.allowed:
            if (fnmatch.fnmatchcase(contact.body_a, first) and fnmatch.fnmatchcase(contact.body_b, second)) or \
               (fnmatch.fnmatchcase(contact.body_b, first) and fnmatch.fnmatchcase(contact.body_a, second)):
                return False
        return True


@dataclass(frozen=True)
class TaskSpec:
    name: str
    instruction: str   # one sentence; see task.yaml
    object_body: str
    lift_height_m: float
    hold_s: float
    max_episode_s: float
    left_fingers: Tuple[str, ...]
    right_fingers: Tuple[str, ...]
    collisions: CollisionRules
    limit_tolerance_rad: float = 1e-3
    limit_tolerance_by_joint: Mapping[str, float] = field(default_factory=dict)
    collision_probe: Mapping[str, float] = field(default_factory=dict)   # joint targets that hit the shelf; used by conformance.py; optional
    stand_in: str = ""
    scene: str = DEFAULT_SCENE   # config/scenes/<scene>.yaml, or a scene file path relative to the task folder
    start_keyframe: str = ""   # the robot's start state at reset; every backend reports it in describe() (`keyframe`)

    def limit_tolerances(self, layout: JointLayout) -> np.ndarray:
        """The joint-limit tolerance of every joint, in layout order."""
        unknown = set(self.limit_tolerance_by_joint) - set(layout.names)
        if unknown:
            raise ValueError(f"joint-limit tolerance for unknown joints {sorted(unknown)}")
        return np.array([self.limit_tolerance_by_joint.get(name, self.limit_tolerance_rad) for name in layout.names])

    def hold_steps(self, layout: JointLayout) -> int:
        """Consecutive held steps needed for success. N steps last N / rate seconds."""
        return max(1, math.ceil(self.hold_s * layout.rate_hz - 1e-9))

    def max_steps(self, layout: JointLayout) -> int:
        """Steps until the time limit."""
        return int(round(self.max_episode_s * layout.rate_hz))


def load_task(name: str, directory: pathlib.Path = TASKS_DIR) -> TaskSpec:
    """The task called `name`, from `directory/<name>/task.yaml`. The name in the file must match."""
    path = task_config_path(name, directory)
    if not path.is_file():
        raise ValueError(f"no task {name!r}: {path} does not exist")
    data = load_yaml(path)
    if data["name"] != name:
        raise ValueError(f"{path} defines task {data['name']!r}, not {name!r}")
    if not str(data.get("instruction", "")).strip():
        raise ValueError(f"{path}: missing instruction")
    scene = str(data.get("scene", DEFAULT_SCENE))
    if not scene_path(scene, path.parent).is_file():
        raise ValueError(f"{path}: scene {scene!r} not found ({scene_path(scene, path.parent)})")
    if scene.endswith(".yaml"):   # a scene file of the task's own: keep where it is, wherever the task is loaded from
        scene = str(scene_path(scene, path.parent).resolve())
    from oa_embodied_ai.gym.manifest import load_scene   # manifest imports this module

    pinned = load_scene(pathlib.Path(scene) if scene.endswith(".yaml") else scene)
    robot, bodies = load_robot_bodies(pinned["robot"]), load_scene_bodies(pinned)
    roles = role_bodies(robot, bodies, choice(robot_pin(pinned["robot"]), "floor_contacts"))
    allowed = []
    for first, second in data["collisions"]["allowed"]:
        for role in (first, second):
            if role not in roles:
                raise ValueError(f"{path}: unknown role {role!r} in collisions.allowed; roles are {sorted(roles)}")
        allowed += [(a, b) for a in roles[first] for b in roles[second]]
    tolerance = choice(pinned, "joint_limit_tolerance_rad")
    return TaskSpec(
        name=data["name"],
        instruction=str(data["instruction"]).strip(),
        object_body=bodies.product,
        lift_height_m=float(choice(data, "lift_height_m")),
        hold_s=float(choice(data, "hold_s")),
        max_episode_s=float(choice(data, "max_episode_s")),
        left_fingers=robot.fingers["left"],
        right_fingers=robot.fingers["right"],
        collisions=CollisionRules(environment=bodies.environment, object=(bodies.product,), allowed=tuple(allowed)),
        limit_tolerance_rad=float(tolerance["default"]),
        limit_tolerance_by_joint={name: float(value) for name, value in (tolerance.get("joints") or {}).items()},
        collision_probe={joint: float(value) for joint, value in choice(pinned, "collision_probe").items()},
        stand_in=data.get("stand_in", ""),
        scene=scene,
        start_keyframe=str(choice(data, "start_keyframe")) if "start_keyframe" in data.get("choices", {}) else "",
    )


def role_bodies(robot, scene, floor_contacts: Sequence[str]) -> Mapping[str, Tuple[str, ...]]:
    """What each role in task.yaml stands for: body names (or, for floor_contacts, body-name patterns) of this scene and robot."""
    fingers = robot.fingers["left"] + robot.fingers["right"]
    return {"product": (scene.product,), "world": (scene.world,), "environment": scene.environment, "fingers": fingers,
            "left_fingers": robot.fingers["left"], "right_fingers": robot.fingers["right"], "floor_contacts": tuple(floor_contacts)}


def grasping_hands(contacts: Sequence[Contact], task: TaskSpec) -> Tuple[str, ...]:
    """Hands whose both fingers touch the object."""
    touching = set()
    for contact in contacts:
        if contact.body_a == task.object_body:
            touching.add(contact.body_b)
        elif contact.body_b == task.object_body:
            touching.add(contact.body_a)
    hands = []
    if all(f in touching for f in task.left_fingers):
        hands.append("left")
    if all(f in touching for f in task.right_fingers):
        hands.append("right")
    return tuple(hands)


def is_supported(contacts: Sequence[Contact], task: TaskSpec) -> bool:
    """Whether the object touches the environment (shelf, tote): it may be resting there, not carried by the hand."""
    environment = task.collisions.environment
    return any((c.body_a == task.object_body and _matches(c.body_b, environment)) or
               (c.body_b == task.object_body and _matches(c.body_a, environment)) for c in contacts)


def is_held(record: StepRecord, task: TaskSpec) -> bool:
    """Lifted, grasped and carried by the hand alone."""
    return is_lifted(record, task) and bool(grasping_hands(record.contacts, task)) and not is_supported(record.contacts, task)


def reset_problems(task: TaskSpec, contacts: Sequence[Contact]) -> List[str]:
    """What the task needs at reset, beyond what every task needs (conformance.py calls it). Grasp and lift: the object rests on the
    environment, so a backend that leaves it floating is caught."""
    if is_supported(contacts, task):
        return []
    return [f"no contact between {task.object_body} and {list(task.collisions.environment)} is reported"]


@dataclass(frozen=True)
class LimitViolation:
    step: int
    joint: str
    value: float
    lower: float
    upper: float


@dataclass(frozen=True)
class CollisionEvent:
    step: int
    body_a: str
    body_b: str


@dataclass(frozen=True)
class StepOutcome:
    success: bool
    fail: bool
    failure: Optional[str] = None


@dataclass(frozen=True)
class EpisodeOutcome:
    success: bool
    failure: Optional[str]
    prohibited_collisions: Tuple[CollisionEvent, ...]
    joint_limit_violations: Tuple[LimitViolation, ...]
    lifted_held_s: float
    duration_s: float
    steps_to_success: Optional[int] = None
    clipped_actions: int = 0   # reported, not a failure
    scenario: Optional[Scenario] = None   # the gate needs it


def joint_limit_violations(records: Sequence[StepRecord], layout: JointLayout,
                           tolerance: Union[float, np.ndarray] = 1e-3) -> List[LimitViolation]:
    """Measured states outside the layout limits by more than `tolerance` radians (one value, or one per joint). NaN is outside."""
    found = []
    lower, upper = layout.lower, layout.upper
    for index, record in enumerate(records):
        state = np.asarray(record.state)
        outside = np.nonzero(~((state >= lower - tolerance) & (state <= upper + tolerance)))[0]
        for j in outside:
            found.append(LimitViolation(index, layout.joints[j].name, float(state[j]), float(lower[j]), float(upper[j])))
    return found


def prohibited_collisions(records: Sequence[StepRecord], rules: CollisionRules) -> List[CollisionEvent]:
    """Each prohibited body pair, counted once per episode at its first step. Uses what touched during each step (`touched`), so a
    touch shorter than one control step counts, and the contacts at its end."""
    first_seen = {}
    for index, record in enumerate(records):
        for contact in (*record.touched, *record.contacts):
            if rules.is_prohibited(contact):
                pair = tuple(sorted((contact.body_a, contact.body_b)))
                first_seen.setdefault(pair, index)
    return [CollisionEvent(step, a, b) for (a, b), step in sorted(first_seen.items(), key=lambda item: item[1])]


def is_lifted(record: StepRecord, task: TaskSpec) -> bool:
    now, start = record.task.bodies[task.object_body], record.task.at_reset[task.object_body]
    return now.lowest_z_m - start.lowest_z_m >= task.lift_height_m


def held_steps(records: Sequence[StepRecord], task: TaskSpec, at_most: Optional[int] = None) -> int:
    """How many steps, up to and including the last, the object has been held (see is_held) without interruption."""
    count = 0
    for record in reversed(records):
        if count == at_most or not is_held(record, task):
            break
        count += 1
    return count


def step_outcome(history: Sequence[StepRecord], layout: JointLayout, task: TaskSpec) -> StepOutcome:
    """Whether the newest step ends the episode. Call it after every step; a failure on an earlier step has already ended it.

    A failure wins over a success on the same step. The time limit is the caller's: it is neither a success nor a failure here.
    """
    newest = history[-1:]
    if prohibited_collisions(newest, task.collisions):
        return StepOutcome(False, True, PROHIBITED_COLLISION)
    if joint_limit_violations(newest, layout, task.limit_tolerances(layout)):
        return StepOutcome(False, True, JOINT_LIMIT)
    needed = task.hold_steps(layout)
    return StepOutcome(held_steps(history, task, at_most=needed) >= needed, False)


def evaluate_episode(records: Sequence[StepRecord], layout: JointLayout, task: TaskSpec,
                     scenario: Optional[Scenario] = None) -> EpisodeOutcome:
    """Judge an episode up to the step that ends it or the time limit; anything recorded after that is ignored."""
    records = records[:task.max_steps(layout)]
    end = StepOutcome(False, False)
    for count in range(1, len(records) + 1):
        end = step_outcome(records[:count], layout, task)
        if end.success or end.fail:
            records = records[:count]
            break
    held = held_steps(records, task)

    failure = end.failure
    if not end.success and not end.fail:
        if not any(grasping_hands(r.contacts, task) for r in records):
            failure = MISSED_GRASP
        elif not any(is_lifted(r, task) for r in records):
            failure = NOT_LIFTED
        else:
            failure = NOT_HELD if held else DROPPED
    return EpisodeOutcome(success=end.success, failure=failure,
                          prohibited_collisions=tuple(prohibited_collisions(records, task.collisions)),
                          joint_limit_violations=tuple(joint_limit_violations(records, layout, task.limit_tolerances(layout))),
                          lifted_held_s=held / layout.rate_hz, duration_s=len(records) / layout.rate_hz,
                          steps_to_success=len(records) if end.success else None,
                          clipped_actions=sum(r.clipped for r in records), scenario=scenario)


def _matches(name: str, patterns: Sequence[str]) -> bool:
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns)
