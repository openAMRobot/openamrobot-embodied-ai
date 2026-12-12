"""Backend conformance: the checks every backend must pass before the expert or the evaluator uses it.

Run it on the temporary MuJoCo backend, on AG02's environment and later on Isaac Lab. A backend that passes can replace another
without changes to the expert or the evaluator.

    problems = check_backend(lambda: MyBackend(...), task=load_task("grocery-pick-lift"))
    assert not problems, problems

It can't see a mistake that is the same in the state and the action (a flipped joint sign), swapped head and base images, or an object
height that never changes. For those, replay a successful expert episode on the new backend once the expert exists, and look at the
images.
"""

from __future__ import annotations

import math
from typing import Callable, List, Optional, Sequence

import numpy as np

from oa_embodied_ai.gym.interfaces import Backend, BodyState, Contact, Observation, TaskState
from oa_embodied_ai.gym.manifest import load_scene
from oa_embodied_ai.gym.scenarios import Scenario, load_scenarios, scenario_path
from oa_embodied_ai.gym.spec import IMAGE_KEY_PREFIX, ObservationSpec, load_robot_bodies
from oa_embodied_ai.gym.splits import TRAIN, VAL
from oa_embodied_ai.gym.task import TaskSpec, reset_problems

# Each tolerance against what the temporary MuJoCo backend does, measured 9 Dec 2026 on the 50 val scenarios (grocery scene, bp000):
# reset places the product within 0.17 mm and 7e-5 rad of its scenario pose, and its lowest point is 70 mm below its origin; moving one
# joint by PROBE_RAD moves that arm's hand at least 55 mm and the other hand at most 0.04 mm; the slowest joint is within half the probe
# after 6 of the 20 probe steps.
POSITION_TOLERANCE_M = 1e-3     # 6 times the placement error measured
ROTATION_TOLERANCE_RAD = 0.02   # about 1 degree: room to settle, but a swapped quaternion order or an ignored yaw is caught
START_HEIGHT_TOLERANCE_M = 1e-3 # the same scale as the placement: at_reset and the first state agree within settling
MAX_OBJECT_HALF_HEIGHT_M = 0.5  # origin minus lowest point: 0.07 m for the product; one not in world z is off by about 0.9 m (origin 0.895 m up)
PROBE_RAD = 0.1                 # how far the response check moves each joint, towards the middle of its range: moves a hand 55 mm or more
PROBE_S = 2.0 / 3.0             # and for how long: 20 steps at 30 Hz, over 3 times what the slowest joint needs
OWN_HAND_M = 0.01               # moving an arm moves its own hand at least this far (measured 55 mm or more) ...
OTHER_HAND_M = 0.005            # ... and the other hand at most this far (measured 0.04 mm or less): swapped arms fail both
EEF_POSES = ("eef_pose_left", "eef_pose_right")   # privileged also holds every scenario body's pose, under its name


def check_backend(make_backend: Callable[[], Backend], *, task: TaskSpec, steps: int = 5,
                  scenarios: Optional[Sequence[Scenario]] = None) -> List[str]:
    """All conformance problems found; empty means the backend conforms.

    `task` is the task the backend is checked for (`load_task(name)`): its scenarios, collision rules and its own checks at reset.
    Uses the first train and the first val scenario of the task by default.
    """
    scenarios = scenarios or [load_scenarios(scenario_path(task.name, split), scene=load_scene(task.scene)).scenarios[0]
                              for split in (TRAIN, VAL)]
    problems: List[str] = []
    backend = make_backend()
    if not isinstance(backend, Backend):
        return ["does not implement the Backend interface"]
    try:
        spec = ObservationSpec(backend.layout, backend.cameras)
        for scenario in scenarios:
            problems += _check_episode(backend, spec, scenario, task, steps)
        if not problems:   # the checks below need well-formed observations
            problems += _check_response(backend, scenarios[0])
            problems += _check_collision_is_reported(backend, scenarios[0], task)
            problems += _check_reset_repeats(backend, scenarios[0], steps)
            problems += _check_describe(backend, task)
    finally:
        backend.close()
    return problems + _check_determinism(make_backend, scenarios[0], steps)


def _check_describe(backend: Backend, task: TaskSpec) -> List[str]:
    """The facts describe() must carry (interfaces.Backend.describe)."""
    from oa_embodied_ai.gym.gate import provenance_problems
    info = backend.describe()
    found = [f"describe(): {p}" for p in provenance_problems(info)]
    from oa_embodied_ai.gym.manifest import accepted_model_hashes
    if info.get("model_sha256") and info["model_sha256"] not in accepted_model_hashes(load_scene(task.scene)):
        found.append(f"describe(): model_sha256 {str(info['model_sha256'])[:8]} is not a build of the task's scene {task.scene}")
    if not isinstance(info.get("stand_in"), bool):
        found.append(f"describe(): stand_in must be a bool, not {info.get('stand_in')!r}")
    if task.start_keyframe and info.get("keyframe") != task.start_keyframe:
        found.append(f"describe(): keyframe {info.get('keyframe')!r}, the task starts from {task.start_keyframe!r}")
    root = load_robot_bodies(load_scene(task.scene)["robot"]).root
    for key, extrinsics in (info.get("camera_extrinsics") or {}).items():
        if extrinsics.get("parent_body") != root or len(extrinsics.get("position", ())) != 3 or len(extrinsics.get("quaternion", ())) != 4:
            found.append(f"describe(): camera_extrinsics[{key}] must give position (3) and quaternion (4) in the root body {root}")
    return found


def _hold(observation: Observation) -> np.ndarray:
    return np.asarray(observation.state, dtype=np.float64).copy()


def _check_episode(backend: Backend, spec: ObservationSpec, scenario: Scenario, task: TaskSpec, steps: int) -> List[str]:
    found = []
    where = f"scenario {scenario.id}"
    observation = backend.reset(scenario)
    found += [f"{where}, reset: {p}" for p in spec.problems(observation.images, observation.state)]
    found += _limit_problems(backend, observation, task, f"{where}, reset")
    found += (_privileged_problems(observation, scenario, f"{where}, reset")
              or _placement_problems(observation, scenario, f"{where}, reset"))
    found += (_task_problems(backend.task_state(), scenario, f"{where}, reset")
              or _start_problems(backend, scenario, task, f"{where}, reset"))
    previous_time = observation.time_s
    period = 1.0 / backend.layout.rate_hz
    for index in range(steps):
        observation = backend.step(_hold(observation))
        label = f"{where}, step {index}"
        found += [f"{label}: {p}" for p in spec.problems(observation.images, observation.state)]
        if not math.isclose(observation.time_s - previous_time, period, rel_tol=1e-6, abs_tol=1e-9):
            found.append(f"{label}: time advanced {observation.time_s - previous_time:.6f} s, expected {period:.6f} s")
        previous_time = observation.time_s
        contacts, touched = backend.contacts(), backend.contacts_since_last_step()
        if not all(isinstance(c, Contact) for c in (*contacts, *touched)):
            found.append(f"{label}: contacts() and contacts_since_last_step() must return Contact objects")
        missing = _pairs(contacts) - _pairs(touched)
        if missing:
            found.append(f"{label}: contacts_since_last_step() lacks pairs that contacts() reports: {sorted(missing)}")
        found += _privileged_problems(observation, scenario, label)
        found += _task_problems(backend.task_state(), scenario, label)
    return found


def _limit_problems(backend: Backend, observation: Observation, task: TaskSpec, label: str) -> List[str]:
    state = np.asarray(observation.state)
    if state.shape != (backend.layout.dim,):
        return []
    tolerance = task.limit_tolerances(backend.layout)
    outside = (state < backend.layout.lower - tolerance) | (state > backend.layout.upper + tolerance)
    return [f"{label}: {backend.layout.joints[j].name} = {state[j]:.4f} outside its limits" for j in np.nonzero(outside)[0]]


def _privileged_problems(observation: Observation, scenario: Scenario, label: str) -> List[str]:
    found = []
    for key in (*scenario.objects, *EEF_POSES):
        pose = np.asarray(observation.privileged.get(key, ()))
        if pose.shape != (7,) or not np.all(np.isfinite(pose)):
            found.append(f"{label}: privileged {key} must be 7 finite values")
    return found


def _placement_problems(observation: Observation, scenario: Scenario, label: str) -> List[str]:
    found = []
    for body, wanted in scenario.objects.items():
        pose, wanted = np.asarray(observation.privileged[body]), np.asarray(wanted)
        distance = float(np.linalg.norm(pose[:3] - wanted[:3]))
        if distance > POSITION_TOLERANCE_M:
            found.append(f"{label}: {body} is {distance * 1000:.2f} mm from its scenario pose")
        angle = 2 * math.acos(min(1.0, abs(float(pose[3:] @ wanted[3:]))))
        if angle > ROTATION_TOLERANCE_RAD:
            found.append(f"{label}: {body} is rotated {angle:.4f} rad from its scenario pose (quaternions are wxyz)")
    return found


def _task_problems(task: TaskState, scenario: Scenario, label: str) -> List[str]:
    if not isinstance(task, TaskState):
        return [f"{label}: task_state() must return a TaskState"]
    found = []
    for name, states in (("bodies", task.bodies), ("at_reset", task.at_reset)):
        if set(states) != set(scenario.objects):
            found.append(f"{label}: task state {name} has {sorted(states)}, the scenario places {sorted(scenario.objects)}")
            continue
        for body, state in states.items():
            values = (*state.pose, state.lowest_z_m) if isinstance(state, BodyState) else ()
            if len(values) != 8 or not all(math.isfinite(v) for v in values):
                found.append(f"{label}: task state {name}[{body}] must be a BodyState with a 7-value pose, all finite")
    return found


def _start_problems(backend: Backend, scenario: Scenario, task: TaskSpec, label: str) -> List[str]:
    """At reset every object is where at_reset says, and its lowest point is below its origin; the task's object rests on the
    task's own checks at reset hold (task.reset_problems); the robot touches nothing it must not."""
    found = []
    state, contacts = backend.task_state(), backend.contacts()
    for body, now in state.bodies.items():
        if abs(now.lowest_z_m - state.at_reset[body].lowest_z_m) > START_HEIGHT_TOLERANCE_M:
            found.append(f"{label}: {body} is not at its start height")
        if not 0.0 <= scenario.objects[body][2] - now.lowest_z_m <= MAX_OBJECT_HALF_HEIGHT_M:
            found.append(f"{label}: {body} lowest point {now.lowest_z_m:.3f} m does not fit its pose (world z of the lowest point)")
    found += [f"{label}: {p}" for p in reset_problems(task, contacts)]
    found += [f"{label}: prohibited contact {c.body_a} / {c.body_b}" for c in contacts if task.collisions.is_prohibited(c)]
    return found


def _check_response(backend: Backend, scenario: Scenario) -> List[str]:
    """Move one joint at a time: that joint must follow, the others stay, and only the hand and wrist image of that arm change."""
    found = []
    layout = backend.layout
    moved = {(arm, hand): 0.0 for arm in ("left", "right") for hand in ("left", "right")}
    changed = dict(moved)
    for index, name in enumerate(layout.names):
        before = backend.reset(scenario)
        start = layout.clip(before.state)
        target = start.copy()
        target[index] += PROBE_RAD if start[index] <= (layout.lower[index] + layout.upper[index]) / 2 else -PROBE_RAD
        for _ in range(math.ceil(PROBE_S * layout.rate_hz)):
            after = backend.step(target)
        error = np.abs(after.state - target)
        if error[index] > PROBE_RAD / 2:
            found.append(f"{name}: does not follow its target ({after.state[index]:.3f}, wanted {target[index]:.3f} rad)")
        if np.delete(error, index).max() > PROBE_RAD / 2:
            found.append(f"{name}: moving it also moves {layout.names[int(np.argmax(np.where(np.arange(layout.dim) == index, 0, error)))]}")
        arm = _side(name)
        if arm is None or "finger" in name:   # grippers move no hand
            continue
        for hand in ("left", "right"):
            pose = f"eef_pose_{hand}"
            distance = float(np.linalg.norm(after.privileged[pose][:3] - before.privileged[pose][:3]))
            moved[arm, hand] = max(moved[arm, hand], distance)
            changed[arm, hand] += _image_change(before, after, _wrist_camera(backend.cameras, hand))
    for arm, other in (("left", "right"), ("right", "left")):
        if moved[arm, arm] < OWN_HAND_M or moved[arm, other] > OTHER_HAND_M:
            found.append(f"moving the {arm} arm moves eef_pose_{arm} by {moved[arm, arm]:.3f} m and eef_pose_{other} by "
                         f"{moved[arm, other]:.3f} m: arms swapped?")
        if changed[arm, arm] <= changed[arm, other]:
            found.append(f"moving the {arm} arm does not change the {arm} wrist image more than the {other} one: cameras swapped or frozen?")
    return found


def _side(name: str) -> Optional[str]:
    """`left` or `right` from a robot name (`openarm_left_joint1`, `left_wrist_camera`), None if it names neither or both."""
    sides = [side for side in ("left", "right") if side in name.split("_")]
    return sides[0] if len(sides) == 1 else None


def _wrist_camera(cameras, hand: str) -> str:
    found = [c.key for c in cameras.cameras if "wrist" in c.key and _side(c.key) == hand]
    if len(found) != 1:
        raise ValueError(f"expected one {hand} wrist camera, found {found}")
    return found[0]


def _image_change(before: Observation, after: Observation, key: str) -> float:
    first, second = (np.asarray(o.images[IMAGE_KEY_PREFIX + key], dtype=np.float64) for o in (before, after))
    return float(np.abs(second - first).mean())


def _check_collision_is_reported(backend: Backend, scenario: Scenario, task: TaskSpec) -> List[str]:
    """Drive a hand into the shelf (task.yaml, collision_probe): the backend must report a prohibited contact. Skipped without a probe."""
    if not task.collision_probe:
        return []
    target = backend.layout.clip(backend.reset(scenario).state)
    for name, value in task.collision_probe.items():
        target[backend.layout.names.index(name)] = value
    for _ in range(math.ceil(2 * PROBE_S * backend.layout.rate_hz)):
        backend.step(target)
        if any(task.collisions.is_prohibited(c) for c in backend.contacts()):
            return []
    return [f"the collision probe {dict(task.collision_probe)} hits the shelf, but no prohibited contact is reported"]


def _trace(backend: Backend, scenario: Scenario, steps: int) -> list:
    observation = backend.reset(scenario)
    trace = [_snapshot(backend, observation)]
    for _ in range(steps):
        observation = backend.step(_hold(observation))
        trace.append(_snapshot(backend, observation))
    return trace


def _snapshot(backend: Backend, observation: Observation) -> tuple:
    task = backend.task_state()
    images = tuple(np.asarray(observation.images[k]).tobytes() for k in observation.images)
    return (np.asarray(observation.state).tobytes(), observation.time_s, images,
            tuple(np.asarray(observation.privileged[k]).tobytes() for k in sorted(observation.privileged)),
            tuple(backend.contacts()), tuple(sorted(task.bodies.items())), tuple(sorted(task.at_reset.items())))


def _check_reset_repeats(backend: Backend, scenario: Scenario, steps: int) -> List[str]:
    """The same episode again after one in which everything moved, so that nothing may be left over from it."""
    first = _trace(backend, scenario, steps)
    for _ in range(math.ceil(PROBE_S * backend.layout.rate_hz)):
        backend.step((backend.layout.lower + backend.layout.upper) / 2)
    if _trace(backend, scenario, steps) != first:
        return [f"scenario {scenario.id}: a second reset with the same scenario in the same backend gives a different episode"]
    return []


def _check_determinism(make_backend: Callable[[], Backend], scenario: Scenario, steps: int) -> List[str]:
    first, second = make_backend(), make_backend()
    try:
        if _trace(first, scenario, steps) != _trace(second, scenario, steps):
            return [f"scenario {scenario.id}: two fresh backends give different episodes (an episode must follow from its scenario alone)"]
        return []
    finally:
        first.close()
        second.close()


def _pairs(contacts) -> set:
    """Body pairs, in either order."""
    return {tuple(sorted((c.body_a, c.body_b))) for c in contacts}
