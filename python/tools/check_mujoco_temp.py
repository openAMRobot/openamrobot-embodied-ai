"""Checks of the temporary MuJoCo backend that need a look or a measurement. Not a test and not the expert.

    OA_UPPERBODY_SW=... python tools/check_mujoco_temp.py --out /tmp/gym-check

1. Renders the four cameras on one scenario, at rest and with the left hand at the product, to PNG.
2. Measures joint-limit overshoot: holding still, and with the left gripper closed on the product and the arm lifting it.
3. Checks that the arm alone (no lift column) can reach the corners of the scenario region and raise the product there.
4. Blind control: replays one fixed arm path on every val scenario. It must stay well below the gate's success rate; if it does not,
   the start ranges in config/tasks/grocery-pick-lift/task.yaml are too small to test whether a policy looks. Also prints the
   longest hold before a drop, the basis of task.yaml's hold_s.

Uses the IK of the pinned checkout's pick.py. All parts place the arm at its pre-grasp pose directly, without a path from home.
"""

import argparse
import itertools
import math
import pathlib
import sys
from collections import Counter
from dataclasses import replace

import numpy as np
from PIL import Image

from oa_embodied_ai.gym.backends.mujoco_temp import TempMujocoBackend, checkout_path
from oa_embodied_ai.gym.interfaces import StepRecord
from oa_embodied_ai.gym.scenarios import load_sampler, load_scenarios, sample_scenarios, scenario_path
from oa_embodied_ai.gym.spec import load_camera_map
from oa_embodied_ai.gym.spec import PICK_LIFT
from oa_embodied_ai.gym.task import DROPPED, evaluate_episode, held_steps, load_task

TASK = load_task(PICK_LIFT)

sys.path.insert(0, str(checkout_path() / "simulation" / "scenes" / "grocery"))
import pick as reference  # noqa: E402

OPEN = 0.6
WIDE_OPEN = 0.78   # the blind control opens the hand as far as it goes
RAISE_M = 0.05


def scenario_at(pose):
    return replace(sample_scenarios("train", 1)[0], id="check", objects={load_sampler().body: tuple(pose)})


def grasp_and_raise(backend, observation, path, opening, on_step=lambda step: None):
    """Put the arm at the start of the path, hand open, then follow the path, close and raise. Returns the step records."""
    layout = backend.layout
    for k in range(1, 8):
        backend.data.qpos[backend.model.joint(f"openarm_left_joint{k}").qposadr[0]] = path[0][k - 1]
    for k in (1, 2):
        backend.data.qpos[backend.model.joint(f"openarm_left_finger_joint{k}").qposadr[0]] = opening
    target = layout.clip(observation.state)
    plan = [(path[0], opening)] * 15 + [(q, opening) for q in np.repeat(path[:21], 2, axis=0)] + [(path[20], 0.0)] * 30 + \
           [(q, 0.0) for q in np.repeat(path[21:], 4, axis=0)] + [(path[-1], 0.0)] * 45
    records = []
    for step, (arm, grip) in enumerate(plan):
        target[:7], target[7] = arm, grip
        observation = backend.step(target)
        records.append(StepRecord(observation.time_s, observation.state, target.copy(), tuple(backend.contacts()), backend.task_state()))
        on_step(step)
    return records


def blind_control(backend, cfg):
    """The best fixed path of a small search: the near edge of the region in x, its middle in y, hand wide open."""
    x, y, z = cfg.nominal_position
    aim = scenario_at((x + cfg.x_offset[0], y + sum(cfg.y_offset) / 2, z, 1.0, 0.0, 0.0, 0.0))
    backend._render = lambda name, height, width: None   # no images needed, and they take most of the time
    backend.reset(aim)
    path, _ = square_path(reference.Pick(backend.model, backend.data), 0.0)
    results, dropped_held = Counter(), []
    for scenario in load_scenarios(scenario_path(TASK.name, "val")).scenarios:
        records = grasp_and_raise(backend, backend.reset(scenario), path, WIDE_OPEN)
        failure = evaluate_episode(records, backend.layout, TASK).failure
        results[failure or "success"] += 1
        if failure == DROPPED:   # the longest uninterrupted hold before the drop: task.yaml's hold_s must be longer
            dropped_held.append(max(held_steps(records[:end + 1], TASK) for end in range(len(records))))
    print("blind control on val:", dict(results))
    print(f"longest hold before a drop: {max(dropped_held, default=0)} steps "
          f"({max(dropped_held, default=0) / backend.layout.rate_hz:.2f} s); hold_s is {TASK.hold_s} s")


def square_path(pick, yaw):
    """Pre-grasp to grasp, then straight up, with the hand square to the product's face. Returns joint vectors and the worst IK error."""
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    grasp = pick.d.xpos[pick.product] + np.array([0, 0, 0.025])
    q, worst, path = np.array([-0.5, 0.0, 0.0, 1.6, 0.0, -0.5, 0.0]), 0.0, []
    for back, up in [(0.08 * (1 - k / 20), 0.0) for k in range(21)] + [(0.0, RAISE_M * k / 20) for k in range(1, 21)]:
        q, err = pick.ik(grasp - rot[:, 0] * back + np.array([0, 0, up]), rot, q)
        worst = max(worst, *err)
        path.append(q)
    return np.array(path), worst


def overshoot(layout, states):
    states = np.array(states)
    return np.maximum(np.maximum(layout.lower - states, states - layout.upper).max(axis=0), 0.0)


def report(title, layout, values):
    worst = ", ".join(f"{layout.names[i]} {values[i]:.2e}" for i in np.argsort(values)[::-1][:4])
    print(f"{title}: max overshoot {values.max():.2e} rad ({worst})")


def save(observation, out, prefix):
    for key, image in observation.images.items():
        Image.fromarray(image).save(out / f"{prefix}-{key.rsplit('.', 1)[-1]}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)

    backend = TempMujocoBackend()
    save(backend.reset(sample_scenarios("train", 1)[0]), out, "home")
    backend.close()

    small = load_camera_map()
    backend = TempMujocoBackend(cameras=replace(small, cameras=tuple(replace(c, width=64, height=48) for c in small.cameras)))
    layout, rate = backend.layout, backend.layout.rate_hz

    observation = backend.reset(sample_scenarios("train", 1)[0])
    target = layout.clip(observation.state)
    states, touching = [observation.state], set()
    for _ in range(int(5 * rate)):
        states.append(backend.step(target).state)
        touching |= {c for c in backend.contacts() if TASK.collisions.is_prohibited(c)}
    report("holding at home, 5 s", layout, overshoot(layout, states))
    print("prohibited contacts at home:", sorted((c.body_a, c.body_b) for c in touching) or "none")

    cfg = load_sampler()
    x, y, z = cfg.nominal_position
    corners = [(0.0, 0.0, 0.0)] + list(itertools.product(cfg.x_offset, cfg.y_offset, cfg.yaw))
    for index, (dx, dy, yaw) in enumerate(corners):
        observation = backend.reset(scenario_at((x + dx, y + dy, z, math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))))
        pick = reference.Pick(backend.model, backend.data)
        path, error = square_path(pick, yaw)

        def photograph(step):
            if index == 0 and step == 86:   # gripper closed, before the raise
                large = TempMujocoBackend()
                large.data.qpos[:] = backend.data.qpos
                large._mj.mj_forward(large.model, large.data)
                save(large._observe(), out, "grasp")
                large.close()

        records = grasp_and_raise(backend, observation, path, OPEN, photograph)
        outcome = evaluate_episode(records, layout, TASK)
        body = TASK.object_body
        rise = max(r.task.bodies[body].lowest_z_m - r.task.at_reset[body].lowest_z_m for r in records)
        report(f"dx {dx:+.3f} dy {dy:+.3f} yaw {yaw:+.3f}: IK error {error:.1e}, success {outcome.success} ({outcome.failure}), "
               f"rise {rise * 1000:.0f} mm", layout, overshoot(layout, [r.state for r in records]))
        for event in outcome.prohibited_collisions:
            print("   prohibited:", event)
    blind_control(backend, cfg)
    backend.close()


if __name__ == "__main__":
    main()
