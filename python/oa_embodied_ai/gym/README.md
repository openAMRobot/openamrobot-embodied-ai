# Virtual AI Gym foundations (RC2-AG00)

The Gym tests a policy on a task, in simulation. Three things are chosen by name, each with its own config:

- **Robot:** `config/robots/<name>/`: the model pin, joint layout and cameras. Now `bp000`.
- **Scene:** `config/scenes/<name>.yaml`: the model pin of the world around the robot. It names the robot it was composed with. Now
  `grocery`.
- **Task:** `config/tasks/<name>/`: rules, instruction, pass mark and scenarios. It names the scene it runs in, and so the robot. Now
  `grocery-pick-lift`: grasp a product on the shelf and lift it (Use Case 1), judged by the **grasp-and-lift checks** in `task.py`,
  which other tasks can reuse.

The Gym is built on two ideas:

1. **What will change is swappable.** The **simulator** and the **policy** plug in through **small interfaces**; the **robot**, the
   **scene** and the **task** are **chosen by name**. Every combination is judged by the same rules on the same episodes. The robot and scene swaps are not wired
   through yet: see [Swapping the robot or the scene](#swapping-the-robot-or-the-scene).
2. **Config files** hold the facts that may change: one place for each robot, scene and task. C9's joint names, units and camera keys
   are still copied by hand: see [In progress](#in-progress).

## 1. Swappable simulator, policy, robot, scene and task

The simulator and the policy will both change: MuJoCo now and Isaac Lab later, a scripted expert now and a trained ACT policy later.
Each plugs in through a small interface in `interfaces.py`, so a swap does not touch the rest.

```
 Simulator (Backend)                                       Policy
 temporary MuJoCo      ── images, joint values ──>         scripted expert
 later AG02, Isaac Lab <── 16 joint targets ─────          later trained ACT
        │
        │ contacts, joint values, each object's pose and lowest point
        v
 task.py decides: success or failure  ──>  gate.py: PASS, FAIL or INCOMPLETE
```

`rollout.py` runs this loop for one episode.

### Swapping the simulator

A simulator implements `Backend`: place the scenario's objects, apply an action, and report what happened. It knows nothing about the
task; `task.py` judges success from what it reports. In short:

- `reset(scenario)` puts each body in `scenario.objects` (body name -> pose) at its pose. Other bodies keep the scene's pose. It
  samples nothing itself.
- `step(action)` applies 16 joint targets for one 30 Hz step and raises `SimulationError` if the simulation diverges.
- `contacts()` lists touching bodies by name.
- `task_state()` gives a `BodyState` (pose and lowest point, world z) for every body in `scenario.objects`, now and at reset.
- `Observation.privileged` holds the same bodies' poses under their names, plus `eef_pose_left` and `eef_pose_right`.

Before it is used, it must pass the shared checks:

```python
from oa_embodied_ai.gym.conformance import check_backend
from oa_embodied_ai.gym.task import load_task
assert not check_backend(lambda: MyBackend(), task=load_task("grocery-pick-lift"))
```

They check image and state shapes, timing, that every scenario object is placed and reported, and repeatability, on the given task's
scenarios, plus what the task's success checks require at reset (for grasp and lift: the product rests on the shelf or tote). They also move every joint to see that the right arm,
hand and wrist image respond, and drive a hand into the shelf to see that the collision is reported. They do not show that two
simulators have the same physics, so re-check the expert after every swap.

**Backend contract.** AG02 builds on this interface: the `Backend` methods; `Scenario`, `Observation`, `TaskState`, `BodyState` and
`Contact`; the shared configs (`scenes/grocery.yaml` with `robots/bp000/robot.yaml`, read through `load_scene()`; `robots/bp000/joint_layout.yaml`; `robots/bp000/cameras.yaml`; `conventions.yaml`); and `check_backend(..., task=...)`.
It only grows, by fields with defaults; nothing is renamed or removed without the backend owners. `tests/test_gym_contract.py` pins it.
A backend holds no task, and never sets `Observation.instruction`: the episode loop adds it for the policy. `BodyState` covers rigid
bodies; a task with a drawer or door would add joint state as a new optional field.

Until AG02 is ready, the temporary MuJoCo backend stands in, so the expert and the evaluator do not have
to wait.

### Swapping the policy

A policy implements `Policy`: it receives an observation and returns 16 joint targets. The expert and ACT run through the same loop,
with one difference: the expert may read the true product pose from the simulator (`Observation.privileged`). A real robot does not
have that pose, so it is hidden from every policy that does not set `uses_privileged = True`, and it is never recorded as a policy
input. Policies don't get the scenario's seed either, because the pose can be computed from it.

### Swapping the robot or the scene

A task names its scene, and the scene names its robot, so the task fixes what an episode runs on. Scenario files from v3 on record the
scene and robot they were made for, and a set made for another is refused. A new scene is a new `scenes/<name>.yaml`; a new robot is a
new `robots/<name>/` folder. Not wired through yet (internal, no effect on the `Backend` contract):

- The temporary MuJoCo backend always loads the default scene, and `bp000`'s joint layout and cameras. It does not read the task's scene.
- `task.yaml` still holds robot facts (finger and wheel body names, the collision probe) and scene facts (the product and environment
  body names), so a task works only with the robot and scene it was written for.
- Only the 16-joint layout is tested.

So today a different robot or scene also needs its own task folder.

### Adding a task

`grocery-pick-lift` is the only task so far. Tasks are meant to live side by side, each loaded by name, so that
one person can work on task A and another on task B, and one policy can also be trained on several. The Gym keeps what every task
shares apart from what is specific to one:

| Part | Shared by every task | Specific to the task (now: `grocery-pick-lift`) |
|---|---|---|
| Simulator interface | `Backend`: places and measures any named bodies (`Scenario.objects`, `TaskState`, `BodyState`) | — |
| Episode loop and judging | `rollout.py`, `gate.py` (the code), `splits.py`; in `task.py`: collision rules, joint-limit check, time limit, outcome records | The success checks it uses (now the grasp-and-lift checks in `task.py`). `tasks/<name>/task.yaml`, with its `instruction` and `scene`; `tasks/<name>/gate.yaml` |
| Robot and scene | `conventions.yaml`. A robot folder and a scene file are shared by every task that names them | The scene it names, and through it the robot (now `grocery` with `bp000`) |
| Episodes | Scenario file format, seed ranges | `tasks/<name>/scenarios/*.json`; start ranges in its `task.yaml` |
| Backend checks | Shapes, timing, placement of every scenario body, repeatability (`conformance.py`) | `task.reset_problems`: the object rests on the environment at reset; the shelf collision probe (optional, in `task.yaml`) |
| Demonstrations | `Policy` | The scripted expert (AG03, PR #16) |

- **A new task:** its own folder `config/tasks/<name>/` (task.yaml, gate.yaml, scenarios/). If the grasp-and-lift checks don't fit
  it, it also needs its own success checks and its own expert. The simulator interface and the backends do not change. A task in
  another scene or with another robot: see [Swapping the robot or the scene](#swapping-the-robot-or-the-scene).
- **Not done yet (internal, no effect on backends):** the grasp-and-lift checks and failure categories are still inside `task.py`,
  so until they move into a module of their own, new success checks mean editing `task.py`. The v2 scenario files don't record
  their scene; the manifest lists that as a stand-in.

### What stays fixed, so that results can be compared

- **One judge.** Simulators only measure; `task.py` decides. Otherwise 80 % in MuJoCo and 80 % in Isaac Lab could mean different things.
- **The same episodes.** Every policy starts from the same saved scenarios. [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)
  also evaluates from a fixed set of initial states.
- **A separate test set.** Train, val and test use seed ranges that cannot overlap. Val is for choosing checkpoints, test for the final
  report only.

### Why not `gymnasium.Env`?

It would also have worked, since `step()` could call `task.py`. But the tools we plan to use each expect a different kind of Gymnasium
environment:

| Tool | Resets | Steps |
|---|---|---|
| [`lerobot-eval`](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/envhub.mdx) (0.7.0) | Never by itself | One action per environment |
| [Isaac Lab](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/source/isaaclab/isaaclab/envs/manager_based_rl_env.py) (3.0) | Finished environments, inside the same `step()` | One action per environment, in GPU batches |
| [RLinf](https://rlinf.readthedocs.io/en/latest/rst_source/extending/new_env.html) (0.4) | Several environments from one shared start state | Batches of action chunks |

Whichever one the core copied, the others would still need an adapter. So the core holds only what must be the same everywhere
(scenarios, checks, joint and camera names), and each tool gets a thin adapter. The one for `lerobot-eval` is planned.

### Why not an existing cross-simulator framework?

[RoboVerse MetaSim](https://github.com/RoboVerseOrg/RoboVerse) also runs one task on several simulators. Its 1.0 came out on 28 November
2026, too close to rc.2 to build on. It can be tried in January as another `Backend`.

## 2. Config files

These facts belong to other people or may still change. Each has its own file in `config/`, so a decision changes a file, not the code.
The C9 and C11 names in the joint and camera files are copied, not read from C9: see [In progress](#in-progress).
The rows follow the order of a run. Run the tests after any change.

| File | Why it exists | How it is applied | If you change it | Status |
|---|---|---|---|---|
| `scenes/<scene>.yaml` (now `scenes/grocery.yaml`) and `robots/<robot>/robot.yaml` (now `robots/bp000/robot.yaml`) | Everyone loads the same robot and scene. The robot pin says which generated robot model; the scene pin says which scene was composed with it (it names its `robot:`). `load_scene()` reads both, checks they come from one commit, and returns them as one pin | **Load:** the backend opens this scene and stops if the scene or robot file differs from the pinned one (mesh files are not checked) | Rebuild the scene, update `model_sha256`, joint limits and camera values if they moved, re-check the expert | Stand-in: draft PR #87 |
| `robots/<robot>/joint_layout.yaml` | Says what each of the 16 numbers in a state or action means | **Load:** the backend stops if the limits differ from the model. **Each step:** the action is clipped to the limits, converted to simulator values and applied for 1/30 s | Record and train again | Stand-in: 16 channels at 30 Hz, not confirmed. Names and order copied from the C9 profile in embodied-ai PR #5, in radians instead of its degrees; not checked against C9 |
| `robots/<robot>/cameras.yaml` | Says which simulator camera feeds which policy input, so a left/right mix-up is caught (by name here, by image in `conformance.py`) | **Load:** the backend stops if a field of view differs from the model. **Each step:** it renders the four images under the policy's names | Record and train again | Stand-in: values from the model, not calibration. Keys copied from C9, order from the C11 trainer, not checked against either; the wrist cameras do not see the product yet |
| `tasks/<name>/scenarios/*.json` | Every policy is tested on the same episodes | **Reset:** the backend puts each body in a row's `objects` at its pose (v2 rows hold only the product, as `object_pose`) | Never edit: write a new version with `tools/write_scenarios.py` | v2: 1,500 train (AG04 needs 1,000 accepted episodes), 50 val, 100 test. Don't use v1: its start ranges were so small that a fixed arm path passed the gate |
| `tasks/<name>/task.yaml` | The task's rules, the same for the expert and the trained policy, loaded by name (`load_task("grocery-pick-lift")`). Its `instruction` says the task in one sentence: the policy gets it, and datasets record it as C9's `task.instruction`. The wording is provisional. Its `scene` names the scene it runs in (`grocery`), or a scene file of its own, relative to the task folder | **Before any run:** its start ranges are used to write the scenario files. **Each step:** `task.py` ends the episode on success (held 3 cm up for 1 s, touching only the hand), a prohibited collision or a joint-limit violation; the time limit is 20 s | Rules: evaluate again. Start ranges: write new scenario files, or nothing changes | Rules proposed; start ranges are a stand-in (estimated) |
| `tasks/<name>/gate.yaml` | The pass mark of the task, set before the result is known (`load_gate("grocery-pick-lift")`) | **After all episodes:** `gate.py` gives PASS, FAIL or INCOMPLETE. It needs every test scenario exactly once: 100 episodes, at least 80 % success, no prohibited collision, no joint-limit violation | Judge the results again | From the Gym spec (`09_VIRTUAL_AI_GYM.md`) |
| `conventions.yaml` | One set of units, quaternion order and frames for every simulator | **Not a switch:** it is a written rule, and each backend converts its own values to match | Change the code as well; editing the file converts nothing | Fixed |

A stand-in is a value we chose until the real one arrives. `manifest.py` records the settings of a run and lists its stand-ins.

## Limits and open work

### By design

- One robot (`bp000`), one scene (`grocery`) and one task (`grocery-pick-lift`) so far, with one set of success checks, grasp and
  lift; see [Swapping the robot or the scene](#swapping-the-robot-or-the-scene) and [Adding a task](#adding-a-task).
- Simulation only. It tests the policy, not the ROS policy runner or the real robot. Results are development evidence (L1 and L2),
  never physical, safety or release acceptance.
- Not for reinforcement learning: there is no reward, and one environment runs at a time. Adding it would need a reward computed
  next to the task's success checks, a Gymnasium-style adapter (`terminated` for success or failure, `truncated` for the time
  limit) and many environments at once, best on a GPU backend such as Isaac Lab or MJX.
- The start region is what the left arm can reach without the lift, not the whole tote.

### Reading results

- A fixed arm path that never looks at the product still succeeds on 39 of 100 test and 33 of 50 val scenarios. Compare a policy
  with that, not with zero (`tools/check_mujoco_temp.py` measures it).
- If the simulation breaks down, `run_episode` raises `SimulationError`. That episode is invalid, neither a success nor a failure,
  and the gate stays INCOMPLETE.

### Known issues

- The MuJoCo backend reads contacts once per action (30 Hz), so it can miss a shorter touch.
- `test_conforms_on_two_scenarios` is flaky: when two MuJoCo backends are open at the same time, the head image at the first step
  sometimes differs. Joint values, poses, contacts and `TaskState` are identical. The fix is not chosen yet.

### Stand-ins until other work lands

- The temporary MuJoCo backend, until AG02 replaces it.
- The scene is pinned to draft openamr-upperbody-sw #87, with the single-hull fingers, until the finger shapes are chosen (openamr-upperbody-sw #111).
- The wrist camera poses. AG02 uses the values from openamr-upperbody-sw #109, marked provisional. The temporary backend keeps the
  pinned model's poses, in which the wrist cameras do not see the product.
- Camera calibration comes from the simulation model.

### In progress

- Wiring C9 into the config. The joint names and units (`robots/bp000/joint_layout.yaml`) and the camera keys (`robots/bp000/cameras.yaml`, `C9_CAMERA_KEYS` in `spec.py`) are copied by hand from the C9 profile table in embodied-ai PR #5 and the C11 trainer, and nothing checks them against C9. The camera order called "C9 order" is the C11 trainer's. Plan: pin openamrobot-interfaces at a commit, as the robot model is pinned; keep in our files only what C9 doesn't hold (simulator names, limits, gripper signs, fields of view); test names, units and order against the pin. Radians instead of C9's degrees stays a stated departure. Inside the Gym; the backend contract doesn't change.

### Not built yet

- The scripted expert (AG03, PR #16), the evaluator, the LeRobot exporter and the `lerobot-eval` wrapper.
- Moving the grasp and lift checks out of `task.py` into a module of their own.
- Wiring the robot and scene swaps through: the backend loads the scene its task names; robot facts (finger and wheel bodies, the
  collision probe) move from `task.yaml` into the robot folder, and scene facts (product and environment bodies) into the scene.

## Reference

### Modules

| Module | Content |
|---|---|
| `interfaces.py` | `Backend` and `Policy` interfaces; `Observation`, `Contact`, `TaskState`, `BodyState`, `StepRecord` |
| `spec.py` | Joint layout (order, radians, limits, gripper sign) and camera map (simulator name to C9 key, in the C11 trainer's order) |
| `task.py` | Loads a task by name (`load_task`); the outcome checks: success (the grasp-and-lift checks: lifted and held), prohibited collisions, joint-limit violations |
| `scenarios.py` | Scenarios: the start pose of each named object; deterministic sampling and versioned scenario files, which from v3 record their scene |
| `splits.py` | Train, val and test seeds, disjoint by construction. Val is for tuning and picking checkpoints, test for the final report |
| `gate.py` | The evaluation gate of a task and its verdict: PASS, FAIL or INCOMPLETE |
| `manifest.py` | `load_scene()`, which reads a scene pin and its robot pin as one; the run manifest, including the list of stand-ins in use |
| `rollout.py` | One episode of a policy on a backend; ends at success, failure or the time limit |
| `recording.py` | What a recorded step may contain (never `privileged`) |
| `conformance.py` | Checks every backend must pass |
| `fake.py` | In-memory backend for tests, no simulator |
| `backends/mujoco_temp.py` | Temporary MuJoCo backend, until AG02 replaces it |

### Conventions

Radians inside the Gym. Degrees only in the LeRobot exporter. A gripper is closed at 0 and open at its own
far limit: +0.7854 left, -0.7854 right.
Quaternions are wxyz. Poses are in the world frame, z up.

### Isaac Lab mapping

| AG00 | Isaac Lab 3.0 counterpart |
|---|---|
| Scenario | Reset event term (each object's pose taken from the scenario) |
| Success / fail | Custom termination term(s) |
| Prohibited collision | `ContactSensor` with filtered partners → `illegal_contact` |
| Joint-limit violation | `joint_pos_out_of_limit` termination |
| Observation | Observation terms (`image_rgb`, `joint_pos`) |
| Action | `JointPositionActionCfg(use_default_offset=False)` |
| Conventions | Quaternions xyzw vs our wxyz; camera convention `ros` (default) vs `opengl` |

### Tests

```bash
pip install -e "python[test]"
pytest python/tests -k gym
```

The MuJoCo backend tests run when MuJoCo is installed (`pip install -e "python[test,mujoco]"`; only 4.0.1 is accepted) and the scene is built in the upperbody-sw checkout, found next to this
repository or through `OA_UPPERBODY_SW`. `tools/check_mujoco_temp.py` (also needs Pillow) renders the cameras, measures joint-limit
overshoot and runs the blind control.
