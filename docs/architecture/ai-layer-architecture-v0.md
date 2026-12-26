<!--
As delivered on 22 Nov 2026 (claude.ai export), unchanged below this header. The export is dated 22 Nov 2026.
Status: draft v0, kept as delivered. What changed since: ai-layer-v0-changes-since.md.
-->

# OpenAMRobot 2.0 AI layer: architecture draft v0 (for 30 Nov)

Nov 22, 2026 · @Jaxx

Proposed draft for the 30 Nov review, open for Satya's input and Mohamed's review. Every statement cites a PR, issue or file read on 20–21 Nov with `gh`; "Slack" marks facts from Slack; UNVERIFIED marks the rest. Refs: EA openamrobot-embodied-ai, IF openamrobot-interfaces (main 50ed777), U openamr-upperbody-sw (main a3a93c6), P openamr-platform-sw, M openamrobot-manipulation, UI openamrobot-ui.

## 1. Goal, scope and data flow

**December target** (Slack, Alex): one complete shelf-pick loop in the digital twin with video, partner-ready commands, and real-robot validation only when the hardware is ready.

**In scope:** capture, conversion, dataset QA, imitation-learning training and evaluation, the policy runtime, how a policy's output reaches the arms and base, and the contracts between those blocks. **Out of scope:** the stop chain, motor control, firmware and hardware; EA README.md:47-55 says EA never holds safety logic, stop interfaces or motor control.

**Evidence class:** everything here is software or simulation. No block has physical acceptance (EA #5 and #6 keep NOT\_VERIFIED\_PHYSICAL).

**Data flow, left to right:**

1. **Twin.** The Gazebo Baseline 1 mission (U #91) and scripted MuJoCo episodes on the #69 model (Manas, Slack) produce runs.
2. **Capture.** The opt-in bag recorder (`baseline1_record.py`) and the capture binding and profile (U #91, EA #8) turn a run into C9 channels.
3. **Data.** `oa-convert-bag` (EA #6, #8) writes a LeRobot v3.0 dataset with C9 sidecars; the C10 gate (EA #3, #5) checks it.
4. **Learning.** C11 ACT training (EA #4, #5, #7) and C14 evaluation (offline and rollout).
5. **Runtime.** The policy runner (EA main, skeleton) sends base Twist to `twist_mux` and the stop gate (P #90). Arm output is refused today (section 4). Rollouts run back into the twin.
6. **Operator.** UI #62 and the read-only control room (U #84) observe; they hold no command authority in this loop.

## 2. Blocks

Ten blocks, each with its current state and the criterion it must meet by December. All are draft or skeleton today.

| Block | Interface | State today (evidence) | Owner | December criterion |
| --- | --- | --- | --- | --- |
| Twin and mission (Gazebo) | ROS 2 topics; opt-in capture `BASELINE1_AI_CAPTURE=1` (U #91) | Run 44448676604 passed 8/8 phases, `sim-oracle` profile. Object and base poses come from ground truth (U #73). DART `/odom` over-reports (V01 item 5: 0.9467 m vs 0.7182 m ground truth). Grippers stall on DART since 37b93f5 (U #101; fix in draft U #110) | Alex, Om; capture Arka | One recorded run where the grippers move, engine named in the sidecar |
| MuJoCo twin and reference data | `simulation/tools/generate.py` (U #69) | #69 is the common MuJoCo/Isaac path; Manas closed #78 and is moving its parts into #69. `openamrobot/mujoco-pick-v1`: 6 synthetic episodes, LeRobot 0.6.1, C9 sidecars (Slack) | Manas | #69 named canonical for data; parameter register #97 covers it |
| Capture and profile | `/build1/capture/gripper_command` (Proposed topic), 4 cameras with `camera_info`, `/odom`, `/joint_states`; profile `openamrobot-baseline1-gazebo-sim-oracle-v1.json` (EA #8: proposed, fps 5, max skew 100 ms) | EA main's recorder writes nothing (EA `docs/interfaces.md:17-22`); recording code is in U #91. Two copies of the profile, none canonical. `APPROVED_CAPTURE_PROFILES` is empty (EA `recording/profile.py:9-11`) | Arka, Satya | One canonical profile, registered with a reviewed digest |
| Converter | `oa-convert-bag` on branch `satya/capture-conversion-benchmark` (9643da1); not on EA main | Takes `robot_configuration_hash` from the hand-written template (`conversion/native.py:32, 180-189`; IF #43). Equal timestamps refused unless the stream declares `keep_last` (EA #8; IF #44) | Satya | Hash comes from the profile; `unknown` refuses |
| Dataset format | LeRobot 0.6.1 (Proposed pin), format v3.0 | Release naming, Hub organisation and licence are Proposed in U `docs/ai/dataset_location_proposal.md`. AV1 needs OpenCV ≥ 5.1 (Slack) | Satya; pins Tushar | One version pin written in EA and U, OpenCV constraint tested |
| C10 quality gate | Sidecars against native artefacts | On `mujoco-pick-v1`: 0 REJECT except `C10_BINDING` (Slack). Training refuses unverified data (EA #4, exit 2). All draft | Satya; reviewer Mohamed | A Gazebo dataset passes C10 with `C10_BINDING` cleared, labelled simulation |
| C11 training | ACT: 4-camera ResNet-18 CVAE-transformer, chunk 100 (EA #4); spatial tokens, camera subsets (EA #7) | Needs the 16-channel profile (Slack). Adapter profile in degrees (EA `docs/c11/state_action_mapping.md:12-13`), twin in radians; IF #41/#42 propose radians canonical | Marcus (baseline, EA README.md:25), Satya (integration) | One 16-channel model from a C10-passed dataset; offline loss reported apart from rollout |
| C14 evaluation | `evaluation/offline_eval.py`, `rollout_eval.py`; Wilson-interval phase success (EA #4) | Owner "to be assigned by Alex" (EA README.md:26) | Unassigned | Owner named; rollouts run in the twin through the policy runner |
| Policy runner | `geometry_msgs/Twist` on `cmd_vel_topic` into `twist_mux` (EA `policy_runner_node.py:4`) | Skeleton. Arm output refused (`:62-63`); motion refused without a configured software stop (`:84-89`); observation timeout 0.2 s (`policy_runner.yaml:15`); observation topic unset | Mohamed | Consumes a trained checkpoint in the twin; base output only; stop configured |
| Operator side | UI #62 (twin profile, writes `/goal_pose` only, depends on P #90); control room U #84 (read-only, publishes only under `/control_room/`) | Both open | Parth, Nikolai | The December video comes from the control-room replay, not a live UI |

## 3. Contracts

Only the C9 v1 shape is accepted. Everything built on top of it is still Proposed or draft.

| Contract | State | Evidence |
| --- | --- | --- |
| C9 capture sidecar, v1 shape | Accepted (software lead, 30 Sep); implementation merged 2 Oct | IF #18 |
| C9 change: component mapping | Proposed | IF #39 |
| C9 change: radians canonical | Proposed | IF #41, #42 |
| C9 changes: config hash, equal timestamps, held gripper goal | Proposed (opened 20 Nov) | IF #43, #44, #45 |
| C10 quality gate | Draft, in EA only (the interfaces draft #25 is closed) | EA #3, #5; IF #25 |
| C11 ACT | Draft; no accepted action bounds, no lift channel | EA #4, #5, #7; EA `docs/c10/robot-profile-compatibility-v1.md:160-170` |
| C14 evaluation | Not started; owner unassigned | EA README.md:26 |

C9 objects are closed, so a new field needs a version change (C9 contract:14-16); IF #44 therefore recommends no schema change now. EA main pins C9 at 87ab8a9 (EA `docs/interfaces.md:10-11`) while IF main is 50ed777, so the pin has drifted. The gripper unit question (U #79) was decided as radians on 17 Nov; the measured motor-to-finger table is still open.

## 4. Safety and ownership

A policy can drive only the base today, through the existing arbitration and stop gate. Nothing in this layer touches the stop chain.

- **Policy output is bounded to the base.** Arm output is refused in code (EA `policy_runner_node.py:62-63`). Changing that is a decision for Mohamed and the owners of M, not for this draft.
- **AD-16:** the manipulation server also orchestrates controller ownership; direct and policy control are declared, never bypassed (audits A-01 rev18.1, line 18). **AD-30:** base and active arm motion never happen together; a gripper may hold during travel (same file, line 222). So the loop is sequenced (travel, stop, manipulate, release, travel), and a policy that moves base and arm in one step is out of scope.
- **Base arbitration** is `twist_mux` plus the stop gate (P #90). EA docs call the software stop "PR #35" (`docs/interfaces.md:24`, README.md:75), but P #35 is the issue; the reference needs correcting.
- **Lift:** the real profile has no lift command interface; the lift firmware owns it (U `ros2_control.xacro:21-22`), with the interlock in platform-fw #20. A policy never commands the lift.
- **Stop chain untouched:** nothing here adds, bypasses or reinterprets the hardwired E-stop or the software stop. Safety authority stays deterministic and independent of AI output (M README.md:48).
- **Simulation labelling:** a Gazebo dataset's base state is odometry, not ground truth, until U #56 and #75 land. Camera calibration ids built from `camera_info` are simulation identities, not calibrations (my #91 comment, 20 Nov).

## 5. Versions and pins

Every dataset must name the `config_id` of the model it ran (IF #43). A dataset recorded before U #109 and one recorded after it are not comparable.

| Item | Pin | Source |
| --- | --- | --- |
| LeRobot | 0.6.1 (Proposed) | Slack, 19 Nov |
| C9 schema in EA | 87ab8a9 (drifted; IF main is 50ed777) | EA `docs/interfaces.md:10` |
| Converter | branch `satya/capture-conversion-benchmark` 9643da1; #8 head cf7f283 | EA #6, #8 |
| Baseline 1 capture | U #91 head d58cb2a | U #91 |
| Model | U main a3a93c6; platform-sw 8e7a454; openarm\_description 14ff67b; openarm\_ros2 4e837e1 | U `upstream_pins.yaml` |
| Wrist camera frames | upstream 8dbfcc9, not pinned; in draft U #109 (adopted by Mohamed) | U #109 |
| `config_id` | Changes with every datums revision; U #109 changes all three profiles | `print_config_id.py` |

## 6. December plan (Proposed dates)

Six milestones from the 30 Nov review to an 18 Dec twin loop with video. Each is closed by evidence, not by a statement. The integration window runs 23 Nov to 18 Dec (platform-fw #20); the bench power-on is 30 Nov to 4 Dec.

| Date | Milestone | Acceptance evidence |
| --- | --- | --- |
| 30 Nov | Draft reviewed; owners accept, change or reject the open decisions in section 7 | Review notes; decisions recorded as issues |
| 4 Dec | Contract decisions: IF #43, #44, #45 and #41/#42 decided; canonical Baseline 1 profile named; DART gripper fixed (U #110) or Bullet declared the capture engine | Issue states; one merged or closed PR per item |
| 8 Dec | Converter writes the config hash from the profile and refuses `unknown`; a Gazebo capture with moving grippers converts | `oa-convert-bag` run log; C9 validation; manifest with dropped counts |
| 11 Dec | That dataset passes C10 with `C10_BINDING` cleared; a 16-channel C11 model is trained, with the offline report kept separate | C10 report; training manifest, exit code 0 |
| 15 Dec | The policy runner drives the base in the twin from the checkpoint; arm-path decision taken | Rollout log; a recorded stop test in the twin |
| 18 Dec | One shelf-pick loop in the twin with video from the replay; partner-facing commands documented; real-robot validation only if the hardware and interlock #20 are ready | Video plus control-room report; run id; `config_id` |

Bench data from the sim-to-real protocol (U #103) feeds model fidelity, not these AI milestones.

## 7. Risks and open decisions

The biggest risk is that the policy learns the simulator's defects. The biggest gap is that arm output has no approved path yet.

**Risks**

1. **Simulation artefacts become the policy.** On DART, odometry over-reports by about 32 % (V01 item 5) and the grippers stall until U #110 lands. Mitigation: label the data, record the engine, evaluate on the other engine.
2. **Arm output has no home.** The runner refuses it and M's arbitration is undefined (EA `docs/interfaces.md:35-39`). Without an arm path by 15 Dec, the pick is scripted, not learned.
3. **Oracle dependence.** The Baseline 1 mission uses ground-truth poses (U #73); a policy trained on its episodes inherits an oracle the real robot will not have.
4. **Pin drift and draft stack.** C9 87ab8a9 vs 50ed777; a moving converter branch; EA main contains neither C10 nor C11, so everything depends on EA #3 to #8 merging.
5. **Units.** Radians in the twin, degrees in the adapter profile. A mix-up scales a gripper command by 57.3.
6. **Owner gaps.** C14 has no owner.

**Open decisions**

| # | Decision | Owner |
| --- | --- | --- |
| 1 | Accept IF #43, #44 (option 1) and #45 (option 1) | Mohamed (software lead) |
| 2 | Canonical Baseline 1 profile location (EA or U) | Satya, Arka |
| 3 | Capture engine: DART with U #110 merged, or Bullet | Tushar, Alex |
| 4 | Arm output path for policies; which part of AD-16's orchestration applies | Mohamed, owners of M |
| 5 | C14 owner | Alex |
| 6 | Radians canonical (IF #41/#42) and the 16-channel profile for C11 | Mohamed, Satya, Marcus |
| 7 | LeRobot 0.6.1 and OpenCV ≥ 5.1 pins | Satya, Tushar |
| 8 | Dataset licence and Hub organisation | Alex (U `docs/ai/dataset_location_proposal.md`) |
| 9 | Correct the "PR #35" references in EA docs | Satya |

Resolved since the first draft: #69 is the one MuJoCo/Isaac pipeline, and Manas closed #78 (Slack, 20–21 Nov).

## Sources

Read with `gh` on 20–21 Nov 2026:

- **EA** main 56bbd36: README.md, `docs/interfaces.md`, the policy runner and its config, `datasets/registry.yaml`. EA PRs #3–#8. Branches `satya/capture-conversion-benchmark` 9643da1, `satya/c10-c11-integration-review` 2469ab4, `ai/capture-timestamp-rule` cf7f283.
- **IF** main 50ed777, issues and PRs #16–#45.
- **U** #69 (4270e53), #73, #75, #78 (090801f), #79, #84 (dda3583), #91 (d58cb2a), #97 (a716d01), #101, #103, #109, #110.
- **M** README at be76d30.
- **UI** main 51b4af3, #62.
- **P** #35, #90.
- **platform-fw** #20.
- **Audits:** `A-01_Architecture_References_rev18.1`.
- **Slack:** Alex 19–22 Nov (roles, December target, LeRobot pin); Manas (`mujoco-pick-v1`, C10, C11, OpenCV, #78 closed).

**UNVERIFIED:** the engine of run 44448676604; whether the Hub organisation exists; whether EA's C14 code has a CLI beyond its tree listing.
