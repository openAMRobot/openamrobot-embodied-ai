<!--
As delivered on 22 Nov 2026 (claude.ai export), unchanged below this header. The export is dated 17 Nov 2026.
Status: draft v0, kept as delivered. What changed since: ai-layer-v0-changes-since.md.
-->

# OpenAMRobot 2.0 AI layer: one-page outline (draft v0)

Nov 17, 2026 · @Jaxx · with Satya (AI owner), review Mohamed · for Alex by Tue 24 Nov, full draft 30 Nov

## Goal

Partners get one toolchain to **record, train, evaluate and deploy** embodied-AI policies on OpenAMRobot 2.0 and on its digital twin, built only on what the community already uses: LeRobot datasets and tools, MuJoCo, Isaac, ROS 2 Jazzy. Simple enough that a partner can run it with their own clients.

## Blocks

| # | Block | Built on | State today | Owner |
| --- | --- | --- | --- | --- |
| 1 | **Robot and twin I/O.** One observation and action contract for real robot, Gazebo, MuJoCo and Isaac: joints, lift, base, cameras, with units | C9 capture contract (openamrobot-interfaces, component mapping proposed in #39); dataset schema with typed components and units (upperbody-sw #35); lift as its own phase (#36) | Contract proposed, not approved; gripper unit mismatch open (upperbody-sw #79) | Satya, Tushar |
| 2 | **Record.** Teleop demos on robot or in sim, as ROS 2 bags, then converted to LeRobotDataset | upperbody-sw #37; embodied-ai #6; `openamrobot_ai_recorder` | Recorder skeleton; oa-convert-bag exists. Baseline 1 bag capture (#91, embodied-ai #8) still lacks images, gripper goals and /odom. Reference sample: Manas's mujoco-pick-v1, 6 synthetic MuJoCo episodes, LeRobot v3.0 (0.6.1 writer) with C9 sidecars | Satya |
| 3 | **Dataset QA.** Reject incomplete or inconsistent episodes before training | `oa-dataset-qa` (C10); converter fails cleanly on a missing component (#39) | Passes Manas's sample (0 REJECT) except C10\_BINDING: the binding fields are in the C9 sidecar, not info.json | Satya |
| 4 | **Train.** Off-robot GPU, LeRobot CLI. ACT baseline first, then a VLA fine-tune (SmolVLA or π0.5) | LeRobot 0.6.1 (proposed December pin); C11 loader reads the sample with the C9 16-channel profile | ACT baseline planned (C11) | Satya |
| 5 | **Evaluate.** In the twin first, then on the robot with human corrections | MuJoCo model from the combined xacro (upperbody-sw #69 / #78, parity tests); Gazebo Build 1 scene for ROS-integrated runs; Isaac for rendering and synthetic data; `lerobot-eval`, `lerobot-rollout` | #69 is the agreed common MuJoCo/Isaac path (not #78); parameter register #97; evaluation (C14) has no owner yet | Tushar (twin), Satya (eval) |
| 6 | **Deploy.** A policy acquires declared ownership of the arms, never bypasses stop or interlocks | `openamrobot_policy_runner` lifecycle node; on-board inference for ACT on the Orin NX, or LeRobot's remote policy server for large VLAs on a GPU machine | Runner skeleton: approved inputs only, refuses motion without software stop, stops on stale observations (0.2 s); no arm output yet (arm arbitration undefined) | Satya, Mohamed |
| 7 | **UI.** Record, replay, dataset list, start and stop a policy, all through the same ownership and stop rules | openamrobot-ui | Not started for AI | UI owner |

Team (Alex, 19 Nov): Tushar integration lead, contract and end-to-end acceptance; Manas MuJoCo model and reference data; Satya training and evaluation; Mohamed ROS 2, arbitration and safety review; Om real driver and units; Arka capture and timestamps; Adrian OpenRAL interoperability. Rules carried over from the plan: base and arm never move together (AD-30); controller ownership is declared, never bypassed (AD-16); nothing non-deterministic actuates directly; the hardwired E-stop stays the safety function.

## Interfaces to freeze first

1. Observation and action keys and units (block 1), aligned with OpenArm dataset camera names (`wrist_left`, `wrist_right`, `head`) so OpenArm data and checkpoints load without remapping. Lift in metres.
2. Recorder input: which ROS topics, at which rates, with which clock.
3. Policy runner: observation in, action out, ownership request and release, stop and stale behaviour.
4. Twin parity: the same keys and units from Gazebo, MuJoCo and Isaac as from the robot.

## What we show in December

1. **Twin loop, end to end:** scripted or teleoperated demos of one shelf pick in the twin, converted to a LeRobotDataset on the Hub, ACT trained, evaluated in the twin, with a video.
2. **Robot loop, one task:** only when the hardware and the lift interlock (platform-fw #20) are ready: teleop demos recorded on the bench, ACT trained, one shelf pick under the policy runner. Otherwise December shows the twin loop alone.
3. **Partner kit:** one documented command per step (record, convert, QA, train, evaluate, deploy), runnable on a partner's machine.

## Risks and open decisions

- **LeRobot version pin.** v0.7.0 (5 Nov 2026) has breaking changes, including CUDA 13 builds that need NVIDIA driver 580.65 or newer: so the proposal (19 Nov) is to pin 0.6.1 for December, the version that wrote Manas's sample, and revisit after.
- C9 approval is on the critical path for blocks 1 to 3. Gaps found on 20 Nov in the capture path (#91, embodied-ai #8): the converter never writes robot\_configuration\_hash; dataset\_id and dataset\_revision are written into info.json against C9; C9 has no equal-timestamp rule; the held gripper command has no fitting action timestamp value.
- Arm command arbitration for the policy runner is not defined.
- Camera viewpoint against OpenArm datasets: compare in the twin before any hardware change (separate thread).
- Orin NX inference budget for ACT with ROS 2 and MoveIt running: benchmark pending.

*v1, 22 Nov: built from the repositories and Manas's sample. The full architecture draft (blocks, contracts, safety, pins, dated December plan, open decisions with owners) is a separate doc for 30 Nov. Satya's review pending; Mohamed reviews.*
