# AI layer v0: what changed since 22 November 2026

Status: factual list, 11 December 2026 (sections 2 and 3 filled from the decision record and the plan). Author: Tushar Goel, with Claude Code. It does not edit
[ai-layer-outline-v0.md](ai-layer-outline-v0.md) or [ai-layer-architecture-v0.md](ai-layer-architecture-v0.md); both stay as delivered. Each line names its source. Two sources are documents, not files in this repository: the **RC2 decision record** (7 Dec 2026, Alex, "final") and the **RC.2 engineering plan** (3 Dec 2026).

## 1. Gym: MuJoCo first (RC2-AG00, AG02)

- The Virtual AI Gym is added by embodied-ai [#15](https://github.com/openAMRobot/openamrobot-embodied-ai/pull/15) (head `bcb4eb7`, draft when read on 10 Dec 2026; merged into main on 12 Dec 2026 as `32f0560`): "a place where any simulator and any policy are tested by the same rules on the same episodes, so a success rate means the same in MuJoCo now and in Isaac Lab later" (PR description).
- The first simulator backend is MuJoCo: a temporary backend `python/oa_embodied_ai/gym/backends/mujoco_temp.py` (#15), to be replaced by AG02 (`mujoco_temp.py:1`).
- The scripted expert for the task is RC2-AG03, embodied-ai [#16](https://github.com/openAMRobot/openamrobot-embodied-ai/pull/16) (head `a32f9ea`, draft when read on 10 Dec 2026; head `2ba37a4`, draft, on 13 Dec 2026).
- v0 section 2 draws the simulators as Gazebo twin, MuJoCo model and scripted MuJoCo episodes; the Gym adds one task, `grocery-pick-lift`, and one robot, `bp000`, judged by the Gym's own checks (#15 `README.md`).
- The rc.1 Digital Twin is Gazebo; MuJoCo is experimental and not in rc.1 (docs.openamrobot.ai, "Known issues and limitations": "Not included: ... Isaac Sim, MuJoCo, LeRobot and AI policies", read 10 Dec 2026).

## 2. Isaac qualification out of the rc.2 criteria

- RC2 decision record, section 4, open item 56: "RC2-D10 is out of the rc.2 criteria. The simulation gate is the Gazebo to MuJoCo parity report. Isaac is listed as "generated, qualification not run", also in release #26."
- RC.2 engineering plan, "Simulation and digital twin": the Virtual AI Gym runs "MuJoCo first, Isaac Lab when the GPU host exists; non-gating" (RC2-AG00 to AG07). Section "Engineering board", team changes of 3 Dec: "The Gym runs on MuJoCo first. The Isaac GPU job is blocked without a runner".
- v0 section 2 (Blocks) names upperbody-sw #69 as "the common MuJoCo/Isaac path". That stays; what changed is that Isaac is not an rc.2 criterion.

## 3. Roles per the RC.2 board

RC.2 engineering plan, section "Engineering board" (status as stated there):

| Role | Accountable | Reviews | Status |
|---|---|---|---|
| Combined robot model, RViz, cameras, Gym environment | Tushar | Manas | Accepted |
| MuJoCo, Isaac Sim, model parity | Manas | Tushar | Accepted |
| Virtual AI Gym lead | Xiaodong | Mohamed Sayed | Proposed: offered 2 Dec, hours to confirm |
| Datasets, LeRobot, C10 QA | Satya | Xiaodong | Accepted |
| ACT training | Marcus | Satya | Accepted |

- Team changes of 3 Dec (same section): Xiaodong leads the Gym, "foundations, scripted expert and evaluation (AG00, AG03, AG07)"; Tushar "builds the Gym environment (AG02) and reviews the Gym foundations against his architecture".
- The v0 outline names Satya as AI owner (its date line) and, under "Team (Alex, 19 Nov)", Tushar as integration lead and Satya for training and evaluation. For rc.2 the board above replaces that split.
- In this repository: `CODEOWNERS` is `* @SatyaA27 @panthera-momagdii`; AG00 (#15) and AG03 (#16) are authored by `sudongtan`.

## 4. Other changes already recorded

See the 26 November re-check of the v0 claims: heads moved (embodied-ai main, interfaces, upperbody, manipulation, UI), the model pin moved from platform-sw `8e7a454` toward `2ac4070` (upperbody-sw #146, merged 27 Nov 2026), C10 progress (embodied-ai #3, #5), and upperbody-sw #78 closed in favour of #69. That re-check is a local file of the author and is not part of this change.
