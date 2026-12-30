<!-- SPDX-License-Identifier: CC-BY-4.0 -->
# Repository state

24 October 2026 — C10 draft migration from interfaces PR #25. Registry QA remains
unchanged. Episode/native QA, semantic checks, optional media dependencies,
reproducible evidence and a fail-closed C11 handoff live under `python/`.
See [integration audit](docs/c10/integration-audit.md),
[verification](docs/c10/verification.md) and [acceptance checklist](docs/c10/acceptance-checklist.md).

Runtime location follows EMBODIED-AI-REPO. Implementation adoption and release,
profile/timing/calibration decisions remain pending. No real recording supplied;
REAL_EPISODE_NOT_VERIFIED, production acceptance NOT_VERIFIED. Synthetic tests
exercise reporting and rejection behavior only. C11/C14 and ROS runtime code are
outside this migration; the existing skeletons and safety boundaries remain intact.

2 November 2026 — C10/C11 integration corrections on a dedicated draft branch,
combining C10 `79ac48e` and C11 `db19992` without rewriting either contributor's
branch. Canonical C10 invocation, immutable input/policy bindings, native media
loading, profile checks and honest offline/reporting behavior are implemented.
The custom visual model is experimental; real rollout execution is unavailable.
See [audit](docs/c10/c11-integration-audit.md),
[mapping](docs/c10/robot-profile-compatibility-v1.md) and
[evidence](docs/c10/c11-integration-verification.md). C11-owner adoption and
actual recording/release/profile policies remain pending. REAL_EPISODE_NOT_VERIFIED;
physical and production acceptance NOT_VERIFIED. PR #3 remains draft.

12 November 2026 — PR #5 remains the proposed canonical integration path: exact
C10 and C11 contributor commits are ancestors, and #3/#4 stay open pending owner
coordination. Documented 16-channel interim versus historical 19-channel scope
and the current lift/base proposal dependencies. Existing-head local baseline:
166 tests + 17 subtests passed; hosted C10/CPU/Python/ROS pass at 59bb4bf. Five
Satya-authored commits still lack DCO sign-off; no shared history was rewritten.
Physical/production acceptance remains NOT_VERIFIED. Recorder/converter/benchmark
work is prepared separately for a dependent draft, not claimed as accepted here.

12 November 2026 — dependent capture/conversion/benchmark draft: shared component
validation, explicit-unit import, observational bag CLI, native LeRobot 0.6.1
writer/loader and inference-only timing/telemetry are implemented. Synthetic CDR
bag conversion loads all four cameras and C10 remains NOT_VERIFIED/exit 2.
Bounded synthetic visual C11 training/reload/offline evaluation executes; no rollout.
Actual capture profiles are unregistered pending owners; ROS/Gazebo and Jetson
execution remain BLOCKED/NOT_VERIFIED. See docs/execution and conversion/README.

12 November 2026 — continuation: atomic ordered multi-bag export now feeds the
actual native loader and a continuous explicitly synthetic C10/C11 smoke. Joint
and camera samples are checked before resampling. Shared video boundaries use
integer PTS and rational time bases; reverting to decimal-text comparison fails
the regression. Actual capture-profile acceptance and physical results remain
NOT_VERIFIED. Docker is running for isolated generated-model checks; no physical
commands or actual Gazebo recording are claimed.

22 November 2026 — Follow-up proposal based on PR #5 at `2469ab4` uses the
same private manifest, policy and dataset bytes for C10 and C11, checks explicit
episode identities and rejects contradictory report fields. C10 keeps recorded
simulation outside real-episode evidence. See [canonical follow-up](docs/c10/pr5-current-review.md)
for review order, the current DCO and CLA status, and software verification.

25 November 2026 — C10 requires a literal integer index and nonblank recording
review evidence text in legacy single-episode policies. Malformed bindings
cannot satisfy the real-episode check. Valid policies, multi-episode routing
and the accepted C9 contract are unchanged.

26 November 2026 — Marcus approved PR #5 through `ad8d92b` as the canonical
C10/C11 path from the C11 side. The README follow-up documents the experimental
trainer and held-out offline evaluator. Closed-loop evaluation and physical
acceptance remain unverified. Superseding #3 and #4 awaits Mohamed and owner
coordination.

30 December 2026 — PR #6 integrates canonical #5 through 43691b5.
Preserves Gym and dataset extras together and LeRobot 0.6.1 for RC.2.
Synthetic conversion and offline training remain separate from executed
rollouts, production acceptance and hardware measurements.
