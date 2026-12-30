# Bag capture and native LeRobot conversion

`oa-record-bag` is a new observational subprocess workflow, separate from the
legacy ROS recorder node (which remains a configuration-only skeleton). It
publishes no motion commands. Actual capture profiles are not registered yet;
claims of `accepted` in input JSON cannot enable an actual profile. Source-owner
adoption is required before registration. Each approved registry entry binds the
capture origin, contract digest and owner approval reference. Synthetic
development is explicit.

The converter checks declared components before extraction, topic/type/frame
identity, source fields, units, dimensions, clock monotonicity, all four canonical
cameras, and explicit ordering. It rejects missing/stale/reused camera frames,
uses nearest observations within the declared skew and causal commands, and
retains original timestamps in C9. Mixed clock domains need a reviewed affine
adapter and currently reject. It does not interpolate, pad, truncate or guess
mappings. It exports either one episode or an explicitly ordered collection in one atomic
native-writer transaction. Collection paths resolve relative to their manifest;
duplicate selections, mismatched capture semantics/origins/revisions and changed
source artifacts reject before creating output.

Native output uses the real LeRobot 0.6.1 writer, finalization, video storage and
loader. Every frame is loaded to verify dimensions, vector values, episode/frame/
task indices, timestamps and decoded images. C9 v1 remains unchanged and is loaded
from its pinned canonical interfaces asset, not copied here. A supplied C9 template
binds configuration/calibration artifacts; the converter does not manufacture
physical calibration or reviewed policy evidence. Destination creation is atomic
and refuses overwrite. Source artifacts are hashed before/after conversion.

Install in a separate Python 3.12 development environment:

```bash
uv venv --python 3.12 /tmp/oa-conversion-env
uv pip install --python /tmp/oa-conversion-env/bin/python -e 'python[test,native,training,conversion,benchmark]'
source /tmp/oa-conversion-env/bin/activate
```

This inspected LeRobot version requires Torch <2.12 and Python >=3.12. It is a
development interoperability pin, not project release approval. Registry/core C10
keeps its existing Python >=3.10 support. The existing Torch 2.15 verification
environment must not be silently downgraded to test the native adapter.

After an approved capture profile exists, the workflow is:

```bash
oa-record-bag --profile reviewed-capture.json --output /data/episode-001 --seconds 30
oa-convert-bag /data/episode-001/bag --profile reviewed-capture.json --sidecar-template reviewed-c9.json --output /data/dataset-001
oa-c10-check --dataset-path /data/dataset-001 --policy reviewed-policy.json --report /data/c10-report.json
```

`--validate-only` runs bag/alignment checks without export. On this implementation,
actual capture remains BLOCKED until owners register the exact profile; these
commands describe that gated interface, not completed ROS testing. The recorder
checks the graph before starting, captures to a unique episode directory, sends
SIGINT on the requested stop/bounded duration, retains interruption logs and
manifests, and independently validates bag content after a clean recorder exit.

Reproduce the executed synthetic CDR fixture workflow from repository root:

```bash
python python/tests/capture_fixture.py /tmp/oa-synthetic-capture
python -m oa_embodied_ai.conversion.cli /tmp/oa-synthetic-capture/bag --profile /tmp/oa-synthetic-capture/profile.json --sidecar-template /tmp/oa-synthetic-capture/sidecar-template.json --output /tmp/oa-synthetic-native --synthetic-development
python -m pytest python/native_tests/test_bag_conversion.py -q
python python/tools/prove_converter_negative.py
```

The fixture writes serialized ROS 2 messages directly to a bag through rosbags.
It is **synthetic**, not Gazebo, ROS graph execution or physical recording. The
native test also runs C10: no REJECT finding; NOT_VERIFIED/exit 2 and false
training readiness remain mandatory. Existing C10 tests cover malformed native
metadata, missing Parquet, corrupted video and provenance/identity mutations.

Capture contract fields are illustrated by `python/tests/capture_fixture.py`.
Each stream declares topic, ROS type, component, frame, timestamp source and
clock domain; cameras additionally declare calibration and canonical feature
identity. Each state/action channel declares the source stream, field/joint,
ordered name and explicit source/target units. All declared streams are required;
optional streams need a separate profile. Headerless messages require an explicit
configuration frame source and receipt-time semantics. The fixture's
`/fixture/*` topics are test-only, not proposed robot topics.

Equal timestamps (Proposed, 19 Nov 2026). A stream's time is its header stamp
(`timestamp_source: header`) or the bag receipt time (`bag`, required for
headerless topics such as `/cmd_vel`, ordered as received). A decreasing time
always rejects as a clock discontinuity. An equal time rejects unless the stream
declares `equal_timestamp_rule: keep_last`; then the last sample of each stamp in
bag order is kept and the dropped count per stream is written to the conversion
manifest (`episodes[].stream_timestamps`). Alignment to the dataset grid is
unchanged. Under simulation time the stamps are /clock values (1 ms in Gazebo
Baseline 1), so two messages can share one: measured in openamr-upperbody-sw run
44448676604, `/arm/joint_states` 122 equal header pairs in 53209 messages,
`/cmd_vel` 1288 equal receipt times in 2952. The rule is part of the reviewed
capture contract (streams are hashed); cameras keep strict refusal.

Empty header frames (Proposed, 19 Nov 2026). A header-stamped message whose
`frame_id` is empty (JointState, controller states) takes the stream's declared
`frame_id` when the stream sets `frame_id_source: configuration`; a non-empty
header frame must still equal the declared frame.

Proposed conversion rules (19 Nov 2026, none approved). A profile lists the
rules it relies on in `proposed_rules` (hashed with the capture contract) and the
caller enables each by name: `oa-convert-bag ... --enable-proposed RULE`. A
declared rule that is not enabled, or a declaration whose rule is not listed,
refuses; without declarations nothing changes. The conversion manifest records
`proposed_rules_enabled` and states that the dataset is development evidence.

| Rule | Declaration | Behaviour |
| --- | --- | --- |
| `episode_origin` | `episode_origin: first_complete_grid` | Grid times are multiples of 1/fps in the clock domain; the origin is the first grid time at or after the latest first sample of the required streams. Leading frames that select a sample (time or receipt) before it are dropped and counted (`alignment.episode_origin`); the recording interval covers every referenced timestamp. |
| `command_semantics` | `semantics` per action channel | Actions are commanded values (`controller_reference`, `held_gripper_goal`, `lift_stop_target`, `requested_velocity`), states measured, from disjoint streams. The sidecar states the relationship: action[t] is the latest request at or before t, observation[t] the measured samples nearest t. |
| `controller_reference` | `names_field: joint_names`, `field: reference.positions` | Arm commands read from `JointTrajectoryControllerState.reference` as recorded; no new publisher. |
| `vector_segments` | `vector_segments.state/action`: ordered `{stream, names}` | A vector from several streams. The single-source check stays for undeclared vectors; the C9 v1 entry describes the composed vector, its per-frame time is the earliest selected segment sample and its source frame ID names every segment sample. |
| `stop_index` | `source_unit: stop_index`, `stop_targets` | An integer stop index maps to its declared target (`L1000/L1175/L1350` to 0.0/0.175/0.350 m from the decisions register ARM-MOUNT and CONFIG-IDS); other indices refuse. |
| `range_tolerance` | `range_tolerance` per ranged channel | A value outside its range by at most the tolerance is kept unchanged (never clamped) and counted per channel (`alignment.range_tolerance_flags`). |
| `held_command` | stream `hold: {rule: until_next or while_zero, before_first}` | A command holds its last message beyond `max_skew_ns`: always (`until_next`) or only while every commanded value is zero (`while_zero`). `before_first` is the value before the first message, checked against the first measured state. Held streams do not bound the episode; held frames are counted. |
| `lift_positioning_from_command` | `phase_evidence.lift_positioning` | lift_positioning intervals from each lift command to arrival (or the next command). |
| `lift_phase_report` | `phase_evidence.on_missing_evidence: report` | Missing lift-phase evidence is written to the manifest (`lift_phase`, status NOT_VERIFIED) instead of refusing. A stowed-pose review object needs `status: reviewed` and an `approval_ref`; a placeholder never passes. |
| `reference_integrity` | `integrity`: canonical units, `action_convention`, `camera_sync_max_skew_ns`, `gripper` opening signs, `calibration_sources`, `robot_model` | Checks on the recorded messages that refuse with a named code: `UNITS_DEGREES`, `UNITS`, `UNITS_RANGE` (says when a value fits degrees, millimetres or a stop index), `LIFT_UNIT`, `GRIPPER_SIGN`, `TIMESTAMP_RECONCILE` (read = kept + dropped = the bag's metadata.yaml count, consecutive grid), `ACTION_CONVENTION` (action[t] is the latest command at or before t; a one-frame shift is named), `CAMERA_MISSING`, `CAMERA_SYNC`, `CALIBRATION_MISMATCH`, `TEMPLATE_HASH`. The sidecar takes the recorded camera_info and model hashes; `conversion.json` gains `reference` (configuration hashes, sidecar template, output file hashes) and each episode a `reference` report (bag file hashes, metadata counts, recording run and commits, calibration, NOT_AVAILABLE items, check results). |

`--enable-proposed proposed_capture_profile` (caller only) converts a profile listed
in `PROPOSED_CAPTURE_PROFILES` when its contract digest matches, with its bound
Proposed C9 component contract; the manifest records `profile_registered: false`.

Registration of the Baseline 1 profile (for the embodied-AI owner and the
software lead). The exact entry for the current contract digest is:

```python
APPROVED_CAPTURE_PROFILES = {
    "openamrobot-baseline1-gazebo-sim-oracle-v1": {
        "sha256": "aad2e9636cf2d06406199e568d5b69100139e1fc22b79240f44f72038f6ecbce",
        "approval_ref": "<owner approval reference>",
    },
}
```

with `"status": "accepted"` and the same `approval_ref` in the profile (neither
field is part of the digest). The profile carries its provenance: run id, run head
SHA, source commits, simulator and physics versions, model hash, seed, acceptance
profile `sim-oracle`, pose sources `ground_truth`. While its rules stay Proposed,
conversion still needs `--enable-proposed`; a rule decision changes the profile
and so its digest. Actual-data export also needs the C9 component contract
(interfaces #39) accepted.

Proposed canonical whole-body names/ranges live in interfaces PR #39. A lift
profile must bind that component artifact by exact SHA256; state/action mapping
must match it. Moving lift source samples (including samples between export-grid
frames) require `lift_positioning` interval coverage, measured stopped-base
odometry and a complete reviewed stowed-arm pose. The check is data validation,
not a safety interlock. It supplies neither a stowed pose nor a tolerance.
The baseline `park` pose cannot establish acceptance. Base training action must
be requested velocity; Nav2 goals or applied telemetry are rejected substitutes.

Not verified: actual robot/simulator topics, mixed-device clock calibration,
Gazebo recording, real Enactic sample conversion, full-body action approval,
physical calibration, hardware or production acceptance. Native host `/opt/ros` is absent. Docker Desktop was started during follow-up;
generated-model verification uses ROS Jazzy in an isolated container. Live Gazebo
recording remains unverified. Model source: current upperbody 2ca7392; the model
pins platform 131e500 even though current platform main is 713574f. No claim is
made that substituting current platform main preserves simulator compatibility.

Dependencies added explicitly: LeRobot 0.6.1 with dataset extra (Apache-2.0,
https://github.com/huggingface/lerobot/tree/7e241bd630a3719a56157a497ce5d08f244784f1),
rosbags 0.11.9 (Apache-2.0, https://gitlab.com/ternaris/rosbags). Native LeRobot's
PyAV/codec dependencies retain upstream licences; no binaries are vendored.
No new ROS node, topic, launch or control contract is represented as accepted.

## Ordered episode collections and the continuous synthetic training smoke

A collection is an application input manifest, not a second C9 schema. Example:

```json
{
  "collection_version": 1,
  "episodes": [
    {"bag": "episode-001/bag", "profile": "episode-001/profile.json", "sidecar_template": "episode-001/c9.json"},
    {"bag": "episode-002/bag", "profile": "episode-002/profile.json", "sidecar_template": "episode-002/c9.json"}
  ]
}
```

```bash
oa-convert-bag --collection episodes.json --output /data/converted-episodes
```

The selected order determines native episode indices; unique source episode IDs
are retained in C9. Task indices follow the upstream writer's first-occurrence
ordering. Each episode's sampling timestamps restart at its own origin; native
global indices and shared-video offsets are generated by the upstream writer.
No Parquet/video concatenation is implemented by this adapter. `--validate-only`
checks cross-episode compatibility without starting a writer.

The software evidence command below creates two distinct synthetic CDR bags,
converts them to native LeRobot, supplies explicitly synthetic QA fixtures, binds
an immutable snapshot, trains the visual C11 model, reloads its checkpoint and
runs held-out offline evaluation:

```bash
python python/tools/run_bag_training_smoke.py --output-dir .verification/bag-training --expected-head <full-clean-head-sha>
```

The QA fixture binding adds synthetic source/configuration/calibration/release
fixtures and modifies only C9 sidecars. It verifies native writer payload hashes
remain unchanged. Both the unbound converter report and the bound raw C10 report
are retained. Raw C10 stays NOT_VERIFIED/exit 2, and training is still blocked
without the explicit synthetic override. This demonstrates the continuous
**synthetic** bag-to-training path, with no simulation, robot, approved release,
rollout or physical acceptance claim. CI retains manifests and reports; checkpoint
bytes stay local and are explicitly excluded from the uploaded archive.

C10 and C11 now share integer-PTS video segment selection. ffprobe's rounded
decimal timestamp strings caused boundary frames at 30 Hz to leak between
episodes; rational video time bases and integer presentation ticks avoid that.
The old decimal comparison is restored only in an isolated mutation proof and
causes the expected regression failure. Source-sample validation also runs before
resampling, so invalid joint values or corrupt camera messages between export-grid
frames cannot disappear silently.

### Verify a reference dataset (Proposed)

`oa-verify-reference DATASET --bag BAG [--run-log LOG] [--require-clean-converter] [--expected-manifest-sha256 HEX]`

Use the published digest of `conversion.json` as `--expected-manifest-sha256`
when verifying a published release. Reference manifest v2 records per-source
selection and receipt times, stand-ins, observation span and frames containing
post-grid observations. The v2 dataset revision binds native files and their
source evidence, and retains the recording revision label separately. The
verifier still accepts v1. C9 identity remains in the
sidecar, and a reviewed C10 policy supplies independent native identity for
writer metadata without those identifiers.
The verifier recomputes the conversion from the bag with the profile, rules and sidecar template
recorded in `conversion.json` and refuses on the first difference:
`TAMPERED_OUTPUT` (a file differs from `reference.output_sha256`), `SOURCE_MISMATCH`
(bag files), `MANIFEST_MISMATCH` (an episode report), `SIDECAR_MISMATCH`,
`STATE_MISMATCH`, `ACTION_SHIFTED` / `ACTION_MISMATCH` (stored float32 actions against
the recomputed ones), `TIMESTAMP_MISMATCH`, `VIDEO_FRAMES` (decoded frame counts) and,
with `--run-log`, `ROBOT_MODEL` (the model hash must appear in the recording run log).
Video pixels are not compared with the bag. A PASS is development evidence only.
The test fixture `python/tests/fixtures/baseline1_slice` is a 5 s slice of run
44448676604 cut with `python/tools/cut_bag_slice.py` (bytes unchanged; provenance in
`baseline1_slice_provenance.json`); `python/tools/prove_reference_negative.py`
reverts each check in a source copy and requires its test to fail.
