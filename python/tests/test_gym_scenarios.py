"""AG00 scenarios: deterministic sampling, disjoint splits, and scenario files that don't change."""

import json
import os
import pathlib
import subprocess
import sys
from dataclasses import replace

import pytest

from oa_embodied_ai.gym import scenarios as sc
from oa_embodied_ai.gym import splits as s
from oa_embodied_ai.gym.manifest import build_manifest, load_scene
from oa_embodied_ai.gym.spec import PICK_LIFT, load_camera_map, load_joint_layout
from oa_embodied_ai.gym.task import load_task

from oa_embodied_ai.gym.spec import RobotModelMissing
from _robot import robot_missing

try:
    CFG = sc.load_sampler()
except RobotModelMissing as missing:
    robot_missing(str(missing), module=True)


def test_a_scenario_depends_only_on_its_split_and_index():
    assert sc.sample_scenarios(s.TRAIN, 10) == sc.sample_scenarios(s.TRAIN, 10)
    assert sc.sample_scenarios(s.VAL, 3, CFG, start=5) == sc.sample_scenarios(s.VAL, 8, CFG)[5:]


def test_train_val_and_test_scenarios_never_overlap():
    everything = [x for split in s.SPLITS for x in sc.sample_scenarios(split, 300)]
    assert len({x.id for x in everything}) == len({x.seed for x in everything}) == len({x.objects[CFG.body] for x in everything}) == 900


def test_poses_stay_inside_the_configured_region():
    for scenario in sc.sample_scenarios(s.TRAIN, 300):
        x, y, z = (a - b for a, b in zip(scenario.objects[CFG.body], CFG.nominal_position))
        assert CFG.x_offset[0] - 1e-8 <= x <= CFG.x_offset[1] + 1e-8
        assert CFG.y_offset[0] - 1e-8 <= y <= CFG.y_offset[1] + 1e-8
        assert z == 0.0


def test_scenario_rejects_a_wrong_split_or_pose():
    good = sc.sample_scenarios(s.TRAIN, 1)[0]
    pose = good.objects[CFG.body]
    for change in (dict(split=s.TEST), dict(objects={}), dict(objects={CFG.body: (0.0,) * 7}), dict(objects={CFG.body: pose[:6]})):
        with pytest.raises(ValueError):
            replace(good, **change)


def test_scenario_file_round_trip_hash_and_no_overwrite(tmp_path):
    rows = sc.sample_scenarios(s.VAL, 3)
    path = sc.write_scenarios("pick", rows, CFG, version=1, directory=tmp_path)
    assert path.name == "pick-val-v1.json"
    loaded = sc.load_scenarios(path)
    assert list(loaded.scenarios) == rows and loaded.by_id("val-00002") == rows[2]
    with pytest.raises(FileExistsError):
        sc.write_scenarios("pick", rows, CFG, version=1, directory=tmp_path)

    data = json.loads(path.read_text())
    path.write_text(json.dumps(data, indent=4))             # layout only: same content, same hash
    assert sc.load_scenarios(path).sha256 == loaded.sha256
    data["scenarios"][0]["object_pose"][0] += 0.001
    path.write_text(json.dumps(data))
    assert sc.load_scenarios(path).sha256 != loaded.sha256


@pytest.mark.parametrize("split, count", [(s.TRAIN, 1500), (s.VAL, 50), (s.TEST, 100)])
def test_the_shipped_scenario_files_load(split, count):
    shipped = sc.load_scenarios(sc.scenario_path(load_task(PICK_LIFT).name, split))
    assert shipped.split == split and len(shipped.scenarios) == count


def test_sets_from_version_3_hold_several_objects(tmp_path):
    good = sc.sample_scenarios(s.VAL, 2)
    tote = (0.75, 0.16, 0.85, 1.0, 0.0, 0.0, 0.0)
    rows = [replace(x, objects={**x.objects, "tote": tote}) for x in good]
    path = sc.write_scenarios("pick", rows, CFG, version=sc.OBJECTS_FROM_VERSION, directory=tmp_path, scene=load_scene())
    data = json.loads(path.read_text())
    assert "object_pose" not in data["scenarios"][0] and data["sampler"]["body"] == CFG.body
    loaded = sc.load_scenarios(path)
    assert list(loaded.scenarios) == rows and loaded.scenarios[0].objects["tote"] == tote
    with pytest.raises(ValueError):   # an older set holds only the product, as object_pose
        sc.write_scenarios("pick", rows, CFG, version=sc.OBJECTS_FROM_VERSION - 1, directory=tmp_path)


def test_shipped_v2_sets_keep_their_hash():
    """The 8 Dec manifests record these. Loading v2 files into `objects` must not change them."""
    expected = {s.TRAIN: "3e9da631cf397ce8768d572720cbb35c76e43323af6f450305ded9a74af82f3d",
                s.VAL: "82c178068d8f503b1aea5b9bc295b66e3b65c8b99a7b07cae298f37b056e5679",
                s.TEST: "dace238eadaeb159f7450a22b01bd2ea58c77023f05454ed5f8e3eb7867c07af"}
    for split, sha in expected.items():
        loaded = sc.load_scenarios(sc.scenario_path(load_task(PICK_LIFT).name, split, version=2))
        assert loaded.sha256 == sha and all(set(x.objects) == {sc.V2_OBJECT_BODY} for x in loaded.scenarios)


D12_TEST = "b8c5f915eb20ecff43ba603e0c1a7254fe7c7ec892623c0a5b327c94d16e36c8"   # content hash of test-v3, posted on #24 before any run


def test_the_d12_test_set_shares_no_seed_with_train_val_or_s14():
    """test-v3 is the D12 retest: test scenarios 100 to 199, after test-v2 (0 to 99), which S14 ran on."""
    task = load_task(PICK_LIFT)
    d12 = sc.load_scenarios(sc.scenario_path(task.name, s.TEST, version=3), scene=load_scene(task.scene))
    assert d12.sha256 == D12_TEST and len(d12.scenarios) == 100
    assert [x.id for x in d12.scenarios] == [f"test-{i:05d}" for i in range(100, 200)]
    assert [x.seed for x in d12.scenarios] == s.seeds(s.TEST, 100, start=100)
    for split in (s.TRAIN, s.VAL, s.TEST):
        older = sc.load_scenarios(sc.scenario_path(task.name, split, version=2))
        assert not {x.seed for x in d12.scenarios} & {x.seed for x in older.scenarios}


def test_write_scenarios_makes_the_d12_test_set_again(tmp_path):
    """The committed tool, run with the command in its docstring, writes the same set: the file comes from committed code."""
    root = pathlib.Path(__file__).resolve().parents[1]
    done = subprocess.run([sys.executable, "tools/write_scenarios.py", "--split", "test", "--count", "100", "--start", "100",
                           "--version", "3", "--out", str(tmp_path)], cwd=root, env={**os.environ, "PYTHONPATH": str(root)},
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert sc.load_scenarios(tmp_path / "grocery-pick-lift-test-v3.json").sha256 == D12_TEST


def test_from_v3_a_scenario_file_records_its_scene_and_runs_only_there(tmp_path):
    scene, rows = load_scene(), sc.sample_scenarios(s.VAL, 2)
    with pytest.raises(ValueError, match="record their scene"):
        sc.write_scenarios("pick", rows, CFG, version=sc.SCENE_FROM_VERSION, directory=tmp_path)
    path = sc.write_scenarios("pick", rows, CFG, version=sc.SCENE_FROM_VERSION, directory=tmp_path, scene=scene)
    made = sc.load_scenarios(path, scene=scene)
    assert made.scene == {"name": "grocery", "robot": "bp000", "model_sha256": scene["model_sha256"]}
    assert sc.scene_label(made, scene) == ""
    moved = dict(scene, model_sha256="0" * 64)   # the scene was rebuilt or replaced
    with pytest.raises(ValueError, match="were made in scene"):
        sc.load_scenarios(path, scene=moved)
    with pytest.raises(ValueError, match="were made in scene"):
        build_manifest(moved, load_joint_layout(), load_camera_map(), load_task(PICK_LIFT), scenario_sets=[made])


def test_v2_files_do_not_record_their_scene_and_the_manifest_says_so():
    scene = load_scene()
    shipped = sc.load_scenarios(sc.scenario_path(PICK_LIFT, s.TEST), scene=scene)   # accepted: nothing to compare
    assert shipped.scene is None
    manifest = build_manifest(scene, load_joint_layout(), load_camera_map(), load_task(PICK_LIFT), scenario_sets=[shipped])
    assert manifest["scenarios"][0]["scene"] == "not recorded"
    assert any("does not record its scene" in label for label in manifest["stand_ins"])
