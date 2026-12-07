"""AG00 scenarios: deterministic sampling, disjoint splits, and scenario files that don't change."""

import json
from dataclasses import replace

import pytest

from oa_embodied_ai.gym import scenarios as sc
from oa_embodied_ai.gym import splits as s
from oa_embodied_ai.gym.task import load_task

CFG = sc.load_sampler()


def test_a_scenario_depends_only_on_its_split_and_index():
    assert sc.sample_scenarios(s.TRAIN, 10) == sc.sample_scenarios(s.TRAIN, 10)
    assert sc.sample_scenarios(s.VAL, 3, CFG, start=5) == sc.sample_scenarios(s.VAL, 8, CFG)[5:]


def test_train_val_and_test_scenarios_never_overlap():
    everything = [x for split in s.SPLITS for x in sc.sample_scenarios(split, 300)]
    assert len({x.id for x in everything}) == len({x.seed for x in everything}) == len({x.object_pose for x in everything}) == 900


def test_poses_stay_inside_the_configured_region():
    for scenario in sc.sample_scenarios(s.TRAIN, 300):
        x, y, z = (a - b for a, b in zip(scenario.object_pose, CFG.nominal_position))
        assert CFG.x_offset[0] - 1e-8 <= x <= CFG.x_offset[1] + 1e-8
        assert CFG.y_offset[0] - 1e-8 <= y <= CFG.y_offset[1] + 1e-8
        assert z == 0.0


def test_scenario_rejects_a_wrong_split_or_pose():
    good = sc.sample_scenarios(s.TRAIN, 1)[0]
    for change in (dict(split=s.TEST), dict(object_pose=(0.0,) * 7), dict(object_pose=good.object_pose[:6])):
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
    shipped = sc.load_scenarios(sc.scenario_path(load_task().name, split))
    assert shipped.split == split and len(shipped.scenarios) == count
