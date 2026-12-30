"""Where every config value comes from: robot and scene facts are read from the pinned robot and scene (listed in `reads`), our
choices state their basis (`choices`), and the task holds rules in roles, no body names."""

import pytest

from oa_embodied_ai.gym.manifest import load_scene
from oa_embodied_ai.gym.spec import (PICK_LIFT, ROBOT_READS, SCENE_READS, SCENES_DIR, choice, load_camera_map, load_joint_layout,
                                     load_robot_bodies, load_scene_bodies, load_yaml, robot_dir, task_config_path)
from oa_embodied_ai.gym.task import load_task, role_bodies


def test_reads_list_exactly_the_facts_the_loaders_read_and_name_a_source_file_of_the_pin():
    robot = load_yaml(robot_dir("bp000") / "robot.yaml")
    scene = load_yaml(SCENES_DIR / "grocery.yaml")
    assert tuple(robot["reads"]) == ROBOT_READS
    assert tuple(scene["reads"]) == SCENE_READS
    for pin, reads in ((robot, robot["reads"]), (scene, scene["reads"])):
        for fact, entry in reads.items():
            assert entry["from"] in pin and entry["rule"], fact


def test_every_choice_states_its_basis():
    for path in (robot_dir("bp000") / "robot.yaml", SCENES_DIR / "grocery.yaml", task_config_path(PICK_LIFT)):
        pin = load_yaml(path)
        for key in pin["choices"]:
            choice(pin, key)   # raises without a basis
    with pytest.raises(ValueError, match="no owner"):
        choice({"choices": {"x": {"value": 1, "basis": "b"}}}, "x")
    with pytest.raises(ValueError, match="no basis"):
        choice({"choices": {"x": {"value": 1, "owner": "o"}}}, "x")


def test_the_spaces_are_ag02s_choices_and_a_backend_can_pass_its_own():
    # Gym spec: AG02 writes down the observation and action spaces. robot.yaml holds defaults; a backend passes its own.
    robot = load_yaml(robot_dir("bp000") / "robot.yaml")
    assert {k for k, v in robot["choices"].items() if v["owner"] == "AG02"} == {"policy_controllers", "action_rate_hz", "image"}
    default = load_joint_layout()
    passed = load_joint_layout(rate_hz=30, policy_controllers=robot["choices"]["policy_controllers"]["value"])
    assert (passed.joints, passed.rate_hz) == (default.joints, default.rate_hz)   # passing the defaults changes no value
    assert "(default, robot.yaml; owner AG02)" in default.source
    own = load_joint_layout(rate_hz=15, policy_controllers=["left_arm_controller", "right_arm_controller"])
    assert (own.rate_hz, own.dim) == (15, 14) and "finger" not in " ".join(own.names)
    assert own.joints == tuple(j for j in default.joints if "finger" not in j.name)   # the facts do not change with the choice
    assert "action_rate_hz 15 (passed by the caller)" in own.source
    with pytest.raises(ValueError, match="not in the controller file"):
        load_joint_layout(policy_controllers=["no_such_controller"])
    small = load_camera_map(width=64, height=48)
    assert {c.shape for c in small.cameras} == {(48, 64, 3)} and "passed by the caller" in small.source
    assert [c.fovy_deg for c in small.cameras] == [c.fovy_deg for c in load_camera_map().cameras]
    with pytest.raises(ValueError, match="both width and height"):
        load_camera_map(width=64)


def test_the_task_names_no_body_and_its_roles_bind_to_the_scene_and_robot():
    text = task_config_path(PICK_LIFT).read_text()
    scene = load_scene()
    robot, bodies = load_robot_bodies(), load_scene_bodies(scene)
    for body in (bodies.product, *bodies.environment, *robot.fingers["left"], *robot.fingers["right"]):
        assert body == bodies.world or body not in text, body   # `world` is also the role's name
    task = load_task(PICK_LIFT)
    assert (task.object_body, task.left_fingers, task.right_fingers) == (bodies.product, robot.fingers["left"], robot.fingers["right"])
    assert task.collisions.environment == bodies.environment
    roles = role_bodies(robot, bodies, ["*wheel_link"])
    assert set(roles) == {"product", "world", "environment", "fingers", "left_fingers", "right_fingers", "floor_contacts"}


def test_an_unknown_role_is_refused(tmp_path):
    folder = tmp_path / "bad"
    folder.mkdir()
    text = task_config_path(PICK_LIFT).read_text().replace(f"name: {PICK_LIFT}", "name: bad")
    (folder / "task.yaml").write_text(text.replace("[fingers, product]", "[fingers, tote]"))
    with pytest.raises(ValueError, match="unknown role 'tote'"):
        load_task("bad", tmp_path)


def test_every_number_in_the_config_is_a_choice_with_a_basis_or_from_a_stated_source():
    """No exemptions: a number anywhere in a config file must sit under `choices` (owner and basis, checked above), in a file
    specified by a named `source` (the gate, from the Gym spec), or be a pin's own identifier (schema_version, a patch's PR number)."""
    def numbers(value, path=()):
        if isinstance(value, bool):
            return
        if isinstance(value, (int, float)):
            yield path
        elif isinstance(value, dict):
            for key, item in value.items():
                yield from numbers(item, (*path, key))
        elif isinstance(value, list):
            for index, item in enumerate(value):
                yield from numbers(item, (*path, index))
    from oa_embodied_ai.gym.spec import CONFIG_DIR
    unexplained = []
    for path in sorted(CONFIG_DIR.rglob("*.yaml")):
        data = load_yaml(path)
        for where in numbers(data):
            if where[0] in ("choices", "schema_version") or data.get("status") == "specified" and "source" in data or where[:1] == ("patches",) and where[-1] == "pr":
                continue
            unexplained.append(f"{path.relative_to(CONFIG_DIR)}: {'.'.join(map(str, where))}")
    assert unexplained == []


def test_the_scenario_files_hold_the_chosen_counts():
    from oa_embodied_ai.gym.scenarios import load_scenarios, scenario_path
    counts = choice(load_yaml(task_config_path(PICK_LIFT)), "scenario_counts")
    assert {split: len(load_scenarios(scenario_path(PICK_LIFT, split)).scenarios) for split in counts} == counts
