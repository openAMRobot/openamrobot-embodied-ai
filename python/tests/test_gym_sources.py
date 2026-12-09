"""Where every config value comes from: robot and scene facts are read from the pinned robot and scene (listed in `reads`), our
choices state their basis (`choices`), and the task holds rules in roles, no body names."""

import pytest

from oa_embodied_ai.gym.manifest import load_scene
from oa_embodied_ai.gym.spec import (PICK_LIFT, ROBOT_READS, SCENE_READS, SCENES_DIR, choice, load_robot_bodies, load_scene_bodies,
                                     load_yaml, robot_dir, task_config_path)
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
    with pytest.raises(ValueError, match="no basis"):
        choice({"choices": {"x": {"value": 1}}}, "x")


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
