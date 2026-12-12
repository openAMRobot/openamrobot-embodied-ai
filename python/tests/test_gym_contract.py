"""The contract a backend (AG02, later Isaac Lab) builds on. It may only grow, by fields with defaults; renaming or removing anything
here breaks every backend. If this test fails, the change needs the backend owners' agreement first (gym/README.md, "Backend contract")."""

import dataclasses
import inspect
from dataclasses import replace

import numpy as np
import pytest

from oa_embodied_ai.gym.conformance import check_backend
from oa_embodied_ai.gym.fake import FakeBackend
from oa_embodied_ai.gym.interfaces import Backend, BodyState, Contact, Observation, TaskState
from oa_embodied_ai.gym.rollout import run_episode
from oa_embodied_ai.gym.scenarios import Scenario, sample_scenarios
from oa_embodied_ai.gym.spec import PICK_LIFT
from oa_embodied_ai.gym.splits import TRAIN
from oa_embodied_ai.gym.task import load_task


def fields(cls):
    return {f.name: f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING for f in dataclasses.fields(cls)}


def test_backend_interface_is_pinned():
    members = {name for name in dir(Backend) if not name.startswith("_")}
    assert members >= {"reset", "step", "contacts", "contacts_since_last_step", "task_state", "describe", "close"}
    assert set(Backend.__annotations__) == {"layout", "cameras"}   # no task: a backend knows nothing about the task
    assert list(inspect.signature(Backend.reset).parameters) == ["self", "scenario"]
    assert list(inspect.signature(Backend.step).parameters) == ["self", "action"]


def test_data_types_are_pinned():
    # name -> required (no default). New fields must come with a default.
    assert fields(Scenario) == {"id": True, "split": True, "seed": True, "objects": True, "variant": False}
    assert fields(Observation) == {"images": True, "state": True, "time_s": True, "privileged": False, "instruction": False}
    assert fields(TaskState) == {"bodies": True, "at_reset": True}
    assert fields(BodyState) == {"pose": True, "lowest_z_m": True}
    assert fields(Contact) == {"body_a": True, "body_b": True}


def test_conformance_is_called_with_a_task():
    signature = inspect.signature(check_backend)
    assert signature.parameters["task"].kind is inspect.Parameter.KEYWORD_ONLY
    assert signature.parameters["task"].default is inspect.Parameter.empty
    assert check_backend(FakeBackend, task=load_task(PICK_LIFT)) == []


def test_a_task_is_loaded_by_name_and_has_an_instruction(tmp_path):
    task = load_task(PICK_LIFT)
    assert task.name == PICK_LIFT and task.instruction
    with pytest.raises(ValueError, match="no task"):
        load_task("no-such-task")
    other = tmp_path / "renamed"
    other.mkdir()
    (other / "task.yaml").write_text(f"name: {PICK_LIFT}\ninstruction: x\n")
    with pytest.raises(ValueError, match="not 'renamed'"):
        load_task("renamed", directory=tmp_path)


def test_the_policy_sees_the_instruction_and_the_backend_never_sets_it():
    task = replace(load_task(PICK_LIFT), max_episode_s=0.1)
    backend = FakeBackend(task=task)
    seen = []

    class Records:
        def reset(self, seed):
            pass

        def act(self, observation):
            seen.append(observation.instruction)
            return np.asarray(observation.state)

    full = []
    run_episode(backend, Records(), sample_scenarios(TRAIN, 1)[0], task, on_step=lambda o, a: full.append(o.instruction))
    assert seen and set(seen) == {task.instruction}
    assert set(full) == {""}   # what the backend returned, before the loop adds the instruction for the policy


def test_the_loaders_a_backend_uses_are_pinned():
    # A backend imports these from here and calls them with no arguments. Where their values come from may change; the import
    # paths, the fields and the keys may not.
    from oa_embodied_ai.gym.manifest import load_scene
    from oa_embodied_ai.gym.spec import Camera, CameraMap, Joint, JointLayout, load_camera_map, load_joint_layout

    assert fields(Joint) == {"name": True, "sim_joint": True, "sim_actuator": True, "sign": True, "lower": True, "upper": True}
    assert fields(JointLayout) == {"profile": True, "rate_hz": True, "joints": True, "source": False, "stand_in": False}
    assert fields(Camera) == {"key": True, "sim_name": True, "width": True, "height": True, "fovy_deg": True,
                              "calibration_source": True}
    assert fields(CameraMap) == {"cameras": True, "source": False, "stand_in": False}

    layout = load_joint_layout()
    assert isinstance(layout, JointLayout) and layout.dim == 16
    for member in ("dim", "names", "dimensions", "lower", "upper", "signs", "to_sim", "to_canonical", "clip"):
        assert hasattr(layout, member), member
    cameras = load_camera_map()
    assert isinstance(cameras, CameraMap) and len(cameras.cameras) == 4
    for member in ("observation_key", "shape", "intrinsics"):
        assert hasattr(cameras.cameras[0], member), member
    assert hasattr(cameras, "keys") and hasattr(cameras, "by_key")

    scene = load_scene()
    assert {"scene_file", "robot_file", "mujoco_version", "model_sha256", "expansion_sha256"} <= set(scene)
