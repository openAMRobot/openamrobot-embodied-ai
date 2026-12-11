"""The temporary MuJoCo backend on the pinned scene. Skipped without MuJoCo or without the built scene."""

from dataclasses import replace

import numpy as np
import pytest

from _robot import robot_missing

try:
    import mujoco  # noqa: F401
except ImportError:
    robot_missing("MuJoCo is not installed", module=True)

from oa_embodied_ai.gym.spec import PICK_LIFT
from oa_embodied_ai.gym.task import load_task
from oa_embodied_ai.gym.backends.mujoco_temp import TempMujocoBackend, _checked_scene_hash, scene_path  # noqa: E402
from oa_embodied_ai.gym.conformance import check_backend  # noqa: E402
from oa_embodied_ai.gym.interfaces import SimulationError  # noqa: E402
from oa_embodied_ai.gym.manifest import accepted_model_hashes, load_scene  # noqa: E402
from oa_embodied_ai.gym.scenarios import sample_scenarios  # noqa: E402
from oa_embodied_ai.gym.spec import load_camera_map, load_joint_layout  # noqa: E402
from oa_embodied_ai.gym.splits import TRAIN, VAL  # noqa: E402

from oa_embodied_ai.gym.spec import RobotModelMissing  # noqa: E402

try:
    SCENE = scene_path()
except RobotModelMissing as missing:
    robot_missing(str(missing), module=True)
if not SCENE.is_file():
    robot_missing(f"scene not built: {SCENE}", module=True)


def small_cameras():
    cameras = load_camera_map()
    return replace(cameras, cameras=tuple(replace(c, width=64, height=48) for c in cameras.cameras))


def test_conforms_on_two_scenarios():
    scenarios = sample_scenarios(TRAIN, 1) + sample_scenarios(VAL, 1)
    assert check_backend(lambda: TempMujocoBackend(cameras=small_cameras()), task=load_task(PICK_LIFT), scenarios=scenarios) == []


def test_camera_extrinsics_use_the_ros_optical_frame():
    # +z of the ROS optical frame is where the camera looks: the base and head cameras look forward (+x of the root body), the head
    # camera tilted down (ub docs: 25 degrees). A MuJoCo frame left unturned would point backwards.
    import mujoco
    backend = TempMujocoBackend(cameras=small_cameras())
    backend.reset(sample_scenarios(TRAIN, 1)[0])
    extrinsics = backend.describe()["camera_extrinsics"]
    backend.close()
    def forward(key):
        matrix = np.zeros(9)
        mujoco.mju_quat2Mat(matrix, np.array(extrinsics[key]["quaternion"]))
        return matrix.reshape(3, 3)[:, 2]
    assert forward("base_camera")[0] > 0.9
    head = forward("head_camera")
    assert head[0] > 0.8 and head[2] < -0.3


def test_describes_the_simulator_for_the_manifest():
    info = TempMujocoBackend(cameras=small_cameras()).describe()
    assert (info["nq"], info["nv"]) == (50, 47) and info["version"] and info["model_sha256"] in accepted_model_hashes(load_scene())
    assert info["stand_in"] is True and "temporary" in info["stand_in_reason"]
    assert (info["expansion_sha256"], info["upperbody_sw"]["commit"]) == (load_scene()["expansion_sha256"], load_scene()["commit"])
    assert info["keyframe"] == load_task(PICK_LIFT).start_keyframe == "L1000_home"
    assert set(info["camera_extrinsics"]) == set(load_camera_map().keys)
    assert all(len(e["position"]) == 3 and len(e["quaternion"]) == 4 and e["parent_body"] == "base_footprint"
               for e in info["camera_extrinsics"].values())


def test_refuses_another_mujoco_version(monkeypatch):
    monkeypatch.setattr("mujoco.__version__", "4.1.0")
    with pytest.raises(RuntimeError, match="pins 4.0.1"):
        TempMujocoBackend(cameras=small_cameras())


def test_refuses_a_layout_that_differs_from_the_model():
    layout = load_joint_layout()
    wrong = replace(layout, joints=(replace(layout.joints[0], upper=1.0),) + layout.joints[1:])
    with pytest.raises(ValueError, match="openarm_left_joint1"):
        TempMujocoBackend(layout=wrong, cameras=small_cameras())


def test_refuses_an_edited_scene(tmp_path):
    scene, robot = scene_path(), scene_path().parent / "openamrobot_bp000.xml"
    (tmp_path / robot.name).write_bytes(robot.read_bytes())
    (tmp_path / scene.name).write_bytes(scene.read_bytes() + b"<!-- a comment changes nothing -->")
    assert _checked_scene_hash(tmp_path / scene.name, load_scene()) in accepted_model_hashes(load_scene())
    (tmp_path / robot.name).write_text(robot.read_text().replace('gravity="0 0 -9.81"', 'gravity="0 0 -1"'))
    with pytest.raises(ValueError, match="differs from the pinned one"):
        _checked_scene_hash(tmp_path / scene.name, load_scene())


def test_a_diverged_simulation_ends_the_episode_and_the_next_reset_recovers(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)   # MuJoCo writes MUJOCO_LOG.TXT to the working directory
    backend = TempMujocoBackend(cameras=small_cameras())
    scenario = sample_scenarios(TRAIN, 1)[0]
    hold = backend.layout.clip(backend.reset(scenario).state)
    backend.data.qvel[:] = 1e12
    with pytest.raises(SimulationError):
        backend.step(hold)
    backend.reset(scenario)
    backend.step(hold)
    backend.close()
