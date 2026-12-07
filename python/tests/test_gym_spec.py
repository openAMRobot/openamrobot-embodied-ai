"""AG00 specs: joint layout and camera map."""

from dataclasses import replace

import numpy as np
import pytest

from oa_embodied_ai.gym.spec import (
    C9_CAMERA_KEYS,
    CameraMap,
    JointLayout,
    ObservationSpec,
    camera_map_problems,
    load_camera_map,
    load_joint_layout,
)

# Profile A, the 16-channel C9 adapter (PR #5, docs/c10/robot-profile-compatibility-v1.md).
PROFILE_A = [f"left_joint_{i}.pos" for i in range(1, 8)] + ["left_gripper.pos"] + \
            [f"right_joint_{i}.pos" for i in range(1, 8)] + ["right_gripper.pos"]


def test_layout_matches_the_16_channel_profile_order():
    layout = load_joint_layout()
    assert layout.dim == 16
    assert list(layout.dimensions) == PROFILE_A


def test_grippers_are_closed_at_zero_and_open_at_their_own_far_limit():
    """09_VIRTUAL_AI_GYM.md, section 6: +0.7854 rad left, -0.7854 rad right, the same in simulation and on the robot."""
    layout = load_joint_layout()
    left, right = layout.names.index("left_gripper"), layout.names.index("right_gripper")
    assert (layout.lower[left], layout.upper[left]) == (0.0, 0.7854)
    assert (layout.lower[right], layout.upper[right]) == (-0.7854, 0.0)
    assert layout.joints[left].sign == layout.joints[right].sign == 1


def test_a_joint_sign_is_applied_in_both_directions():
    layout = load_joint_layout()
    mirrored = replace(layout, joints=(replace(layout.joints[0], sign=-1),) + layout.joints[1:])
    sim = np.full(16, 0.1)
    assert mirrored.to_canonical(sim)[0] == -0.1 and mirrored.to_canonical(sim)[1] == 0.1
    assert np.allclose(mirrored.to_sim(mirrored.to_canonical(sim)), sim)


def test_clip_keeps_actions_inside_limits():
    layout = load_joint_layout()
    clipped = layout.clip(np.full(16, 10.0))
    assert np.all(clipped <= layout.upper) and np.allclose(clipped, layout.upper)


def test_layout_rejects_bad_definitions():
    layout = load_joint_layout()
    with pytest.raises(ValueError):
        JointLayout("x", 30, layout.joints + (layout.joints[0],))
    with pytest.raises(ValueError):
        JointLayout("x", 30, (replace(layout.joints[0], sign=2),))
    with pytest.raises(ValueError):
        JointLayout("x", 30, (replace(layout.joints[0], lower=1.0, upper=0.0),))
    with pytest.raises(ValueError):
        layout.to_canonical(np.zeros(15))


def test_camera_map_is_c9_keys_in_trainer_order():
    cameras = load_camera_map()
    assert cameras.keys == C9_CAMERA_KEYS
    assert [c.observation_key for c in cameras.cameras] == [
        "observation.images.head", "observation.images.base",
        "observation.images.camera_wrist_left", "observation.images.camera_wrist_right"]
    assert not cameras.calibrated  # stand-in until real calibration


def test_camera_map_catches_missing_renamed_reordered_and_swapped_cameras():
    cams = load_camera_map().cameras
    assert camera_map_problems(cams) == []
    assert camera_map_problems(cams[:3])                                                # missing
    assert camera_map_problems((replace(cams[0], key="head_carriage"),) + cams[1:])     # renamed
    assert camera_map_problems((cams[1], cams[0]) + cams[2:])                           # reordered
    swapped = cams[:2] + (replace(cams[2], sim_name=cams[3].sim_name), replace(cams[3], sim_name=cams[2].sim_name))
    assert any("swapped" in p for p in camera_map_problems(swapped))                    # left/right wrist swapped
    assert camera_map_problems(cams[:3] + (replace(cams[3], sim_name=cams[0].sim_name),))  # duplicate simulator name
    with pytest.raises(ValueError):
        CameraMap(swapped)


def test_observation_spec_catches_wrong_images_and_state():
    layout, cameras = load_joint_layout(), load_camera_map()
    spec = ObservationSpec(layout, cameras)
    images = {c.observation_key: np.zeros(c.shape, dtype=np.uint8) for c in cameras.cameras}
    assert spec.problems(images, np.zeros(16)) == []
    reordered = dict(reversed(list(images.items())))
    assert spec.problems(reordered, np.zeros(16))
    wrong_shape = dict(images, **{"observation.images.head": np.zeros((4, 4, 3), dtype=np.uint8)})
    assert spec.problems(wrong_shape, np.zeros(16))
    wrong_dtype = dict(images, **{"observation.images.base": np.zeros(cameras.cameras[1].shape, dtype=np.float32)})
    assert spec.problems(wrong_dtype, np.zeros(16))
    assert spec.problems(images, np.zeros(19))
    assert spec.problems(images, np.full(16, np.nan))
