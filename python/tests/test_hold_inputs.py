"""The hold test's actor (tools/hold_inputs.py): which inputs it holds, and that it changes nothing else. No robot, no torch."""

import importlib

import numpy as np
import pytest

hold = importlib.import_module("tools.hold_inputs")


class Recording:
    """An actor that keeps the frames it is given."""

    settings = {"checkpoint_sha256": "a" * 64}
    camera_keys = ("observation.images.head",)

    def __init__(self):
        self.frames, self.seeds = [], []

    def reset(self, seed=0):
        self.seeds.append(seed)

    def act(self, frame):
        self.frames.append(frame)
        return np.arange(16, dtype=np.float64)


def test_holds_the_right_arm_by_its_c9_names():
    assert hold.RIGHT_ARM == tuple(range(8, 16))
    names = [hold.C9_JOINTS[i][1] for i in hold.RIGHT_ARM]
    assert names == [*(f"right_joint_{i}.pos" for i in range(1, 8)), "right_gripper.pos"]


def test_the_actor_sees_the_held_values_and_nothing_else_changes():
    inner = Recording()
    values = np.linspace(-5.0, 5.0, 8)
    actor = hold.HeldInputs(inner, hold.RIGHT_ARM, values)
    state = np.arange(100, 116, dtype=np.float32)
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    frame = {hold.STATE: state, "observation.images.head": image}
    actor.reset(7)
    action = actor.act(frame)
    seen = inner.frames[0]
    assert np.array_equal(seen[hold.STATE][:8], state[:8])
    assert np.allclose(seen[hold.STATE][8:], values.astype(np.float32))
    assert seen["observation.images.head"] is image
    assert np.array_equal(frame[hold.STATE], np.arange(100, 116, dtype=np.float32))   # the caller's frame is not edited
    assert np.array_equal(action, np.arange(16)) and inner.seeds == [7]
    assert actor.camera_keys == inner.camera_keys
    assert actor.settings["checkpoint_sha256"] == "a" * 64
    assert list(actor.settings["held_state_inputs"]) == [hold.C9_JOINTS[i][1] for i in hold.RIGHT_ARM]


def test_refuses_indices_and_values_of_different_lengths():
    with pytest.raises(ValueError):
        hold.HeldInputs(Recording(), hold.RIGHT_ARM, [0.0] * 7)
