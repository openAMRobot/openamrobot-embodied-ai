"""An in-memory backend with no simulator, for tests of everything above the Backend seam.

Physics is a toy: each joint moves a fixed fraction of the way to its target every step. The right hand "reaches" the object when
openarm_right_joint4 is past REACH_RAD, its fingers touch the object when the right gripper is then within CLOSED_RAD of closed, and the object
rises off the tote while a hand grasps it and openarm_right_joint2 is past LIFT_RAD. The left arm hits the shelf when openarm_left_joint1 is below
SHELF_RAD. Each hand moves along x with the sum of its arm's joints. Each camera image is filled with its own value, and a wrist image
also changes with its hand, so a swapped camera is visible in the images.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List, Optional

import numpy as np

from oa_embodied_ai.gym.interfaces import BodyState, Contact, Observation, TaskState
from oa_embodied_ai.gym.scenarios import Scenario
from oa_embodied_ai.gym.spec import PICK_LIFT, CameraMap, JointLayout, load_camera_map, load_joint_layout
from oa_embodied_ai.gym.task import TaskSpec, load_task

# Toy values of the fake's own physics, not of any robot or scene: any values that make the toy reach, grasp, lift and hit the
# shelf at distinct joint positions would do.
REACH_RAD = 1.0
CLOSED_RAD = 0.1
LIFT_RAD = 1.0
LIFT_M = 0.05
SHELF_RAD = -1.0
GAIN = 0.5


class FakeBackend:
    def __init__(self, layout: Optional[JointLayout] = None, cameras: Optional[CameraMap] = None,
                 task: Optional[TaskSpec] = None, image_size: tuple = (8, 8)) -> None:
        self.layout = layout or load_joint_layout()
        cameras = cameras or load_camera_map()
        height, width = image_size  # small images keep tests fast; the camera map says so, so the spec still matches
        self.cameras = CameraMap(tuple(replace(c, width=width, height=height) for c in cameras.cameras),
                                 source=cameras.source, stand_in=cameras.stand_in)
        self.task = task or load_task(PICK_LIFT)   # the toy physics is grasp and lift only
        self._index = {name: i for i, name in enumerate(self.layout.names)}
        self._state = np.zeros(self.layout.dim)
        self._time = 0.0
        self._scenario: Optional[Scenario] = None

    # Backend interface
    def reset(self, scenario: Scenario) -> Observation:
        self._scenario = scenario
        self._state = self.layout.clip(np.zeros(self.layout.dim))
        self._state[self._index["openarm_right_finger_joint1"]] = self.layout.lower[self._index["openarm_right_finger_joint1"]]  # open
        self._time = 0.0
        return self._observe()

    def step(self, action: np.ndarray) -> Observation:
        if self._scenario is None:
            raise RuntimeError("step() before reset()")
        target = self.layout.clip(action)
        self._state = self._state + GAIN * (target - self._state)
        self._time += 1.0 / self.layout.rate_hz
        return self._observe()

    def contacts(self) -> List[Contact]:
        found = [Contact(finger, self.task.object_body) for finger in self.task.right_fingers] if self._grasped() else []
        if not self._lifted():
            found.append(Contact(self.task.object_body, self.task.collisions.environment[0]))   # resting on the environment
        if self._joint("openarm_left_joint1") < SHELF_RAD:
            found.append(Contact("openarm_left_link4", "world"))
        return found

    def contacts_since_last_step(self) -> List[Contact]:
        """The toy physics has no physics steps between control steps, so this is contacts()."""
        return self.contacts()

    def task_state(self) -> TaskState:
        start = self._scenario.objects[self.task.object_body]
        at_reset = {self.task.object_body: BodyState(pose=tuple(start), lowest_z_m=float(start[2]))}
        now = self._object_pose()
        return TaskState(bodies={self.task.object_body: BodyState(pose=tuple(float(v) for v in now), lowest_z_m=float(now[2]))},
                         at_reset=at_reset)

    def describe(self) -> Dict[str, Any]:
        """The required facts, taken from the pin: the fake loads no model."""
        from oa_embodied_ai.gym.manifest import load_scene
        scene = load_scene(self.task.scene)
        return {"stand_in": True, "stand_in_reason": "in-memory test backend, no simulator", "keyframe": self.task.start_keyframe,
                "expansion_sha256": scene["expansion_sha256"], "model_sha256": scene["model_sha256"],
                "upperbody_sw": {"repository": scene["repository"], "commit": scene["commit"],
                                 "patches": [p["commit"] for p in scene.get("patches") or []]}}

    def close(self) -> None:
        pass

    # helpers
    def _joint(self, name: str) -> float:
        return float(self._state[self._index[name]])

    def _grasped(self) -> bool:
        return self._joint("openarm_right_joint4") > REACH_RAD and abs(self._joint("openarm_right_finger_joint1")) < CLOSED_RAD

    def _lifted(self) -> bool:
        return self._grasped() and self._joint("openarm_right_joint2") > LIFT_RAD

    def _hand_x(self, side: str) -> float:
        return 0.2 * sum(self._joint(f"openarm_{side}_joint{k}") for k in range(1, 8))

    def _object_pose(self) -> np.ndarray:
        pose = np.array(self._scenario.objects[self.task.object_body], dtype=np.float64)
        if self._lifted():
            pose[2] += LIFT_M
        return pose

    def _observe(self) -> Observation:
        images = {}
        for index, camera in enumerate(self.cameras.cameras):
            value = 40 * (index + 1)
            for side in ("left", "right"):
                if side in camera.key:
                    value += int(round(100 * self._hand_x(side))) % 40
            images[camera.observation_key] = np.full(camera.shape, value, dtype=np.uint8)
        privileged = {self.task.object_body: self._object_pose()}
        privileged.update({f"eef_pose_{side}": np.array([self._hand_x(side), 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]) for side in ("left", "right")})
        return Observation(images=images, state=self._state.copy(), time_s=self._time, privileged=privileged)
