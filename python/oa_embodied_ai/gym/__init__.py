"""Virtual AI Gym foundations (RC2-AG00): task API, specs, outcome checks, scenarios, splits, gate and manifest.

Simulator-agnostic. Backends (MuJoCo now, Isaac Lab later) implement `Backend`; the scripted expert and trained policies implement
`Policy`. Every outside input is a config file in `config/`, so a decision changes one file. See README.md.
"""

from oa_embodied_ai.gym.interfaces import Backend, BodyState, Contact, Episode, Observation, Policy, StepRecord, TaskState
from oa_embodied_ai.gym.scenarios import Scenario, ScenarioSet, load_scenarios, sample_scenarios
from oa_embodied_ai.gym.spec import (
    C9_CAMERA_KEYS,
    CameraMap,
    JointLayout,
    ObservationSpec,
    load_camera_map,
    load_joint_layout,
)

__all__ = [
    "Backend",
    "C9_CAMERA_KEYS",
    "CameraMap",
    "Contact",
    "Episode",
    "JointLayout",
    "Observation",
    "ObservationSpec",
    "Policy",
    "Scenario",
    "ScenarioSet",
    "StepRecord",
    "TaskState",
    "BodyState",
    "load_camera_map",
    "load_joint_layout",
    "load_scenarios",
    "sample_scenarios",
]
