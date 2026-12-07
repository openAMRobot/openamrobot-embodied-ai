"""The two seams of the Gym: `Backend` (a simulator running the task) and `Policy` (whatever chooses actions).

The scripted expert and the evaluator use only these. A MuJoCo backend (the temporary one, then AG02), a later Isaac Lab backend and
a trained ACT checkpoint plug in by implementing them; nothing else changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Protocol, Tuple, runtime_checkable

import numpy as np

from oa_embodied_ai.gym.scenarios import Scenario
from oa_embodied_ai.gym.spec import CameraMap, JointLayout


class SimulationError(RuntimeError):
    """The simulation broke down (diverged, non-finite values). The episode is invalid: neither a success nor a policy failure."""


@dataclass(frozen=True)
class Observation:
    """One observation. Images use the C9 observation keys in C9 order; state is canonical radians in layout order.

    `privileged` is simulator truth: `object_pose`, `eef_pose_left` and `eef_pose_right`, each x, y, z, qw, qx, qy, qz in the world
    frame. The scripted expert may read it. Learned policies and the dataset's policy inputs must never use it.
    """

    images: Dict[str, np.ndarray]
    state: np.ndarray
    time_s: float
    privileged: Mapping[str, np.ndarray] = field(default_factory=dict)


@dataclass(frozen=True)
class Contact:
    """One contact between two bodies, by body name."""

    body_a: str
    body_b: str


@dataclass(frozen=True)
class TaskState:
    """What the backend measures about the task. Judgements (grasped, success) are made in task.py, the same for every backend."""

    object_height_m: float        # lowest point of the object, world z
    object_start_height_m: float  # the same at reset


@dataclass(frozen=True)
class StepRecord:
    """What is kept per step for outcome checks and reports: no images."""

    time_s: float
    state: np.ndarray
    action: np.ndarray
    contacts: Tuple[Contact, ...]
    task: TaskState
    clipped: bool = False   # the policy asked for more than the joint limits allow


@runtime_checkable
class Backend(Protocol):
    """A simulator running the task. Must pass `oa_embodied_ai.gym.conformance.check_backend`."""

    layout: JointLayout
    cameras: CameraMap

    def reset(self, scenario: Scenario) -> Observation:
        """Start an episode with the object at `scenario.object_pose`. Never sample poses here; derive any noise from `scenario.seed`.
        The same scenario gives the same episode."""

    def step(self, action: np.ndarray) -> Observation:
        """Apply one joint position target (canonical radians, layout order) for 1 / layout.rate_hz seconds.
        Raises SimulationError if the simulation diverges."""

    def contacts(self) -> List[Contact]:
        """Contacts at the current state."""

    def task_state(self) -> TaskState:
        """Object height at the current state."""

    def describe(self) -> Dict[str, Any]:
        """Facts for the manifest, such as simulator version and model size. May be empty.

        `stand_in` says that the backend itself is temporary. `camera_extrinsics` gives, per camera key, the parent body and the camera's
        position and quaternion in it."""

    def close(self) -> None:
        """Release simulator resources."""


@runtime_checkable
class Policy(Protocol):
    """Chooses actions: the scripted expert, a replay of recorded actions, or a trained policy.

    A policy that needs `observation.privileged` sets `uses_privileged = True`; otherwise the rollout hides it.
    """

    def reset(self, seed: int) -> None:
        """Called once per episode, after the backend's reset. `seed` is for the policy's own randomness; it is not the scenario's seed."""

    def act(self, observation: Observation) -> np.ndarray:
        """A joint position target in canonical radians, layout order."""


@dataclass
class Episode:
    """A finished rollout: the scenario and the per-step records."""

    scenario: Scenario
    records: List[StepRecord] = field(default_factory=list)
