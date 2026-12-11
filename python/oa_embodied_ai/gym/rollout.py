"""Run one episode of a policy on a backend. Shared by recording (the expert) and evaluation (any policy)."""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from oa_embodied_ai.gym.interfaces import Backend, Episode, Observation, Policy, SimulationError, StepRecord
from oa_embodied_ai.gym.scenarios import Scenario
from oa_embodied_ai.gym.task import TaskSpec, step_outcome


def run_episode(backend: Backend, policy: Policy, scenario: Scenario, task: TaskSpec,
                on_step: Optional[Callable[[Observation, np.ndarray], None]] = None, policy_seed: int = 0) -> Episode:
    """Reset both, then step until success, failure or max_episode_s. Actions are clipped to the layout limits before they are sent.

    The policy sees `observation.privileged` only if it sets `uses_privileged = True` (the scripted expert does).
    It gets a copy, so a policy that edits its input can't change what is recorded.
    The policy's observation carries the task's `instruction`, so one policy can serve several tasks.
    `on_step` sees every full observation with the action chosen for it (the recorder uses it to keep images).
    `policy_seed` is separate from the scenario's seed, because the object pose can be computed from that one.
    Raises SimulationError if the simulation breaks down: the episode is then invalid and has no outcome.
    """
    layout = backend.layout
    privileged = getattr(policy, "uses_privileged", False)
    observation = backend.reset(scenario)
    policy.reset(policy_seed)
    episode = Episode(scenario=scenario)
    for _ in range(task.max_steps(layout)):
        wanted = np.asarray(policy.act(_policy_view(observation, privileged, task.instruction)), dtype=np.float64)
        if not np.all(np.isfinite(wanted)):
            raise ValueError(f"scenario {scenario.id}: the policy returned a non-finite action")
        action = layout.clip(wanted)
        if on_step is not None:
            on_step(observation, action)
        observation = backend.step(action)
        task_state = backend.task_state()
        measured = [v for body in task_state.bodies.values() for v in (*body.pose, body.lowest_z_m)]
        if not (np.all(np.isfinite(observation.state)) and np.all(np.isfinite(measured))):
            raise SimulationError(f"scenario {scenario.id}: non-finite joint state or object state")
        episode.records.append(StepRecord(time_s=observation.time_s, state=np.asarray(observation.state).copy(),
                                          action=action, contacts=tuple(backend.contacts()), task=task_state,
                                          clipped=not np.array_equal(action, wanted),
                                          touched=tuple(backend.contacts_since_last_step())))
        outcome = step_outcome(episode.records, layout, task)
        if outcome.success or outcome.fail:
            break
    return episode


def _policy_view(observation: Observation, privileged: bool, instruction: str) -> Observation:
    return Observation(images={key: np.array(image) for key, image in observation.images.items()}, state=np.array(observation.state),
                       time_s=observation.time_s,
                       privileged={key: np.array(value) for key, value in observation.privileged.items()} if privileged else {},
                       instruction=instruction)
