"""What a recorded step may contain. The one place that turns an observation into dataset features."""

from __future__ import annotations

from typing import Dict

import numpy as np

from oa_embodied_ai.gym.interfaces import Observation


def policy_frame(observation: Observation, action: np.ndarray) -> Dict[str, np.ndarray]:
    """The policy inputs (`observation.*`) and the action of one step. `observation.privileged` is left out on purpose."""
    return {**observation.images, "observation.state": np.asarray(observation.state).copy(), "action": np.asarray(action).copy()}
