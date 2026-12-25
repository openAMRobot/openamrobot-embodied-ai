"""Hold test (#24, S17-5): a trained ACT actor whose right-arm state inputs are held at the mean it was trained with.

The task uses the left hand; the right arm only holds still. A policy should therefore not depend on the right arm's state inputs.
The hold test runs the same scenarios as the normal evaluation, with those eight inputs (C9 `right_joint_1.pos` to
`right_gripper.pos`) replaced by the checkpoint's `normalization_stats.state_mean` before the actor sees them, and compares the
outcomes scenario by scenario. It is the hold test of S17-4, run through tools/evaluate.py, so its report has the same columns and
manifest as the normal run. The camera images, the other state inputs and the actions are not touched.

    PYTHONPATH=. python tools/evaluate.py --policy tools.hold_inputs:make_held_act_actor \\
        --policy-arg checkpoint_path='"PATH/act_policy_best.pt"' --policy-arg device='"cpu"' --policy-arg query_stride=1 \\
        --policy-arg temporal_agg=true --policy-arg temporal_agg_k=0.01 \\
        --trained-on DATASET --backend oa_embodied_ai.gym.backends.mujoco_openamrobot:MujocoOpenAMRobotBackend \\
        --split val --out OUT

The arguments are those of `training.c9_actor.make_c11_act_actor`.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from oa_embodied_ai.gym.c9_writer import C9_JOINTS

STATE = "observation.state"
# The right arm's place in the C9 state, by name (C9_JOINTS is the order C9 and the dataset use).
RIGHT_ARM = tuple(i for i, (_, c9) in enumerate(C9_JOINTS) if c9.startswith("right_"))


class HeldInputs:
    """A C9 actor that sees `values` in place of the state inputs at `indices`. Everything else is passed through unchanged."""

    def __init__(self, actor: Any, indices: Sequence[int], values: Sequence[float]) -> None:
        if len(indices) != len(values):
            raise ValueError(f"{len(indices)} indices but {len(values)} values")
        self._actor = actor
        self._indices = list(indices)
        self._values = np.asarray(values, dtype=np.float32)
        self.settings = {**dict(getattr(actor, "settings", {})),
                         "held_state_inputs": {C9_JOINTS[i][1]: float(v) for i, v in zip(self._indices, self._values)}}

    def reset(self, seed: int = 0) -> None:
        self._actor.reset(seed)

    def act(self, frame: Mapping[str, Any]) -> np.ndarray:
        state = np.asarray(frame[STATE], dtype=np.float32).copy()
        state[self._indices] = self._values
        return self._actor.act({**frame, STATE: state})

    def __getattr__(self, name: str) -> Any:
        return getattr(self._actor, name)


def make_held_act_actor(checkpoint_path: str, **kwargs: Any) -> HeldInputs:
    """The checkpoint's actor (`make_c11_act_actor`, same arguments) with the right arm's state inputs held at its training mean."""
    import torch   # here, so the wrapper above can be tested without a learning framework
    from oa_embodied_ai.training.c9_actor import make_c11_act_actor

    actor = make_c11_act_actor(checkpoint_path, **kwargs)
    mean = torch.load(checkpoint_path, map_location="cpu", weights_only=True)["normalization_stats"]["state_mean"]
    if len(mean) != len(C9_JOINTS):
        raise ValueError(f"the checkpoint's state_mean has {len(mean)} values, C9 has {len(C9_JOINTS)}")
    return HeldInputs(actor, RIGHT_ARM, [mean[i] for i in RIGHT_ARM])
