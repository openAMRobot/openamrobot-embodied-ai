# SPDX-License-Identifier: MIT
"""AG07 and C11 evaluation. Keep the optional training stack out of Gym imports."""

from .rollout_eval import ClosedLoopRolloutEvaluator, SUBTASK_PHASES, compute_wilson_ci, run_rollout_eval

__all__ = [
    "ClosedLoopRolloutEvaluator",
    "compute_offline_metrics",
    "temporal_ensemble_predict",
    "SUBTASK_PHASES",
    "compute_wilson_ci",
    "run_rollout_eval",
]


def __getattr__(name):
    if name in ("compute_offline_metrics", "temporal_ensemble_predict"):
        from . import offline_eval

        return getattr(offline_eval, name)
    raise AttributeError(name)
