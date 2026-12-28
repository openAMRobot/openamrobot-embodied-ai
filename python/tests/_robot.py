"""What a Gym test does when the pinned robot is not available (not built, no upperbody-sw checkout, or no MuJoCo): it skips, and the
skip names the tracking issue. With OA_GYM_REQUIRE_ROBOT=1 it fails instead, so a job that has the robot can never pass on skips."""

import os

import pytest

REQUIRE_ENV = "OA_GYM_REQUIRE_ROBOT"
TRACKING = "openamrobot-embodied-ai#17"   # "CI builds the pinned robot for the Gym tests"


def robot_required() -> bool:
    return os.environ.get(REQUIRE_ENV) == "1"


def robot_missing(reason: str, module: bool = False) -> None:
    """Skip the test (or, with `module`, the whole module) because the robot is missing; fail if REQUIRE_ENV is set."""
    if robot_required():
        pytest.fail(f"{REQUIRE_ENV}=1 and the robot is not available: {reason}", pytrace=False)
    pytest.skip(f"robot not available, tracked in {TRACKING}: {reason}", allow_module_level=module)  # #17
