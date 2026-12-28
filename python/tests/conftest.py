"""A test that reads the pinned robot skips when it is not available (tests/_robot.py), as the MuJoCo backend's tests do. A module
that reads it at import catches RobotModelMissing itself; nothing here matches error text, so any other error stays an error."""

import pytest

from _robot import TRACKING, robot_required
from oa_embodied_ai.gym.spec import RobotModelMissing


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    outcome = yield
    if outcome.excinfo is not None and issubclass(outcome.excinfo[0], RobotModelMissing) and not robot_required():
        outcome.force_exception(pytest.skip.Exception(f"robot not available, tracked in {TRACKING}: {outcome.excinfo[1]}",  # #17
                                                      _use_item_location=True))
