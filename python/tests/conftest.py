"""Tests that need the pinned robot model skip when it is not built (or MuJoCo is not installed), as the MuJoCo backend's tests do."""

import pytest

from oa_embodied_ai.gym.spec import RobotModelMissing


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    outcome = yield
    if outcome.excinfo is not None and issubclass(outcome.excinfo[0], RobotModelMissing):
        outcome.force_exception(pytest.skip.Exception(f"robot model not available: {outcome.excinfo[1]}", _use_item_location=True))


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    """A test module that reads the robot or scene at import skips as a whole when they are not available."""
    outcome = yield
    report = outcome.get_result()
    if report.failed and "RobotModelMissing" in str(report.longrepr):
        report.outcome = "skipped"
        report.longrepr = (str(collector.path), 0, "Skipped: robot model not available")
