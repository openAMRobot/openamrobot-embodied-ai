"""A test that reads the pinned robot skips when it is not available (tests/_robot.py), as the MuJoCo backend's tests do. A module
that reads it at import catches RobotModelMissing itself; nothing here matches error text, so any other error stays an error."""

import pytest

from _robot import TRACKING, robot_required
from oa_embodied_ai.gym.spec import RobotModelMissing


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    outcome = yield
    if outcome.excinfo is not None and issubclass(outcome.excinfo[0], RobotModelMissing) and not robot_required():
        outcome.force_exception(pytest.skip.Exception(f"robot not available, tracked in {TRACKING}: {outcome.excinfo[1]}",
                                                      _use_item_location=True))


# On Windows, torch C++ runtime must initialize before pyarrow to prevent DLL initialization collision
try:
    import torch  # noqa: F401 - initialize Windows runtime before PyArrow
except ImportError:
    pass


import json
import shutil

import pytest


@pytest.fixture(scope="session")
def synthetic_template(tmp_path_factory):
    import torch
    from c11_fixture import synthetic_dataset

    torch.set_num_threads(1)
    return synthetic_dataset(tmp_path_factory.mktemp("c11-template") / "dataset")


@pytest.fixture
def synthetic_inputs(synthetic_template, tmp_path):
    root, policy, manifest = synthetic_template
    copied = tmp_path / "dataset"
    shutil.copytree(root, copied)
    policy_copy, manifest_copy = tmp_path / policy.name, tmp_path / manifest.name
    shutil.copyfile(policy, policy_copy)
    shutil.copyfile(manifest, manifest_copy)
    return copied, policy_copy, manifest_copy


@pytest.fixture
def tiny_config():
    from oa_embodied_ai.training.config import get_profile_config

    cfg = get_profile_config("lerobot-v0.6.1-bi-openarm-position")
    cfg.chunk_size, cfg.d_model, cfg.n_heads = 3, 32, 4
    cfg.enc_layers = cfg.dec_layers = 1
    cfg.dim_feedforward, cfg.image_size = 64, (32, 32)
    cfg.dropout, cfg.device = 0.0, "cpu"
    return cfg


@pytest.fixture
def rebind():
    from oa_embodied_ai.training.inputs import file_sha256, inventory

    def update(inputs):
        root, policy, manifest_path = inputs
        manifest = json.loads(manifest_path.read_text())
        manifest.update(files_sha256=inventory(root), policy_sha256=file_sha256(policy))
        manifest_path.write_text(json.dumps(manifest))

    return update
