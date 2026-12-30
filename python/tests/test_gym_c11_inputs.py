"""Exercise the integrated Gym writer to C11 input handoff."""

import json
import pathlib
import subprocess
import sys

from oa_embodied_ai.gym import c9_writer as c9
from oa_embodied_ai.training.inputs import file_sha256, inventory

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "tools" / "c11_inputs.py"


def test_gym_manifest_binds_synthetic_inputs_and_refuses_actual(tmp_path):
    root = tmp_path / "dataset"
    sidecars = root / c9.SIDECAR_DIR
    sidecars.mkdir(parents=True)
    (root / "meta/info.json").write_text(json.dumps({"total_episodes": 1}))
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({"native_identity": {"dataset_id": "gym", "dataset_revision": "v1"}}))
    for origin in ("actual", "synthetic"):
        sidecar = {"openamrobot": {"provenance": {"data_origin": origin}}}
        (sidecars / "episode-000000.json").write_text(json.dumps(sidecar))
        manifest, config = tmp_path / "manifest.json", tmp_path / "train.yaml"
        result = subprocess.run([sys.executable, str(SCRIPT), "--dataset", str(root), "--policy", str(policy),
                                 "--manifest", str(manifest), "--config", str(config)], capture_output=True, text=True)
        if origin == "actual":
            assert result.returncode and "not Gym data" in result.stderr
            assert not manifest.exists() and not config.exists()
        else:
            assert result.returncode == 0, result.stderr
            data = json.loads(manifest.read_text())
            assert data["profile"] == c9.FEATURE_PROFILE and data["episode_indices"] == [0]
            assert data["files_sha256"] == inventory(root) and data["policy_sha256"] == file_sha256(policy)
            assert config.is_file()
