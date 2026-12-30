"""The recorder must not turn unknown source bytes into an apparently pinned C9 record."""
import importlib.util
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from oa_embodied_ai.gym.c9_writer import SCHEMA_PATH


def recorder():
    path = Path(__file__).resolve().parents[1] / "tools/record_expert.py"
    spec = importlib.util.spec_from_file_location("record_expert", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_schema_revision_tracks_consumed_bytes(tmp_path):
    tool = recorder()

    def git(*args):
        return subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True).stdout

    git("init")
    path = tmp_path / SCHEMA_PATH
    path.parent.mkdir(parents=True)
    path.write_bytes(b"{}")
    git("add", SCHEMA_PATH)
    git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.org", "-c", "commit.gpgsign=false",
        "commit", "-m", "schema fixture")
    original = path.read_bytes()
    assert tool._schema_revision(tmp_path, original) == git("rev-parse", "HEAD").decode().strip()
    assert tool._schema_revision(path.parent, original) == "unknown"
    path.write_bytes(b'{"changed":true}')
    changed = path.read_bytes()
    assert tool._schema_revision(tmp_path, changed) == "unknown"
    git("add", SCHEMA_PATH)
    assert tool._schema_revision(tmp_path, changed) == "unknown"
    path.write_bytes(original)
    assert tool._schema_revision(tmp_path, changed) == "unknown"


@pytest.mark.parametrize("version", ["4.0.1", "unidentified"])
def test_only_pinned_releases_receive_source_commits(monkeypatch, version):
    tool = recorder()
    monkeypatch.setitem(sys.modules, "lerobot", SimpleNamespace(__version__="0.6.1"))
    monkeypatch.setitem(sys.modules, "mujoco", SimpleNamespace(__version__=version))
    backend = {"upperbody_sw": {"commit": "1" * 40, "patches": [], "repository": "fixture"}}
    entries = tool.software(backend, interfaces="unknown", ours="2" * 40 + "-dirty")
    revisions = {item["name"]: item["commit"] for item in entries}
    assert revisions["openamrobot-interfaces"] is revisions["openamrobot-embodied-ai"] is None
    assert revisions["mujoco"] == ("4ed093a9f06b170bd1564942fa37e1bb907d93e3" if version == "4.0.1" else None)
    assert revisions["lerobot"] == tool.LEROBOT_RELEASE_PIN["commit"]


def test_nonpositive_recording_count_is_refused_before_loading_robot(monkeypatch, tmp_path, capsys):
    tool = recorder()
    monkeypatch.setattr(sys, "argv", ["record_expert", "--count", "-1", "--out", str(tmp_path / "out")])
    with pytest.raises(SystemExit) as error:
        tool.main()
    assert error.value.code == 2 and "--count must be positive" in capsys.readouterr().err


def test_policy_build_keeps_only_first_full_sidecar(tmp_path):
    import json
    from oa_embodied_ai.gym import c10_policy as policy

    (tmp_path / policy.SIDECAR_DIR).mkdir(parents=True)
    for name in (policy.MANIFEST_FILE, policy.ARTIFACTS_FILE, "meta/info.json"):
        (tmp_path / name).write_text("{}")
    for i in (2, 0, 1):
        path = tmp_path / policy.SIDECAR_DIR / f"episode-{i:06d}.json"
        path.write_text(json.dumps({"openamrobot": {"samples": [i]},
                                    "native_lerobot": {"episode_index": i, "episode_id": str(i), "features": {}}}))
    full = policy.read_dataset(tmp_path)["sidecars"]
    compact = policy.read_dataset(tmp_path, policy_only=True)["sidecars"]
    assert compact[0] == full[0]
    for i in (1, 2):
        assert full[i]["openamrobot"]["samples"] == [i]
        assert compact[i] == {"native_lerobot": {"episode_index": i, "episode_id": str(i)}}
