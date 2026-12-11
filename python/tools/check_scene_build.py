"""Check the built scene against its pin, without MuJoCo. Prints the build's model_sha256 and whether config/scenes/grocery.yaml
accepts it (the pin, or a documented build of the same pin on another OS), and a fingerprint of each file to compare two machines.
Exits 1 if the build is not accepted.

    python tools/check_scene_build.py
"""

import hashlib
import pathlib
import re
import sys

from oa_embodied_ai.gym.backends.mujoco_temp import _checked_scene_hash, scene_path
from oa_embodied_ai.gym.manifest import accepted_model_hashes, load_scene


def fingerprint(data: bytes) -> str:
    """SHA-256 without XML comments (the generator's header varies), first 16 hex digits."""
    return hashlib.sha256(re.sub(rb"<!--.*?-->", b"", data, flags=re.DOTALL)).hexdigest()[:16]


scene = load_scene()
path = scene_path()
if not path.is_file():
    sys.exit(f"{path} not found: build the scene (config/scenes/grocery.yaml, `build`)")
robot = path.parent / pathlib.Path(scene["robot_file"]).name
print(f"{fingerprint(path.read_bytes())}  {path.name}")
print(f"{fingerprint(robot.read_bytes())}  {robot.name}")
meshes = sorted(p.name for p in (path.parent / "meshes").iterdir())
names_md5 = hashlib.md5("".join(name + "\n" for name in meshes).encode()).hexdigest()[:12]
print(f"meshes: {len(meshes)} files, name list md5 {names_md5} (not part of model_sha256)")
try:
    found = _checked_scene_hash(path, scene)
except ValueError as error:
    sys.exit(f"NOT ACCEPTED: {error}")
print(f"model_sha256 {found}: accepted, {accepted_model_hashes(scene)[found]}")
