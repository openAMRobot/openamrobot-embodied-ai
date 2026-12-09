"""Run manifest: everything needed to reproduce or judge a recording or an evaluation, including which stand-ins were used."""

from __future__ import annotations

import pathlib
import subprocess
from dataclasses import asdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

from oa_embodied_ai.gym.gate import Gate
from oa_embodied_ai.gym.scenarios import ScenarioSet, scene_label
from oa_embodied_ai.gym.spec import (DEFAULT_SCENE, ROBOTS_DIR, CameraMap, JointLayout, load_conventions, load_yaml, robot_dir,
                                     scene_path)
from oa_embodied_ai.gym.task import TaskSpec

MANIFEST_VERSION = 1
# Target dataset format (r6): LeRobot 0.7.0 writes dataset format v3.0. Used by the exporter; recorded here so a run says what it targets.
LEROBOT_VERSION = "0.7.0"
DATASET_FORMAT = "v3.0"
# 09_VIRTUAL_AI_GYM.md, section 1.
EVIDENCE = "development evidence (L1 unit tests, L2 simulation); never physical, safety or release acceptance"
SCENE_KEYS = ("repository", "commit", "configuration", "expansion_sha256", "model_sha256", "mujoco_version", "scene_file", "robot_file", "build")

REQUIRED = ("manifest_version", "evidence", "scene", "joint_layout", "cameras", "task", "units", "conventions", "action_rate_hz", "dataset",
            "licences", "scenarios", "backend_info", "embodied_ai_commit", "stand_ins")


SCENE_FILE_KEYS = ("name", "robot", "repository", "commit", "model_sha256", "mujoco_version", "scene_file", "build", "licences")
ROBOT_FILE_KEYS = ("name", "repository", "commit", "configuration", "expansion_sha256", "robot_file", "build", "licences")


def _pin(path: pathlib.Path, keys: Sequence[str]) -> dict:
    if not path.is_file():
        raise ValueError(f"{path} does not exist")
    data = load_yaml(path)
    for key in keys:
        if not data.get(key):
            raise ValueError(f"{path}: missing {key}")
    for name, entry in data["licences"].items():
        if not isinstance(entry, dict) or not all(entry.get(key) for key in ("licence", "source", "revision")):
            raise ValueError(f"{path}: {name} needs a licence, a source and a revision")
    if len(str(data["commit"])) != 40:
        raise ValueError(f"{path}: commit must be a full 40-character SHA")
    return data


def load_scene(scene: Union[str, pathlib.Path] = DEFAULT_SCENE, robots: pathlib.Path = ROBOTS_DIR) -> dict:
    """The scene pin with the pin of the robot it was composed with, as one dict: `config/scenes/<scene>.yaml` (or a scene
    file path) plus `config/robots/<robot>/robot.yaml`. Both must come from the same repository and commit."""
    path = scene if isinstance(scene, pathlib.Path) else scene_path(scene)
    data = _pin(path, SCENE_FILE_KEYS)
    robot_path = robot_dir(data["robot"], robots) / "robot.yaml"
    robot = _pin(robot_path, ROBOT_FILE_KEYS)
    for key in ("repository", "commit"):
        if robot[key] != data[key]:
            raise ValueError(f"{path} and {robot_path} differ in {key}: the scene must be composed with the pinned robot")
    merged = {**{k: v for k, v in robot.items() if k not in ("name", "schema_version")}, **data}
    merged["build"] = list(robot["build"]) + list(data["build"])          # generate the robot, then compose the scene
    merged["licences"] = {**robot["licences"], **data["licences"]}
    merged["stand_in"] = " ".join(text for text in (data.get("stand_in", ""), robot.get("stand_in", "")) if text).strip()
    return merged


def embodied_ai_commit() -> str:
    """The commit this package runs from, with `-dirty` if the checkout has changes; `unknown` outside its own git checkout."""
    here = pathlib.Path(__file__).resolve().parent

    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(here), *args], capture_output=True, text=True, check=True).stdout.strip()

    try:
        # An installed copy can sit inside some other project's repository: that commit would be wrong.
        if pathlib.Path(git("rev-parse", "--show-toplevel")).resolve() / "python" / "oa_embodied_ai" / "gym" != here:
            return "unknown"
        return git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain") else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def stand_ins(scene: dict, layout: JointLayout, cameras: CameraMap, task: TaskSpec) -> List[str]:
    """Labels for every input that is still a stand-in, so reports say so instead of hiding it."""
    labels = []
    if scene.get("stand_in"):
        labels.append(f"scene: {scene['stand_in']}")
    if layout.stand_in:
        labels.append(f"joint layout: {layout.stand_in}")
    if not cameras.calibrated:
        sources = sorted({c.calibration_source for c in cameras.cameras})
        labels.append(f"cameras: calibration from {', '.join(sources)}, not calibrated")
    if cameras.stand_in:
        labels.append(f"cameras: {cameras.stand_in}")
    if task.stand_in:
        labels.append(f"task: {task.stand_in}")
    return labels


def build_manifest(scene: dict, layout: JointLayout, cameras: CameraMap, task: TaskSpec, gate: Optional[Gate] = None,
                   backend: str = "", extra_stand_ins: Optional[List[str]] = None,
                   scenario_sets: Sequence[ScenarioSet] = (), backend_info: Optional[Mapping[str, Any]] = None) -> Dict:
    """`backend_info` is `Backend.describe()`; `scenario_sets` are the scenario files the run used.

    Two of its keys are used here: `stand_in` (the backend itself is one) and `camera_extrinsics` (by camera key)."""
    scenario_labels = [label for label in (scene_label(s, scene) for s in scenario_sets) if label]   # refuses a set from another scene
    info = dict(backend_info or {})
    extrinsics = info.pop("camera_extrinsics", {})
    backend_stand_in = [f"backend: {info['stand_in']}"] if info.get("stand_in") else []
    conventions = asdict(load_conventions())
    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "evidence": EVIDENCE,
        "scene": {"name": scene["name"], "robot": scene["robot"], **{k: scene[k] for k in SCENE_KEYS}},
        "licences": dict(scene["licences"]),
        "backend": backend,
        "backend_info": info,
        "embodied_ai_commit": embodied_ai_commit(),
        "scenarios": [{"name": s.name, "split": s.split, "count": len(s.scenarios), "sha256": s.sha256,
                       "scene": s.scene or "not recorded"} for s in scenario_sets],
        "joint_layout": {"profile": layout.profile, "dimensions": list(layout.dimensions),
                         "lower": layout.lower.tolist(), "upper": layout.upper.tolist(),
                         "joints": [dict(asdict(j), unit=conventions["units"]["joint_position"]) for j in layout.joints]},
        "cameras": [{"key": c.observation_key, "sim_name": c.sim_name, "width": c.width, "height": c.height,
                     "fovy_deg": c.fovy_deg, "calibration_source": c.calibration_source,
                     "intrinsics": c.intrinsics, "extrinsics": extrinsics.get(c.key)} for c in cameras.cameras],
        "task": {"name": task.name, "instruction": task.instruction, "scene": task.scene, "object_body": task.object_body, "lift_height_m": task.lift_height_m,
                 "hold_s": task.hold_s, "max_episode_s": task.max_episode_s,
                 "left_fingers": list(task.left_fingers), "right_fingers": list(task.right_fingers),
                 "collisions": {"environment": list(task.collisions.environment), "object": list(task.collisions.object),
                                "allowed": [list(pair) for pair in task.collisions.allowed]},
                 "joint_limit_tolerance_rad": dict(zip(layout.names, task.limit_tolerances(layout).tolist()))},
        "units": conventions["units"],
        "conventions": conventions,
        "action_rate_hz": layout.rate_hz,
        "dataset": {"lerobot_version": LEROBOT_VERSION, "format": DATASET_FORMAT},
        "stand_ins": stand_ins(scene, layout, cameras, task) + scenario_labels + backend_stand_in + list(extra_stand_ins or []),
    }
    if gate is not None:
        manifest["gate"] = {"heldout_episodes": gate.heldout_episodes, "min_success_rate": gate.min_success_rate,
                            "max_prohibited_collisions": gate.max_prohibited_collisions,
                            "max_joint_limit_violations": gate.max_joint_limit_violations, "status": gate.status}
    missing = [key for key in REQUIRED if key not in manifest]
    if missing:
        raise ValueError(f"manifest is missing {missing}")
    return manifest
