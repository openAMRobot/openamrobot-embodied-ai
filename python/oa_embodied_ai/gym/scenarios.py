"""Scenarios: what an episode starts from. Every backend places each object where the scenario says and samples nothing itself.

A scenario names its objects by body: `objects` maps a body name to its start pose. The task decides which bodies; the backend only
places them. Sets up to version 2 were written for one object, `target_product`, as `object_pose`; they load unchanged and keep their hash.

Sampling is deterministic from (split, index). A scenario file is written once and then loaded, so the episodes stay the same even if
the sampler config or numpy's random streams change later. To change a set, write a new version; don't overwrite the old one (tools/write_scenarios.py).
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from oa_embodied_ai.gym.spec import PICK_LIFT, TASKS_DIR, choice, load_scene_bodies, load_yaml, task_config_path, task_dir
from oa_embodied_ai.gym.splits import seeds, split_of

FILE_VERSION = 2              # the current scenario sets
OBJECTS_FROM_VERSION = 3      # sets from this version store `objects`; older ones store `object_pose`
SCENE_FROM_VERSION = 3        # sets from this version record the scene they were generated in; older ones don't
SCENE_REF_KEYS = ("name", "robot", "model_sha256")
V2_OBJECT_BODY = "target_product"   # the one object of the older sets

Pose = Tuple[float, ...]   # x, y, z, qw, qx, qy, qz in the world frame


@dataclass(frozen=True)
class Scenario:
    id: str
    split: str
    seed: int
    objects: Mapping[str, Pose]   # body name -> start pose
    variant: Dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if split_of(self.seed) != self.split:
            raise ValueError(f"scenario {self.id}: seed {self.seed} is not in split {self.split!r}")
        if not self.objects:
            raise ValueError(f"scenario {self.id}: no objects")
        objects = {}
        for body, pose in self.objects.items():
            pose = tuple(float(v) for v in pose)
            if len(pose) != 7 or not all(math.isfinite(v) for v in pose):
                raise ValueError(f"scenario {self.id}: the pose of {body} must be 7 finite values")
            if abs(math.sqrt(sum(v * v for v in pose[3:])) - 1.0) > 1e-6:
                raise ValueError(f"scenario {self.id}: the quaternion of {body} must have unit length")
            objects[str(body)] = pose
        object.__setattr__(self, "objects", objects)


@dataclass(frozen=True)
class SamplerConfig:
    """Where one object starts: uniform offsets from a nominal upright pose, metres along world x and y, radians of yaw."""

    body: str
    nominal_position: Tuple[float, ...]
    x_offset: Tuple[float, ...]
    y_offset: Tuple[float, ...]
    yaw: Tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.nominal_position) != 3:
            raise ValueError("nominal_position must be x, y, z")
        for name in ("x_offset", "y_offset", "yaw"):
            values = getattr(self, name)
            if len(values) != 2 or values[0] > values[1]:
                raise ValueError(f"{name} must be [low, high]")


def load_sampler(name: str = PICK_LIFT) -> SamplerConfig:
    """Where the task's product starts: its position in the built scene (scene.yaml `reads`) plus the task's start region."""
    from oa_embodied_ai.gym.manifest import load_scene   # manifest imports this module
    from oa_embodied_ai.gym.task import load_task

    task = load_task(name)
    pinned = load_scene(pathlib.Path(task.scene) if task.scene.endswith(".yaml") else task.scene)
    bodies = load_scene_bodies(pinned)
    region = choice(load_yaml(task_config_path(name)), "start_region")
    return SamplerConfig(body=bodies.product, nominal_position=bodies.product_start,
                         **{key: tuple(float(v) for v in region[key]) for key in ("x_offset", "y_offset", "yaw")})


def sample_scenarios(split: str, count: int, sampler_cfg: Optional[SamplerConfig] = None, start: int = 0) -> List[Scenario]:
    """Scenarios `start` to `start + count - 1` of a split. Each depends only on its split and index."""
    cfg = sampler_cfg or load_sampler()
    found = []
    for index, seed in enumerate(seeds(split, count, start), start):
        rng = np.random.default_rng(seed)
        x, y, z = cfg.nominal_position
        dx, dy, yaw = (float(rng.uniform(*bounds)) for bounds in (cfg.x_offset, cfg.y_offset, cfg.yaw))
        # Rounded so that the last bit of a platform's sin/cos can't change the content hash.
        pose = tuple(round(v, 9) for v in (x + dx, y + dy, z, math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)))
        found.append(Scenario(id=f"{split}-{index:05d}", split=split, seed=seed, objects={cfg.body: pose}))
    return found


@dataclass(frozen=True)
class ScenarioSet:
    task: str
    split: str
    version: int
    sampler: Dict
    scenarios: Tuple[Scenario, ...]
    scene: Optional[Dict] = None   # name, robot and model_sha256 of the scene the poses were generated in (v3 on)

    def __post_init__(self) -> None:
        if len({s.id for s in self.scenarios}) != len(self.scenarios):
            raise ValueError("duplicate scenario IDs")
        if any(s.split != self.split for s in self.scenarios):
            raise ValueError(f"every scenario must be in split {self.split!r}")

    @property
    def name(self) -> str:
        return f"{self.task}-{self.split}-v{self.version}"

    @property
    def sha256(self) -> str:
        """Hash of the content, independent of the file's whitespace and key order."""
        return hashlib.sha256(json.dumps(_plain(self), sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def by_id(self, scenario_id: str) -> Scenario:
        for scenario in self.scenarios:
            if scenario.id == scenario_id:
                return scenario
        raise KeyError(scenario_id)


def _plain(scenario_set: ScenarioSet) -> dict:
    data = json.loads(json.dumps(asdict(scenario_set)))
    if data["scene"] is None:   # older sets have no scene: leave the key out, so their hash is unchanged
        data.pop("scene")
    if scenario_set.version < OBJECTS_FROM_VERSION:
        data["scenarios"] = [_old_row(row) for row in data["scenarios"]]
    return data


def _old_row(row: dict) -> dict:
    if set(row["objects"]) != {V2_OBJECT_BODY}:
        raise ValueError(f"scenario {row['id']}: sets before version {OBJECTS_FROM_VERSION} hold only {V2_OBJECT_BODY}")
    return {**{k: v for k, v in row.items() if k != "objects"}, "object_pose": row["objects"][V2_OBJECT_BODY]}


def _new_row(row: dict) -> dict:
    if "object_pose" not in row:
        return row
    return {**{k: v for k, v in row.items() if k != "object_pose"}, "objects": {V2_OBJECT_BODY: row["object_pose"]}}


def scenario_dir(task: str, tasks: pathlib.Path = TASKS_DIR) -> pathlib.Path:
    """Where the scenario files of a task live: its own folder."""
    return task_dir(task, tasks) / "scenarios"


def scenario_path(task: str, split: str, version: int = FILE_VERSION, directory: Optional[pathlib.Path] = None) -> pathlib.Path:
    """A task's scenario file; `directory` defaults to the task's own `scenarios/` folder."""
    return pathlib.Path(directory or scenario_dir(task)) / f"{task}-{split}-v{version}.json"


def write_scenarios(task: str, scenarios: Sequence[Scenario], sampler_cfg: SamplerConfig, version: int = FILE_VERSION,
                    directory: Optional[pathlib.Path] = None, scene: Optional[Mapping] = None) -> pathlib.Path:
    """Write a scenario file. Fails if it exists: a published set never changes. From version 3 on, `scene` (from `load_scene()`)
    is required: the file records the scene the poses were generated in."""
    if not scenarios:
        raise ValueError("no scenarios to write")
    if version >= SCENE_FROM_VERSION and not scene:
        raise ValueError(f"scenario sets from version {SCENE_FROM_VERSION} on record their scene: pass scene=load_scene(...)")
    sampler = asdict(sampler_cfg)
    if version < OBJECTS_FROM_VERSION:
        sampler.pop("body")   # older sets did not record it
    recorded = scene_ref(scene) if version >= SCENE_FROM_VERSION else None
    content = ScenarioSet(task, scenarios[0].split, version, sampler, tuple(scenarios), recorded)
    data = _plain(content)
    rows = ",\n  ".join(json.dumps(row) for row in data.pop("scenarios"))   # one scenario per line keeps the file readable
    path = scenario_path(task, content.split, version, directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as handle:
        handle.write(json.dumps(data)[:-1] + ', "scenarios": [\n  ' + rows + "\n]}\n")
    return path


def load_scenarios(path: pathlib.Path, scene: Optional[Mapping] = None) -> ScenarioSet:
    """A scenario file. With `scene` (from `load_scene()`), a set made in another scene is refused."""
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    rows = tuple(Scenario(**_new_row(row)) for row in data["scenarios"])
    loaded = ScenarioSet(data["task"], data["split"], data["version"], data["sampler"], rows, data.get("scene"))
    if scene is not None:
        scene_label(loaded, scene)
    return loaded


def scene_ref(scene: Mapping) -> Dict:
    """What a scenario set records about its scene."""
    return {key: scene[key] for key in SCENE_REF_KEYS}


def scene_label(scenario_set: ScenarioSet, scene: Mapping) -> str:
    """Refuses a set made in another scene. Returns a stand-in label for a set that does not record its scene (before v3), else ""."""
    if scenario_set.scene is None:
        return (f"scenarios {scenario_set.name}: the file does not record its scene; taken as made in {scene['name']} "
                f"({str(scene['model_sha256'])[:8]})")
    expected = scene_ref(scene)
    if scenario_set.scene != expected:
        raise ValueError(f"scenarios {scenario_set.name} were made in scene {scenario_set.scene}, not in {expected}: "
                         "write new scenario files for this scene")
    return ""
