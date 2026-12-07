"""Scenarios: what an episode starts from. Every backend places the object where the scenario says and samples nothing itself.

Sampling is deterministic from (split, index). A scenario file is written once and then loaded, so the episodes stay the same even if
the sampler config or numpy's random streams change later. To change a set, write a new version; don't overwrite the old one (tools/write_scenarios.py).
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from oa_embodied_ai.gym.spec import CONFIG_DIR, load_yaml
from oa_embodied_ai.gym.splits import seeds, split_of

SCENARIO_DIR = CONFIG_DIR / "scenarios"
FILE_VERSION = 2


@dataclass(frozen=True)
class Scenario:
    id: str
    split: str
    seed: int
    object_pose: Tuple[float, ...]   # x, y, z, qw, qx, qy, qz in the world frame
    variant: Dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if split_of(self.seed) != self.split:
            raise ValueError(f"scenario {self.id}: seed {self.seed} is not in split {self.split!r}")
        if len(self.object_pose) != 7 or not all(math.isfinite(v) for v in self.object_pose):
            raise ValueError(f"scenario {self.id}: object_pose must be 7 finite values")
        if abs(math.sqrt(sum(v * v for v in self.object_pose[3:])) - 1.0) > 1e-6:
            raise ValueError(f"scenario {self.id}: the quaternion must have unit length")


@dataclass(frozen=True)
class SamplerConfig:
    """Uniform offsets from a nominal upright pose: metres along world x and y, radians of yaw."""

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


def load_sampler(path: pathlib.Path = CONFIG_DIR / "task.yaml") -> SamplerConfig:
    data = load_yaml(path)["scenarios"]
    return SamplerConfig(**{key: tuple(float(v) for v in data[key]) for key in ("nominal_position", "x_offset", "y_offset", "yaw")})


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
        found.append(Scenario(id=f"{split}-{index:05d}", split=split, seed=seed, object_pose=pose))
    return found


@dataclass(frozen=True)
class ScenarioSet:
    task: str
    split: str
    version: int
    sampler: Dict
    scenarios: Tuple[Scenario, ...]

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
    return json.loads(json.dumps(asdict(scenario_set)))


def scenario_path(task: str, split: str, version: int = FILE_VERSION, directory: pathlib.Path = SCENARIO_DIR) -> pathlib.Path:
    return pathlib.Path(directory) / f"{task}-{split}-v{version}.json"


def write_scenarios(task: str, scenarios: Sequence[Scenario], sampler_cfg: SamplerConfig, version: int = FILE_VERSION,
                    directory: pathlib.Path = SCENARIO_DIR) -> pathlib.Path:
    """Write a scenario file. Fails if it exists: a published set never changes."""
    if not scenarios:
        raise ValueError("no scenarios to write")
    content = ScenarioSet(task, scenarios[0].split, version, asdict(sampler_cfg), tuple(scenarios))
    data = _plain(content)
    rows = ",\n  ".join(json.dumps(row) for row in data.pop("scenarios"))   # one scenario per line keeps the file readable
    path = scenario_path(task, content.split, version, directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as handle:
        handle.write(json.dumps(data)[:-1] + ', "scenarios": [\n  ' + rows + "\n]}\n")
    return path


def load_scenarios(path: pathlib.Path) -> ScenarioSet:
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    rows = tuple(Scenario(**dict(row, object_pose=tuple(row["object_pose"]))) for row in data["scenarios"])
    return ScenarioSet(data["task"], data["split"], data["version"], data["sampler"], rows)
