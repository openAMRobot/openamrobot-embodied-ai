"""Observation and action specs: joint layout and cameras, loaded from the config files.

Everything a backend, the expert or the evaluator needs to know about joint order, units, limits and camera keys comes from here,
so a decision on the layout or the camera names changes one config file and nothing else.
"""

from __future__ import annotations

import math
import pathlib
from dataclasses import dataclass
from typing import Dict, Mapping, Sequence, Tuple

import numpy as np
import yaml

CONFIG_DIR = pathlib.Path(__file__).resolve().parent / "config"
TASKS_DIR = CONFIG_DIR / "tasks"     # one folder per task, named after it: task.yaml, gate.yaml, scenarios/
SCENES_DIR = CONFIG_DIR / "scenes"   # one file per scene: <name>.yaml, the composed model a backend loads
ROBOTS_DIR = CONFIG_DIR / "robots"   # one folder per robot: robot.yaml, joint_layout.yaml, cameras.yaml
PICK_LIFT = "grocery-pick-lift"      # the rc.2 task (use case 1)
DEFAULT_SCENE = "grocery"            # the scene a backend loads unless told otherwise
DEFAULT_ROBOT = "bp000"              # the robot of the default scene


def task_dir(name: str, directory: pathlib.Path = TASKS_DIR) -> pathlib.Path:
    """The folder of the task called `name`."""
    return pathlib.Path(directory) / name


def task_config_path(name: str, directory: pathlib.Path = TASKS_DIR) -> pathlib.Path:
    """The config file of the task called `name`."""
    return task_dir(name, directory) / "task.yaml"


def scene_path(scene: str, base: pathlib.Path = SCENES_DIR) -> pathlib.Path:
    """A scene by name (`config/scenes/<name>.yaml`), or a path to a scene file of one's own, relative to `base`."""
    if str(scene).endswith(".yaml"):
        return pathlib.Path(base) / scene
    return SCENES_DIR / f"{scene}.yaml"


def robot_dir(robot: str = DEFAULT_ROBOT, directory: pathlib.Path = ROBOTS_DIR) -> pathlib.Path:
    """The folder of the robot called `robot`."""
    return pathlib.Path(directory) / robot

# C9 camera keys in the C11 trainer's order (embodied-ai PR #5, training/config.py CANONICAL_CAMERA_KEYS).
C9_CAMERA_KEYS: Tuple[str, ...] = ("head", "base", "camera_wrist_left", "camera_wrist_right")
IMAGE_KEY_PREFIX = "observation.images."


def load_yaml(path: pathlib.Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping")
    return data


@dataclass(frozen=True)
class Conventions:
    units: Mapping[str, str]
    quaternion_order: str
    camera_frame: str
    world_up: str
    gripper: str

    def __post_init__(self) -> None:
        # Poses are stored as wxyz throughout the Gym; the config declares that, it can't switch it.
        if self.quaternion_order != "wxyz":
            raise ValueError("quaternion_order must be wxyz inside the Gym; convert in the backend")


def load_conventions(path: pathlib.Path = CONFIG_DIR / "conventions.yaml") -> Conventions:
    data = load_yaml(path)
    return Conventions(**{k: data[k] for k in ("units", "quaternion_order", "camera_frame", "world_up", "gripper")})


@dataclass(frozen=True)
class Joint:
    """One controlled joint. Canonical value = sign * simulator value, in radians."""

    name: str
    sim_joint: str
    sim_actuator: str
    sign: int
    lower: float
    upper: float

    @property
    def dimension(self) -> str:
        """The C9 / LeRobot dimension name, e.g. `left_joint_1.pos`."""
        return f"{self.name}.pos"


@dataclass(frozen=True)
class JointLayout:
    profile: str
    rate_hz: float
    joints: Tuple[Joint, ...]
    source: str = ""
    stand_in: str = ""

    def __post_init__(self) -> None:
        names = [j.name for j in self.joints]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate joint names in layout {self.profile}")
        for joint in self.joints:
            if joint.sign not in (1, -1):
                raise ValueError(f"{joint.name}: sign must be 1 or -1")
            if not joint.lower < joint.upper:
                raise ValueError(f"{joint.name}: lower limit must be below upper limit")
        if self.rate_hz <= 0:
            raise ValueError("rate_hz must be positive")

    @property
    def dim(self) -> int:
        return len(self.joints)

    @property
    def names(self) -> Tuple[str, ...]:
        return tuple(j.name for j in self.joints)

    @property
    def dimensions(self) -> Tuple[str, ...]:
        return tuple(j.dimension for j in self.joints)

    @property
    def lower(self) -> np.ndarray:
        return np.array([j.lower for j in self.joints], dtype=np.float64)

    @property
    def upper(self) -> np.ndarray:
        return np.array([j.upper for j in self.joints], dtype=np.float64)

    @property
    def signs(self) -> np.ndarray:
        return np.array([j.sign for j in self.joints], dtype=np.float64)

    def to_canonical(self, sim_values: Sequence[float]) -> np.ndarray:
        """Simulator joint values, in layout order, to canonical radians."""
        return self.signs * self._vector(sim_values)

    def to_sim(self, canonical: Sequence[float]) -> np.ndarray:
        """Canonical radians to simulator joint values, in layout order."""
        return self.signs * self._vector(canonical)

    def clip(self, canonical: Sequence[float]) -> np.ndarray:
        return np.clip(self._vector(canonical), self.lower, self.upper)

    def _vector(self, values: Sequence[float]) -> np.ndarray:
        vector = np.asarray(values, dtype=np.float64)
        if vector.shape != (self.dim,):
            raise ValueError(f"expected shape ({self.dim},), got {vector.shape}")
        return vector


@dataclass(frozen=True)
class Camera:
    key: str
    sim_name: str
    width: int
    height: int
    fovy_deg: float
    calibration_source: str

    @property
    def observation_key(self) -> str:
        return IMAGE_KEY_PREFIX + self.key

    @property
    def shape(self) -> Tuple[int, int, int]:
        return (self.height, self.width, 3)

    @property
    def intrinsics(self) -> Dict[str, float]:
        """Pinhole intrinsics in pixels: square pixels, principal point in the image centre, no distortion."""
        focal = self.height / 2 / math.tan(math.radians(self.fovy_deg) / 2)
        return {"fx": focal, "fy": focal, "cx": self.width / 2, "cy": self.height / 2}


@dataclass(frozen=True)
class CameraMap:
    cameras: Tuple[Camera, ...]
    source: str = ""
    stand_in: str = ""

    def __post_init__(self) -> None:
        problems = camera_map_problems(self.cameras)
        if problems:
            raise ValueError("invalid camera map: " + "; ".join(problems))

    @property
    def keys(self) -> Tuple[str, ...]:
        return tuple(c.key for c in self.cameras)

    def by_key(self, key: str) -> Camera:
        for camera in self.cameras:
            if camera.key == key:
                return camera
        raise KeyError(key)

    @property
    def calibrated(self) -> bool:
        return all(c.calibration_source == "calibration" for c in self.cameras)


def camera_map_problems(cameras: Sequence[Camera]) -> list:
    """Everything wrong with a camera map: missing, extra, out-of-order, duplicated or side-swapped cameras."""
    problems = []
    keys = [c.key for c in cameras]
    sims = [c.sim_name for c in cameras]
    if sorted(keys) != sorted(C9_CAMERA_KEYS):
        problems.append(f"keys {keys} are not the C9 keys {list(C9_CAMERA_KEYS)}")
    elif tuple(keys) != C9_CAMERA_KEYS:
        problems.append(f"keys {keys} are not in the C9 order {list(C9_CAMERA_KEYS)}")
    if len(set(sims)) != len(sims):
        problems.append(f"simulator names are not unique: {sims}")
    for camera in cameras:
        for side, other in (("left", "right"), ("right", "left")):
            if side in camera.key and (other in camera.sim_name or side not in camera.sim_name):
                problems.append(f"{camera.key} maps to {camera.sim_name}: left/right swapped or unclear")
        if camera.width <= 0 or camera.height <= 0:
            problems.append(f"{camera.key}: resolution must be positive")
    return problems


def load_joint_layout(path: pathlib.Path = ROBOTS_DIR / DEFAULT_ROBOT / "joint_layout.yaml") -> JointLayout:
    data = load_yaml(path)
    joints = tuple(Joint(**{k: entry[k] for k in ("name", "sim_joint", "sim_actuator", "sign", "lower", "upper")})
                   for entry in data["joints"])
    return JointLayout(profile=data["profile"], rate_hz=float(data["rate_hz"]), joints=joints,
                       source=data.get("source", ""), stand_in=data.get("stand_in", ""))


def load_camera_map(path: pathlib.Path = ROBOTS_DIR / DEFAULT_ROBOT / "cameras.yaml") -> CameraMap:
    data = load_yaml(path)
    cameras = tuple(Camera(**{k: entry[k] for k in ("key", "sim_name", "width", "height", "fovy_deg", "calibration_source")})
                    for entry in data["cameras"])
    return CameraMap(cameras=cameras, source=data.get("source", ""), stand_in=data.get("stand_in", ""))


@dataclass(frozen=True)
class ObservationSpec:
    """What every observation must look like: one uint8 image per C9 camera, in order, plus the canonical joint state."""

    layout: JointLayout
    cameras: CameraMap

    @property
    def image_keys(self) -> Tuple[str, ...]:
        return tuple(c.observation_key for c in self.cameras.cameras)

    def problems(self, images: Mapping[str, np.ndarray], state: np.ndarray) -> list:
        found = []
        if tuple(images.keys()) != self.image_keys:
            found.append(f"image keys {list(images.keys())} != {list(self.image_keys)}")
        for camera in self.cameras.cameras:
            image = images.get(camera.observation_key)
            if image is None:
                continue
            if image.shape != camera.shape:
                found.append(f"{camera.observation_key}: shape {image.shape} != {camera.shape}")
            if image.dtype != np.uint8:
                found.append(f"{camera.observation_key}: dtype {image.dtype} != uint8")
        state = np.asarray(state)
        if state.shape != (self.layout.dim,):
            found.append(f"state shape {state.shape} != ({self.layout.dim},)")
        elif not np.all(np.isfinite(state)):
            found.append("state has non-finite values")
        return found
