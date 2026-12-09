"""Write a scenario file from the sampler in a task's config (config/tasks/<name>/task.yaml). Never overwrites one.

    python tools/write_scenarios.py --task grocery-pick-lift --split val --count 50 --version 2
"""

import argparse
import pathlib

from oa_embodied_ai.gym import scenarios as sc
from oa_embodied_ai.gym.spec import PICK_LIFT
from oa_embodied_ai.gym.splits import SPLITS
from oa_embodied_ai.gym.task import load_task

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default=PICK_LIFT)
parser.add_argument("--split", choices=SPLITS, required=True)
parser.add_argument("--count", type=int, required=True)
parser.add_argument("--version", type=int, default=sc.FILE_VERSION)
parser.add_argument("--out", type=pathlib.Path, default=None, help="default: the task's scenarios/ folder")
args = parser.parse_args()
config = sc.load_sampler(args.task)
path = sc.write_scenarios(load_task(args.task).name, sc.sample_scenarios(args.split, args.count, config), config, args.version, args.out)
print(path, sc.load_scenarios(path).sha256)
