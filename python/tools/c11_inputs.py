"""Write C11's input manifest and training config for a Gym dataset, for a C11 smoke run (PR #5's `oa-c11-train`).

Install this checkout with the native and training extras. From python/ run

    python tools/c11_inputs.py --dataset <dataset> --policy <policy.json> --manifest <manifest.json> --config <training.yaml>
    oa-c11-train --dataset-path <dataset> --policy <policy.json> --input-manifest <manifest.json> --config <training.yaml> \\
        --output-dir <fresh folder> --smoke-test --allow-synthetic-eval

The policy is the one `tools/c10_policy.py` wrote for the same dataset. The manifest fields are those #5's training README lists;
the file hashes come from #5's own `inventory()`, so C11 compares the dataset against exactly what it hashes itself. The config is
#5's default for the profile. A software test only: the manifest says so, and C11 keeps the result NOT_VERIFIED_PHYSICAL.
"""

import argparse
import json
import pathlib
import sys

from oa_embodied_ai.gym.c9_writer import FEATURE_PROFILE as PROFILE, SIDECAR_DIR
from oa_embodied_ai.training.config import get_profile_config, save_config
from oa_embodied_ai.training.inputs import file_sha256, inventory

DATA_ORIGIN = "synthetic"
EVIDENCE = ("Gym expert episodes recorded in simulation (RC2-AG03); C11 software test only, not recording or production "
            "evidence")


def _outside(path: pathlib.Path, dataset: pathlib.Path) -> None:
    if path.resolve().is_relative_to(dataset.resolve()):
        sys.exit(f"{path} is inside the dataset; C11 hashes every file in it, so write the manifest and config elsewhere")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=pathlib.Path, required=True)
    parser.add_argument("--policy", type=pathlib.Path, required=True, help="the dataset's C10 policy (tools/c10_policy.py)")
    parser.add_argument("--manifest", type=pathlib.Path, required=True, help="where to write the input manifest")
    parser.add_argument("--config", type=pathlib.Path, required=True, help="where to write the training config")
    args = parser.parse_args()
    for path in (args.manifest, args.config):
        _outside(path, args.dataset)

    info = json.loads((args.dataset / "meta" / "info.json").read_text(encoding="utf-8"))
    identity = json.loads(args.policy.read_text(encoding="utf-8"))["native_identity"]
    episodes = list(range(info["total_episodes"]))
    for index in episodes:
        sidecar = json.loads((args.dataset / SIDECAR_DIR / f"episode-{index:06d}.json").read_text(encoding="utf-8"))
        origin = sidecar["openamrobot"]["provenance"]["data_origin"]
        if origin != DATA_ORIGIN:
            sys.exit(f"episode {index} says data_origin {origin!r}, not {DATA_ORIGIN!r}: not Gym data")

    manifest = {
        "manifest_version": 1,
        "dataset_id": identity["dataset_id"],
        "dataset_revision": identity["dataset_revision"],
        "episode_indices": episodes,
        "profile": PROFILE,
        "data_origin": DATA_ORIGIN,
        "evidence": EVIDENCE,
        "policy_sha256": file_sha256(args.policy),
        "files_sha256": inventory(args.dataset),
    }
    args.manifest.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    save_config(get_profile_config(PROFILE), args.config)
    print(f"{args.manifest}: {len(episodes)} episodes, {len(manifest['files_sha256'])} files; {args.config}: {PROFILE}")


if __name__ == "__main__":
    main()
