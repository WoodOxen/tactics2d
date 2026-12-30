# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Check the model files used by the behavior tests, optionally downloading them first."""

import argparse
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

REPOSITORY = "MotacillaAlba/tactics2d-behavior"
CHECKPOINTS = Path("tactics2d/data/checkpoints")
ASSETS = (
    "bits/bits_planner_nusc_resnet50.ckpt",
    "bits/bits_predictor_nusc_resnet18.ckpt",
    "intersim/relation_predictor_waymo.pt",
    "smart/smart_waymo_ep0.pt",
    "smart/motion_codebook.pkl",
    "smart/map_codebook.pkl",
)


def _download() -> None:
    with TemporaryDirectory() as staging:
        subprocess.run(["hf", "download", REPOSITORY, "--local-dir", staging], check=True)
        # The upstream directory layout can differ from the paths used by the tests.
        sources = {}
        for asset in ASSETS:
            target = CHECKPOINTS / asset
            matches = [path for path in Path(staging).rglob(target.name) if path.is_file()]
            if len(matches) != 1:
                raise SystemExit(
                    f"Expected one {target.name} in {REPOSITORY}, found {len(matches)}"
                )
            sources[target] = matches[0]
        for target, source in sources.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(source, target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch files from Hugging Face.")
    if parser.parse_args().download:
        _download()
    missing = [asset for asset in ASSETS if not (CHECKPOINTS / asset).is_file()]
    if missing:
        raise SystemExit(f"Missing files in {CHECKPOINTS}: {', '.join(missing)}")


if __name__ == "__main__":
    main()
