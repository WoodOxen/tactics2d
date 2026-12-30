# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Convert one Argoverse 2 recording into standalone, non-overlapping samples."""

import argparse
import csv
import json
from pathlib import Path

from tactics2d.dataset_parser import Argoverse2Parser
from tactics2d.map.extraction import MapFilter
from tactics2d.scenario import (
    ParticipantFilter,
    Region,
    Scenario,
    ScenarioBuilder,
    validate_manifests,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="One AV2 directory containing parquet and map JSON"
    )
    parser.add_argument("output", type=Path, help="New or empty destination")
    parser.add_argument("--format", choices=("tactics", "pt"), default="tactics")
    parser.add_argument("--config", type=Path, help="TacticsNet YAML or research profile JSON")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    config = {
        "data_processing": {
            "target_FPS": 10,
            "target_frame_length": 100,
            "scenario_time_length": 4000,
        }
    }
    if args.config:
        text = args.config.read_text(encoding="utf-8")
        if args.config.suffix == ".json":
            config = json.loads(text)
        else:
            try:
                import yaml
            except ImportError:
                parser.error("Install PyYAML to read a YAML config")
            else:
                config = yaml.safe_load(text)

    tracks = list(args.source.glob("*.parquet"))
    maps = list(args.source.glob("*.json"))
    if len(tracks) != 1 or len(maps) != 1:
        parser.error("Expected exactly one trajectory parquet and one map JSON")
    av2 = Argoverse2Parser()
    people, times = av2.parse_trajectory(tracks[0].name, args.source)
    map_ = av2.parse_map(maps[0].name, args.source)
    builder = ScenarioBuilder(people, map_, times, recording_id=f"av2/{tracks[0].stem}")
    manifest = builder.export_config(
        args.output,
        config,
        format=args.format,
        workers=args.workers,
        ego_id="AV",
        region=lambda actors: Region.from_trajectory(actors["AV"].trajectory, buffer_m=15),
        participant_filter=ParticipantFilter(buffer_m=5),
        map_filter=MapFilter(buffer_m=10, topology_depth=1),
    )
    count = validate_manifests(manifest)
    with manifest.open(encoding="utf-8", newline="") as stream:
        row = next(csv.DictReader(stream))
    scene = Scenario.load(args.output / row["file"])
    print(f"Exported {count} windows to {manifest}")
    print(
        f"First sample: {scene.time_range} ms, {scene.num_frames} frames, "
        f"{scene.num_participants} participants, {len(scene.map_.lanes)} lanes, ego={scene.ego_id!r}"
    )


if __name__ == "__main__":
    main()
