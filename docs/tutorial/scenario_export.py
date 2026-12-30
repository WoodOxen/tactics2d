# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Convert one Argoverse 2 recording into standalone, non-overlapping samples."""

import argparse
import json
from pathlib import Path

AV2_WINDOW = dict(duration_s=4, fps=10)


def quickstart():
    import os
    from pathlib import Path

    from tactics2d.dataset_parser import Argoverse2Parser
    from tactics2d.scenario import Scenario, ScenarioBuilder
    from tactics2d.traffic import ScenarioReplay, ScenarioStatus

    source = Path(os.environ["AV2_SCENE"])
    (track,) = source.glob("*.parquet")
    result = Argoverse2Parser().parse_trajectory(track.name, source)
    builder = ScenarioBuilder(result.participants, time_range=result.time_range)
    scene = builder.build(start_time_ms=builder.start, **AV2_WINDOW)
    scene.save("window.tactics")

    player = ScenarioReplay(Scenario.load("window.tactics"))
    print(player.frame, list(player.get_observation()))
    while player.scenario_status != ScenarioStatus.COMPLETED:
        states = player.update()
        print(player.frame, list(states))


def parse_av2(track, map_file):
    from tactics2d.dataset_parser import Argoverse2Parser
    from tactics2d.scenario import ScenarioBuilder

    parser = Argoverse2Parser()
    participants, time_range = parser.parse_trajectory(track.name, track.parent)
    map_ = parser.parse_map(map_file.name, map_file.parent)
    return ScenarioBuilder(participants, map_, time_range, recording_id=f"av2/{track.stem}")


def export_windows(builder, output, *, config=None, format="tactics", workers=1):
    from tactics2d.map.extraction import MapFilter
    from tactics2d.scenario import ParticipantFilter, Region

    options = dict(
        format=format,
        workers=workers,
        ego_id="AV",
        region=lambda window: Region.from_trajectory(window["AV"].trajectory, buffer_m=15),
        participant_filter=ParticipantFilter(buffer_m=5),
        map_filter=MapFilter(buffer_m=10, topology_depth=1),
    )
    if config is None:
        return builder.export(output, **AV2_WINDOW, **options)
    return builder.export_config(output, config, **options)


def screen_windows(builder, output):
    from tactics2d.scenario import QualityRules, ScenarioCatalog

    rules = QualityRules(scope="ego", min_observed_coverage=0.9, min_continuous_frames=20)
    manifest = builder.export(output, ego_id="AV", quality_rules=rules, duration_s=4, fps=10)
    catalog = ScenarioCatalog(manifest)
    for batch in catalog.iter_batches(16, workers=2):
        for scene in batch:
            yield scene.id_, scene.quality()


def read_first(manifest):
    import csv

    from tactics2d.scenario import Scenario, validate_manifests

    count = validate_manifests(manifest)
    with manifest.open(encoding="utf-8", newline="") as stream:
        row = next(csv.DictReader(stream))
    return count, Scenario.load(manifest.parent / row["file"])


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="One AV2 directory containing parquet and map JSON"
    )
    parser.add_argument("output", type=Path, help="New or empty destination")
    parser.add_argument("--format", choices=("tactics", "pt"), default="tactics")
    parser.add_argument("--config", type=Path, help="TacticsNet YAML or research profile JSON")
    parser.add_argument("--workers", type=int, default=1)
    return parser


def main():
    parser = argument_parser()
    args = parser.parse_args()
    config = None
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
        if config is None:
            parser.error("Expected a configuration mapping")

    tracks = list(args.source.glob("*.parquet"))
    maps = list(args.source.glob("*.json"))
    if len(tracks) != 1 or len(maps) != 1:
        parser.error("Expected exactly one trajectory parquet and one map JSON")
    builder = parse_av2(tracks[0], maps[0])
    manifest = export_windows(
        builder, args.output, config=config, format=args.format, workers=args.workers
    )
    count, scene = read_first(manifest)
    print(f"Exported {count} windows to {manifest}")
    print(
        f"First sample: {scene.time_range} ms, {scene.num_frames} frames, "
        f"{scene.num_participants} participants, {len(scene.map_.lanes)} lanes, ego={scene.ego_id!r}"
    )


if __name__ == "__main__":
    main()
