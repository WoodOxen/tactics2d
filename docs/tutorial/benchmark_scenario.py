# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Benchmark highD 01 with its OSM map. Print one JSON record per measured run."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from tactics2d.dataset_parser import LevelXParser
from tactics2d.map.parser import OSMParser
from tactics2d.scenario import ScenarioBuilder, benchmark_export


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Parent directory of trajectory_sample and map")
    parser.add_argument("--workers", nargs="+", type=int, default=[1])
    parser.add_argument("--backend", choices=["thread", "process"], default="thread")
    parser.add_argument("--batch-size", type=int, help="Run a second pass in batches")
    parser.add_argument("--read-workers", type=int, default=1)
    parser.add_argument("--compression-level", type=int, choices=range(10))
    parser.add_argument("--format", choices=["tactics", "pt"], default="tactics")
    parser.add_argument("--limit", type=int, help="Maximum windows per run")
    parser.add_argument("--directory", type=Path, help="Existing scratch directory")
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    source = args.root / "trajectory_sample/highD/data"
    levelx = LevelXParser("highD")
    config = levelx.parse_recording(1, source)["map_config"]
    actors, times = levelx.parse_trajectory(1, source)
    m = OSMParser(lanelet2=True).parse(str(args.root / "map/highD" / config["osm_file"]), config)
    builder = ScenarioBuilder(actors, m, times, recording_id="highD/01")
    for run in range(args.repeat):
        # Rotate execution order to distribute first-run effects.
        i = run % len(args.workers)
        for workers in args.workers[i:] + args.workers[:i]:
            result = benchmark_export(
                builder,
                duration_s=4,
                fps=10,
                workers=workers,
                backend=args.backend,
                batch_size=args.batch_size,
                read_workers=args.read_workers,
                format=args.format,
                compression_level=args.compression_level,
                limit=args.limit,
                directory=args.directory,
            )
            print(
                json.dumps(
                    dict(
                        run=run + 1,
                        **asdict(result),
                        samples_per_second=result.samples_per_second,
                        bytes_per_sample=result.bytes_per_sample,
                        batch_samples_per_second=result.batch_samples_per_second,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
