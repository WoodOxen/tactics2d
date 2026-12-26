# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Offline smoke tests for installed samples. No downloads or writes to source data."""

import os
from itertools import islice
from pathlib import Path

import pytest

from tactics2d.dataset_parser import (
    Argoverse2Parser,
    CitySimParser,
    InteractionParser,
    LevelXParser,
    WOMDParser,
)
from tactics2d.map.map_config import HIGHD_MAP_CONFIG
from tactics2d.map.parser import OSMParser
from tactics2d.scenario import MapFilter, Region, Scenario, ScenarioBuilder

pytestmark = [pytest.mark.integration, pytest.mark.private_data, pytest.mark.dataset_parser]


def sample(root, pattern):
    path = next(iter(sorted(root.glob(pattern))), None)
    if path is None:
        pytest.skip(f"Missing local sample {root}/{pattern}")
    return path


def recording(dataset):
    base = Path(os.environ.get("TACTICS2D_DATA_ROOT", "tactics2d/data/trajectory_sample"))
    map_ = None
    if dataset == "AV2":
        pytest.importorskip("fastparquet")
        path = sample(base, "Argoverse/train/*/*.parquet")
        parser = Argoverse2Parser()
        actors, times = parser.parse_trajectory(path.name, path.parent)
        map_ = parser.parse_map(sample(path.parent, "*.json").name, path.parent)
    elif dataset == "highD":
        folder = sample(base, "highD/data/01_tracks.csv").parent
        actors, times = LevelXParser("highD").parse_trajectory(1, str(folder), (0, 10000))
        osm = sample(base.parent, "map/highD/highD_2.osm")
        map_ = OSMParser(lanelet2=True).parse(str(osm), HIGHD_MAP_CONFIG["highD_2"])
    elif dataset == "WOMD":
        path = sample(base, "WOMD/motion_data_one_scenario.tfrecord")
        parser = WOMDParser()
        actors, times = parser.parse_trajectory(0, file=path.name, folder=str(path.parent))
        map_ = parser.parse_map(0, file=path.name, folder=str(path.parent))
    elif dataset == "CitySim":
        root = Path(os.environ.get("CITYSIM_RAW_ROOT", base / "CitySim"))
        path = sample(root, "Intersection B*/Trajectories/IntersectionB-01.csv")
        actors, times = CitySimParser().parse_trajectory(path.name, str(path.parent))
    else:
        path = sample(
            base, "INTERACTION/recorded_trackfiles/DR_USA_Intersection_EP0/vehicle_tracks_000.csv"
        )
        actors, times = InteractionParser().parse_trajectory(0, str(path.parent), (0, 10000))
    return ScenarioBuilder(actors, map_, times, recording_id=dataset)


@pytest.mark.parametrize("dataset", ["AV2", "highD", "WOMD", "CitySim", "INTERACTION"])
def test_real_recording_windows(dataset, tmp_path):
    builder = recording(dataset)
    windows = builder.windows(duration_s=4, fps=10, ego_id="AV" if dataset == "AV2" else None)
    first, second = islice(windows, 2)
    assert first.time_range[1] == second.time_range[0]
    for scene in (first, second):
        path = tmp_path / f"{dataset}_{scene.time_range[0]}.tactics"
        warnings = scene.save(path)
        restored = Scenario.load(path)
        assert restored.frames == scene.frames and len(scene.frames) == 40
        assert restored.participants.keys() == scene.participants.keys()
        assert restored.external_links == scene.external_links
        for pid, actor in restored.participants.items():
            assert actor.trajectory.frames == scene.participants[pid].trajectory.frames
        if scene.map_ is not None:
            assert restored.map_.lanes.keys() == scene.map_.lanes.keys()
            assert restored.map_.regulations.keys() == scene.map_.regulations.keys()
        if dataset == "WOMD":
            signals = [r for r in restored.map_.regulations.values() if r.is_traffic_light()]
            assert signals
            for rule in signals:
                assert rule.custom_tags["states"]
                assert all(
                    scene.time_range[0] <= s["time_ms"] < scene.time_range[1]
                    for s in rule.custom_tags.get("states", [])
                )
        print(
            dataset,
            scene.time_range,
            "actors",
            scene.num_participants,
            "lanes",
            len(scene.map_.lanes) if scene.map_ else 0,
            "warnings",
            len(warnings),
            "invalid outlines",
            sum("Invalid outline" in w for w in warnings),
        )
    if dataset == "AV2":
        local = builder.build(
            start_time_ms=builder.start,
            duration_s=4,
            fps=10,
            ego_id="AV",
            region=lambda p: Region.from_trajectory(p["AV"].trajectory, 15),
            map_filter=MapFilter(topology_depth=1),
        )
        assert 0 < len(local.map_.lanes) <= len(first.map_.lanes)
        local.save(tmp_path / "roi.tactics")
        assert Scenario.load(tmp_path / "roi.tactics").ego.id_ == "AV"
