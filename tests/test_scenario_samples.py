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
    NuPlanParser,
    WOMDParser,
)
from tactics2d.map.map_config import (
    EXID_MAP_CONFIG,
    HIGHD_MAP_CONFIG,
    IND_MAP_CONFIG,
    INTERACTION_MAP_CONFIG,
    ROUND_MAP_CONFIG,
)
from tactics2d.map.parser import OSMParser
from tactics2d.scenario import MapFilter, QualityRules, Region, Scenario, ScenarioBuilder

pytestmark = [pytest.mark.integration, pytest.mark.private_data, pytest.mark.dataset_parser]


def sample(root, pattern):
    path = next(iter(sorted(root.glob(pattern))), None)
    if path is None:
        pytest.skip(f"Missing local sample {root}/{pattern}")
    return path


LEVELX_MAPS = {
    "highD": HIGHD_MAP_CONFIG,
    "inD": IND_MAP_CONFIG,
    "rounD": ROUND_MAP_CONFIG,
    "exiD": EXID_MAP_CONFIG,
}


def recording(dataset):
    base = Path(os.environ.get("TACTICS2D_DATA_ROOT", "tactics2d/data/trajectory_sample"))
    map_ = None
    if dataset == "AV2":
        pytest.importorskip("fastparquet")
        path = sample(base, "Argoverse/train/*/*.parquet")
        parser = Argoverse2Parser()
        actors, times = parser.parse_trajectory(path.name, path.parent)
        map_ = parser.parse_map(sample(path.parent, "*.json").name, path.parent)
    elif dataset in LEVELX_MAPS or dataset == "uniD":
        index = 1 if dataset == "highD" else 0
        folder = sample(base, f"{dataset}/data/{index:02d}_tracks.csv").parent
        parser = LevelXParser(dataset)
        actors, times = parser.parse_trajectory(index, str(folder), (0, 10000))
        if dataset in LEVELX_MAPS:
            name = f"{dataset}_{int(parser.get_location(index, str(folder)))}"
            osm = sample(base.parent, f"map/{dataset}/{name}.osm")
            map_ = OSMParser(lanelet2=True).parse(str(osm), LEVELX_MAPS[dataset][name])
    elif dataset.startswith("NuPlan/"):
        split = dataset.split("/")[1]
        db = sample(base, f"NuPlan/data/cache/{split}/*.db")
        actors, times = NuPlanParser().parse_trajectory(db.name, str(db.parent))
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
        name = "DR_USA_Intersection_" + dataset.split("/")[1]
        path = sample(base, f"INTERACTION/recorded_trackfiles/{name}/vehicle_tracks_000.csv")
        actors, times = InteractionParser().parse_trajectory(0, str(path.parent), (0, 10000))
        if name == "DR_USA_Intersection_GL":
            osm = sample(base.parent, f"map/INTERACTION/{name}.osm")
            map_ = OSMParser(lanelet2=True).parse(str(osm), INTERACTION_MAP_CONFIG[name])
    return ScenarioBuilder(actors, map_, times, recording_id=dataset)


@pytest.mark.parametrize(
    "dataset",
    [
        "AV2",
        "highD",
        "WOMD",
        "CitySim",
        "INTERACTION/EP0",
        "INTERACTION/GL",
        "inD",
        "rounD",
        "exiD",
        "uniD",
        "NuPlan/train_boston",
        "NuPlan/train_pittsburgh",
        "NuPlan/train_singapore",
        "NuPlan/train_vegas_1",
        "NuPlan/test",
        "NuPlan/val",
    ],
)
def test_real_recording_windows(dataset, tmp_path):
    builder = recording(dataset)
    windows = builder.windows(duration_s=4, fps=10, ego_id="AV" if dataset == "AV2" else None)
    first, second = islice(windows, 2)
    assert first.time_range[1] == second.time_range[0]
    for scene in (first, second):
        path = tmp_path / f"scene_{scene.time_range[0]}.tactics"
        warnings = scene.save(path)
        restored = Scenario.load(path)
        rules = QualityRules(
            scope="all",
            min_coverage=0.5,
            min_observed_coverage=0.25,
            min_continuous_frames=4,
            max_speed_mps=80,
            max_accel_mps2=20,
            proximity_m=15,
            min_proximity_frames=3,
            min_lane_fraction=0.5,
        )
        report = rules.evaluate(restored)
        assert report == rules.evaluate(scene)
        assert len(report.tracks) == scene.num_participants
        assert all(0 <= track.observed_coverage <= track.coverage <= 1 for track in report.tracks)
        if scene.map_ is None:
            assert all(track.lane_fraction is None for track in report.tracks)
        assert restored.frames == scene.frames and len(scene.frames) == 40
        assert restored.participants.keys() == scene.participants.keys()
        assert restored.external_links == scene.external_links
        assert sorted(restored.validate()) == sorted(warnings)
        for pid, actor in restored.participants.items():
            original = scene.participants[pid]
            assert actor.trajectory.frames == original.trajectory.frames
            if dataset.startswith("NuPlan/"):
                assert actor.source_id == original.source_id
            for frame, state in actor.trajectory.history_states.items():
                expected = original.trajectory.get_state(frame)
                assert state.location == expected.location
                for field in ("length", "width", "height", "confidence"):
                    if hasattr(expected, field):
                        assert getattr(state, field) == getattr(expected, field)
        if scene.map_ is not None:
            assert restored.map_.boundary == pytest.approx(scene.map_.boundary)
            assert restored.map_.lanes.keys() == scene.map_.lanes.keys()
            for key, lane in scene.map_.lanes.items():
                other = restored.map_.lanes[key]
                assert other.successors == lane.successors
                assert other.predecessors == lane.predecessors
                assert other.left_neighbors == lane.left_neighbors
                assert other.right_neighbors == lane.right_neighbors
            assert restored.map_.regulations.keys() == scene.map_.regulations.keys()
        if dataset == "WOMD":
            signals = [r for r in restored.map_.regulations.values() if r.is_traffic_light()]
            assert signals
            for rule in signals:
                assert rule.custom_tags["states"]
                assert (
                    rule.custom_tags["states"]
                    == scene.map_.regulations[rule.id_].custom_tags["states"]
                )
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
