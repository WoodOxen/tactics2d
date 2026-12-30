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
from tactics2d.map.extraction import MapFilter
from tactics2d.map.map_config import INTERACTION_MAP_CONFIG
from tactics2d.map.parser import OSMParser
from tactics2d.scenario import QualityRules, Region, Scenario, ScenarioBuilder

pytestmark = [pytest.mark.integration, pytest.mark.private_data, pytest.mark.dataset_parser]


def sample(root, pattern):
    path = next(iter(sorted(root.glob(pattern))), None)
    if path is None:
        pytest.skip(f"Missing local sample {root}/{pattern}")
    return path


# Recording ID, participants in the first 10 seconds.
LEVELX_RECORDINGS = {
    "highD": (1, 20),
    "inD": (0, 10),
    "rounD": (0, 12),
    "exiD": (1, 38),
    "uniD": (0, 47),
}


def recording(dataset, base):
    map_ = None
    if dataset == "AV2":
        pytest.importorskip("fastparquet")
        path = sample(base, "Argoverse/train/*/*.parquet")
        parser = Argoverse2Parser()
        participants, time_range = parser.parse_trajectory(path.name, path.parent)
        map_ = parser.parse_map(sample(path.parent, "*.json").name, path.parent)
    elif dataset in LEVELX_RECORDINGS:
        index, expected = LEVELX_RECORDINGS[dataset]
        folder = sample(base, f"{dataset}/data/{index:02d}_tracks.csv").parent
        parser = LevelXParser(dataset)
        participants, time_range = parser.parse_trajectory(index, folder, (0, 10000))
        assert len(participants) == expected
        assert 0 <= time_range[0] <= time_range[1] <= 10000
        # Use the recording's own calibration. Some locations have no matching OSM file.
        config = parser.parse_recording(index, folder)["map_config"]
        if "osm_file" in config:
            osm = sample(base.parent, f"map/{dataset}/{config['osm_file']}")
            map_ = OSMParser(lanelet2=True).parse(str(osm), config)
    elif dataset == "NuPlan":
        # All six logs are checked by test_nuplan_parser. Use one for scene serialization.
        db = sample(base, "NuPlan/data/cache/train_boston/*.db")
        participants, time_range = NuPlanParser().parse_trajectory(db.name, str(db.parent))
    elif dataset == "WOMD":
        path = sample(base, "WOMD/motion_data_one_scenario.tfrecord")
        parser = WOMDParser()
        participants, time_range = parser.parse_trajectory(file=path.name, folder=str(path.parent))
        map_ = parser.parse_map(file=path.name, folder=str(path.parent))
    elif dataset == "CitySim":
        root = Path(os.environ.get("CITYSIM_RAW_ROOT", base / "CitySim"))
        path = sample(root, "Intersection B*/Trajectories/IntersectionB-01.csv")
        participants, time_range = CitySimParser().parse_trajectory(path.name, str(path.parent))
    else:
        name = "DR_USA_Intersection_" + dataset.split("/")[1]
        path = sample(base, f"INTERACTION/recorded_trackfiles/{name}/vehicle_tracks_000.csv")
        participants, time_range = InteractionParser().parse_trajectory(
            0, str(path.parent), (0, 10000)
        )
        assert 0 <= time_range[0] <= time_range[1] <= 10000
        if name == "DR_USA_Intersection_EP0":
            assert len(participants) == 5
        if name == "DR_USA_Intersection_GL":
            osm = sample(base.parent, f"map/INTERACTION/{name}.osm")
            map_ = OSMParser(lanelet2=True).parse(str(osm), INTERACTION_MAP_CONFIG[name])
    return ScenarioBuilder(participants, map_, time_range, recording_id=dataset)


@pytest.mark.parametrize(
    "dataset",
    ["AV2", *LEVELX_RECORDINGS, "WOMD", "CitySim", "INTERACTION/EP0", "INTERACTION/GL", "NuPlan"],
)
def test_real_recording_windows(dataset, tmp_path, trajectory_root):
    builder = recording(dataset, trajectory_root)
    windows = builder.windows(duration_s=4, fps=10, ego_id="AV" if dataset == "AV2" else None)
    first, second = islice(windows, 2)
    assert first.time_range[1] == second.time_range[0]
    for scene in (first, second):
        path = tmp_path / f"scene_{scene.time_range[0]}.tactics"
        warnings = scene.save(path)
        restored = Scenario.load(path)
        assert restored.metadata["recording_id"] == dataset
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
            if dataset == "NuPlan":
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
