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
from tactics2d.scenario import MapFilter, Region, Scenario, ScenarioBuilder

pytestmark = [pytest.mark.integration, pytest.mark.private_data, pytest.mark.dataset_parser]


def sample(root, pattern):
    path = next(iter(sorted(root.glob(pattern))), None)
    if path is None:
        pytest.skip(f"Missing local sample {root}/{pattern}")
    return path


# Recording ID, participants in the first 10 seconds, optional map configuration.
LEVELX_RECORDINGS = {
    "highD": (1, 20, HIGHD_MAP_CONFIG),
    "inD": (0, 10, IND_MAP_CONFIG),
    "rounD": (0, 12, ROUND_MAP_CONFIG),
    "exiD": (1, 38, EXID_MAP_CONFIG),
    "uniD": (0, 47, None),
}


def recording(dataset, base):
    map_ = None
    if dataset == "AV2":
        pytest.importorskip("fastparquet")
        path = sample(base, "Argoverse/train/*/*.parquet")
        parser = Argoverse2Parser()
        actors, times = parser.parse_trajectory(path.name, path.parent)
        map_ = parser.parse_map(sample(path.parent, "*.json").name, path.parent)
    elif dataset in LEVELX_RECORDINGS:
        index, expected, maps = LEVELX_RECORDINGS[dataset]
        folder = sample(base, f"{dataset}/data/{index:02d}_tracks.csv").parent
        parser = LevelXParser(dataset)
        actors, times = parser.parse_trajectory(index, str(folder), (0, 10000))
        assert len(actors) == expected
        assert 0 <= times[0] <= times[1] <= 10000
        if maps is not None:
            name = f"{dataset}_{int(parser.get_location(index, str(folder)))}"
            osm = sample(base.parent, f"map/{dataset}/{name}.osm")
            map_ = OSMParser(lanelet2=True).parse(str(osm), maps[name])
    elif dataset == "NuPlan":
        # All six logs are checked by test_nuplan_parser. Use one for scene serialization.
        db = sample(base, "NuPlan/data/cache/train_boston/*.db")
        actors, times = NuPlanParser().parse_trajectory(db.name, str(db.parent))
    elif dataset == "WOMD":
        path = sample(base, "WOMD/motion_data_one_scenario.tfrecord")
        parser = WOMDParser()
        actors, times = parser.parse_trajectory(file=path.name, folder=str(path.parent))
        map_ = parser.parse_map(file=path.name, folder=str(path.parent))
    elif dataset == "CitySim":
        root = Path(os.environ.get("CITYSIM_RAW_ROOT", base / "CitySim"))
        path = sample(root, "Intersection B*/Trajectories/IntersectionB-01.csv")
        actors, times = CitySimParser().parse_trajectory(path.name, str(path.parent))
    else:
        name = "DR_USA_Intersection_" + dataset.split("/")[1]
        path = sample(base, f"INTERACTION/recorded_trackfiles/{name}/vehicle_tracks_000.csv")
        actors, times = InteractionParser().parse_trajectory(0, str(path.parent), (0, 10000))
        assert 0 <= times[0] <= times[1] <= 10000
        if name == "DR_USA_Intersection_EP0":
            assert len(actors) == 5
        if name == "DR_USA_Intersection_GL":
            osm = sample(base.parent, f"map/INTERACTION/{name}.osm")
            map_ = OSMParser(lanelet2=True).parse(str(osm), INTERACTION_MAP_CONFIG[name])
    return ScenarioBuilder(actors, map_, times, recording_id=dataset)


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
