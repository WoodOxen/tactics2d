# Copyright (C) 2024, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Test dataset parsers against recorded samples."""

import shutil
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

from tactics2d.dataset_parser import (
    Argoverse2Parser,
    CitySimParser,
    InteractionParser,
    LevelXParser,
    NGSIMParser,
    NuPlanParser,
    WOMDParser,
)
from tactics2d.dataset_parser.parse_driveinsightd import DriveInsightDParser
from tactics2d.map.map_config import NUPLAN_MAP_CONFIG

pytestmark = pytest.mark.dataset_parser


@pytest.mark.parametrize(
    "sub_folder, expected",
    [
        ("train/0a0a2bb7-c4f4-44cd-958a-9ee15cb34aca", 40),
        ("test/0a0af725-fbc3-41de-b969-3be718f694e2", 19),
        ("val/00a0ec58-1fb9-4a2b-bfd7-f4e5da7a9eff", 73),
    ],
)
@pytest.mark.private_data
def test_argoverse2_parser(sample_path, sub_folder, expected):
    folder = sample_path("Argoverse") / sub_folder
    dataset_parser = Argoverse2Parser()
    map_file = next(folder.glob("*.json")).name
    trajectory_file = next(folder.glob("*.parquet")).name

    participants, _ = dataset_parser.parse_trajectory(trajectory_file, folder)
    map_ = dataset_parser.parse_map(map_file, folder)

    assert len(participants) == expected
    lanes = map_.lanes
    assert any(lane.successors for lane in lanes.values())
    assert any(lane.left_neighbors or lane.right_neighbors for lane in lanes.values())
    for lane in lanes.values():
        assert lane.left_neighbors | lane.right_neighbors <= lanes.keys()
        for successor_id in lane.successors:
            assert lane.id_ in lanes[successor_id].predecessors


@pytest.mark.parametrize("ids, expected", [(None, 136), ([1, 2, 3], 3)])
@pytest.mark.private_data
def test_citysim_parser(sample_path, ids, expected):
    sample = sample_path(
        "CitySim/Intersection B (Non-Signalized Intersection)/Trajectories/IntersectionB-01.csv"
    )
    participants, _ = CitySimParser().parse_trajectory(sample.name, sample.parent, ids=ids)
    assert len(participants) == expected
    if ids is not None:
        assert set(participants) == set(ids)


@pytest.mark.slow
@pytest.mark.usefixtures("bulk_recording")
@pytest.mark.parametrize(
    "dataset, file_id, time_range, expected",
    [
        ("highD", "01_recordingMeta.csv", (-float("inf"), float("inf")), 1047),
        ("inD", "0", None, 384),
        ("rounD", "00", None, 348),
        ("exiD", "01_tracks.csv", None, 871),
        ("uniD", "00_tracksMeta.csv", None, 362),
    ],
)
@pytest.mark.private_data
def test_levelx_parser(sample_path, dataset, file_id, time_range, expected):
    folder = sample_path(dataset) / "data"
    parser = LevelXParser(dataset)
    participants, actual_time_range = parser.parse_trajectory(file_id, folder, time_range)
    assert len(participants) == expected
    assert actual_time_range == parser.get_time_range(file_id, folder)


@pytest.mark.private_data
def test_interaction_parser(sample_path):
    folder = sample_path("INTERACTION") / "recorded_trackfiles/DR_USA_Intersection_EP0"
    parser = InteractionParser()
    participants, actual_time_range = parser.parse_trajectory(0, folder)
    assert len(participants) == 97
    assert actual_time_range == parser.get_time_range(0, folder)


@pytest.mark.slow
@pytest.mark.private_data
@pytest.mark.usefixtures("bulk_recording")
def test_dlp_parser(dlp_recording):
    parser, folder = dlp_recording
    participants, (first, last) = parser.parse_trajectory(12, folder)
    assert len(participants) == 342
    assert first < last


@pytest.mark.private_data
def test_ngsim_parser(sample_path):
    participants, _ = NGSIMParser().parse_trajectory(
        "trajectories-0750am-0805am.csv", sample_path("NGSIM"), ids=[2, 4]
    )
    assert set(participants) == {2, 4}


@pytest.mark.private_data
def test_ngsim_metadata(sample_path, tmp_path):
    file = "trajectories-0750am-0805am.csv"
    shutil.copyfile(sample_path("NGSIM") / file, tmp_path / file)
    parser = NGSIMParser()
    parser.extract_meta_data(file, tmp_path)
    metadata = pd.read_csv(tmp_path / "trajectories-0750am-0805am-meta.csv")
    participants, actual_time_range = parser.parse_trajectory(file, tmp_path)
    assert not metadata.empty and metadata.Vehicle_ID.is_unique
    assert set(metadata.Vehicle_ID) == participants.keys()
    assert actual_time_range == (100 * metadata.Start_Frame.min(), 100 * metadata.End_Frame.max())


@pytest.mark.parametrize(
    "file_name, time_range, expected",
    [
        (
            "train_boston/2021.08.26.18.24.36_veh-28_00578_00663.db",
            None,
            {"participants": 343, "location": "us-ma-boston"},
        ),
        (
            "train_pittsburgh/2021.09.13.19.54.06_veh-45_00781_00843.db",
            None,
            {"participants": 57, "location": "us-pa-pittsburgh-hazelwood"},
        ),
        (
            "train_singapore/2021.09.29.01.04.10_veh-49_00808_00872.db",
            (-float("inf"), float("inf")),
            {"participants": 35, "location": "sg-one-north"},
        ),
        (
            "train_vegas_1/2021.05.18.21.31.22_veh-30_00062_00160.db",
            (-float("inf"), float("inf")),
            {"participants": 285, "location": "las_vegas"},
        ),
        (
            "val/2021.08.24.12.39.05_veh-42_01860_01929.db",
            None,
            {"participants": 45, "location": "us-pa-pittsburgh-hazelwood"},
        ),
        (
            "test/2021.09.16.14.14.03_veh-45_00441_00502.db",
            None,
            {"participants": 48, "location": "us-pa-pittsburgh-hazelwood"},
        ),
    ],
)
@pytest.mark.private_data
def test_nuplan_parser(sample_path, file_name, time_range, expected):
    folder = sample_path("NuPlan")
    folder_path = str(folder / "data/cache")
    map_folder_path = folder.parents[1] / "map/NuPlan"
    if (map_folder_path / "maps").is_dir():
        map_folder_path /= "maps"

    parser = NuPlanParser()
    participants, actual_time_range = parser.parse_trajectory(file_name, folder_path, time_range)
    location = parser.get_location(file_name, folder_path)
    assert len(participants) == expected["participants"]
    assert actual_time_range[0] <= actual_time_range[1]
    assert location == expected["location"]
    assert all(isinstance(pid, int) for pid in participants)
    render_ids = {pid + 0.5 for pid in participants}
    assert len(participants.keys() | render_ids) == 2 * len(participants)
    assert all(hasattr(participant, "source_id") for participant in participants.values())
    assert any(participant.type_ == "vehicle" for participant in participants.values())
    assert any(
        hasattr(state, "confidence") and hasattr(state, "length") and hasattr(state, "width")
        for participant in participants.values()
        for state in participant.trajectory.history_states.values()
    )
    map_config = NUPLAN_MAP_CONFIG[location]
    map_path = Path(map_config["folder"]) / map_config["gpkg_file"]
    if (map_folder_path / map_path).is_file():
        map_ = parser.parse_map(str(map_path), str(map_folder_path))
        assert map_.roadlines and map_.junctions
        assert any(lane.centerline() is not None for lane in map_.lanes.values())
        assert any(lane.successors for lane in map_.lanes.values())
        assert any(lane.left_neighbors or lane.right_neighbors for lane in map_.lanes.values())
        assert any(
            regulation.subtype == "traffic_light" for regulation in map_.regulations.values()
        )
        assert any(area.subtype == "crosswalk" for area in map_.areas.values())


@pytest.mark.parametrize(
    "file_name, scenario_id, expected",
    [
        (
            "uncompressed_scenario_training_training.tfrecord-00001-of-01000",
            "610c7fcfe8e7eb4d",
            {
                "time_range": (0, 9000),
                "classes": {"Vehicle": 44, "Pedestrian": 42, "Cyclist": 21},
                "areas": {"crosswalk": 6, "drivable_area": 10},
                "regs": {"traffic_light": 11},
                "lane_count": 79,
                "roadline_count": 63,
            },
        ),
        (
            "uncompressed_scenario_validation_interactive_validation_interactive.tfrecord-00000-of-00150",
            "234dfbe99b740c80",
            {
                "time_range": (0, 8997),
                "classes": {"Vehicle": 52, "Pedestrian": 2, "Cyclist": 1},
                "areas": {"crosswalk": 32, "speed_bump": 18, "drivable_area": 36},
                "regs": {"stop_sign": 10, "traffic_light": 6},
                "lane_count": 664,
                "roadline_count": 143,
            },
        ),
        (
            "uncompressed_scenario_validation_validation.tfrecord-00001-of-00150",
            None,
            {
                "time_range": (0, 9002),
                "classes": {"Vehicle": 202, "Pedestrian": 6},
                "areas": {"crosswalk": 14, "speed_bump": 7, "drivable_area": 20},
                "regs": {"stop_sign": 2, "traffic_light": 13},
                "lane_count": 327,
                "roadline_count": 111,
            },
        ),
    ],
)
@pytest.mark.private_data
def test_womd_parser_official_shards(sample_path, file_name, scenario_id, expected):
    folder_path = sample_path("WOMD")
    parser = WOMDParser()
    participants, actual_time_range = parser.parse_trajectory(
        scenario_id, file=file_name, folder=folder_path
    )
    map_ = parser.parse_map(scenario_id, file=file_name, folder=folder_path)

    assert actual_time_range == expected["time_range"]
    assert Counter(type(p).__name__ for p in participants.values()) == expected["classes"]
    assert Counter(area.subtype for area in map_.areas.values()) == expected["areas"]
    assert Counter(reg.subtype for reg in map_.regulations.values()) == expected["regs"]
    assert len(map_.lanes) == expected["lane_count"]
    assert len(map_.roadlines) == expected["roadline_count"]

    for lane in map_.lanes.values():
        assert lane.explicit_centerline is not None
        assert lane.left_side is not None and len(lane.left_side.coords) >= 2
        assert lane.right_side is not None and len(lane.right_side.coords) >= 2
    for reg in map_.regulations.values():
        if reg.subtype == "traffic_light":
            assert reg.dynamic and reg.is_traffic_light()
            assert reg.custom_tags["states"]
            assert any(reg.applies_to_lane(lane_id) for lane_id in reg.ways)
            assert reg.state_at() is not None and reg.stop_point_at() is not None


@pytest.mark.parametrize(
    "scenario_id, folder, map_name, expected",
    [
        ("6", "jp_taito", "jp_taito.xodr", 13),
        ("11", "cz_zlin", "cz_zlin.xodr", None),
        ("4464", "us_coldwater", "usa_coldwater.xodr", None),
    ],
)
@pytest.mark.private_data
def test_driveinsightd_parser(
    trajectory_root, scenario_id: str, folder: str, map_name: str, expected
):
    folder = str(trajectory_root / "DriveInsightD" / folder)
    if not Path(folder).is_dir():
        pytest.skip(f"Dataset folder not found: {folder}")

    scene = DriveInsightDParser().parse(scenario_id=scenario_id, folder=folder, map_name=map_name)
    assert scene["scenario_id"] == scenario_id
    assert scene["map"] is not None
    assert scene["participants"]
    assert scene["time_range"][0] <= scene["time_range"][1]
    if expected is not None:
        assert len(scene["participants"]) == expected
