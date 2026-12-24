#! python3
# Copyright (C) 2024, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for dataset parser."""


import sys

sys.path.append(".")
sys.path.append("..")

import logging
import os
import pickle
import struct
import time
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

import geopandas as gpd
import pandas as pd
import pyogrio
import pytest
import shapely
from shapely.geometry import LineString, Point, Polygon, box

from tactics2d.dataset_parser import (
    Argoverse2Parser,
    CitySimParser,
    DLPParser,
    InteractionParser,
    LevelXParser,
    NGSIMParser,
    NuPlanParser,
    PINNSParser,
    WOMDParser,
)
from tactics2d.dataset_parser.parse_driveinsightd import DriveInsightDParser
from tactics2d.dataset_parser.womd_proto import scenario_pb
from tactics2d.map.map_config import NUPLAN_MAP_CONFIG


def _get_pinns_dataset_folder():
    folder = os.environ.get("PINNS_DATASET_PATH")
    if folder is None:
        folder = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "..", "PINNS_dataset")
        )
    return folder


@pytest.mark.dataset_parser
@pytest.mark.parametrize(
    "sub_folder, expected",
    [
        ("train/0a0a2bb7-c4f4-44cd-958a-9ee15cb34aca", 40),
        ("test/0a0af725-fbc3-41de-b969-3be718f694e2", 19),
        ("val/00a0ec58-1fb9-4a2b-bfd7-f4e5da7a9eff", 73),
    ],
)
def test_argoverse2_parser(sub_folder, expected):
    dataset_folder = "./tactics2d/data/trajectory_sample/Argoverse"
    folder = Path(dataset_folder) / sub_folder
    dataset_parser = Argoverse2Parser()
    files = [p.name for p in Path(folder).iterdir()]
    map_file = [file for file in files if ".json" in file][0]
    trajectory_files = [file for file in files if ".parquet" in file][0]

    t1 = time.time()
    participants, _ = dataset_parser.parse_trajectory(trajectory_files, folder)
    t2 = time.time()
    map_ = dataset_parser.parse_map(map_file, folder)
    t3 = time.time()

    assert len(participants) == expected
    lanes = map_.lanes
    assert any(lane.successors for lane in lanes.values())
    assert any(lane.left_neighbors or lane.right_neighbors for lane in lanes.values())
    for lane in lanes.values():
        assert lane.left_neighbors | lane.right_neighbors <= lanes.keys()
        for successor_id in lane.successors:
            assert lane.id_ in lanes[successor_id].predecessors

    logging.info(f"The time needed to parse an Argoverse trajectory file: {t2 - t1}s")
    logging.info(f"The time needed to parse an Argoverse map file: {t3 - t2}s")


@pytest.mark.dataset_parser
@pytest.mark.parametrize("ids, expected", [(None, 136), ([1, 2, 3], 3)])
def test_citysim_parser(ids, expected):
    folder = "./tactics2d/data/trajectory_sample/CitySim/Intersection B (Non-Signalized Intersection)/Trajectories"
    file = "IntersectionB-01.csv"
    dataset_parser = CitySimParser()

    t1 = time.time()
    participants, _ = dataset_parser.parse_trajectory(file, folder, ids=ids)
    t2 = time.time()

    assert len(participants) == expected
    logging.info(f"The time needed to parse a CitySim trajectory file: {t2 - t1}s")


@pytest.mark.dataset_parser
@pytest.mark.parametrize(
    "dataset, file_id, stamp_range, expected",
    [
        ("highD", 1, (-float("inf"), float("inf")), 1047),
        ("inD", "0", (-float("inf"), float("inf")), 384),
        ("rounD", "00", (-float("inf"), float("inf")), 348),
        ("exiD", "01_tracks.csv", None, 871),
        ("uniD", "00_tracksMeta.csv", None, 362),
        ("highD", "01_recordingMeta.csv", (0, 10000), 20),
        ("inD", 0, (0, 10000), 10),
        ("rounD", 0, (0, 10000), 12),
        ("exiD", 1, (0, 10000), 38),
        ("uniD", 0, (0, 10000), 47),
    ],
)
def test_levelx_parser(dataset: str, file_id: int, stamp_range: tuple, expected: int):
    file_path = f"./tactics2d/data/trajectory_sample/{dataset}/data/"

    dataset_parser = LevelXParser(dataset)

    t1 = time.time()
    participants, _ = dataset_parser.parse_trajectory(file_id, file_path, stamp_range)
    t2 = time.time()

    assert len(participants) == expected
    logging.info(f"The time needed to parse a {dataset} scenario: {t2 - t1}s")


@pytest.mark.dataset_parser
@pytest.mark.parametrize(
    "file_id, stamp_range, expected",
    [(0, None, 97), (0, (-float("inf"), float("inf")), 97), (0, (0, 10000), 5)],
)
def test_interaction_parser(file_id: int, stamp_range: tuple, expected: int):
    folder_path = (
        "./tactics2d/data/trajectory_sample/INTERACTION/recorded_trackfiles/DR_USA_Intersection_EP0"
    )
    dataset_parser = InteractionParser()

    t1 = time.time()
    participants, _ = dataset_parser.parse_trajectory(file_id, folder_path, stamp_range)
    t2 = time.time()

    assert len(participants) == expected
    logging.info(f"The time needed to parse an INTERACTION scenario: {t2 - t1}s")


@pytest.mark.dataset_parser
def test_pinns_parser():
    folder = _get_pinns_dataset_folder()
    if not os.path.isdir(folder):
        pytest.skip(f"PINNS dataset folder not found: {folder}")

    file_name = "america_crossroad_summer_daytime_sunny_0.txt"
    dataset_parser = PINNSParser()

    t1 = time.time()
    participants, actual_time_range = dataset_parser.parse_trajectory(file_name, folder)
    t2 = time.time()

    scene_info = dataset_parser.get_scene_info(file_name, folder)
    filtered_participants, filtered_time_range = dataset_parser.parse_trajectory(
        file_name, folder, time_range=(0, 1000), ids=[0, 2]
    )

    assert len(participants) == 53
    assert actual_time_range == (0, 41100)
    assert scene_info["location"] == "america"
    assert scene_info["scene"] == "crossroad"
    assert scene_info["fps"] == 30.0
    assert {"pts_2d", "pts_3d", "x_min", "x_max", "y_min", "y_max"} <= set(scene_info.keys())

    assert set(filtered_participants.keys()) == {0, 2}
    assert filtered_time_range[0] >= 0
    assert filtered_time_range[1] <= 1000
    assert any(type(participant).__name__ == "Vehicle" for participant in participants.values())
    assert any(
        type(participant).__name__ == "Pedestrian" for participant in participants.values()
    )

    participant = participants[0]
    state = participant.trajectory.initial_state
    assert participant.source_id == 0
    assert participant.scene_name == "america_crossroad_summer_daytime_sunny"
    assert participant.type_ == "car"
    assert participant.trajectory.fps == 30.0
    assert state.frame == 33
    assert state.source_frame == 1
    assert state.x == pytest.approx(3.552340)
    assert state.y == pytest.approx(24.009134)
    assert state.image_x == pytest.approx(82.9)
    assert state.image_y == pytest.approx(569.78)
    assert state.image_width == pytest.approx(86.8)
    assert state.image_height == pytest.approx(50.84)
    assert state.confidence == pytest.approx(1.0)
    assert state.interaction_id == -1

    logging.info(f"The time needed to parse a PINNS scenario: {t2 - t1}s")

#新增。测试 PINNS Parser 的数据读取、字段解析、格式校验、过滤功能和异常处理
@pytest.mark.dataset_parser
def test_pinns_map_inference(tmp_path):
    folder = _get_pinns_dataset_folder()
    if not os.path.isdir(folder):
        pytest.skip(f"PINNS dataset folder not found: {folder}")

    file_name = "america_crossroad_summer_daytime_sunny_0.txt"
    dataset_parser = PINNSParser()

    map_ = dataset_parser.parse_map(file_name, folder, max_lanes=8)
    output_path = tmp_path / "pinns_inferred_map.png"
    dataset_parser.draw_map(file_name, folder, str(output_path), max_lanes=8)

    assert map_.name == "PINNS_america_crossroad_summer_daytime_sunny"
    assert map_.scenario_type == "crossroad"
    assert map_.country == "america"
    assert map_.customs["generation"] == "inferred_from_trajectories"
    assert {"scene_boundary", "inferred_drivable_area", "inferred_interaction_area"} <= set(
        map_.areas.keys()
    )
    assert len(map_.roadlines) > 0
    assert len(map_.lanes) > 0
    assert all(lane.custom_tags["inferred"] for lane in map_.lanes.values())
    assert all(lane.centerline() is not None for lane in map_.lanes.values())
    assert map_.boundary[0] <= 0
    assert map_.boundary[1] >= 30
    assert output_path.exists()
    assert output_path.stat().st_size > 0


@pytest.mark.dataset_parser
def test_pinns_parser_exceptions(tmp_path):
    dataset_root = tmp_path / "PINNS"
    label_folder = dataset_root / "labels"
    calib_folder = dataset_root / "videos" / "test_scene"
    label_folder.mkdir(parents=True)
    calib_folder.mkdir(parents=True)
    (calib_folder / "calib.json").write_text('{"fps": 30.0}', encoding="utf-8")

    dataset_parser = PINNSParser()

    bad_class_file = label_folder / "test_scene_0.txt"
    bad_class_file.write_text(
        "0 Bike 1 1.0 2.0 1.0 3.0 4.0 5.0 6.0 -1 0.0\n",
        encoding="utf-8",
    )
    with pytest.raises(KeyError):
        dataset_parser.parse_trajectory("test_scene_0.txt", str(dataset_root))

    incomplete_file = label_folder / "test_scene_1.txt"
    incomplete_file.write_text("0 Car 1 1.0\n", encoding="utf-8")
    with pytest.raises(ValueError):
        dataset_parser.parse_trajectory("test_scene_1.txt", str(dataset_root))

    with pytest.raises(FileNotFoundError):
        dataset_parser.parse_trajectory("not_existing.txt", str(dataset_root))


@pytest.mark.dataset_parser
@pytest.mark.parametrize(
    "file_id, stamp_range, expected",
    [
        (12, None, 342),
        ("DJI_0012_frames.json", (-float("inf"), float("inf")), 342),
        ("12", (0, 10000), 252),
    ],
)
def test_dlp_parser(file_id: int, stamp_range: tuple, expected: int):
    zip_path = "./tactics2d/data/trajectory_sample/DLP.zip"
    unzip_path = "./tactics2d/data/trajectory_sample"
    file_path = "./tactics2d/data/trajectory_sample/DLP"

    with ZipFile(zip_path, "r") as zipObj:
        zipObj.extractall(unzip_path)

    dataset_parser = DLPParser()

    t1 = time.time()
    participants, _ = dataset_parser.parse_trajectory(file_id, file_path, stamp_range)
    t2 = time.time()

    assert (len(participants)) == expected
    logging.info(f"The time needed to parse a DLP scenario: {t2 - t1}s")


@pytest.mark.dataset_parser
@pytest.mark.parametrize(
    "file, stamp_range, ids",
    [
        ("trajectories-0750am-0805am.csv", None, None),
        ("trajectories-0750am-0805am.csv", None, [2]),
        ("trajectories-0750am-0805am.csv", None, [2, 4]),
    ],
)
def test_ngsim_parser(file, stamp_range, ids):
    folder = "./tactics2d/data/trajectory_sample/NGSIM"
    parser = NGSIMParser()

    t1 = time.time()
    participants, _ = parser.parse_trajectory(file, folder, stamp_range, ids)
    t2 = time.time()

    if ids is not None:
        assert len(ids) == len(participants)
    logging.info(f"The time needed to parse a NGSIM file: {t2 - t1}s.")

    parser.extract_meta_data(file, folder)


@pytest.mark.dataset_parser
@pytest.mark.parametrize(
    "file_name, stamp_range, expected",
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
def test_nuplan_parser(file_name: str, stamp_range: tuple, expected: dict):
    folder_path = "./tactics2d/data/trajectory_sample/NuPlan/data/cache"
    map_folder_path = "./tactics2d/data/map/NuPlan/maps"
    if not Path(map_folder_path).exists():
        map_folder_path = "./tactics2d/data/map/NuPlan"

    dataset_parser = NuPlanParser()

    t1 = time.time()
    participants, time_range = dataset_parser.parse_trajectory(file_name, folder_path, stamp_range)
    t2 = time.time()
    location = dataset_parser.get_location(file_name, folder_path)
    map_config = NUPLAN_MAP_CONFIG[location]
    map_path = Path(map_config["folder"]) / map_config["gpkg_file"]
    full_map_path = Path(map_folder_path) / map_path
    map_ = (
        dataset_parser.parse_map(str(map_path), str(map_folder_path))
        if full_map_path.exists()
        else None
    )

    t3 = time.time()

    assert len(participants) == expected["participants"]
    assert time_range[0] <= time_range[1]
    assert location == expected["location"]
    participant_ids = list(participants.keys())
    participant_render_ids = participant_ids + [
        participant_id + 0.5 for participant_id in participant_ids
    ]
    assert all(isinstance(participant_id, int) for participant_id in participant_ids)
    assert len(set(participant_render_ids)) == len(participant_render_ids)
    assert all(hasattr(participant, "source_id") for participant in participants.values())
    assert any(participant.type_ == "vehicle" for participant in participants.values())
    assert any(
        hasattr(state, "confidence") and hasattr(state, "length") and hasattr(state, "width")
        for participant in participants.values()
        for state in participant.trajectory.history_states.values()
    )
    if map_ is None:
        logging.info(f"NuPlan map file not found: {full_map_path}")
    else:
        assert len(map_.lanes) > 0
        assert len(map_.roadlines) > 0
        assert len(map_.areas) > 0
        assert len(map_.junctions) > 0
        assert len(map_.regulations) > 0

        assert any(lane.centerline() is not None for lane in map_.lanes.values())
        assert any(lane.successors for lane in map_.lanes.values())
        assert any(lane.left_neighbors or lane.right_neighbors for lane in map_.lanes.values())
        assert any(
            regulation.subtype == "traffic_light" for regulation in map_.regulations.values()
        )
        assert any(area.subtype == "crosswalk" for area in map_.areas.values())

    logging.info(f"The time needed to parse a NuPlan scenario: {t2 - t1}s")
    logging.info(f"The time needed to parse the map for a NuPlan scenario: {t3 - t2}s")


_NUPLAN_LINK_POLYGONS = "gen_lane_connectors_scaled_width_polygons"
_NUPLAN_LINK_SHAPE = Polygon([(10, -5), (10, 5), (15, 3), (15, -3)])


def _write_nuplan(path, missing, *, invalid_outline=False):
    """Build a projected map with sparse polygon FIDs and a partial connector network."""
    meta = pd.DataFrame({"key": ["projectedCoordSystem"], "value": ["EPSG:3857"]})
    pyogrio.write_dataframe(meta, path, layer="meta")

    def write(layer, geometry, crs="EPSG:3857", **fields):
        frame = gpd.GeoDataFrame(geometry=geometry, crs=crs).assign(**fields)
        if layer in ("lanes_polygons", _NUPLAN_LINK_POLYGONS):
            frame = frame.to_crs("EPSG:4326")
        elif layer == "baseline_paths" and missing == "none":
            frame.geometry = shapely.force_2d(frame.geometry)
        elif missing == "all" and layer in ("stop_polygons", "traffic_lights"):
            frame = frame.iloc[:0]
        pyogrio.write_dataframe(frame, path, layer=layer)

    sides = [LineString([(0, y), (10, y)]) for y in (1, -1)]
    write("boundaries", sides, fid=[11, 12], boundary_type_fid=[0, 2])
    left, right = {
        "none": ([11, 11, 11], [12, 12, 12]),
        "some": ([11, 99, 11], [12, 12, 98]),
        "all": ([99, 99, 99], [98, 98, 98]),
    }[missing]
    keys = dict(fid=[21, 22, 23])
    if missing != "none":
        keys = dict(fid=[101, 205, 307], lane_fid=[21, 22, 23])
    write(
        "lanes_polygons",
        [box(0, -y, 10, y) for y in (2, 3, 4)],
        lane_index=[0, 1, 2],
        lane_group_fid=1,
        left_boundary_fid=left,
        right_boundary_fid=right,
        from_edge_fid=1,
        to_edge_fid=2,
        **keys,
    )
    center = LineString([(5, 0, 7), (0, 0, 6)])
    write(
        "baseline_paths",
        [LineString([(10, 0, 9), (7, 0, 8), (5, 0, 7)]), center, center],
        lane_fid=[21, 21, None],
        lane_connector_fid=[None, None, 31],
    )
    write(
        "lane_connectors",
        [center] * 3,
        fid=[31, 33, 34],
        exit_lane_fid=[21, 21, 23],
        entry_lane_fid=[22, 22, 99],
        intersection_fid=41,
        turn_type_fid=0,
        traffic_light_stop_line_fids="51",
    )
    # Both polygons for 31 have the same bounds but only the last shape applies.
    # 32 has no connector, 33 has no polygon.
    polygon = box(0, -2, 10, 2)
    outline = None if invalid_outline else _NUPLAN_LINK_SHAPE
    write(
        _NUPLAN_LINK_POLYGONS,
        [_NUPLAN_LINK_SHAPE.envelope, polygon, outline, polygon],
        fid=[401, 503, 607, 701],
        lane_connector_fid=[31, 32, 31, 34],
        left_boundary_fid=[None, None, left[-1], 11],
        right_boundary_fid=[98, 98, right[-1], 12],
        from_edge_fid=2,
        to_edge_fid=3,
    )
    write("intersections", [polygon], fid=41)
    areas = ("generic_drivable_areas", "carpark_areas", "walkways", "road_segments")
    for fid, layer in enumerate(areas, 42):
        write(layer, [polygon], fid=fid)
    write("crosswalks", [polygon], fid=46, lane_fids="21, 99", is_marked=True)
    write("stop_polygons", [polygon], fid=51, lane_fids="21", lane_connector_fids="31")
    write("traffic_lights", [Point(0.0001, 0, 5)], fid=52, crs="EPSG:4326")


@pytest.mark.dataset_parser
@pytest.mark.parametrize(
    "missing, fids", [("none", []), ("some", [205, 307]), ("all", [101, 205, 307])]
)
def test_nuplan_projected_outlines_and_lane_links(tmp_path, monkeypatch, missing, fids):
    path = tmp_path / "map.gpkg"
    _write_nuplan(path, missing)
    reads = []
    read = pyogrio.read_dataframe

    def record_polygons(path, **kwargs):
        frame = read(path, **kwargs)
        layer = kwargs["layer"]
        if layer in ("lanes_polygons", _NUPLAN_LINK_POLYGONS):
            reads.append((layer, sorted(frame.index)))
            return frame.iloc[::-1]  # Match by polygon FID even if GDAL reorders rows.
        return frame

    monkeypatch.setattr(pyogrio, "read_dataframe", record_polygons)
    map_ = NuPlanParser().parse_map(path.name, str(tmp_path))
    expected = [("lanes_polygons", fids), (_NUPLAN_LINK_POLYGONS, [607])]
    assert reads == (expected if fids else [])
    for i, fid in enumerate((101, 205, 307)):
        height = i + 2 if fid in fids else 1
        bounds = map_.lanes[str(21 + i)].geometry.bounds
        assert bounds == pytest.approx((0, -height, 10, height), abs=1e-8)

    assert set(map_.lanes) == {"21", "22", "23", "31", "34"}
    lane, right, link = (map_.lanes[key] for key in ("21", "22", "31"))
    expected_shape = _NUPLAN_LINK_SHAPE if fids else box(0, -1, 10, 1)
    assert link.geometry.hausdorff_distance(expected_shape.exterior) < 1e-8
    assert (link.right_side is None) == bool(fids)
    assert lane.subtype == "road"
    assert lane.speed_limit is None
    assert list(lane.explicit_centerline.coords) == [(10, 0), (7, 0), (5, 0)]
    assert right.explicit_centerline is None
    assert list(link.explicit_centerline.coords) == [(5, 0), (0, 0)]
    assert lane.right_neighbors == {"22"}
    assert right.left_neighbors == {"21"}
    assert lane.successors == {"31"}
    assert link.predecessors == {"21"}
    assert link.successors == {"22"}
    assert right.predecessors == {"31"}
    assert not map_.lanes["34"].successors
    assert link.custom_tags["traffic_light_stop_line_fids"] == ["51"]
    assert map_.areas["46"].custom_tags["lane_ids"] == ["21", "99"]
    assert map_.junctions["41"].custom_tags["intersection_type_fid"] == -1
    if missing == "all":
        assert not map_.regulations
    else:
        assert map_.regulations["51"].ways == {"21": "refers", "31": "refers"}
        assert map_.regulations["52"].position.coords[0] == pytest.approx((11.132, 0), abs=0.001)


@pytest.mark.dataset_parser
def test_nuplan_requires_an_exterior_for_a_missing_boundary(tmp_path):
    path = tmp_path / "map.gpkg"
    _write_nuplan(path, "some", invalid_outline=True)
    with pytest.raises(ValueError, match="Missing polygon exterior.*FID 607"):
        NuPlanParser().parse_map(str(path))


def _womd_records(names):
    return [scenario_pb.Scenario(scenario_id=name).SerializeToString() for name in names]


@pytest.mark.dataset_parser
@pytest.mark.parametrize(
    "selection, expected, consumed",
    [(None, "a", 1), ("b", "b", 2), ("missing", "a", 3), (1, "b", 2), (-1, "c", 3), (4, "b", 3)],
)
def test_womd_lookup_consumes_only_the_required_records(selection, expected, consumed):
    records = _womd_records("abc")
    dataset = map(memoryview, records)
    assert WOMDParser().parse_map(selection, dataset=dataset).name == f"womd_{expected}"
    assert list(dataset) == records[consumed:]


@pytest.mark.dataset_parser
def test_womd_scenario_ids_preserve_order_and_optional_bytes():
    names = ["b", "a", "b"]
    records = _womd_records(names)
    parser = WOMDParser()
    assert parser.get_scenario_ids(map(memoryview, records)) == names
    assert parser.get_scenario_ids(map(memoryview, records), cache_data=True) == (names, records)


def _polyline(feature, coords):
    for x, y in coords:
        feature.polyline.add(x=x, y=y, z=5)
    return feature


def _womd_record(name, line_id=1):
    from tfrecord.writer import TFRecordWriter

    scenario = scenario_pb.Scenario(scenario_id=name)
    _polyline(scenario.map_features.add(id=line_id).road_line, [(0, 0), (1, 0)])
    data = scenario.SerializeToString()
    size = struct.pack("<Q", len(data))
    return size + TFRecordWriter.masked_crc(size) + data + TFRecordWriter.masked_crc(data)


@pytest.fixture
def womd_shard(tmp_path, monkeypatch):
    monkeypatch.setattr("tactics2d.dataset_parser.parse_womd._OFFSET_CACHE_DIR", tmp_path / "cache")
    path = tmp_path / "scenes.tfrecord"
    return path, dict(file=path.name, folder=path.parent)


@pytest.mark.dataset_parser
def test_womd_reuses_selected_record_and_indexes_first_occurrence(womd_shard, monkeypatch):
    shard, source = womd_shard
    shard.write_bytes(_womd_record("a") + _womd_record("b", 2) + _womd_record("b", 3))
    parser = WOMDParser()
    decode = Mock(wraps=scenario_pb.Scenario.FromString)
    monkeypatch.setattr(scenario_pb.Scenario, "FromString", decode)
    assert parser.parse_map(**source).name == "womd_a"
    assert decode.call_count == 1
    parser.parse_trajectory("b", **source)
    assert parser.last_scenario_id == "b"
    assert list(parser.parse_map("b", **source).roadlines) == ["00002"]
    assert decode.call_count == 2

    # A worker can reuse the index without the protobuf, including duplicate IDs.
    parser = pickle.loads(pickle.dumps(parser))
    assert list(parser.parse_map(-1, **source).roadlines) == ["00003"]
    assert list(parser.parse_map("b", **source).roadlines) == ["00002"]
    assert parser.parse_map("unknown", **source).name == "womd_a"
    assert decode.call_count == 5


@pytest.mark.dataset_parser
def test_womd_empty_and_truncated_shards(womd_shard):
    shard, source = womd_shard
    shard.touch()
    parser = WOMDParser()
    assert parser.parse_map(**source) is None
    assert parser.parse_trajectory("a", **source)[0] == {}
    shard.write_bytes(_womd_record("a") + _womd_record("b")[:-1])
    assert parser.parse_map("a", **source).name == "womd_a"
    with pytest.raises(RuntimeError, match="Incomplete TFRecord"):
        parser.parse_map("b", **source)


def _womd_map(scenario, parser=None):
    return (parser or WOMDParser()).parse_map(dataset=[memoryview(scenario.SerializeToString())])


@pytest.mark.dataset_parser
def test_womd_centerlines_and_widths_without_measured_boundaries():
    scenario = scenario_pb.Scenario()
    points = [(9, 0), (6, 0), (2, 3)]
    lane = _polyline(scenario.map_features.add(id=42).lane, points)
    lane.left_boundaries.add(lane_start_index=1, lane_end_index=2, boundary_feature_id=7)
    bike = _polyline(scenario.map_features.add(id=43).lane, [(0, 0), (10, 0)])
    bike.type = bike.TYPE_BIKE_LANE

    lanes = _womd_map(scenario).lanes
    assert list(lanes["00042"].explicit_centerline.coords) == points
    segment = lanes["00042"].custom_tags["boundary_segments"]["left"][0]
    assert (segment["lane_start_index"], segment["lane_end_index"]) == (1, 2)
    assert (segment["start_s"], segment["end_s"]) == pytest.approx((3, 8))
    bike = lanes["00043"]
    assert bike.left_side.xy[1] == pytest.approx([0.9, 0.9])
    assert bike.right_side.xy[1] == pytest.approx([-0.9, -0.9])
    assert bike.custom_tags["boundary_segments"] == {"left": [], "right": []}


@pytest.mark.dataset_parser
@pytest.mark.parametrize("right_y", [None, -2.5])
def test_womd_segmented_boundaries_use_the_nearest_line_in_each_range(right_y):
    scenario = scenario_pb.Scenario()
    add = scenario.map_features.add
    lane = _polyline(add(id=42).lane, [(x, 0) for x in (0, 2, 3, 8, 12)])
    # The nearer line comes first at index 1 and last at index 3.
    for id_, y, start, end in [(7, 1, 1, -2), (8, 4, 1, 1), (9, 5, 3, 99), (10, 3, 3, 3)]:
        _polyline(add(id=id_).road_line, [(0, y), (12, y)])
        lane.left_boundaries.add(
            lane_start_index=start, lane_end_index=end, boundary_feature_id=id_
        )
    lane.right_boundaries.add(lane_start_index=1, lane_end_index=3, boundary_feature_id=11)
    if right_y is not None:
        _polyline(add(id=11).road_edge, [(0, right_y), (12, right_y)])

    parsed = _womd_map(scenario).lanes["00042"]
    # The gap at x=3 is halfway between indices 1 and 3, irrespective of arc length.
    assert parsed.left_side.xy[1] == pytest.approx([1, 1, 2, 3, 5])
    expected_right = [-1, -1, -2, -3, -5] if right_y is None else [right_y] * 5
    assert parsed.right_side.xy[1] == pytest.approx(expected_right)
    assert parsed.line_ids == {"left": ["00007", "00008", "00009", "00010"], "right": ["00011"]}
    segments = parsed.custom_tags["boundary_segments"]
    ranges = [(s["lane_start_index"], s["lane_end_index"]) for s in segments["left"]]
    assert ranges == [(0, 1), (1, 1), (3, 4), (3, 3)]
    right = segments["right"][0]
    assert right["roadline_id"] == "00011"
    assert (right["start_s"], right["end_s"]) == pytest.approx((2, 8))


@pytest.mark.dataset_parser
def test_womd_long_boundary_index_is_exact_and_shared_within_one_map(monkeypatch):
    build = Mock(wraps=shapely.STRtree)
    monkeypatch.setattr(shapely, "STRtree", build)
    parser = WOMDParser()
    xs = (0, 7.5, 20, 30, 55, 80, 122, 124)
    for height in (8, 10):
        scenario = scenario_pb.Scenario()
        add = scenario.map_features.add
        # The folded tail has repeated vertices and nearest points inside segments.
        coords = [(x, height) for x in range(125)] + [(124, height)] * 8
        coords.extend([(122, 6), (122, 3), (30, 1)])
        _polyline(add(id=7).road_edge, coords)
        _polyline(add(id=8).road_line, [(0, 1.75), (124, 1.75)])
        _polyline(add(id=9).road_line, [(x, 6) for x in range(129)])  # Unreferenced.
        for id_, y in ((41, 1), (42, 0)):
            lane = _polyline(add(id=id_).lane, [(x, y) for x in xs])
            lane.left_boundaries.add(lane_start_index=0, lane_end_index=7, boundary_feature_id=7)
            if id_ == 42:
                lane.left_boundaries.add(
                    lane_start_index=3, lane_end_index=5, boundary_feature_id=8
                )

        map_ = _womd_map(scenario, parser)
        reference = LineString(coords)
        assert map_.roadlines["00007"].geometry.equals_exact(reference, 0)
        upper = [1 + reference.distance(Point(x, 1)) for x in xs]
        assert map_.lanes["00041"].left_side.xy[1] == pytest.approx(upper, abs=1e-12)
        expected = [reference.distance(Point(x, 0)) for x in xs]
        expected[3:6] = [min(value, 1.75) for value in expected[3:6]]
        parsed = map_.lanes["00042"]
        assert parsed.left_side.xy[1] == pytest.approx(expected, abs=1e-12)
        assert parsed.right_side.xy[1] == pytest.approx([-d for d in expected], abs=1e-12)
    assert build.call_count == 2  # One per map, none for the unreferenced boundary.


@pytest.mark.dataset_parser
def test_womd_light_keeps_first_known_position_and_per_frame_stop_points():
    scenario = scenario_pb.Scenario()
    scenario.timestamps_seconds.extend([0, 0.101, 0.201])
    scenario.dynamic_map_states.add().lane_states.add(lane=42)
    stop = scenario.dynamic_map_states.add().lane_states.add(lane=42)
    stop.state = stop.LANE_STATE_STOP
    stop.stop_point.x, stop.stop_point.y = 3, 4
    go = scenario.dynamic_map_states.add().lane_states.add(lane=42)
    go.state = go.LANE_STATE_GO
    go.stop_point.x, go.stop_point.y = 5, 6

    light = _womd_map(scenario).regulations["traffic_light_00042"]
    assert light.position.coords[0] == (3, 4)
    assert light.custom_tags["states"] == [
        {"time_ms": 0, "state": "unknown"},
        {"time_ms": 101, "state": "stop", "stop_point": [3, 4]},
        {"time_ms": 201, "state": "go", "stop_point": [5, 6]},
    ]


@pytest.mark.dataset_parser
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
def test_womd_parser_official_shards(file_name: str, scenario_id: str, expected: dict):
    folder_path = "./tactics2d/data/trajectory_sample/WOMD"

    dataset_parser = WOMDParser()

    t1 = time.time()
    participants, actual_time_range = dataset_parser.parse_trajectory(
        scenario_id, file=file_name, folder=folder_path
    )
    t2 = time.time()
    map_ = dataset_parser.parse_map(scenario_id, file=file_name, folder=folder_path)
    t3 = time.time()

    class_counts = {}
    for participant in participants.values():
        class_name = type(participant).__name__
        class_counts[class_name] = class_counts.get(class_name, 0) + 1

    area_counts = {}
    for area in map_.areas.values():
        area_counts[area.subtype] = area_counts.get(area.subtype, 0) + 1

    reg_counts = {}
    for regulation in map_.regulations.values():
        reg_counts[regulation.subtype] = reg_counts.get(regulation.subtype, 0) + 1

    actual = {
        "time_range": actual_time_range,
        "classes": class_counts,
        "areas": area_counts,
        "regs": reg_counts,
        "lane_count": len(map_.lanes),
        "roadline_count": len(map_.roadlines),
    }

    assert actual == expected

    logging.info(f"The time needed to parse official WOMD shard trajectories: {t2 - t1}s")
    logging.info(f"The time needed to parse official WOMD shard map: {t3 - t2}s")


@pytest.mark.dataset_parser
@pytest.mark.parametrize(
    "file_name, scenario_id, expected_light_count",
    [
        ("uncompressed_scenario_training_training.tfrecord-00001-of-01000", "610c7fcfe8e7eb4d", 11),
        (
            "uncompressed_scenario_validation_interactive_validation_interactive.tfrecord-00000-of-00150",
            "234dfbe99b740c80",
            6,
        ),
        ("uncompressed_scenario_validation_validation.tfrecord-00001-of-00150", None, 13),
    ],
)
def test_womd_dynamic_traffic_lights(file_name: str, scenario_id: str, expected_light_count: int):
    folder_path = "./tactics2d/data/trajectory_sample/WOMD"

    dataset_parser = WOMDParser()
    map_ = dataset_parser.parse_map(scenario_id, file=file_name, folder=folder_path)

    dynamic_lights = [reg for reg in map_.regulations.values() if reg.subtype == "traffic_light"]
    lane_centerlines_complete = all(
        lane.explicit_centerline is not None for lane in map_.lanes.values()
    )
    lane_boundaries_complete = all(
        lane.left_side is not None
        and len(lane.left_side.coords) >= 2
        and lane.right_side is not None
        and len(lane.right_side.coords) >= 2
        for lane in map_.lanes.values()
    )
    signal_metadata_complete = all(
        reg.dynamic
        and reg.custom_tags
        and "states" in reg.custom_tags
        and len(reg.custom_tags["states"]) > 0
        and reg.is_traffic_light()
        and any(reg.applies_to_lane(lane_id) for lane_id in reg.ways)
        and reg.state_at() is not None
        and reg.stop_point_at() is not None
        for reg in dynamic_lights
    )

    assert len(dynamic_lights) == expected_light_count
    assert lane_centerlines_complete
    assert lane_boundaries_complete
    assert signal_metadata_complete


@pytest.mark.dataset_parser
def test_womd_parse_trajectory_by_record_index_matches_the_scenario_id():
    """An integer index with file/folder reads the same scene as its scenario id."""
    folder_path = "./tactics2d/data/trajectory_sample/WOMD"
    file_name = "uncompressed_scenario_validation_validation.tfrecord-00001-of-00150"

    dataset_parser = WOMDParser()
    by_index, index_range = dataset_parser.parse_trajectory(0, file=file_name, folder=folder_path)
    scenario_id = dataset_parser.last_scenario_id
    by_id, id_range = dataset_parser.parse_trajectory(
        scenario_id, file=file_name, folder=folder_path
    )

    assert sorted(by_index) == sorted(by_id)
    assert index_range == id_range


@pytest.mark.dataset_parser
def test_womd_distinguishes_same_named_shards_and_replacements(womd_shard):
    shard, source = womd_shard
    other = shard.parent / "other" / shard.name
    other.parent.mkdir()
    # Equal size and timestamp, different offset for the second record.
    shard.write_bytes(_womd_record("a") + _womd_record("bb"))
    other.write_bytes(_womd_record("cc") + _womd_record("d"))
    stat = shard.stat()
    assert other.stat().st_size == stat.st_size
    timestamps = (stat.st_atime_ns, stat.st_mtime_ns)
    os.utime(other, ns=timestamps)

    parser = WOMDParser()
    assert parser.parse_map(1, **source).name == "womd_bb"
    assert WOMDParser().parse_map(1, file=other.name, folder=other.parent).name == "womd_d"
    # Replace the shard, then truncate in place, keeping the timestamp.
    assert parser.parse_map(0, **source).name == "womd_a"
    other.replace(shard)
    assert parser.parse_map(0, **source).name == "womd_cc"
    assert parser.parse_map(1, **source).name == "womd_d"
    shard.write_bytes(_womd_record("e"))
    os.utime(shard, ns=timestamps)
    assert parser.scenario_count(**source) == 1
    assert parser.parse_map("cc", **source).name == "womd_e"
    assert parser.parse_map(4, **source).name == "womd_e"


@pytest.mark.dataset_parser
def test_womd_failed_cache_write_leaves_no_partial_index(womd_shard, monkeypatch):
    shard, source = womd_shard
    cache = shard.parent / "cache"
    shard.write_bytes(_womd_record("a"))

    def interrupt_write(offsets, handle):
        handle.write(b"partial")
        handle.flush()
        assert not list(cache.glob("*.pkl"))
        raise OSError("interrupted write")

    with monkeypatch.context() as patch:
        patch.setattr(pickle, "dump", interrupt_write)
        with pytest.raises(OSError, match="interrupted write"):
            WOMDParser().scenario_count(**source)
    assert not list(cache.iterdir())
    assert WOMDParser().scenario_count(**source) == 1


@pytest.mark.dataset_parser
@pytest.mark.parametrize(
    "scenario_id, folder, map_name, expected",
    [
        ("6", "./tactics2d/data/trajectory_sample/DriveInsightD/jp_taito", "jp_taito.xodr", 13),
        ("11", "./tactics2d/data/trajectory_sample/DriveInsightD/cz_zlin", "cz_zlin.xodr", None),
        (
            "4464",
            "./tactics2d/data/trajectory_sample/DriveInsightD/us_coldwater",
            "usa_coldwater.xodr",
            None,
        ),
    ],
)
def test_driveinsightd_parser(scenario_id: str, folder: str, map_name: str, expected):
    if not Path(folder).is_dir():
        pytest.skip(f"Dataset folder not found: {folder}")

    dataset_parser = DriveInsightDParser()

    t1 = time.time()
    participants, _ = dataset_parser.parse_trajectory(file=scenario_id, folder=folder)
    t2 = time.time()
    _ = dataset_parser.parse(scenario_id=scenario_id, folder=folder, map_name=map_name)
    t3 = time.time()

    if expected is not None:
        assert len(participants) == expected
    else:
        assert len(participants) > 0
    logging.info(f"The time needed to parse a DriveInsightD trajectory file: {t2 - t1}s")
    logging.info(f"The time needed to parse a DriveInsightD map file: {t3 - t2}s")
