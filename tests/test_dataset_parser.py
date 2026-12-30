# Copyright (C) 2024, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for dataset parsers."""

import os
import pickle
import shutil
import struct
from collections import Counter
from math import pi, radians
from pathlib import Path
from unittest.mock import Mock

import geopandas as gpd
import pandas as pd
import pyogrio
import pytest
import shapely
from shapely.geometry import LineString, Point, Polygon, box

from tactics2d.dataset_parser import (
    Argoverse2Parser,
    CitySimParser,
    InteractionParser,
    LevelXParser,
    NGSIMParser,
    NuPlanParser,
    TrajectoryParseResult,
    WOMDParser,
)
from tactics2d.dataset_parser.parse_driveinsightd import DriveInsightDParser
from tactics2d.dataset_parser.womd_proto import scenario_pb
from tactics2d.map.map_config import NUPLAN_MAP_CONFIG
from tactics2d.participant.element import Vehicle
from tactics2d.participant.trajectory import State
from tactics2d.scenario import Scenario, ScenarioBuilder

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


_NUPLAN_LINK_POLYGONS = "gen_lane_connectors_scaled_width_polygons"
_NUPLAN_LINK_SHAPE = Polygon([(10, -5), (10, 5), (15, 3), (15, -3)])


def _write_nuplan(path, missing, *, invalid_outline=False, speeds=None):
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
    if speeds is not None:
        keys["speed_limit_mps"] = speeds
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


@pytest.fixture
def nuplan_file(tmp_path, monkeypatch):
    def make(missing, **options):
        path = tmp_path / "map.gpkg"
        # Skip per-layer disk sync only when creating this disposable test map.
        with monkeypatch.context() as patch:
            patch.setenv("OGR_SQLITE_SYNCHRONOUS", "OFF")
            _write_nuplan(path, missing, **options)
        return path

    return make


@pytest.mark.integration
@pytest.mark.parametrize(
    "missing, fids", [("none", []), ("some", [205, 307]), ("all", [101, 205, 307])]
)
def test_nuplan_projected_outlines_and_lane_links(nuplan_file, monkeypatch, missing, fids):
    path = nuplan_file(missing)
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
    map_ = NuPlanParser().parse_map(path.name, str(path.parent))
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
    assert all(
        key in map_.roadlines
        for element in map_.lanes.values()
        for side in element.line_ids.values()
        for key in side
    )
    if fids:
        assert right.custom_tags["missing_line_ids"]["left"] == ["99"]
        assert link.custom_tags["missing_line_ids"]["right"] == ["98"]
    else:
        assert "missing_line_ids" not in link.custom_tags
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


def _roundtrip_map(map_, path):
    vehicle = Vehicle("AV", length=4, width=2)
    vehicle.add_state(State(frame=0, x=5, y=0, heading=0))
    scene = ScenarioBuilder({"AV": vehicle}, map_).build(
        start_time_ms=0, duration_s=0.1, fps=10, ego_id="AV"
    )
    scene.save(path)
    return Scenario.load(path).map_


@pytest.mark.integration
@pytest.mark.parametrize("suffix", [".tactics", ".pt"])
def test_nuplan_speed_and_boundary_roundtrip(tmp_path, nuplan_file, suffix):
    if suffix == ".pt":
        pytest.importorskip("torch")
    path = nuplan_file("some", speeds=[11.5, None, 12.5])
    map_ = NuPlanParser().parse_map(str(path))
    restored = _roundtrip_map(map_, tmp_path / f"map{suffix}")
    assert restored.lanes["21"].speed_limit == 11.5
    lane = restored.lanes["22"]
    assert lane.speed_limit is None
    assert lane.line_ids == {"left": [], "right": ["12"]}
    assert lane.custom_tags["missing_line_ids"] == {"left": ["99"]}
    assert lane.geometry.equals(map_.lanes["22"].geometry)


@pytest.mark.integration
@pytest.mark.parametrize(
    "boundaries, options, error",
    [
        ("none", {"speeds": [11.5, -1.0, 12.5]}, "Invalid speed limit on lane '22'"),
        ("none", {"speeds": [11.5, float("inf"), 12.5]}, "Invalid speed limit on lane '22'"),
        ("some", {"invalid_outline": True}, "Missing polygon exterior.*FID 607"),
    ],
    ids=["negative-speed", "infinite-speed", "missing-exterior"],
)
def test_nuplan_rejects_invalid_lane_data(nuplan_file, boundaries, options, error):
    path = nuplan_file(boundaries, **options)
    with pytest.raises(ValueError, match=error):
        NuPlanParser().parse_map(str(path))


def _womd_records(names):
    return [scenario_pb.Scenario(scenario_id=name).SerializeToString() for name in names]


@pytest.mark.parametrize(
    "selection, expected, consumed",
    [(None, "a", 1), ("b", "b", 2), ("missing", "a", 3), (1, "b", 2), (-1, "c", 3), (4, "b", 3)],
)
def test_womd_lookup_consumes_only_the_required_records(selection, expected, consumed):
    records = _womd_records("abc")
    dataset = map(memoryview, records)
    assert WOMDParser().parse_map(selection, dataset=dataset).name == f"womd_{expected}"
    assert list(dataset) == records[consumed:]


def test_womd_scenario_ids_preserve_order_and_optional_bytes():
    names = ["b", "a", "b"]
    records = _womd_records(names)
    parser = WOMDParser()
    assert parser.get_scenario_ids(map(memoryview, records)) == names
    assert parser.get_scenario_ids(map(memoryview, records), cache_data=True) == (names, records)


@pytest.mark.parametrize(
    "fill,limit,frames", [(False, 1, [0, 200]), (True, 0, [0, 200]), (True, 1, [0, 100, 200])]
)
def test_womd_trajectory_options_with_dataset_iterator(fill, limit, frames):
    scenario = scenario_pb.Scenario(scenario_id="selected")
    scenario.timestamps_seconds.extend([0.0, 0.1, 0.2])
    track = scenario.tracks.add(id=17, object_type=1)
    for index in range(3):
        track.states.add(valid=index != 1, center_x=index, length=4, width=2, height=1.5)
    records = _womd_records(["other"]) + [scenario.SerializeToString()]
    result = WOMDParser().parse_trajectory(
        scenario_id="selected",
        dataset=map(memoryview, records),
        fill_invalid_gaps=fill,
        max_gap_frames=limit,
    )
    assert isinstance(result, TrajectoryParseResult)
    assert result.time_range == (0, 200)
    assert result.participants[17].trajectory.frames == frames


def test_womd_gap_follows_elapsed_time_and_shortest_turn():
    scenario = scenario_pb.Scenario()
    scenario.timestamps_seconds.extend([0, 0.09, 0.2])
    track = scenario.tracks.add(id=17, object_type=1)
    for x, angle, speed in [(0, 170, 9), (0, 0, 0), (2, -170, 11)]:
        track.states.add(
            valid=speed > 0,
            center_x=-x,
            heading=radians(angle),
            velocity_x=-speed,
            length=4,
            width=2,
            height=1.5,
        )
    result = WOMDParser().parse_trajectory(
        dataset=[memoryview(scenario.SerializeToString())], fill_invalid_gaps=True
    )
    # 90 ms is 45% of this interval even though it is the middle frame index.
    state = result.participants[17].get_state(90)
    assert state.location == pytest.approx((-0.9, 0))
    assert state.velocity == pytest.approx((-9.9, 0))
    assert state.heading == pytest.approx(pi - radians(1))


def test_womd_cyclist_dimensions_average_per_axis():
    scenario = scenario_pb.Scenario(scenario_id="cyclist")
    scenario.timestamps_seconds.extend([0.0, 0.1])
    track = scenario.tracks.add(id=17, object_type=3)
    track.states.add(valid=True, length=2.2, width=0.0, height=1.8)
    track.states.add(valid=True, length=2.0, width=0.72, height=float("nan"))
    result = WOMDParser().parse_trajectory(dataset=[memoryview(scenario.SerializeToString())])
    actor = result.participants[17]
    assert (actor.length, actor.width, actor.height) == pytest.approx((2.1, 0.72, 1.8))


def _polyline(feature, coords):
    for x, y in coords:
        feature.polyline.add(x=x, y=y, z=5)
    return feature


def _womd_record(name, line_id=1, *, track_id=None):
    from tfrecord.writer import TFRecordWriter

    scenario = scenario_pb.Scenario(scenario_id=name)
    _polyline(scenario.map_features.add(id=line_id).road_line, [(0, 0), (1, 0)])
    if track_id is not None:
        scenario.timestamps_seconds.append(0.1)
        track = scenario.tracks.add(id=track_id, object_type=1)
        track.states.add(valid=True, length=4, width=2, height=1.5)
    data = scenario.SerializeToString()
    size = struct.pack("<Q", len(data))
    return size + TFRecordWriter.masked_crc(size) + data + TFRecordWriter.masked_crc(data)


@pytest.fixture
def womd_shard(tmp_path, monkeypatch):
    monkeypatch.setattr("tactics2d.dataset_parser.parse_womd._OFFSET_CACHE_DIR", tmp_path / "cache")
    path = tmp_path / "scenes.tfrecord"
    return path, dict(file=path.name, folder=path.parent)


@pytest.mark.parametrize("selection", [1, "b"], ids=["index", "scenario-id"])
def test_womd_map_reuses_selected_trajectory_record(womd_shard, monkeypatch, selection):
    shard, source = womd_shard
    shard.write_bytes(_womd_record("a", track_id=11) + _womd_record("b", 2, track_id=22))
    parser = WOMDParser()
    decode = Mock(wraps=scenario_pb.Scenario.FromString)
    monkeypatch.setattr(scenario_pb.Scenario, "FromString", decode)
    assert parser.parse_map(**source).name == "womd_a"
    decode.assert_called_once()
    result = parser.parse_trajectory(selection, **source)
    assert parser.last_scenario_id == "b"
    assert set(result.participants) == {22}
    assert result.time_range == (100, 100)
    decode.reset_mock()
    assert list(parser.parse_map("b", **source).roadlines) == ["00002"]
    decode.assert_not_called()


def test_womd_duplicate_id_selects_first_record_after_pickle(womd_shard):
    shard, source = womd_shard
    shard.write_bytes(_womd_record("a") + _womd_record("b", 2) + _womd_record("b", 3))
    parser = WOMDParser()
    assert list(parser.parse_map("b", **source).roadlines) == ["00002"]

    parser = pickle.loads(pickle.dumps(parser))
    assert list(parser.parse_map(-1, **source).roadlines) == ["00003"]
    assert list(parser.parse_map("b", **source).roadlines) == ["00002"]
    assert parser.parse_map("unknown", **source).name == "womd_a"


def test_womd_empty_and_truncated_shards(womd_shard):
    shard, source = womd_shard
    shard.touch()
    parser = WOMDParser()
    assert parser.parse_map(**source) is None
    result = parser.parse_trajectory("a", **source)
    assert isinstance(result, TrajectoryParseResult)
    assert result == ({}, (float("inf"), -float("inf")))
    shard.write_bytes(_womd_record("a") + _womd_record("b")[:-1])
    assert parser.parse_map("a", **source).name == "womd_a"
    # A valid map-only record also has an empty trajectory range.
    assert parser.parse_trajectory("a", **source) == result
    assert parser.last_scenario_id == "a"
    with pytest.raises(RuntimeError, match="Incomplete TFRecord"):
        parser.parse_map("b", **source)


def _womd_map(scenario, parser=None):
    return (parser or WOMDParser()).parse_map(dataset=[memoryview(scenario.SerializeToString())])


def test_womd_centerlines_and_widths_without_measured_boundaries(tmp_path):
    scenario = scenario_pb.Scenario()
    points = [(9, 0), (6, 0), (2, 3)]
    lane = _polyline(scenario.map_features.add(id=42).lane, points)
    lane.left_boundaries.add(lane_start_index=1, lane_end_index=2, boundary_feature_id=7)
    bike = _polyline(scenario.map_features.add(id=43).lane, [(0, 0), (10, 0)])
    bike.type = bike.TYPE_BIKE_LANE

    lanes = _roundtrip_map(_womd_map(scenario), tmp_path / "map.tactics").lanes
    assert list(lanes["00042"].explicit_centerline.coords) == points
    assert lanes["00042"].line_ids == {"left": [], "right": []}
    assert lanes["00042"].custom_tags["missing_line_ids"] == {"left": ["00007"]}
    segment = lanes["00042"].custom_tags["boundary_segments"]["left"][0]
    assert segment["roadline_id"] == "00007"
    assert (segment["lane_start_index"], segment["lane_end_index"]) == (1, 2)
    assert (segment["start_s"], segment["end_s"]) == pytest.approx((3, 8))
    bike = lanes["00043"]
    assert bike.left_side.xy[1] == pytest.approx([0.9, 0.9])
    assert bike.right_side.xy[1] == pytest.approx([-0.9, -0.9])
    assert bike.custom_tags["boundary_segments"] == {"left": [], "right": []}


@pytest.mark.parametrize("right_y", [None, -2.5])
def test_womd_nearest_boundary_per_segment(right_y):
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
    assert parsed.line_ids["left"] == ["00007", "00008", "00009", "00010"]
    if right_y is None:
        assert parsed.line_ids["right"] == []
        assert parsed.custom_tags["missing_line_ids"] == {"right": ["00011"]}
    else:
        assert parsed.line_ids["right"] == ["00011"]
        assert "missing_line_ids" not in parsed.custom_tags
    segments = parsed.custom_tags["boundary_segments"]
    ranges = [(s["lane_start_index"], s["lane_end_index"]) for s in segments["left"]]
    assert ranges == [(0, 1), (1, 1), (3, 4), (3, 3)]
    right = segments["right"][0]
    assert right["roadline_id"] == "00011"
    assert (right["start_s"], right["end_s"]) == pytest.approx((2, 8))


def test_womd_boundary_index_is_local_to_each_map(monkeypatch):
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


def test_womd_signal_position_and_timed_stop_points():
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
