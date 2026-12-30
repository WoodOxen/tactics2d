# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Check nuScenes keyframes, ego sweeps and vector maps using synthetic JSON."""

import json
from math import inf, pi, sqrt
from pathlib import Path
from runpy import run_path

import pytest
from shapely import Point, Polygon, box, is_prepared

from tactics2d.dataset_parser import NuScenesParser, TrajectoryParseResult
from tactics2d.map.extraction import validate_map
from tactics2d.map.parser import NuScenesMapParser
from tactics2d.participant.element import Cyclist, Other, Pedestrian, Vehicle
from tactics2d.scenario import Scenario, ScenarioBuilder

pytestmark = pytest.mark.dataset_parser

START_US = 1_550_000_000_000_987
START_MS = START_US // 1000
SCENE = "a" * 32
CAR = "b" * 32
BUS = "b" * 31 + "c"


def _tables():
    categories = {
        CAR: "vehicle.car",
        BUS: "vehicle.bus.rigid",
        "bike": "vehicle.bicycle",
        "person": "human.pedestrian.adult",
        "cone": "movable_object.trafficcone",
    }
    tables = {
        "log": [dict(token="log", location="boston-seaport")],
        "scene": [
            dict(
                name="scene-0001",
                token=SCENE,
                log_token="log",
                nbr_samples=2,
                first_sample_token="first",
                last_sample_token="last",
            ),
            dict(
                name="scene-0002",
                token="other",
                log_token="log",
                nbr_samples=1,
                first_sample_token="single",
                last_sample_token="single",
            ),
        ],
        "sample": [
            dict(
                token="last", scene_token=SCENE, timestamp=START_US + 500_000, prev="first", next=""
            ),
            dict(token="single", scene_token="other", timestamp=START_US, prev="", next=""),
            dict(token="first", scene_token=SCENE, timestamp=START_US, prev="", next="last"),
        ],
        "category": [dict(token=name, name=name) for name in categories.values()],
        "instance": [dict(token=key, category_token=name) for key, name in categories.items()],
        "sensor": [
            dict(token="top", channel="LIDAR_TOP"),
            dict(token="front", channel="CAM_FRONT"),
        ],
        "calibrated_sensor": [
            dict(token="lidar", sensor_token="top"),
            dict(token="cam", sensor_token="front"),
        ],
        "sample_data": [],
        "ego_pose": [],
        "sample_annotation": [],
    }
    for token, sample, channel, offset in [
        ("end", "last", "lidar", 500_000),
        ("sweep", "last", "lidar", 50_000),
        ("camera", "first", "cam", 20_000),
        ("start", "first", "lidar", 0),
        ("separate", "single", "lidar", 0),
    ]:
        tables["sample_data"].append(
            dict(
                token=f"data-{token}",
                sample_token=sample,
                calibrated_sensor_token=channel,
                ego_pose_token=token,
                timestamp=START_US + offset,
                is_key_frame=token != "sweep",
            )
        )
        tables["ego_pose"].append(
            dict(
                token=token,
                timestamp=START_US + offset,
                translation=[offset / 1000, 3, 0],
                rotation=[1, 0, 0, 0],
            )
        )
    for key in categories:
        for sample in ("last", "first") if key == CAR else ("first",):
            tables["sample_annotation"].append(
                dict(
                    token=f"{sample}-{key}",
                    sample_token=sample,
                    instance_token=key,
                    translation=[20, -8, 1],
                    rotation=[sqrt(0.5), 0, 0, sqrt(0.5)],
                    size=[2, 4 if sample == "first" else 5, 1.5],
                )
            )
    return tables


def _write_metadata(folder, tables):
    folder.mkdir()
    for name, rows in tables.items():
        (folder / f"{name}.json").write_text(json.dumps(rows), encoding="utf-8")
    return folder


def _roundtrip(scene, tmp_path):
    path = tmp_path / "scene.tactics"
    scene.save(path)
    return Scenario.load(path)


@pytest.fixture(scope="module")
def metadata(tmp_path_factory):
    return _write_metadata(tmp_path_factory.mktemp("nuscenes") / "v1.0-mini", _tables())


@pytest.fixture(scope="module")
def recordings(metadata):
    return NuScenesParser(version="v1.0-mini").parse_scenes(["scene-0001", 2], metadata.parent)


def test_scene_selection_and_sample_chain(metadata, recordings):
    parser = NuScenesParser(version="v1.0-mini")
    assert parser.get_location(SCENE, metadata.parent) == "boston-seaport"
    assert parser.get_time_range(1, metadata) == (START_MS, START_MS + 500)
    first = recordings["scene-0001"]
    assert first.location == "boston-seaport"
    assert [(s["index"], s["token"], s["timestamp_us"]) for s in first.samples] == [
        (0, "first", START_US),
        (1, "last", START_US + 500_000),
    ]
    assert first.trajectories.time_range == (START_MS, START_MS + 500)
    assert set(recordings["scene-0002"].trajectories.participants) == {"ego"}


def test_native_tokens_categories_and_boxes(recordings):
    participants = recordings["scene-0001"].trajectories.participants
    assert all(pid == actor.id_ == actor.trajectory.id_ for pid, actor in participants.items())
    assert isinstance(participants["ego"], Vehicle)
    assert participants["ego"].trajectory.frames == [START_MS, START_MS + 50, START_MS + 500]
    assert isinstance(participants["bike"], Cyclist)
    assert isinstance(participants["person"], Pedestrian)
    assert participants["person"].geometry == pytest.approx(1.0)
    assert participants["bike"].geometry.bounds == (-2, -1, 2, 1)
    assert isinstance(participants["cone"], Other)
    assert isinstance(participants[BUS], Vehicle) and participants[BUS].type_ == "bus"
    assert participants[BUS].category == "vehicle.bus.rigid"
    assert (participants[BUS].length, participants[BUS].width, participants[BUS].height) == (
        4,
        2,
        1.5,
    )
    car = participants[CAR]
    assert isinstance(car, Vehicle) and car.type_ == "car"
    assert car.length == 4.5
    assert car.trajectory.frames == [START_MS, START_MS + 500]
    state = car.get_state(START_MS)
    assert state.location == (20, -8)
    assert state.heading == pytest.approx(pi / 2)
    assert state.annotation_token == f"first-{CAR}"
    assert state.timestamp_us == START_US
    assert (state.length, state.width, state.height) == (4, 2, 1.5)
    assert car.get_state(START_MS + 500).length == 5


def test_scenario_roundtrip_keeps_tokens_and_dimensions(recordings, tmp_path):
    participants, time_range = recordings["scene-0001"].trajectories
    sample = ScenarioBuilder(participants, time_range=time_range).build(
        start_time_ms=START_MS, duration_s=1, fps=2, ego_id="ego", target_ids=[CAR], max_gap_ms=0
    )
    restored = _roundtrip(sample, tmp_path)
    assert restored.ego.id_ == "ego" and restored.target_ids == [CAR]
    assert restored.participants[CAR].get_state(START_MS + 500).length == 5
    assert restored.participants[BUS].category == "vehicle.bus.rigid"
    assert not restored.interpolated_frames


def test_native_window_uses_right_endpoint_and_survives_reload(recordings, tmp_path):
    record = recordings["scene-0001"]
    scene = record.to_scenario(
        0,
        fps=25,
        frame_count=13,
        max_ego_gap_us=450_000,
        max_annotation_gap_us=500_000,
        category_prefixes=("vehicle.",),
    )
    assert scene.map_ is None
    assert scene.id_ == f"{record.name}:{START_MS}:{START_MS + 520}"
    assert scene.metadata["recording_id"] == record.name
    assert scene.time_range == (START_MS, START_MS + 520)
    assert scene.frames[-1] == START_MS + 480
    assert set(scene.participants) == {"ego", CAR, BUS, "bike"}
    assert scene.participants[BUS].trajectory.frames == [START_MS]
    assert scene.ego.get_state(START_MS + 480).x == pytest.approx(480)
    assert scene.ego.get_state(START_MS + 480).vx == pytest.approx(1000)
    assert scene.interpolated_frames == {"ego": scene.frames[1:], CAR: scene.frames[1:]}
    source = scene.metadata["source"]
    assert source["samples"][-1]["timestamp_us"] == START_US + 500_000
    assert source["samples"][-1]["annotations"][CAR]["size"] == [2, 5, 1.5]
    assert source["ego_poses"][1] == [START_US + 50_000, 50, 3, 0]
    assert source["max_ego_gap_us"] == 450_000
    assert "annotations" not in record.samples[0]
    assert record.trajectories.participants["ego"].trajectory.initial_state.velocity is None
    scene.set_targets([CAR, BUS])
    restored = _roundtrip(scene, tmp_path)
    assert restored.ego_id == "ego" and restored.target_ids == [CAR, BUS]
    assert restored.metadata == scene.metadata
    assert restored.interpolated_frames == scene.interpolated_frames


def test_native_window_detects_submillisecond_offsets(tmp_path):
    tables = _tables()
    sweep = next(row for row in tables["ego_pose"] if row["token"] == "sweep")
    sweep["timestamp"] += 10
    metadata = _write_metadata(tmp_path / "v1.0-mini", tables)
    record = NuScenesParser().parse_scenes([1], metadata)["scene-0001"]
    scene = record.to_scenario(
        0, fps=20, frame_count=11, max_ego_gap_us=450_000, max_annotation_gap_us=500_000
    )
    assert scene.frames[1] == sweep["timestamp"] // 1000
    assert scene.ego.get_state(scene.frames[1]).x == pytest.approx(50 * 50_000 / 50_010)
    assert scene.interpolated_frames["ego"] == scene.frames[1:-1]
    assert scene.interpolated_frames[CAR] == scene.frames[1:-1]
    assert "cone" in scene.participants


def test_native_window_has_separate_ego_and_annotation_gaps(recordings):
    record = recordings["scene-0001"]
    params = dict(fps=20, frame_count=11, max_annotation_gap_us=499_999)
    scene = record.to_scenario(0, **params, max_ego_gap_us=450_000)
    assert scene.participants[CAR].trajectory.frames == [START_MS, START_MS + 500]
    assert len(scene.ego.trajectory) == 11
    with pytest.raises(ValueError, match="ego pose coverage"):
        record.to_scenario(0, **params, max_ego_gap_us=449_999)
    with pytest.raises(ValueError, match="sample coverage"):
        record.to_scenario(1, **params, max_ego_gap_us=450_000)


def test_unlabelled_split_has_only_observed_ego_poses(tmp_path):
    tables = _tables()
    del tables["sample_annotation"]
    folder = _write_metadata(tmp_path / "v1.0-test", tables)
    result = NuScenesParser(version="v1.0-test").parse_trajectory(SCENE, folder.parent)
    assert isinstance(result, TrajectoryParseResult)
    participants, time_range = result
    assert set(participants) == {"ego"} and time_range == (START_MS, START_MS + 500)
    assert participants["ego"].get_state(START_MS).velocity is None


def test_inclusive_window_filters_ego_and_annotations(metadata):
    parser = NuScenesParser()
    sweep = START_MS + 50
    participants, time_range = parser.parse_trajectory("scene-0001", metadata, (sweep, sweep))
    assert time_range == (sweep, sweep) and set(participants) == {"ego"}
    assert participants["ego"].get_state(sweep).timestamp_us == START_US + 50_000
    assert participants["ego"].get_state(sweep).location == (50, 3)
    last = START_MS + 500
    participants, time_range = parser.parse_trajectory(1, metadata, (sweep + 1, last))
    assert time_range == (last, last) and set(participants) == {"ego", CAR}
    assert participants[CAR].get_state(last).timestamp_us == START_US + 500_000
    assert parser.parse_trajectory(1, metadata, (sweep + 1, sweep + 2)) == ({}, (inf, -inf))


def test_repeated_sample_in_chain_is_rejected(tmp_path):
    tables = _tables()
    first = next(row for row in tables["sample"] if row["token"] == "first")
    first["next"] = "first"
    metadata = _write_metadata(tmp_path / "v1.0-mini", tables)
    with pytest.raises(ValueError, match="sample timestamps must increase"):
        NuScenesParser().parse_trajectory(1, metadata)


def _polygon(token, exterior, *holes):
    return dict(
        token=token,
        exterior_node_tokens=list(exterior),
        holes=[dict(node_tokens=list(ring)) for ring in holes],
    )


def _write_map(root, points, *, location="test-city", **layers):
    nodes = [dict(token=str(i), x=x, y=y) for i, (x, y) in enumerate(points)]
    path = root / "maps" / "expansion" / f"{location}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(version="1.3", node=nodes, **layers)), encoding="utf-8")
    return path


@pytest.mark.integration
def test_nuscenes_window_tutorial(tmp_path):
    tutorial = Path(__file__).resolve().parents[1] / "docs/tutorial/scenario_examples.py"
    _write_metadata(tmp_path / "v1.0-trainval", _tables())
    _write_map(
        tmp_path,
        [(-1, -10), (50, -10), (50, 4), (-1, 4)],
        location="boston-seaport",
        polygon=[_polygon("p", "0123")],
        drivable_area=[dict(token="road", polygon_tokens=["p"])],
    )
    path = tmp_path / "window.tactics"
    build = run_path(str(tutorial))["nuscenes_window"]
    sample = build(tmp_path, path, name="scene-0001", start_sample=0, frame_count=2)

    scene = Scenario.load(path)
    assert sample.frames == scene.frames == [START_MS, START_MS + 40]
    assert scene.ego_id == "ego" and scene.ego.get_state(START_MS + 40).x == pytest.approx(40)
    assert scene.interpolated_frames[CAR] == [START_MS + 40]
    assert set(scene.map_.areas) == {"road"}


def _straight(x):
    return [
        dict(
            start_pose=[x, 1, 0],
            end_pose=[x + 4, 1, 0],
            shape="LSL",
            radius=2,
            segment_length=[0, 4, 0],
        )
    ]


def test_clipping_preserves_lane_direction_and_links(tmp_path):
    _write_map(
        tmp_path,
        [(0, 0), (4, 0), (4, 2), (0, 2), (8, 0), (8, 2)],
        polygon=[_polygon("p1", "0123"), _polygon("p2", "1452")],
        lane=[dict(token="a", polygon_token="p1", lane_type="CAR")],
        lane_connector=[dict(token="b", polygon_token="p2")],
        arcline_path_3={"a": _straight(0), "b": _straight(4)},
        connectivity={
            "a": dict(incoming=[], outgoing=["b"]),
            "b": dict(incoming=["a"], outgoing=["missing"]),
        },
    )
    parser = NuScenesMapParser()
    region = box(2, -1, 7, 3)
    road = parser.parse("test-city", tmp_path, region=region)
    assert not is_prepared(region)
    assert not validate_map(road)
    a, b = road.lanes["a"], road.lanes["b"]
    assert Polygon(a.geometry).area == pytest.approx(4)
    assert a.custom_tags["lane_type"] == "CAR"
    assert a.centerline().coords[0] == (2, 1)
    assert a.centerline().coords[-1] == b.centerline().coords[0] == (4, 1)
    assert b.centerline().coords[-1] == (7, 1)
    assert b.subtype == "lane_connector"
    assert a.successors == {"b"} and b.predecessors == {"a"}
    assert not b.successors and b.custom_tags["connectivity"]["outgoing"] == ["missing"]
    local = parser.parse("test-city", tmp_path, region=box(0, 0, 4, 2))
    assert set(local.lanes) == {"a"} and not local.lanes["a"].successors


def test_distinct_areas_share_null_polygon_token_and_keep_holes(tmp_path):
    path = _write_map(
        tmp_path,
        [(0, 0), (6, 0), (6, 6), (0, 6), (1, 1), (2, 1), (2, 2), (1, 2)],
        polygon=[_polygon(None, "0123", "4567"), _polygon("inner", "4567")],
        drivable_area=[dict(token=key, polygon_tokens=[None]) for key in ("a", "b")],
        walkway=[dict(token="walk", polygon_token="inner")],
    )
    road = NuScenesMapParser().parse(path)
    assert set(road.areas) == {"a", "walk"}
    drive = road.areas["a"]
    assert drive.subtype == "drivable_area"
    assert drive.geometry.area == pytest.approx(35)
    assert not drive.geometry.intersects(Point(1.5, 1.5))
    assert drive.custom_tags["source_ids"] == ["a", "b"]
    assert drive.custom_tags["polygon_token"] is None
    assert road.areas["walk"].subtype == "walkway"
    restored = _roundtrip(Scenario("map", {}, road, (0, 40), 25), tmp_path)
    assert restored.map_.areas["a"].geometry.equals(drive.geometry)


def test_dividers_split_by_edge_style_and_exclude_unmarked_edges(tmp_path):
    styles = ["SINGLE_SOLID_WHITE", "SINGLE_SOLID_WHITE", "NIL", "DOUBLE_DASHED_WHITE"]
    path = _write_map(
        tmp_path,
        [(x, 0) for x in range(5)],
        polygon=[],
        line=[dict(token="path", node_tokens=list("01234"))],
        road_divider=[dict(token="border", line_token="path")],
        lane_divider=[
            dict(
                token="paint",
                line_token="path",
                lane_divider_segments=[
                    dict(node_token=str(i), segment_type=style) for i, style in enumerate(styles)
                ],
            )
        ],
    )
    road = NuScenesMapParser().parse(str(path), region=box(0.5, -1, 3.75, 1))
    border, solid, dashed = road.roadlines.values()
    assert border.type_ == "road_border" and border.geometry.length == 3.25
    assert solid.subtype == "solid" and solid.geometry.length == 1.5
    assert dashed.subtype == "dashed" and dashed.geometry.length == 0.75
    assert dashed.custom_tags["segment_type"] == "DOUBLE_DASHED_WHITE"
    assert dashed.custom_tags["token"] == solid.custom_tags["token"] == "paint"
    assert dashed.custom_tags["part"] == 1


def test_touching_rings_recovered_only_with_unchanged_boundary(tmp_path):
    points = [(0, 0), (6, 0), (6, 6), (0, 6), (0, 0), (1, 2), (2, 1)]
    path = _write_map(
        tmp_path,
        points,
        polygon=[_polygon("touching", "0123456")],
        walkway=[dict(token="walk", polygon_token="touching")],
    )
    with pytest.warns(UserWarning, match="touching"):
        walk = NuScenesMapParser().parse(path).areas["walk"]
    assert walk.custom_tags["repaired"] and walk.geometry.is_valid
    assert walk.geometry.boundary.equals(Polygon(points).boundary)
    assert len(walk.geometry.interiors) == 1


def test_decline_ambiguous_shape_or_invalid_region(tmp_path):
    path = _write_map(
        tmp_path,
        [(0, 0), (4, 4), (0, 4), (4, 0)],
        polygon=[_polygon("broken", "0123")],
        ped_crossing=[dict(token="cross", polygon_token="broken")],
    )
    parser = NuScenesMapParser()
    with pytest.raises(ValueError, match="broken"):
        parser.parse(path)
    with pytest.raises(ValueError, match="region"):
        parser.parse(path, region=Polygon())
    path.write_text('{"version":"1.0"}', encoding="utf-8")
    with pytest.raises(ValueError, match="v1.3"):
        parser.parse(path)


def test_stop_line_keeps_source_signal_after_clipping(tmp_path):
    path = _write_map(
        tmp_path,
        [(0, 0), (1, 0), (1, 3), (0, 3), (5, 1), (5, 2)],
        polygon=[_polygon("p", "0123")],
        line=[dict(token="support", node_tokens=list("45"))],
        traffic_light=[dict(token="signal", line_token="support", traffic_light_type="VERTICAL")],
        stop_line=[
            dict(
                token="stop",
                polygon_token="p",
                stop_line_type="TRAFFIC_LIGHT",
                traffic_light_tokens=["signal"],
            )
        ],
    )
    parser = NuScenesMapParser()
    road = parser.parse(path)
    assert not validate_map(road)
    light = road.regulations["signal"]
    assert light.is_traffic_light() and light.position.equals(Point(5, 1.5))
    assert road.regulations["stop"].custom_tags["traffic_light_ids"] == ["signal"]
    local = parser.parse(path, region=box(0, 0, 2, 2))
    assert not validate_map(local)
    assert set(local.regulations) == {"stop"}
    tags = local.regulations["stop"].custom_tags
    assert tags["traffic_light_tokens"] == ["signal"] and tags["traffic_light_ids"] == []
    assert tags["geometry"].area == pytest.approx(2)
