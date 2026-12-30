# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Test WOMD trajectories, maps and record lookup with synthetic scenarios."""

import os
import pickle
import struct
from math import pi, radians
from unittest.mock import Mock

import pytest
import shapely
from shapely.geometry import LineString, Point

from tactics2d.dataset_parser import TrajectoryParseResult, WOMDParser
from tactics2d.dataset_parser.womd_proto import scenario_pb

pytestmark = pytest.mark.dataset_parser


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


def test_womd_centerlines_and_widths_without_measured_boundaries(tmp_path, roundtrip_map):
    scenario = scenario_pb.Scenario()
    points = [(9, 0), (6, 0), (2, 3)]
    lane = _polyline(scenario.map_features.add(id=42).lane, points)
    lane.left_boundaries.add(lane_start_index=1, lane_end_index=2, boundary_feature_id=7)
    bike = _polyline(scenario.map_features.add(id=43).lane, [(0, 0), (10, 0)])
    bike.type = bike.TYPE_BIKE_LANE

    lanes = roundtrip_map(_womd_map(scenario), tmp_path / "map.tactics").lanes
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
