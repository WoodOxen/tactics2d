# Copyright (C) 2024, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for map element."""

import logging
import pickle

import numpy as np
import pytest
from shapely.geometry import LineString, Point, Polygon, box

import tactics2d.map.element as map_element
from tactics2d.map.generator import ParkingLotGenerator

pytestmark = pytest.mark.map_element


@pytest.mark.parametrize(
    "make_element, side",
    [(map_element.Lane, "left"), (lambda key: map_element.Area(key, box(0, 0, 2, 1)), "outer")],
)
def test_default_map_references_belong_to_one_element(make_element, side):
    first, second = make_element(1), make_element(2)
    first.line_ids[side].append(3)
    first.regulatory_ids.add(4)
    assert second.line_ids[side] == []
    assert second.regulatory_ids == set()


def test_default_regulatory_members_do_not_leak_between_signs():
    first, second = (map_element.Regulatory(i, subtype="stop_sign") for i in (1, 2))
    first.ways[3] = "refers"
    first.nodes[4] = "refers"
    first.relations[5] = "refers"
    assert first.applies_to_lane(3)
    assert not second.applies_to_lane(3)
    assert second.nodes == second.relations == {}


@pytest.mark.parametrize(
    "speed,unit,expected",
    [
        (None, "km/h", None),
        (20, "km/h", 5.556),
        (2.237, "mi/h", 1.0),
        (15, "mph", 6.705),
        (1.23456, "m/s", 1.23456),
        (30, "unknown", None),
        (None, "unknown", None),
    ],
)
def test_lane_and_area_speed_limits(speed, unit, expected, caplog):
    kwargs = dict(speed_limit=speed, speed_limit_unit=unit)
    outline = box(0, 0, 10, 3)
    with caplog.at_level(logging.WARNING):
        lane = map_element.Lane("lane", geometry=outline.exterior, **kwargs)
        area = map_element.Area("area", outline, **kwargs)
    assert lane.speed_limit == area.speed_limit == expected
    assert caplog.text.count("Invalid speed limit unit") == (2 if unit == "unknown" else 0)


def test_node():
    node1 = map_element.Node(0, 1, 2)
    node2 = map_element.Node(1, 3, 4)
    assert node1.x == 1
    assert node1.y == 2

    node3 = node1 + node2
    assert node3.x == 4
    assert node3.y == 6

    node4 = node1 - node2
    assert node4.x == -2
    assert node4.y == -2


def test_lane_outline_and_relationships():
    left = [(1, 3, 8), (2, 4, 9), (5, 3, 10)]
    right = [(1, 0, 7), (5, 0, 9)]
    lane = map_element.Lane("1", LineString(left), LineString(right), speed_limit=20)
    assert lane.starts == [left[0], right[0]]
    assert lane.ends == [left[-1], right[-1]]
    assert lane.shape == left + right[::-1] + [left[0]]
    assert list(lane.right_side.coords) == right
    assert map_element.Lane("outline", geometry=lane.geometry).geometry is lane.geometry

    lane.add_related_lane("2", 1)
    lane.add_related_lane("3", map_element.LaneRelationship.LEFT_NEIGHBOR)
    assert lane.is_related("2") == map_element.LaneRelationship.PREDECESSOR
    assert lane.is_related("3") == 3
    assert not lane.is_related("4")


def test_lane_width_by_sample_count():
    left = LineString([(0, 2), (2, 2), (2, 4)])
    lane = map_element.Lane("A", left, LineString([(0, 0), (6, 0)]))
    assert lane.get_width(1) == pytest.approx((2 + np.sqrt(32)) / 2)
    assert lane.get_width(3) == pytest.approx((2 + np.sqrt(5) + np.sqrt(32)) / 3)


@pytest.mark.parametrize(
    "right", [None, LineString([(2, 0), (2, 0)])], ids=["missing", "zero-length"]
)
def test_lane_width_fallback_for_invalid_side(right):
    lane = map_element.Lane("A", LineString([(0, 2), (2, 2)]), right)
    assert lane.get_width() is None
    assert lane.get_width(default=0.0) == 0.0
    assert lane.get_width(default=3.1) == 3.1


def test_centerline_sampling_and_cache_invalidation():
    left = LineString([(0, 2), (50, 2), (105, 2)])
    lane = map_element.Lane("A", left, LineString([(0, 0), (105, 0)]))
    original = lane.centerline()
    assert lane.explicit_centerline is None
    assert len(original.coords) == 12
    assert len(lane.centerline(None).coords) == 10
    assert lane.centerline() is original
    assert lane.length == pytest.approx(105)
    with pytest.raises(ValueError, match="positive or None"):
        lane.centerline(0)

    supplied = LineString([(0, 1), (5, 1.2), (105, 1)])
    lane.set_centerline(supplied)
    assert lane.centerline(None) is lane.centerline(2.0) is supplied
    assert lane.length == supplied.length
    lane.set_centerline(None)
    assert lane.centerline() is not original
    assert lane.centerline().equals_exact(original, 0.0)

    lane.left_side = LineString([(0, 6), (105, 6)])
    assert lane.centerline().coords[0] == (0, 3)


@pytest.mark.parametrize("source", ["tags", "saved-lane"])
def test_legacy_centerline_preserves_source_order_and_tags(source):
    points = [[0, 1], [1, 2], [9, 3]]
    tags = {"centerline": np.array(points, dtype=float)[::-1], "turn": "left"}
    if source == "tags":
        lane = map_element.Lane("reverse", custom_tags=tags)
    else:
        lane = map_element.Lane("saved")
        stale = {10.0: LineString([(0, 0), (10, 0)])}
        lane.__setstate__((None, {"custom_tags": tags, "_centerline": stale}))
        lane = pickle.loads(pickle.dumps(lane))

    assert lane.centerline() is lane.explicit_centerline
    np.testing.assert_array_equal(lane.centerline().coords, points[::-1])
    lane.set_centerline(None)
    assert lane.centerline() is None
    assert lane.custom_tags == {"turn": "left"}
    np.testing.assert_array_equal(tags["centerline"], points[::-1])


@pytest.mark.parametrize(
    "invalid, error, message",
    [
        ([(0, 1), (1, 1)], TypeError, "LineString"),
        (LineString([(0, 0, 1), (1, 0, 2)]), ValueError, "XY"),
        (LineString(), ValueError, "nonempty"),
    ],
)
def test_rejected_centerline_preserves_projection(invalid, error, message):
    line = LineString([(2, 1), (1, 2), (0, 1)])
    lane = map_element.Lane("A", centerline=line)
    with pytest.raises(error, match=message):
        lane.set_centerline(invalid)
    assert lane.geometry is None
    assert lane.centerline() is lane.centerline(None) is line
    assert lane.project_point((1, 2)).s == pytest.approx(line.length / 2)


@pytest.mark.parametrize("reverse", [False, True])
def test_lane_projection_uses_travel_direction_and_finite_endpoints(reverse):
    points = [(0, 0), (10, 0)]
    lane = map_element.Lane("A", centerline=LineString(points[::-1] if reverse else points))
    # The query is 3 m past the eastern endpoint and 4 m north of it.
    result = lane.project_point((13, 4))
    assert result.s == pytest.approx(0 if reverse else 10)
    assert result.point.coords[0] == pytest.approx((10, 0))
    assert result.distance == pytest.approx(5)
    assert result.d == pytest.approx(-5 if reverse else 5)
    assert np.cos(result.heading) == pytest.approx(-1 if reverse else 1)


def test_junction():
    connection1 = map_element.Junction(
        id_="1", incoming_road="2", connecting_road="3", contact_point="start", lane_links=[]
    )
    connection2 = map_element.Junction(
        id_="2", incoming_road="4", connecting_road="5", contact_point="end", lane_links=[]
    )
    junction = map_element.Junction(id_="0", connections={connection1.id_: connection1})
    junction.add_connection(connection2)
    assert len(junction.connections) == 2


def test_regulatory_semantic_helpers():
    traffic_light = map_element.Regulatory(
        id_="tl_A",
        ways={"A": "refers"},
        subtype="traffic_light",
        dynamic=True,
        position=Point(1.0, 10.0),
        custom_tags={
            "states": [
                {"time_ms": 0, "state": "LANE_STATE_STOP", "stop_point": [1.0, 10.0]},
                {"time_ms": 100, "state": "LANE_STATE_GO", "stop_point": [1.0, 11.0]},
            ]
        },
    )
    stop_sign = map_element.Regulatory(id_="stop_A", ways={"A": "refers"}, subtype="stop_sign")

    assert traffic_light.is_traffic_light()
    assert not traffic_light.is_stop_sign()
    assert traffic_light.applies_to_lane("A")
    assert not traffic_light.applies_to_lane("B")
    assert traffic_light.state_at(90)["state"] == "LANE_STATE_GO"
    assert traffic_light.stop_point_at(90).equals(Point(1.0, 11.0))
    assert stop_sign.is_stop_sign()


def test_area_shape_preserves_outer_and_inner_boundaries():
    outer = box(0, 0, 4, 4).exterior
    hole = box(1, 1, 2, 2).exterior
    area = map_element.Area("1", Polygon(outer, [hole]))
    assert area.shape == (list(outer.coords), [list(hole.coords)])


def test_map_resets_generated_areas(monkeypatch):
    # A flipped parallel target between two walls.
    monkeypatch.setattr(np, "random", np.random.RandomState(42))
    map_ = map_element.Map(name="test_map", scenario_type="test_scenario", country="test_country")
    _, target, _ = ParkingLotGenerator(type_proportion=0).generate(map_)
    assert map_.get_by_id(target.id_) is target
    assert all(area.geometry.is_valid for area in map_.areas.values())
    assert map_.boundary[0] < map_.boundary[1]
    map_.reset()
    assert not map_.areas and not map_.ids
