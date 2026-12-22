# Copyright (C) 2024, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for map element."""

import logging
import pickle

import numpy as np
import pytest
from shapely.geometry import LineString, Point, Polygon

import tactics2d.map.element as map_element
from tactics2d.map.generator import ParkingLotGenerator


@pytest.mark.map_element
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


@pytest.mark.map_element
def test_lane():
    lane1 = map_element.Lane(
        id_="1",
        left_side=LineString([(0, 0), (0, 1), (0, 2)]),
        right_side=LineString([(1, 0), (1, 1), (1, 2)]),
        line_ids=None,
        regulatory_ids=None,
        type_="lanelet",
        subtype=None,
        color=None,
        location=None,
        inferred_participants=None,
        speed_limit=20,
        speed_limit_unit="km/h",
        speed_limit_mandatory=True,
        custom_tags=None,
    )
    logging.info(f"start: {lane1.starts}")
    logging.info(f"end: {lane1.ends}")
    logging.info(f"shape: {lane1.shape}")

    lane1.add_related_lane(id_="2", relationship=1)
    lane1.add_related_lane(id_="3", relationship=map_element.LaneRelationship.LEFT_NEIGHBOR)

    logging.info(f"related lanes: {lane1.predecessors}")
    logging.info(f"related lanes: {lane1.successors}")
    logging.info(f"related lanes: {lane1.left_neighbors}")
    logging.info(f"related lanes: {lane1.right_neighbors}")

    assert lane1.is_related("2") == map_element.LaneRelationship.PREDECESSOR
    assert lane1.is_related("3") == 3
    assert not lane1.is_related("4")


@pytest.mark.map_element
def test_lane_centerline_sampling_spacing():
    lane = map_element.Lane(
        id_="sampling",
        left_side=LineString([(0.0, 1.0), (105.0, 1.0)]),
        right_side=LineString([(0.0, -1.0), (105.0, -1.0)]),
    )

    metric_centerline = lane.centerline()
    legacy_centerline = lane.centerline(sample_spacing_m=None)

    assert len(metric_centerline.coords) == 12
    assert len(legacy_centerline.coords) == 10
    assert lane.length == pytest.approx(105.0)
    with pytest.raises(ValueError, match="positive or None"):
        lane.centerline(sample_spacing_m=0.0)


@pytest.mark.map_element
def test_lane_explicit_centerline_takes_precedence_and_clears_cached_samples():
    left = LineString([(0, 2), (50, 3), (120, 2)])
    right = LineString([(0, 0), (120, 0)])
    lane = map_element.Lane("A", left, right)
    original = lane.centerline()
    assert lane.centerline() is original
    assert lane.explicit_centerline is None

    supplied = LineString([(0, 1), (5, 1.2), (120, 1)])
    lane.set_centerline(supplied)
    assert lane.centerline(None) is lane.centerline(2.0) is supplied
    assert lane.length == supplied.length
    lane.set_centerline(None)
    assert lane.centerline() is not original
    assert lane.centerline().equals_exact(original, 0.0)

    lane.left_side = LineString([(0, 6), (120, 6)])
    assert lane.centerline().coords[0] == (0, 3)


@pytest.mark.map_element
def test_lane_centerline_preserves_legacy_inputs_without_aliasing():
    coords = np.array([[0, 1], [1, 2], [9, 3]], dtype=float)
    tags = {"centerline": coords[::-1], "turn": "left"}
    lane = map_element.Lane("reverse", custom_tags=tags)
    assert lane.centerline() is lane.explicit_centerline
    np.testing.assert_array_equal(lane.centerline().coords, coords[::-1])

    lane.set_centerline(None)
    assert lane.centerline() is None
    assert lane.custom_tags == {"turn": "left"}
    np.testing.assert_array_equal(tags["centerline"], coords[::-1])


@pytest.mark.map_element
def test_lane_centerline_supports_explicit_geometry_without_boundaries():
    center = LineString([(2, 1), (1, 2), (0, 1)])
    lane = map_element.Lane("A", centerline=center)
    assert lane.geometry is None
    assert lane.centerline() is lane.centerline(None) is center
    assert lane.project_point((1, 2)).s == pytest.approx(center.length / 2)


@pytest.mark.map_element
def test_lane_rejects_invalid_explicit_centerline_before_replacing_geometry():
    line = LineString([(0, 0), (1, 0)])
    lane = map_element.Lane("A", centerline=line)
    with pytest.raises(TypeError, match="LineString"):
        lane.set_centerline([(0, 1), (1, 1)])
    with pytest.raises(ValueError, match="XY"):
        lane.set_centerline(LineString([(0, 0, 1), (1, 0, 2)]))
    with pytest.raises(ValueError, match="nonempty"):
        lane.set_centerline(LineString())
    assert lane.centerline() is line


@pytest.mark.map_element
def test_lane_restores_legacy_centerline_and_ignores_stale_samples():
    lane = map_element.Lane("saved")
    points = [(0, 1), (4, 2), (10, 1)]
    # Older slotted lanes stored the source coordinates and a spacing-keyed cache.
    slots = {
        "custom_tags": {"centerline": points},
        "_centerline": {10.0: LineString([(0, 0), (10, 0)])},
    }
    lane.__setstate__((None, slots))
    assert list(lane.centerline().coords) == points

    restored = pickle.loads(pickle.dumps(lane))
    assert restored.centerline() is restored.explicit_centerline
    assert list(restored.centerline().coords) == points


@pytest.mark.map_element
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


@pytest.mark.map_element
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


@pytest.mark.map_element
def test_area():
    area = map_element.Area(
        id_="1",
        geometry=Polygon([(0, 0), (0, 1), (1, 1), (1, 0)]),
        line_ids=None,
        regulatory_ids=None,
        type_="multipolygon",
        subtype=None,
        color=None,
        location=None,
        inferred_participants=None,
        speed_limit=20,
        speed_limit_unit="km/h",
        speed_limit_mandatory=True,
        custom_tags=None,
    )

    logging.info(f"shape: {area.shape}")


@pytest.mark.map_element
def test_map():
    map_ = map_element.Map(name="test_map", scenario_type="test_scenario", country="test_country")
    generator = ParkingLotGenerator()
    generator.generate(map_)

    logging.info(f"map boundary: {map_.boundary}")
    _ = map_.get_by_id(0)
    map_.reset()
