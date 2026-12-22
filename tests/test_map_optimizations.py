# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for map performance optimizations."""

import pickle
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from shapely.geometry import LineString, Polygon

from tactics2d.map.element import Area, Junction, Lane, Map, Node, Regulatory, RoadLine
from tactics2d.map.parser import XODRParser


@pytest.mark.map_parser
def test_xodr_single_width_record_uses_section_distance():
    road = ET.fromstring(
        """<road id="1">
            <planView><geometry s="0" x="0" y="0" hdg="0" length="2"><line/></geometry></planView>
            <lanes>
                <laneOffset s="0" a="0.75" b="0" c="0" d="0"/>
                <laneSection s="0"><right><lane id="-1" type="driving">
                    <width sOffset="0" a="3.25" b="0" c="0" d="0"/>
                </lane></right></laneSection>
                <laneSection s="1"><right><lane id="-1" type="driving">
                    <width sOffset="0" a="3.25" b="0.5" c="0.25" d="-0.125"/>
                </lane></right></laneSection>
            </lanes>
        </road>"""
    )
    (first, second), _, _ = XODRParser().load_road(road)
    np.testing.assert_allclose(np.asarray(first.right_side.coords)[:, 1], -2.5)
    assert second.right_side.coords[0] == pytest.approx((1, -2.5))
    assert second.right_side.coords[-1] == pytest.approx((2, -3.125))


@pytest.mark.map_parser
def test_xodr_boundary_removes_short_chord_and_reversal_but_keeps_endpoints():
    road = ET.fromstring(
        """<road id="1">
            <planView>
                <geometry s="0" x="0" y="0" hdg="0" length="0.01"><line/></geometry>
                <geometry s="0.01" x="0.01" y="0" hdg="0" length="0.09"><line/></geometry>
                <geometry s="0.1" x="0.1" y="0" hdg="3.141592653589793" length="0.005">
                    <line/>
                </geometry>
            </planView>
            <lanes><laneSection s="0"><center><lane id="0"/></center></laneSection></lanes>
        </road>"""
    )
    _, (marking,), _ = XODRParser().load_road(road)
    np.testing.assert_allclose(marking.geometry.coords, [(0, 0), (0.095, 0)], atol=1e-12)


@pytest.mark.map_parser
def test_xodr_boundary_filters_right_angle_after_normalization():
    road = ET.fromstring(
        """<road id="1">
            <planView>
                <geometry s="0" x="0" y="0" hdg="0" length="0.2"><line/></geometry>
            </planView>
            <lanes>
                <laneOffset s="0" a="0.1" b="2.275" c="-10.25" d="0"/>
                <laneSection s="0"><center><lane id="0"/></center></laneSection>
            </lanes>
        </road>"""
    )
    _, (marking,), _ = XODRParser().load_road(road)
    np.testing.assert_allclose(marking.geometry.coords, [(0, 0.1), (0.2, 0.145)])


@pytest.mark.map_element
def test_boundary_incremental_update():
    map_ = Map()
    assert map_.boundary == (0, 0, 0, 0)
    map_.add_node(Node("a", 10, 20))
    assert map_.boundary == (10, 10, 20, 20)
    map_.add_node(Node("b", 5, 30))
    assert map_.boundary == (5, 10, 20, 30)
    map_.add_node(Node("c", 50, 60))
    assert map_.boundary == (5, 50, 20, 60)


@pytest.mark.map_element
def test_lane_outline_preserves_unequal_boundaries_and_elevation():
    left = [(1, 3, 8), (2, 4, 9), (5, 3, 10)]
    right = [(1, 0, 7), (5, 0, 9)]
    lane = Lane("lane", left_side=LineString(left), right_side=LineString(right))

    assert list(lane.geometry.coords) == left + right[::-1] + [left[0]]
    assert list(lane.right_side.coords) == right
    assert Lane("outline", geometry=lane.geometry).geometry is lane.geometry


@pytest.mark.map_element
def test_incremental_boundary_combines_nodes_lines_lanes_and_areas():
    map_ = Map()
    map_.add_roadline(RoadLine("empty", LineString()))
    map_.add_junction(Junction("junction"))
    assert map_.boundary == (0, 0, 0, 0)

    map_.add_roadline(RoadLine("line", LineString([(1, 2), (3.5, 9.2), (4, 3)])))
    assert map_.boundary == (1, 4, 2, 10)
    map_.add_node(Node("node", -2.2, 5))
    map_.add_lane(Lane("lane", LineString([(0, 1), (8.2, 1)]), LineString([(0, 0), (8.2, 0)])))
    map_.add_area(Area("area", Polygon([(1, -4.1), (3, 0), (1, 0)])))
    assert map_.boundary == (-3, 9, -5, 10)

    map_.set_boundary((-10, 10, -20, 20))
    map_.add_roadline(RoadLine("outer", LineString([(1, 2), (11.5, 3)])))
    assert map_.boundary == (-10, 12, -20, 20)


@pytest.mark.map_element
def test_boundary_includes_elements_added_directly_by_generators():
    map_ = Map()
    map_.nodes["start"] = Node("start", -7, 0)
    map_.lanes["lane"] = Lane("lane", LineString([(0, 2), (10, 2)]), LineString([(0, 0), (10, 0)]))
    map_.areas["area"] = Area("area", Polygon([(1, -3.2), (3, 0), (1, 0)]))
    map_.roadlines["line"] = RoadLine("line", LineString([(0, 1), (1, 8.1)]))
    assert map_.boundary == (-7, 10, -4, 9)


@pytest.mark.map_element
def test_boundary_after_replacement_keeps_other_elements():
    map_ = Map()
    map_.add_node(Node("fixed", -2, 3))
    map_.add_roadline(RoadLine("moving", LineString([(0, 0), (50, 60)])))
    assert map_.boundary == (-2, 50, 0, 60)

    with pytest.warns(UserWarning, match="already exists"):
        map_.add_roadline(RoadLine("moving", LineString([(10, 20), (12, 22)])))
    map_.add_node(Node("extra", 8, 30))
    assert map_.boundary == (-2, 12, 3, 30)


@pytest.mark.map_element
def test_batch_load_preserves_declared_boundary_and_spatial_queries():
    map_ = Map()
    map_.set_boundary((-10, 10, -10, 10))
    with map_.batch_load():
        map_.add_node(Node(1, 2.5, 0))
        assert map_.get_by_id(1) is map_.nodes[1]
        assert map_.query_point((2.5, 0)) == [1]
        map_.add_node(Node(2, -12.2, 0))
        map_.add_roadline(RoadLine("line", LineString([(0, 1), (8, 15.3)])))
        map_.add_junction(Junction("junction"))
        map_.add_roadline(RoadLine("empty", LineString()))
        map_.add_node(Node(3, 5, 2))
        assert map_.boundary == (-13, 10, -10, 16)
        map_.add_node(Node(4, 11.5, 2))

    assert map_.boundary == (-13, 12, -10, 16)
    assert set(map_.query_bbox(map_.boundary)) == {1, 2, 3, 4, "line"}
    map_.add_node(Node(5, 0, -25))
    assert map_.boundary == (-13, 12, -25, 16)
    assert map_.query_point((0, -25)) == [5]


@pytest.mark.map_element
def test_batch_replacement_updates_existing_index_and_shrinks_extent():
    map_ = Map()
    map_.add_node(Node("fixed", -3, 2))
    map_.add_node(Node("moving", 50, 60))
    assert map_.query_point((50, 60)) == ["moving"]

    with map_.batch_load(), pytest.warns(UserWarning, match="already exists"):
        map_.add_node(Node("moving", 10, 2))
        with map_.batch_load():
            map_.add_node(Node("moving", 5, 1))
        map_.add_roadline(RoadLine("line", LineString([(1, 2), (4, 3)])))

    assert map_.boundary == (-3, 5, 1, 3)
    assert map_.query_point((50, 60)) == []
    assert map_.query_bbox((4.9, 5.1, 0.9, 1.1)) == ["moving"]


@pytest.mark.map_element
def test_batch_keeps_successful_additions_on_id_conflict_and_supports_reset():
    map_ = Map()
    with pytest.raises(KeyError, match="other road element"), map_.batch_load():
        map_.add_node(Node(1, 7, 8))
        map_.add_roadline(RoadLine(1, LineString([(0, 0), (1, 1)])))

    assert map_.query_bbox((6, 8, 7, 9)) == [1]
    with map_.batch_load():
        map_.add_node(Node(2, 10, 20))
        map_.add_junction(Junction(3))
        map_.reset()
        map_.add_node(Node(3, 1, 2))
    assert not map_.junctions
    assert map_.boundary == (1, 1, 2, 2)
    assert map_.query_bbox((-1, 20, -1, 20)) == [3]


@pytest.mark.map_element
def test_batch_matches_incremental_queries_when_lane_geometry_returns():
    def lane(key):
        return Lane(key, LineString([(0, 2), (10, 2)]), LineString([(0, 0), (10, 0)]))

    def replace(map_):
        with pytest.warns(UserWarning, match="already exists"):
            map_.add_lane(Lane("a"))
            map_.add_lane(lane("b"))
            map_.add_lane(lane("a"))

    incremental, batched = Map(), Map()
    for map_ in (incremental, batched):
        map_.add_lane(lane("a"))
    replace(incremental)
    with batched.batch_load():
        replace(batched)

    assert batched.query_point((5, 1)) == incremental.query_point((5, 1))


@pytest.mark.map_element
def test_lane_matching_includes_centerlines_without_an_outline():
    map_ = Map()
    map_.add_node(Node("n", 10, 0))
    map_.add_lane(Lane("other", LineString([(0, 3), (50, 3)]), LineString([(0, 1), (50, 1)])))
    assert map_.find_nearest_lane((10, 0)) == "other"

    with map_.batch_load():
        map_.add_lane(Lane("line", centerline=LineString([(0, 0), (50, 0)])))
        assert map_.find_nearest_lane((10, 0)) == "line"
        assert map_.match_lane(10, 0, 0) == "line"
        assert map_.find_lane_at_pose(10, 0, 0) == ("line", 10.0)
        assert map_.match_lane(10, 0, 0, candidate_lane_ids={"other"}) == "other"


@pytest.mark.map_element
def test_spatial_queries_preserve_ids_for_shared_geometry():
    map_ = Map()
    line = LineString([(0, 0), (10, 0)])
    with map_.batch_load():
        map_.add_roadline(RoadLine("a", line))
        map_.add_roadline(RoadLine("b", line))

    assert sorted(map_.query_point((5, 0))) == ["a", "b"]
    assert sorted(map_.query_bbox((4, 6, -1, 1))) == ["a", "b"]


@pytest.mark.map_element
def test_spatial_queries_survive_pickle_with_an_existing_index():
    map_ = Map()
    map_.add_node(Node("a", 0, 1))
    map_.add_node(Node("b", 50, 5))
    assert map_.query_point((0, 1)) == ["a"]

    restored = pickle.loads(pickle.dumps(map_))
    assert restored.query_point((0, 1)) == ["a"]
    assert restored.query_bbox((49, 51, 4, 6)) == ["b"]


@pytest.mark.map_element
def test_map_saved_before_batch_loading_can_still_be_extended():
    map_ = Map()
    map_.add_node(Node(1, 0, 1))
    vars(map_).pop("_pending_elements", None)
    restored = pickle.loads(pickle.dumps(map_))

    assert restored.boundary == (0, 0, 1, 1)
    with restored.batch_load():
        restored.add_node(Node(2, 5, 10))
    assert restored.boundary == (0, 5, 1, 10)
    assert restored.query_point((5, 10)) == [2]


@pytest.mark.map_element
@pytest.mark.parametrize(
    "element",
    [
        Node("node", 0, 0),
        Lane("lane"),
        Area("area", Polygon()),
        RoadLine("line", LineString()),
        Junction("junction"),
    ],
)
def test_map_elements_use_slots(element):
    assert not hasattr(element, "__dict__")
    with pytest.raises(AttributeError):
        element.extra_attribute = True


@pytest.mark.map_element
def test_spatial_queries_return_only_intersecting_envelopes():
    map_ = Map()
    assert map_.query_point((0, 0)) == []
    assert map_.query_bbox((0, 10, 0, 10)) == []

    for i in range(100):
        map_.add_node(Node(i, i, i))
    assert sorted(map_.query_point((50, 50), buffer=10)) == list(range(40, 61))
    assert sorted(map_.query_bbox((0, 15, 0, 15))) == list(range(16))


@pytest.mark.map_element
def test_batch_boundary_matches_coordinate_extrema():
    map_ = Map()
    xy = np.random.default_rng(42).uniform(-100, 100, size=(1000, 2))
    with map_.batch_load():
        for i, (x, y) in enumerate(xy):
            map_.add_node(Node(i, x, y))
    xmin, ymin = np.floor(xy.min(axis=0))
    xmax, ymax = np.ceil(xy.max(axis=0))
    assert map_.boundary == (xmin, xmax, ymin, ymax)


@pytest.mark.map_element
def test_spatial_index_without_strtree(monkeypatch):
    from tactics2d.map.element import map as map_module

    monkeypatch.setattr(map_module, "HAS_STRTREE", False)
    map_ = Map()
    map_.add_node(Node("node", 5, 5))
    assert map_.query_point((5, 5)) == []
    assert map_.query_bbox((4, 6, 4, 6)) == []


@pytest.mark.map_element
def test_element_id_conflict_and_replacement():
    map_ = Map()
    map_.add_node(Node("shared", 0, 0))
    with pytest.raises(KeyError, match="used by the other road element"):
        map_.add_regulatory(Regulatory("shared", subtype="stop_sign"))

    replacement = Node("shared", 1, 1)
    with pytest.warns(UserWarning, match="already exists"):
        map_.add_node(replacement)
    assert map_.get_by_id("shared") is replacement
    with pytest.warns(UserWarning, match="Cannot find element"):
        assert map_.get_by_id("missing") is None
