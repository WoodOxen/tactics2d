# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for map performance optimizations."""

import pickle
from contextlib import nullcontext

import numpy as np
import pytest
from shapely.geometry import LineString, Polygon

from tactics2d.map.element import Area, Junction, Lane, Map, Node, Regulatory, RoadLine
from tactics2d.map.parser import XODRParser


@pytest.mark.map_parser
def test_xodr_single_width_record_uses_section_distance(tmp_path):
    source = tmp_path / "width.xodr"
    source.write_text(
        """<OpenDRIVE><road id="1">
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
        </road></OpenDRIVE>"""
    )
    first, second = XODRParser().parse(str(source)).lanes.values()
    np.testing.assert_allclose(np.asarray(first.right_side.coords)[:, 1], -2.5)
    assert second.right_side.coords[0] == pytest.approx((1, -2.5))
    assert second.right_side.coords[-1] == pytest.approx((2, -3.125))


@pytest.mark.map_parser
@pytest.mark.parametrize(
    "segments, offset, expected",
    [
        ([(0, 0.01, 0), (0.01, 0.09, 0), (0.1, 0.005, np.pi)], "", [(0, 0), (0.095, 0)]),
        (
            [(0, 0.2, 0)],
            '<laneOffset s="0" a="0.1" b="2.275" c="-10.25" d="0"/>',
            [(0, 0.1), (0.2, 0.145)],
        ),
    ],
    ids=["short-chord-and-reversal", "normalized-right-angle"],
)
def test_xodr_boundary_point_filter(tmp_path, segments, offset, expected):
    plan = "".join(
        f'<geometry s="{s}" x="{s}" y="0" hdg="{heading}" length="{length}"><line/></geometry>'
        for s, length, heading in segments
    )
    source = tmp_path / "boundary.xodr"
    source.write_text(
        f"""<OpenDRIVE><road id="1">
            <planView>{plan}</planView>
            <lanes>{offset}<laneSection s="0"><center><lane id="0"/></center></laneSection></lanes>
        </road></OpenDRIVE>"""
    )
    (marking,) = XODRParser().parse(str(source)).roadlines.values()
    np.testing.assert_allclose(marking.geometry.coords, expected, atol=1e-12)


@pytest.mark.map_element
@pytest.mark.parametrize("load", [nullcontext, Map.batch_load], ids=["incremental", "batch"])
def test_boundary_combines_mixed_elements_and_declared_extent(load):
    map_ = Map()
    with load(map_):
        map_.add_roadline(RoadLine("empty", LineString()))
        map_.add_junction(Junction("junction"))
        assert map_.boundary == (0, 0, 0, 0)

        map_.add_node(Node("start", -2.2, 5))
        assert map_.get_by_id("start") is map_.nodes["start"]
        assert map_.query_point((-2.2, 5)) == ["start"]
        map_.add_roadline(RoadLine("line", LineString([(1, 2), (3.5, 9.2), (4, 3)])))
        map_.add_lane(Lane("lane", LineString([(0, 1), (8.2, 1)]), LineString([(0, 0), (8.2, 0)])))
        map_.add_area(Area("area", Polygon([(1, -4.1), (3, 0), (1, 0)])))
        assert map_.boundary == (-3, 9, -5, 10)

        map_.set_boundary((-10, 10, -20, 20))
        map_.add_node(Node("outer", 11.5, 2))
    assert map_.boundary == (-10, 12, -20, 20)
    assert set(map_.query_bbox(map_.boundary)) == {"start", "line", "lane", "area", "outer"}
    map_.add_node(Node("extra", 0, -25))
    assert map_.boundary == (-10, 12, -25, 20)
    assert map_.query_point((0, -25)) == ["extra"]


@pytest.mark.map_element
def test_boundary_includes_elements_added_directly_by_generators():
    map_ = Map()
    map_.nodes["start"] = Node("start", -7, 0)
    map_.lanes["lane"] = Lane("lane", LineString([(0, 2), (10, 2)]), LineString([(0, 0), (10, 0)]))
    map_.areas["area"] = Area("area", Polygon([(1, -3.2), (3, 0), (1, 0)]))
    map_.roadlines["line"] = RoadLine("line", LineString([(0, 1), (1, 8.1)]))
    assert map_.boundary == (-7, 10, -4, 9)


@pytest.mark.map_element
@pytest.mark.parametrize("load", [nullcontext, Map.batch_load], ids=["incremental", "batch"])
def test_replacement_refreshes_bounds_and_index(load):
    map_ = Map()
    map_.add_node(Node("fixed", -3, 2))
    map_.add_node(Node("moving", 50, 60))
    map_.add_roadline(RoadLine("line", LineString([(0, 0), (80, 96)])))
    assert map_.boundary == (-3, 80, 0, 96)
    assert set(map_.query_point((50, 60))) == {"moving", "line"}

    with load(map_), pytest.warns(UserWarning, match="already exists"):
        map_.add_node(Node("moving", 10, 2))
        replacement = Node("moving", 5, 1)
        with load(map_):
            map_.add_node(replacement)
        map_.add_roadline(RoadLine("line", LineString([(1, 2), (4, 3)])))

    assert map_.get_by_id("moving") is replacement
    assert map_.boundary == (-3, 5, 1, 3)
    assert map_.query_point((50, 60)) == []
    assert map_.query_bbox((4.9, 5.1, 0.9, 1.1)) == ["moving"]


@pytest.mark.map_element
@pytest.mark.parametrize(
    "add, make_element",
    [
        (Map.add_node, lambda: Node(1, 0, 0)),
        (Map.add_roadline, lambda: RoadLine(1, LineString([(0, 0), (1, 1)]))),
        (Map.add_junction, lambda: Junction(1)),
        (Map.add_lane, lambda: Lane(1)),
        (Map.add_area, lambda: Area(1, Polygon([(0, 0), (1, 0), (0, 1)]))),
        (Map.add_regulatory, lambda: Regulatory(1, subtype="stop_sign")),
    ],
    ids=["node", "roadline", "junction", "lane", "area", "regulatory"],
)
def test_duplicate_ids_by_element_type(add, make_element):
    map_ = Map()
    add(map_, make_element())
    replacement = make_element()
    with pytest.warns(UserWarning, match=r"\b1\b") as warnings:
        add(map_, replacement)
    assert len(warnings) == 1
    assert map_.get_by_id(1) is replacement

    occupied = Map()
    if isinstance(replacement, Node):
        occupied.add_junction(Junction(1))
    else:
        occupied.add_node(Node(1, 0, 0))
    original = occupied.get_by_id(1)
    with pytest.raises(KeyError, match=r"\b1\b"):
        add(occupied, replacement)
    assert occupied.get_by_id(1) is original


@pytest.mark.map_element
def test_batch_keeps_additions_before_conflict():
    map_ = Map()
    node = Node(1, 7, 8)
    with pytest.raises(KeyError, match="other road element"), map_.batch_load():
        map_.add_node(node)
        map_.add_roadline(RoadLine(1, LineString([(0, 0), (1, 1)])))
    assert map_.get_by_id(1) is node
    assert map_.query_bbox((6, 8, 7, 9)) == [1]


@pytest.mark.map_element
def test_batch_reset_clears_pending_elements():
    map_ = Map()
    map_.add_node(Node(1, 7, 8))
    with map_.batch_load():
        map_.add_node(Node(2, 10, 20))
        map_.add_junction(Junction(3))
        map_.reset()
        map_.add_node(Node(3, 1, 2))
    with pytest.warns(UserWarning, match="Cannot find element"):
        assert map_.get_by_id(1) is None
    assert not map_.junctions
    assert map_.boundary == (1, 1, 2, 2)
    assert map_.query_bbox((-1, 20, -1, 20)) == [3]


@pytest.mark.map_element
def test_batch_preserves_query_order_when_lane_geometry_returns():
    def query_after_replacement(load):
        map_ = Map()
        sides = LineString([(0, 2), (10, 2)]), LineString([(0, 0), (10, 0)])
        map_.add_lane(Lane("a", *sides))
        with load(map_), pytest.warns(UserWarning, match="already exists"):
            map_.add_lane(Lane("a"))
            map_.add_lane(Lane("b", *sides))
            map_.add_lane(Lane("a", *sides))
        return map_.query_point((5, 1))

    assert query_after_replacement(Map.batch_load) == query_after_replacement(nullcontext)


@pytest.mark.map_element
def test_nearest_lane_search_does_not_stop_at_a_bounding_box():
    road = Map()
    road.add_lane(Lane("bend", centerline=LineString([(-50, 0), (-50, 50), (50, 50)])))
    road.add_lane(Lane("straight", centerline=LineString([(-10, 21), (10, 21)])))
    assert road.find_nearest_lane((0, 0), strict_radius=True) is None
    assert road.find_nearest_lane((0, 0)) == "straight"
    assert road.find_nearest_lane((0, 0), ["bend"]) == "bend"


@pytest.mark.map_element
def test_zero_radius_matches_an_exact_pose_on_the_centerline():
    road = Map()
    road.add_lane(Lane(0, centerline=LineString([(0, 0), (10, 0)])))
    assert road.query_point((5, 0), buffer=0) == [0]
    assert road.find_lane_at_pose(5, 0, 0, radius=0) == (0, 5)
    assert road.find_lane_at_pose(5, 0, np.pi, radius=0) is None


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
def test_shared_geometry_after_pickle_and_update():
    map_ = Map()
    line = LineString([(0, 0), (10, 0)])
    map_.add_roadline(RoadLine("a", line))
    map_.add_roadline(RoadLine("b", line))
    assert sorted(map_.query_point((5, 0))) == ["a", "b"]

    # Older maps had no pending batch state, even with a populated spatial index.
    vars(map_).pop("_pending_elements", None)
    restored = pickle.loads(pickle.dumps(map_))
    assert restored.boundary == (0, 10, 0, 0)
    assert sorted(restored.query_bbox((4, 6, -1, 1))) == ["a", "b"]
    assert sorted(restored.query_point((5, 0))) == ["a", "b"]
    with restored.batch_load():
        restored.add_node(Node("new", 5, 10))
    assert restored.boundary == (0, 10, 0, 10)
    assert restored.query_point((5, 10)) == ["new"]
    assert sorted(restored.query_point((5, 0))) == ["a", "b"]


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
def test_batch_bounds_and_spatial_queries_use_all_nodes():
    map_ = Map()
    assert map_.boundary == (0, 0, 0, 0)
    assert map_.query_point((0, 0)) == []
    assert map_.query_bbox((0, 10, 0, 10)) == []
    with map_.batch_load():
        for i in range(100):
            map_.add_node(Node(i, i, -i))
    assert map_.boundary == (0, 99, -99, 0)
    assert sorted(map_.query_point((50, -50), buffer=10)) == list(range(40, 61))
    assert sorted(map_.query_bbox((0, 15, -15, 0))) == list(range(16))


@pytest.mark.map_element
def test_spatial_index_without_strtree(monkeypatch):
    from tactics2d.map.element import map as map_module

    monkeypatch.setattr(map_module, "HAS_STRTREE", False)
    map_ = Map()
    map_.add_node(Node("node", 5, 5))
    assert map_.query_point((5, 5)) == []
    assert map_.query_bbox((4, 6, 4, 6)) == []
