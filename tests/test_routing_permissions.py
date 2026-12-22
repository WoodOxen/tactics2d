# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for routing permissions."""

import pytest
from shapely.geometry import LineString

from tactics2d.map.element import Lane, Map, RoadLine
from tactics2d.map.query import SemanticMapQuery
from tactics2d.routing import Router
from tactics2d.routing.graph_builder import GraphBuilder

pytestmark = pytest.mark.search


def _add_lane(map_, lane_id, points, subtype="road"):
    lane = Lane(
        id_=lane_id,
        left_side=LineString([(x, y + 1) for x, y in points]),
        right_side=LineString([(x, y - 1) for x, y in points]),
        subtype=subtype,
    )
    map_.add_lane(lane)
    return lane


@pytest.mark.parametrize(
    "subtype, allowed",
    [
        ("road", {"car", "bus", "emergency", "bicycle"}),
        ("highway", {"car", "bus", "emergency"}),
        ("onRamp", {"car", "bus", "emergency"}),
        ("bus_lane", {"bus", "emergency"}),
        ("emergency_lane", {"emergency"}),
        ("biking", {"bicycle"}),
        ("sidewalk", {"pedestrian"}),
        ("crosswalk", {"pedestrian"}),
        ("shared_walkway", {"bicycle", "pedestrian"}),
        ("shoulder", set()),
        ("none", set()),
        (None, {"car", "bus", "emergency", "bicycle", "pedestrian"}),
    ],
)
def test_default_lane_access(subtype, allowed):
    map_ = Map()
    map_.add_lane(Lane(0, subtype=subtype))
    query = SemanticMapQuery(map_)
    users = ("car", "bus", "emergency", "bicycle", "pedestrian")

    assert {user for user in users if query.can_pass(0, user)} == allowed
    assert query.can_pass(0)


def test_connector_inherits_access_from_both_lanes():
    map_ = Map()
    map_.add_lane(Lane(1, subtype="road"))
    map_.add_lane(Lane(2, subtype="lane_connector"))
    map_.add_lane(Lane(3, subtype="bicycle_lane"))
    map_.lanes[2].predecessors.add(1)
    map_.lanes[2].successors.add(3)
    query = SemanticMapQuery(map_)

    assert query.can_pass(2, "bicycle")
    assert not query.can_pass(2, "car")
    assert not query.can_pass(4, "car")
    with pytest.raises(ValueError, match="participant"):
        query.can_pass(2, "unknown")


def test_change_requires_access_to_the_selected_neighbor_and_source():
    map_ = Map()
    for lane_id, subtype in [(0, "road"), (1, "bicycle_lane"), (2, "road")]:
        map_.add_lane(Lane(lane_id, subtype=subtype))
    map_.lanes[0].left_neighbors.update([1, 2])
    map_.lanes[1].right_neighbors.add(0)
    query = SemanticMapQuery(map_)

    assert query.get_lane_change_permission(0, "left", participant="car")
    assert not query.get_lane_change_permission(0, "left", participant="car", target_lane_id=1)
    assert query.get_lane_change_permission(0, "left", participant="bicycle", target_lane_id=1)
    assert not query.get_lane_change_permission(1, "right", participant="car", target_lane_id=0)
    assert not query.get_lane_change_permission(0, "right", participant="car", target_lane_id=2)


def test_missing_boundary_and_gap_closing_do_not_bypass_solid_line():
    map_ = Map()
    a = _add_lane(map_, "a", [(0, 0), (1, 0)])
    b = _add_lane(map_, "b", [(0, 2), (1, 2)])
    map_.build_lane_topology()
    map_.add_roadline(RoadLine("solid", a.left_side, subtype="solid"))
    a.line_ids = {"left": ["missing", "solid"]}
    b.line_ids = {"right": ["solid"]}

    assert not SemanticMapQuery(map_).get_lane_change_permission("a", "left")
    assert not GraphBuilder(participant="car", close_gaps=True).build(map_).edge_relations


def test_whole_lane_change_checks_position_specific_markings():
    map_ = Map()
    a = _add_lane(map_, "a", [(0, 0), (10, 0)])
    _add_lane(map_, "b", [(0, 2), (10, 2)])
    a.left_neighbors.add("b")
    map_.add_roadline(RoadLine("solid", LineString([(0, 1), (4, 1)]), subtype="solid"))
    solid = {"roadline_id": "solid", "start_s": 0, "end_s": 4}
    a.custom_tags = {"boundary_segments": {"left": [solid]}}
    query = SemanticMapQuery(map_)

    assert not query.get_lane_change_permission("a", "left", s=2)
    assert query.get_lane_change_permission("a", "left", s=6)
    assert not GraphBuilder(participant="car").build(map_).edge_relations


@pytest.mark.parametrize("algorithm", ["dijkstra", "a_star"])
def test_car_takes_longer_route_around_bicycle_lane(algorithm):
    map_ = Map()
    entry = _add_lane(map_, "entry", [(0, 0), (10, 0)])
    shortcut = _add_lane(map_, "shortcut", [(10, 0), (40, 0)], "bicycle_lane")
    detour = _add_lane(map_, "detour", [(10, 0), (25, 10), (40, 0)])
    _add_lane(map_, "exit", [(40, 0), (50, 0)], "exit")
    entry.successors.update(["shortcut", "detour"])
    shortcut.successors.add("exit")
    detour.successors.add("exit")

    start, goal = (5, 0), (45, 0)
    unrestricted = Router(algorithm=algorithm).plan(map_, start, goal)
    car = Router(algorithm=algorithm, participant="car").plan(map_, start, goal)

    assert unrestricted.lane_ids == ["entry", "shortcut", "exit"]
    assert car.lane_ids == ["entry", "detour", "exit"]


def test_gap_closing_respects_permissions():
    map_ = Map()
    _add_lane(map_, "a", [(0, 0), (10, 0)])
    _add_lane(map_, "b", [(11, 0), (20, 0)])
    _add_lane(map_, "path", [(21, 0), (30, 0)], "walkway")
    _add_lane(map_, "c", [(31, 0), (40, 0)])
    car = Router(participant="car", close_gaps=True)

    assert car.plan(map_, (5, 0), (15, 0)).lane_ids == ["a", "b"]
    assert car.plan(map_, (5, 0), (35, 0)).is_empty
    route = Router(close_gaps=True).plan(map_, (5, 0), (35, 0))
    assert route.lane_ids == ["a", "b", "path", "c"]


def test_both_endpoints_snap_to_permitted_lanes_within_twenty_meters():
    map_ = Map()
    _add_lane(map_, "path", [(0, 0), (40, 0)], "walkway")
    car = Router(participant="car")
    assert car.plan(map_, (5, 0), (35, 0)).is_empty
    assert Router().plan(map_, (5, -30), (35, -30)).lane_ids == ["path"]

    entry = _add_lane(map_, "entry", [(0, 20), (20, 20)])
    _add_lane(map_, "exit", [(20, 20), (40, 20)])
    entry.successors.add("exit")

    assert car.plan(map_, (5, 0), (35, 0)).lane_ids == ["entry", "exit"]
    assert car.plan(map_, (5, -0.1), (35, 0)).is_empty
    assert car.plan(map_, (5, 0), (35, -0.1)).is_empty


def test_candidate_distance_limit_is_opt_in():
    map_ = Map()
    _add_lane(map_, 1, [(0, 0), (10, 0)])
    assert map_.find_nearest_lane((5, 30), [1]) == 1
    assert map_.find_nearest_lane((5, 30), [1], strict_radius=True) is None
    assert map_.find_nearest_lane((5, 30), [1], search_radius=30, strict_radius=True) == 1


def test_cost_callback_only_sees_permitted_lane_changes_and_successors():
    map_ = Map()
    source = _add_lane(map_, "source", [(0, 0), (10, 0)])
    _add_lane(map_, "left", [(0, 2), (10, 2)])
    right = _add_lane(map_, "right", [(0, -2), (10, -2)], "bicycle_lane")
    _add_lane(map_, "path", [(10, 0), (20, 0)], "walkway")
    source.left_neighbors.add("left")
    source.right_neighbors.add("right")
    right.left_neighbors.add("source")
    source.successors.add("path")
    calls = []

    def cost(map_, from_lane, to_lane, relation):
        calls.append((from_lane.id_, to_lane.id_, relation))
        return 1.0

    graph = GraphBuilder(participant="car", cost_fn=cost).build(map_)

    assert set(graph.lane_ids) == {"source", "left"}
    assert calls == [("source", "left", "neighbor")]
