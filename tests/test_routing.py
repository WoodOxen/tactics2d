# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for lane-level routing."""

from dataclasses import asdict

import numpy as np
import pytest
from shapely.geometry import LineString

from tactics2d.map.element import Lane, LaneRelationship, Map
from tactics2d.routing import Router
from tactics2d.routing.graph_builder import (
    GraphBuilder,
    augment_lane_successors,
    geometric_successor_links,
)


def _build_lane(lane_id: str, x_left: float, x_right: float, y_start: float, y_end: float) -> Lane:
    left_side = LineString([(x_left, y_start), (x_left, y_end)])
    right_side = LineString([(x_right, y_start), (x_right, y_end)])
    return Lane(
        id_=lane_id,
        left_side=left_side,
        right_side=right_side,
        custom_tags={
            "centerline": np.array(
                [[(x_left + x_right) / 2.0, y_start], [(x_left + x_right) / 2.0, y_end]]
            )
        },
    )


def _build_test_map() -> Map:
    map_ = Map(name="routing_test_map")

    lane_a = _build_lane("A", 0.0, 1.0, 0.0, 10.0)
    lane_b = _build_lane("B", 0.0, 1.0, 10.0, 40.0)
    lane_c = _build_lane("C", 1.0, 2.0, 0.0, 5.0)
    lane_d = _build_lane("D", 1.0, 2.0, 5.0, 10.0)
    lane_e = _build_lane("E", 0.5, 1.5, 40.0, 50.0)

    lane_a.add_related_lane("B", LaneRelationship.SUCCESSOR)
    lane_a.add_related_lane("C", LaneRelationship.RIGHT_NEIGHBOR)
    lane_c.add_related_lane("D", LaneRelationship.SUCCESSOR)
    lane_b.add_related_lane("E", LaneRelationship.SUCCESSOR)
    lane_d.add_related_lane("E", LaneRelationship.SUCCESSOR)

    for lane in [lane_a, lane_b, lane_c, lane_d, lane_e]:
        map_.add_lane(lane)

    return map_


@pytest.mark.parametrize(
    "neighbors, penalty, expected, cost",
    [
        pytest.param(False, 0.0, ["A", "B", "E"], 40.0, id="successors-only"),
        pytest.param(True, 4.0, ["A", "C", "D", "E"], 24.0, id="cheap-lane-change"),
        pytest.param(True, 40.0, ["A", "B", "E"], 40.0, id="costly-lane-change"),
    ],
)
def test_route_choice_with_lane_changes(neighbors, penalty, expected, cost):
    router = Router(include_neighbors=neighbors, lane_change_penalty=penalty)
    route = router.plan(_build_test_map(), start=(0.5, 1.0), goal=(1.0, 49.0))

    assert not route.is_empty
    assert (route.start_lane_id, route.goal_lane_id) == ("A", "E")
    assert route.lane_ids == expected
    assert route.total_cost == pytest.approx(cost)
    assert route.path is not None


@pytest.mark.smoke
@pytest.mark.parametrize("algorithm", ["dijkstra", "a_star"])
@pytest.mark.parametrize("participant", [None, "car"])
def test_plan_many_matches_single_routes_in_order(algorithm, participant):
    map_ = _build_test_map()
    map_.lanes["C"].subtype = "bicycle_lane"
    router = Router(algorithm=algorithm, participant=participant)
    a, e, far = (0.5, 1.0), (1.0, 49.0), (200.0, 300.0)
    requests = [(far, a), (a, e), (e, a), (a, a), (a, e)]
    expected = [router.plan(map_, start, goal) for start, goal in requests]
    routes = router.plan_many(map_, iter(requests))
    np.testing.assert_equal([asdict(r) for r in routes], [asdict(r) for r in expected])
    assert routes[2].is_empty
    if participant:
        assert routes[0].start_lane_id is None
        assert routes[1].lane_ids == ["A", "B", "E"]
    assert routes[1] is not routes[-1]
    assert not np.shares_memory(routes[1].path, routes[-1].path)


def test_plan_many_builds_only_for_nonempty_batches(monkeypatch):
    map_ = _build_test_map()
    graphs, heuristics = [], []
    build = GraphBuilder.build

    def counted(builder, map_):
        graph = build(builder, map_)
        graphs.append(graph)
        return graph

    def heuristic_builder(map_, graph):
        heuristics.append(graph)
        return lambda *_: 0.0

    monkeypatch.setattr(GraphBuilder, "build", counted)
    router = Router(algorithm="a_star", participant="car", heuristic_builder=heuristic_builder)
    assert router.plan_many(map_, iter(())) == []
    assert not graphs and not heuristics
    missing = ((200, 200), (0.5, 1))
    assert router.plan_many(map_, [missing])[0].is_empty
    assert len(graphs) == 1 and not heuristics
    pair = ((0.5, 1), (1, 49))
    routes = router.plan_many(map_, [missing, pair, pair])
    assert routes[0].is_empty and not routes[1].is_empty and not routes[2].is_empty
    assert len(graphs) == 2 and len(heuristics) == 1 and heuristics[0] is graphs[-1]


def test_plan_many_rebuilds_after_topology_and_cost_changes():
    map_ = _build_test_map()
    request = ((0.5, 1.0), (1.0, 49.0))
    price = 3.0
    router = Router(include_neighbors=False, cost_fn=lambda *_: price)
    assert [r.total_cost for r in router.plan_many(map_, [request] * 2)] == [6.0, 6.0]
    price = 5.0
    assert router.plan_many(map_, [request])[0].total_cost == 10.0
    map_.lanes["A"].successors.clear()
    assert router.plan_many(map_, [request])[0].is_empty
    map_.lanes["A"].successors.add("B")
    assert router.plan(map_, *request).lane_ids == ["A", "B", "E"]


@pytest.mark.parametrize(
    "mode, lane_ids, total_cost",
    [
        pytest.param("distance", ["A", "C", "D", "E"], 24.0, id="distance"),
        pytest.param("time", ["A", "B", "E"], 5.0, id="time"),
        pytest.param("lanelet2_distance", ["A", "C", "D", "E"], 16.5, id="lanelet2-distance"),
        pytest.param("lanelet2_time", ["A", "B", "E"], 4.5, id="lanelet2-time"),
        pytest.param("apollo_inspired", ["A", "B", "E"], 40.0, id="apollo-inspired"),
    ],
)
@pytest.mark.parametrize("algorithm", ["dijkstra", "a_star"])
def test_router_builtin_cost_modes(mode, lane_ids, total_cost, algorithm):
    map_ = _build_test_map()
    # A, B and E take 1, 3 and 2 s. Averaging adjacent times costs 4.5 s instead of 5 s.
    for lane in map_.lanes.values():
        lane.speed_limit = 5.0 if lane.id_ == "E" else 10.0
    router = Router(algorithm=algorithm, cost_mode=mode, lane_change_penalty=4.0)

    route = router.plan(map_, start=(0.5, 1.0), goal=(1.0, 49.0))

    assert (route.start_lane_id, route.goal_lane_id) == ("A", "E")
    assert route.lane_ids == lane_ids
    assert route.total_cost == pytest.approx(total_cost)


@pytest.mark.parametrize("algorithm", ["dijkstra", "a_star"])
def test_time_routing_uses_seconds_for_a_faster_detour(algorithm):
    road = Map()
    for key, coords, speed_mps in (
        ("start", [(0, 0), (10, 0)], 10),
        ("slow", [(10, 0), (90, 0)], 5),
        ("fast", [(10, 0), (50, 96), (90, 0)], 26),
        ("goal", [(90, 0), (100, 0)], 10),
    ):
        road.add_lane(
            Lane(key, centerline=LineString(coords), speed_limit=speed_mps, speed_limit_unit="m/s")
        )
    road.lanes["start"].successors.update(["slow", "fast"])
    for key in ("slow", "fast"):
        road.lanes[key].successors.add("goal")
    route = Router(algorithm=algorithm, cost_mode="time").plan(road, (5, 0), (95, 0))
    assert route.lane_ids == ["start", "fast", "goal"]
    # Each leg of the detour is 104 m. The slower 80 m link alone would take 16 s.
    assert route.total_cost == pytest.approx(208 / 26 + 10 / 10)


def test_routing_keeps_integer_and_string_ids_distinct():
    road = Map()
    road.add_lane(_build_lane(1, 0, 1, 0, 10))
    road.add_lane(_build_lane("1", 0, 1, 10, 20))
    road.lanes[1].successors.add("1")
    route = Router().plan(road, (0.5, 5), (0.5, 15))
    assert route.lane_ids == [1, "1"]


def test_router_callback_overrides_distance():
    def cost(map_, source, target, relation):
        return 1.0 if relation == "successor" else 10.0

    router = Router(cost_mode="distance", cost_fn=cost)
    route = router.plan(_build_test_map(), start=(0.5, 1.0), goal=(1.0, 49.0))

    assert route.lane_ids == ["A", "B", "E"]
    assert route.total_cost == 2.0


def test_router_rejects_unknown_cost_mode():
    map_ = _build_test_map()
    router = Router(algorithm="dijkstra", include_neighbors=True, cost_mode="not_a_real_cost_mode")

    with pytest.raises(ValueError, match="Unsupported cost mode"):
        router.plan(map_, start=(0.5, 1.0), goal=(1.0, 49.0))


def _build_broken_chain_map() -> Map:
    """Two collinear lanes with a small physical gap but no explicit link."""
    map_ = Map(name="gap_map")
    lane_a = _build_lane("A", 0.0, 1.0, 0.0, 10.0)
    lane_b = _build_lane("B", 0.0, 1.0, 10.3, 40.0)
    for lane in [lane_a, lane_b]:
        map_.add_lane(lane)
    return map_


def test_gap_closing_is_local_until_map_update():
    map_ = _build_broken_chain_map()
    start, goal = (0.5, 1.0), (0.5, 35.0)

    plain = Router(include_neighbors=False)
    gapped = Router(include_neighbors=False, close_gaps=True)
    assert plain.plan(map_, start, goal).is_empty
    assert gapped.plan(map_, start, goal).lane_ids == ["A", "B"]
    assert "B" not in map_.lanes["A"].successors

    augment_lane_successors(map_)
    assert map_.lanes["A"].successors == {"B"}
    assert map_.lanes["B"].predecessors == {"A"}
    assert plain.plan(map_, start, goal).lane_ids == ["A", "B"]
    augment_lane_successors(map_)
    assert map_.lanes["A"].successors == {"B"}


@pytest.mark.parametrize("tag", ["layer", "level"])
def test_gap_closing_respects_grade_separation(tag):
    road = _build_broken_chain_map()
    road.lanes["B"].custom_tags[tag] = "1"
    assert not Router(close_gaps=True).plan(road, (0.5, 1), (0.5, 35)).lane_ids
    road.lanes["A"].custom_tags[tag] = 1
    assert geometric_successor_links(road) == [("A", "B")]


def test_gap_direction_ignores_repeated_vertices_and_skips_stationary_lines():
    road = _build_broken_chain_map()
    road.lanes["A"].set_centerline(LineString([(0.5, 0), (0.5, 10), (0.5, 10)]))
    road.add_lane(Lane("stationary", centerline=LineString([(0.5, 11), (0.5, 11)])))
    assert geometric_successor_links(road) == [("A", "B")]


def test_find_lane_at_pose_respects_driving_direction():
    map_ = Map(name="two_way_map")
    north = _build_lane("N", 0.0, 1.0, 0.0, 10.0)  # heading +y
    south = _build_lane("S", 1.0, 2.0, 10.0, 0.0)  # heading -y, same x-range
    for lane in [north, south]:
        map_.add_lane(lane)

    matched = map_.find_lane_at_pose(x=0.5, y=1.0, heading=0.5 * np.pi)
    assert matched is not None
    assert matched[0] == "N"
    matched_down = map_.find_lane_at_pose(x=1.5, y=9.0, heading=-0.5 * np.pi)
    assert matched_down is not None
    assert matched_down[0] == "S"


def test_find_lane_at_pose_spatial_candidates_match_full_scan(monkeypatch):
    map_ = Map(name="indexed_lane_match")
    for index in range(40):
        x0 = float(index * 20)
        map_.add_lane(_build_lane(f"far-{index}", x0, x0 + 2.0, 0.0, 20.0))
    target = _build_lane("target", 0.0, 2.0, 0.0, 20.0)
    map_.add_lane(target)

    indexed = map_.find_lane_at_pose(x=1.0, y=8.0, heading=0.5 * np.pi, radius=5.0)

    from tactics2d.map.element import map as map_module

    monkeypatch.setattr(map_module, "HAS_STRTREE", False)
    scanned = map_.find_lane_at_pose(x=1.0, y=8.0, heading=0.5 * np.pi, radius=5.0)

    assert indexed == scanned == ("target", 8.0)


@pytest.mark.search
def test_find_nearest_lane_matches_a_lane_without_geometry():
    """A lane carrying only a centerline still takes part in the search."""
    map_ = _build_test_map()
    map_.lanes["A"].geometry = None

    assert map_.find_nearest_lane((0.5, 5.0)) == "A"
    assert map_.find_nearest_lane((0.5, 45.0)) == "E"


def test_geometric_successor_order_and_limits():
    map_ = Map()
    for lane in (
        _build_lane("start", 0, 1, 0, 10),
        _build_lane("r", 1.5, 2.5, 12, 16),
        _build_lane("l", -1.5, -0.5, 12, 16),
        _build_lane("wrong", 0, 1, 12, 10),
        _build_lane("explicit", 0, 1, 11, 17),
    ):
        map_.add_lane(lane)
    map_.lanes["explicit"].custom_tags["explicit_topology"] = True
    assert geometric_successor_links(map_, max_heading_diff_deg=0) == [
        ("start", "r"),
        ("start", "l"),
    ]
    assert geometric_successor_links(map_, lane_ids=["start", "l", "r"]) == [
        ("start", "l"),
        ("start", "r"),
    ]
    assert geometric_successor_links(map_, max_gap=np.nextafter(2.5, 0)) == []
    map_.lanes["start"].successors.add("r")
    assert geometric_successor_links(map_) == [("start", "l")]


def test_geometric_successor_limit():
    map_ = Map()
    with map_.batch_load():
        for i in range(2001):
            map_.add_lane(_build_lane(str(i), 0, 1, i * 10, i * 10 + 9))
    ids = list(map_.lanes)
    assert geometric_successor_links(map_, lane_ids=ids[:2000]) == list(
        zip(ids[:1999], ids[1:2000])
    )
    assert geometric_successor_links(map_) == []


@pytest.mark.parametrize("neighbor_cost", [0.0, 3.0])
def test_routing_graph_uses_last_cost_for_duplicate_edges(neighbor_cost):
    map_ = _build_test_map()
    map_.lanes["A"].successors.add("C")

    def edge_cost(map_, source, destination, relation):
        return neighbor_cost if relation == "neighbor" else 7.0

    graph = GraphBuilder(cost_fn=edge_cost).build(map_)
    a, c = graph.lane_id_to_index["A"], graph.lane_id_to_index["C"]
    assert graph.edge_relations[a, c] == "neighbor"
    assert graph.csr_graph[a, c] == neighbor_cost
    assert (c in graph.csr_graph[a].indices) == bool(neighbor_cost)


def test_duplicate_edge_route_segments_describe_the_selected_edge():
    road = _build_test_map()
    road.lanes["A"].successors.add("C")
    route = Router(lane_change_penalty=4.0).plan(road, (0.5, 1), (1.5, 4))
    assert route.segments[-1].relation_type == "neighbor"
    assert route.total_cost == sum(segment.cost for segment in route.segments) == 9.0


def test_missing_endpoint_does_not_discard_other_geometric_links():
    map_ = Map()
    for i in range(3):
        map_.add_lane(_build_lane(str(i), 0, 1, i * 10, i * 10 + 9))
    with np.errstate(invalid="ignore"):
        map_.lanes["2"].set_centerline(LineString([(np.nan, 20.0), (0.5, 29.0)]))
        assert geometric_successor_links(map_) == [("0", "1")]
