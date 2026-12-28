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


def test_router_returns_successor_route():
    map_ = _build_test_map()
    router = Router(algorithm="dijkstra", include_neighbors=False)

    route = router.plan(map_, start=(0.5, 1.0), goal=(1.0, 49.0))

    assert not route.is_empty
    assert route.start_lane_id == "A"
    assert route.goal_lane_id == "E"
    assert route.lane_ids == ["A", "B", "E"]
    assert route.total_cost > 0.0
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


def test_router_lane_change_penalty_changes_route_choice():
    map_ = _build_test_map()

    low_penalty_router = Router(
        algorithm="dijkstra", include_neighbors=True, lane_change_penalty=4.0
    )
    low_penalty_route = low_penalty_router.plan(map_, start=(0.5, 1.0), goal=(1.0, 49.0))
    assert low_penalty_route.lane_ids == ["A", "C", "D", "E"]

    high_penalty_router = Router(
        algorithm="dijkstra", include_neighbors=True, lane_change_penalty=40.0
    )
    high_penalty_route = high_penalty_router.plan(map_, start=(0.5, 1.0), goal=(1.0, 49.0))
    assert high_penalty_route.lane_ids == ["A", "B", "E"]


def test_router_supports_all_builtin_cost_modes_and_custom_callbacks():
    map_ = _build_test_map()
    start = (0.5, 1.0)
    goal = (1.0, 49.0)

    builtin_modes = [
        ("distance", {"lane_change_penalty": 4.0}),
        ("time", {"lane_change_penalty": 4.0}),
        ("lanelet2_distance", {"lane_change_penalty": 4.0}),
        ("lanelet2_time", {"lane_change_penalty": 4.0}),
        ("apollo_inspired", {"lane_change_penalty": 4.0}),
    ]

    for cost_mode, kwargs in builtin_modes:
        router = Router(algorithm="dijkstra", include_neighbors=True, cost_mode=cost_mode, **kwargs)
        route = router.plan(map_, start=start, goal=goal)
        assert not route.is_empty
        assert route.start_lane_id == "A"
        assert route.goal_lane_id == "E"
        assert route.total_cost > 0.0

    custom_router = Router(
        algorithm="dijkstra",
        include_neighbors=True,
        cost_mode="distance",
        cost_fn=lambda _map, _from_lane, _to_lane, relation: (
            1.0 if relation == "successor" else 10.0
        ),
    )
    custom_route = custom_router.plan(map_, start=start, goal=goal)
    assert custom_route.lane_ids == ["A", "B", "E"]


def test_router_rejects_unknown_cost_mode():
    map_ = _build_test_map()
    router = Router(algorithm="dijkstra", include_neighbors=True, cost_mode="not_a_real_cost_mode")

    try:
        router.plan(map_, start=(0.5, 1.0), goal=(1.0, 49.0))
    except ValueError as exc:
        assert "Unsupported cost mode" in str(exc)
    else:
        raise AssertionError("Router should reject unsupported cost modes.")


def _build_broken_chain_map() -> Map:
    """Two collinear lanes with a small physical gap but no explicit link."""
    map_ = Map(name="gap_map")
    lane_a = _build_lane("A", 0.0, 1.0, 0.0, 10.0)
    lane_b = _build_lane("B", 0.0, 1.0, 10.3, 40.0)
    for lane in [lane_a, lane_b]:
        map_.add_lane(lane)
    return map_


def test_router_close_gaps_links_heading_continuous_lanes():
    map_ = _build_broken_chain_map()

    plain = Router(algorithm="dijkstra", include_neighbors=False, close_gaps=False)
    assert plain.plan(map_, start=(0.5, 1.0), goal=(0.5, 35.0)).is_empty

    gapped = Router(algorithm="dijkstra", include_neighbors=False, close_gaps=True)
    route = gapped.plan(map_, start=(0.5, 1.0), goal=(0.5, 35.0))
    assert route.lane_ids == ["A", "B"]


def test_augment_lane_successors_closes_map_gaps_in_place():
    map_ = _build_broken_chain_map()
    assert "B" not in map_.lanes["A"].successors

    augment_lane_successors(map_)
    assert "B" in map_.lanes["A"].successors

    # Idempotent: a second pass does not duplicate or add spurious links.
    augment_lane_successors(map_)
    assert map_.lanes["A"].successors == {"B"}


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
    """A lane carrying only a centreline still takes part in the search."""
    map_ = _build_test_map()
    map_.lanes["A"].geometry = None

    assert map_.find_nearest_lane((0.5, 5.0)) == "A"
    assert map_.find_nearest_lane((0.5, 45.0)) == "E"


def test_geometric_successors_respect_order_heading_and_gap_threshold():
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


def test_missing_endpoint_does_not_discard_other_geometric_links():
    map_ = Map()
    for i in range(3):
        map_.add_lane(_build_lane(str(i), 0, 1, i * 10, i * 10 + 9))
    with np.errstate(invalid="ignore"):
        map_.lanes["2"].set_centerline(LineString([(np.nan, 20.0), (0.5, 29.0)]))
        assert geometric_successor_links(map_) == [("0", "1")]
