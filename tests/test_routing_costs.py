# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for routing cost builders and lane-change filtering."""

import numpy as np
import pytest
from shapely.geometry import LineString

from tactics2d.map.element import Lane, LaneRelationship, Map, RoadLine
from tactics2d.routing import build_cost_builder, build_cost_function
from tactics2d.routing.graph_builder import GraphBuilder

_APOLLO_OPTIONS = {"base_speed_mps": 10.0, "base_changing_length": 5.0, "left_turn_penalty": 3.0}


def _build_lane(lane_id, x_left, x_right, y_start, y_end, *, speed_limit=36.0, **tags) -> Lane:
    center = (x_left + x_right) / 2
    return Lane(
        id_=lane_id,
        left_side=LineString([(x_left, y_start), (x_left, y_end)]),
        right_side=LineString([(x_right, y_start), (x_right, y_end)]),
        speed_limit=speed_limit,
        speed_limit_unit="km/h",
        custom_tags={"centerline": np.array([[center, y_start], [center, y_end]]), **tags},
    )


def _build_cost_test_map() -> Map:
    """A is 10 m at 10 m/s, B is 30 m at 15 m/s and C is 5 m at 10 m/s."""
    map_ = Map(name="routing_cost_test_map")

    lane_a = _build_lane("A", 0.0, 1.0, 0.0, 10.0)
    lane_b = _build_lane("B", 0.0, 1.0, 10.0, 40.0, speed_limit=54.0)
    lane_c = _build_lane("C", 1.0, 2.0, 0.0, 5.0, turn="left")

    lane_a.add_related_lane("B", LaneRelationship.SUCCESSOR)
    lane_a.add_related_lane("C", LaneRelationship.RIGHT_NEIGHBOR)

    for lane in [lane_a, lane_b, lane_c]:
        map_.add_lane(lane)

    return map_


def _build_lane_change_filtered_map(left_ids, right_ids) -> Map:
    map_ = Map(name="routing_lane_change_filter_map")

    lane_a = _build_lane("A", 0.0, 1.0, 0.0, 10.0)
    lane_b = _build_lane("B", 0.0, 1.0, 10.0, 20.0)
    lane_c = _build_lane("C", 1.0, 2.0, 0.0, 10.0)
    lane_d = _build_lane("D", -1.0, 0.0, 0.0, 10.0)

    lane_a.add_related_lane("B", LaneRelationship.SUCCESSOR)
    lane_a.add_related_lane("C", LaneRelationship.RIGHT_NEIGHBOR)
    lane_a.add_related_lane("D", LaneRelationship.LEFT_NEIGHBOR)

    lane_a.line_ids = {"left": left_ids, "right": right_ids}

    for line_id, x, start, end, permission in (
        ("left_block", 0, 0, 10, (False, False)),
        ("left_allow", 0, 0, 5, (False, True)),
        ("right_allow", 1, 0, 10, (True, False)),
        ("right_allow_1", 1, 0, 5, (True, False)),
        ("right_allow_2", 1, 5, 10, (True, False)),
    ):
        line = LineString([(x, start), (x, end)])
        map_.add_roadline(RoadLine(line_id, line, lane_change=permission))

    for lane in [lane_a, lane_b, lane_c, lane_d]:
        map_.add_lane(lane)

    return map_


@pytest.mark.parametrize(
    "mode, penalty, options, successor_cost, neighbor_cost",
    [
        pytest.param("distance", 0, {"lane_change_penalty": 4.0}, 30.0, 9.0, id="distance"),
        pytest.param("time", 0, {"lane_change_penalty": 4.0}, 2.0, 4.5, id="time"),
        pytest.param(
            "lanelet2_distance", 0, {"lane_change_cost": 7.0}, 20.0, 7.0, id="lanelet2-distance"
        ),
        pytest.param("lanelet2_time", 0, {"lane_change_cost": 7.0}, 1.5, 7.0, id="lanelet2-time"),
        pytest.param("lanelet2_time", 9.0, {}, 1.5, 9.0, id="lanelet2-penalty-alias"),
        # B receives a speed discount. C costs 5 m plus 3 for the turn and 11 for the change.
        pytest.param(
            "apollo_inspired",
            0,
            {**_APOLLO_OPTIONS, "change_penalty": 11.0},
            30 / np.sqrt(1.5),
            19.0,
            id="apollo",
        ),
        pytest.param(
            "apollo_inspired", 11.0, _APOLLO_OPTIONS, 30 / np.sqrt(1.5), 19.0, id="apollo-alias"
        ),
    ],
)
def test_edge_costs_by_relation(mode, penalty, options, successor_cost, neighbor_cost):
    builder = GraphBuilder(cost_mode=mode, lane_change_penalty=penalty, cost_kwargs=options)
    graph = builder.build(_build_cost_test_map())
    index = graph.lane_id_to_index

    assert graph.csr_graph[index["A"], index["B"]] == pytest.approx(successor_cost)
    assert graph.csr_graph[index["A"], index["C"]] == pytest.approx(neighbor_cost)


def test_cost_callback_overrides_builtin_mode():
    def custom_cost(map_, source, target, relation):
        return 42.0 if relation == "successor" else 99.0

    map_ = _build_cost_test_map()
    cost = build_cost_function("distance", cost_fn=custom_cost)
    assert cost(map_, map_.lanes["A"], map_.lanes["B"], "successor") == 42.0
    graph = GraphBuilder(cost_fn=cost).build(map_)
    index = graph.lane_id_to_index
    assert graph.csr_graph[index["A"], index["B"]] == 42.0
    assert graph.csr_graph[index["A"], index["C"]] == 99.0


@pytest.mark.parametrize(
    "left_ids, right_ids",
    [
        pytest.param(["left_block"], ["right_allow"], id="single"),
        pytest.param(
            ["left_allow", "left_block"], ["right_allow_1", "right_allow_2"], id="blocked-last"
        ),
        pytest.param(
            ["left_block", "left_allow"], ["right_allow_1", "right_allow_2"], id="blocked-first"
        ),
    ],
)
def test_lane_change_requires_all_segments(left_ids, right_ids):
    map_ = _build_lane_change_filtered_map(left_ids, right_ids)
    graph = GraphBuilder().build(map_)

    a_idx = graph.lane_id_to_index["A"]
    c_idx = graph.lane_id_to_index["C"]
    d_idx = graph.lane_id_to_index["D"]

    assert graph.edge_relations[a_idx, c_idx] == "neighbor"
    assert graph.csr_graph[a_idx, c_idx] == 10.0
    assert (a_idx, d_idx) not in graph.edge_relations
    assert graph.csr_graph[a_idx, d_idx] == 0.0


def test_apollo_alias_applies_turn_and_lane_change_costs():
    map_ = _build_cost_test_map()
    builder = build_cost_builder("apollo_like", change_penalty=11.0, **_APOLLO_OPTIONS)
    cost = builder.build()
    assert cost(map_, map_.lanes["A"], map_.lanes["C"], "neighbor") == pytest.approx(5 + 3 + 11)


def test_cost_builder_rejects_unknown_mode():
    with pytest.raises(ValueError, match="Unsupported cost mode"):
        build_cost_builder("unsupported_mode")
