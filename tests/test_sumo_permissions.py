# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for SUMO lane and connection permissions."""

import pytest

from tactics2d.map.parser import NetXMLParser
from tactics2d.map.query import SemanticMapQuery
from tactics2d.routing import Router
from tactics2d.routing.graph_builder import GraphBuilder

pytestmark = pytest.mark.map_parser


def _network(tmp_path, elements, *, lefthand=False):
    path = tmp_path / "access.net.xml"
    path.write_text(f'<net lefthand="{str(lefthand).lower()}">{elements}</net>')
    map_ = NetXMLParser().parse(str(path))
    ids = {lane.custom_tags["sumo_id"]: lane.id_ for lane in map_.lanes.values()}
    return map_, ids


@pytest.mark.parametrize(
    "restriction, expected",
    [
        ("", {"bicycle"}),
        ('allow="passenger bus emergency"', {"car", "bus", "emergency"}),
        ('allow="bicycle pedestrian"', {"bicycle", "pedestrian"}),
        ('disallow="passenger bicycle"', {"bus", "emergency", "pedestrian"}),
        ('disallow="all"', set()),
        ('allow="all"', {"car", "bus", "emergency", "bicycle", "pedestrian"}),
        ('allow="tram"', set()),
    ],
)
def test_lane_permissions_override_subtype(tmp_path, restriction, expected):
    map_, ids = _network(
        tmp_path,
        f"""<edge id="cycle" type="highway.cycleway">
            <lane id="cycle_0" index="0" shape="0,0 30,0" {restriction}/>
        </edge>""",
    )
    query = SemanticMapQuery(map_)
    users = ("car", "bus", "emergency", "pedestrian", "bicycle")
    lane = ids["cycle_0"]

    assert {user for user in users if query.can_pass(lane, user)} == expected
    assert query.can_pass(lane)


@pytest.mark.parametrize("lefthand", [False, True])
def test_lane_change_permissions_follow_the_departing_lane(tmp_path, lefthand):
    right_index, left_index = (1, 0) if lefthand else (0, 1)
    map_, ids = _network(
        tmp_path,
        f"""<edge id="east">
            <lane id="right" index="{right_index}" shape="0,0 30,0" changeLeft="passenger"/>
            <lane id="left" index="{left_index}" shape="0,3.2 30,3.2" changeRight="bus"/>
        </edge>""",
        lefthand=lefthand,
    )
    query = SemanticMapQuery(map_)
    right, left = ids["right"], ids["left"]

    assert query.get_passable_neighbors(right, "left", "car") == {left}
    assert query.get_passable_neighbors(left, "right", "car") == set()
    assert query.get_passable_neighbors(right, "left", "bus") == set()
    assert query.get_passable_neighbors(left, "right", "bus") == {right}
    for user, expected in [
        ("car", {(right, left)}),
        ("bus", {(left, right)}),
        (None, {(right, left), (left, right)}),
    ]:
        graph = GraphBuilder(participant=user).build(map_)
        lanes = graph.index_to_lane_id
        assert {(lanes[i], lanes[j]) for i, j in graph.edge_relations} == expected


@pytest.mark.parametrize("algorithm", ["dijkstra", "a_star"])
def test_connection_filters_turns_without_closing_destination_lanes(tmp_path, algorithm):
    map_, ids = _network(
        tmp_path,
        """<edge id="in" from="start" to="fork">
            <lane id="in_0" index="0" shape="0,0 10,0"/>
        </edge>
        <edge id="short" from="fork" to="merge">
            <lane id="short_0" index="0" shape="10,0 30,0"/>
        </edge>
        <edge id="detour" from="fork" to="merge">
            <lane id="detour_0" index="0" shape="10,0 20,10 30,0"/>
        </edge>
        <edge id="out" from="merge" to="end">
            <lane id="out_0" index="0" shape="30,0 40,0"/>
        </edge>
        <junction id="fork" type="priority" x="10" y="0"/>
        <junction id="merge" type="priority" x="30" y="0"/>
        <connection from="in" to="short" fromLane="0" toLane="0" allow="bus"/>
        <connection from="in" to="detour" fromLane="0" toLane="0" disallow="bus emergency"/>
        <connection from="short" to="out" fromLane="0" toLane="0"/>
        <connection from="detour" to="out" fromLane="0" toLane="0"/>""",
    )
    query = SemanticMapQuery(map_)
    entry, exit_ = ids["in_0"], ids["out_0"]
    short, detour = ids["short_0"], ids["detour_0"]

    assert query.can_pass(short, "car") and query.can_pass(detour, "bus")
    assert query.get_passable_successors(entry, "car") == {detour}
    assert query.get_passable_successors(entry, "bus") == {short}
    for user, expected in [
        ("car", [entry, detour, exit_]),
        ("bus", [entry, short, exit_]),
        ("emergency", []),
        (None, [entry, short, exit_]),
    ]:
        router = Router(algorithm=algorithm, participant=user, close_gaps=True)
        assert router.plan(map_, (5, 0), (35, 0)).lane_ids == expected
    assert map_.lanes[entry].successors == {short, detour}


def test_gap_closing_does_not_bypass_restricted_via(tmp_path):
    # The internal lane is shorter than the default 2.5 m gap-closing threshold.
    map_, ids = _network(
        tmp_path,
        """<edge id="in" from="start" to="j">
            <lane id="in_0" index="0" shape="0,0 10,0"/>
        </edge>
        <edge id=":j_0" function="internal">
            <lane id=":j_0_0" index="0" shape="10,0 12,0"/>
        </edge>
        <edge id="out" from="j" to="end">
            <lane id="out_0" index="0" shape="12,0 22,0"/>
        </edge>
        <junction id="j" type="priority" x="11" y="0"/>
        <connection from="in" to="out" fromLane="0" toLane="0" via=":j_0_0" allow="bus"/>
        <connection from=":j_0" to="out" fromLane="0" toLane="0"/>""",
    )
    entry, via, exit_ = ids["in_0"], ids[":j_0_0"], ids["out_0"]
    query = SemanticMapQuery(map_)

    assert query.get_passable_successors(entry, "car") == set()
    assert query.get_passable_successors(entry, "bus") == {via}
    assert query.get_passable_route(entry, [entry, via, exit_], "car") == [entry]
    assert query.get_reference_path(entry, participant="bus").lane_ids == (entry, via, exit_)
    for close_gaps in (False, True):
        car = Router(participant="car", close_gaps=close_gaps)
        bus = Router(participant="bus", close_gaps=close_gaps)
        assert car.plan(map_, (5, 0), (17, 0)).is_empty
        assert bus.plan(map_, (5, 0), (17, 0)).lane_ids == [entry, via, exit_]
    assert Router().plan(map_, (5, 0), (17, 0)).lane_ids == [entry, via, exit_]


def test_pedestrian_connection_inherits_access_across_untagged_internal_lanes(tmp_path):
    map_, ids = _network(
        tmp_path,
        """<edge id="a" type="highway.footway">
            <lane id="a_0" index="0" shape="0,0 10,0"/>
        </edge>
        <edge id=":j_0" function="internal">
            <lane id=":j_0_0" index="0" shape="10,0 12,0"/>
        </edge>
        <edge id=":j_1" function="internal">
            <lane id=":j_1_0" index="0" shape="12,0 14,0"/>
        </edge>
        <edge id="b" type="highway.footway">
            <lane id="b_0" index="0" shape="14,0 24,0"/>
        </edge>
        <connection from=":j_0" to="b" fromLane="0" toLane="0" via=":j_1_0"/>
        <connection from="a" to="b" fromLane="0" toLane="0" via=":j_0_0"/>""",
    )
    route = Router(participant="pedestrian").plan(map_, (5, 0), (19, 0))

    assert route.lane_ids == [ids["a_0"], ids[":j_0_0"], ids[":j_1_0"], ids["b_0"]]
    assert Router(participant="car").plan(map_, (5, 0), (19, 0)).is_empty
