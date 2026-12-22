# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for SUMO geometry, topology, and lane access."""

from pathlib import Path

import pytest
from shapely.geometry import Polygon

from tactics2d.map.element import Lane
from tactics2d.map.element.lane import link_lanes
from tactics2d.map.parser import NetXMLParser
from tactics2d.map.query import SemanticMapQuery
from tactics2d.routing import Router
from tactics2d.routing.graph_builder import GraphBuilder, augment_lane_successors

pytestmark = pytest.mark.map_parser

SAMPLES = Path(__file__).parent / "cases" / "NetXMLSamples"


def _parse(path):
    map_ = NetXMLParser().parse(str(path))
    return map_, {lane.custom_tags["sumo_id"]: lane for lane in map_.lanes.values()}


def _network(tmp_path, *elements, lefthand=False):
    path = tmp_path / "test.net.xml"
    path.write_text(f'<net lefthand="{str(lefthand).lower()}">{"".join(elements)}</net>')
    return _parse(path)


def _edge(name, shape, attrs="", lane_attrs=""):
    """Build a single-lane edge using SUMO's edge_index naming convention."""
    lane = f'<lane id="{name}_0" index="0" shape="{shape}" {lane_attrs}/>'
    return f'<edge id="{name}" {attrs}>{lane}</edge>'


def test_link_lanes_records_both_integer_ids():
    entry, exit_lane = Lane(0), Lane(1)
    link_lanes(entry, exit_lane)

    assert entry.successors == {1}
    assert exit_lane.predecessors == {0}


def test_direct_connections_and_neighbors_use_lane_indices():
    _, lanes = _parse(SAMPLES / "net.net.xml")
    entry = lanes["1fi_0"]
    right, middle, left = (lanes[f"1si_{index}"] for index in range(3))

    assert entry.successors == {right.id_, middle.id_, left.id_}
    assert entry.id_ in middle.predecessors
    assert middle.successors == {lanes["2o_0"].id_}
    assert middle.right_neighbors == {right.id_}
    assert middle.left_neighbors == {left.id_}
    assert right.left_neighbors == left.right_neighbors == {middle.id_}


def test_lane_shapes_keep_xy_samples_widths_and_original_indices(tmp_path):
    _, lanes = _network(
        tmp_path,
        _edge("curve", "0,0,3 2,1,4 10,3,6"),
        """<edge id="valid">
            <lane id="estimated" shape="0,0 10,0"/>
            <lane id="explicit" width="3" shape="0,4 10,4"/>
        </edge>
        <edge id="damaged">
            <lane id="malformed" shape="0,10 invalid,10"/>
            <lane id="fallback" shape="0,14 10,14"/>
            <lane id="next" shape="0,18 10,18"/>
        </edge>""",
    )
    lane = lanes["curve_0"]
    assert "centerline" not in lane.custom_tags
    assert lane.centerline() is lane.explicit_centerline
    assert list(lane.centerline().coords) == [(0, 0), (2, 1), (10, 3)]
    assert lanes["estimated"].get_width() == pytest.approx(4)
    assert lanes["explicit"].get_width() == pytest.approx(3)
    assert "malformed" not in lanes
    assert lanes["fallback"].get_width() == pytest.approx(3.2)
    assert lanes["fallback"].custom_tags["sumo_lane_index"] == 1
    assert lanes["fallback"].left_neighbors == {lanes["next"].id_}


def test_only_missing_junction_shapes_use_incoming_and_internal_endpoints(tmp_path):
    map_, _ = _network(
        tmp_path,
        _edge("in", "0,0 10,0", 'to="missing"', 'width="2"'),
        _edge(":via", "11,2 11,4", 'function="internal" from="missing"', 'width="2"'),
        _edge(":other", "21,2 21,4", 'function="internal" from="explicit"', 'width="2"'),
        '<junction id="missing" type="priority"/>',
        '<junction id="explicit" type="priority" shape="20,0 22,0 21,5"/>',
    )
    shapes = {j.custom_tags["sumo_id"]: j.custom_tags["shape"] for j in map_.junctions.values()}

    assert shapes["explicit"] == [(20, 0), (22, 0), (21, 5)]
    assert Polygon(shapes["missing"]).equals(Polygon([(10, -1), (12, 2), (12, 4), (10, 4)]))


def test_left_hand_network_follows_the_entire_internal_chain():
    map_, lanes = _parse(SAMPLES / "lefthand.net.xml")
    entry, first, second, exit_lane = (
        lanes[name] for name in ("SC_1", ":C_3_0", ":C_20_0", "CE_1")
    )
    assert entry.left_neighbors == {lanes["SC_0"].id_}
    assert lanes["SC_0"].right_neighbors == {entry.id_}
    assert first.id_ in entry.successors
    assert first.successors == {second.id_}
    assert second.successors == {exit_lane.id_}
    assert exit_lane.id_ not in entry.successors
    assert second.id_ in exit_lane.predecessors

    route = Router(include_neighbors=False).plan(map_, (98.4, 45), (150, 101.6))
    assert route.lane_ids == [entry.id_, first.id_, second.id_, exit_lane.id_]

    # Skipped U-turns must not become direct connections.
    assert ":E_0_0" not in lanes
    assert lanes["EC_1"].id_ not in lanes["CE_1"].successors
    assert lanes["CE_1"].id_ not in lanes["EC_1"].predecessors


@pytest.fixture(params=[False, True], ids=["RHT", "LHT"])
def ordered_network(tmp_path, request):
    lefthand = request.param
    right, left = (1, 0) if lefthand else (0, 1)
    return _network(
        tmp_path,
        f"""<edge id="west_in">
            <lane id="left" index="{left}" shape="0,3 10,3" changeRight="bus"/>
            <lane id="right" index="{right}" shape="0,0 10,0" changeLeft="passenger"/>
        </edge>
        <edge id="east_out">
            <lane id="straight" index="0" shape="10,0 20,0" width="3"/>
            <lane id="other" index="1" shape="10,3 20,3" width="3"/>
        </edge>
        <connection from="west_in" fromLane="{right}" to="east_out" toLane="1" via="connector"/>
        <edge id=":junction" function="internal">
            <lane id="connector" index="0" shape="10,0 10,3"/>
        </edge>""",
        lefthand=lefthand,
    )


def test_rebuilding_topology_preserves_explicit_movements_and_dead_ends(ordered_network):
    map_, lanes = ordered_network
    map_.build_lane_topology()
    augment_lane_successors(map_)

    assert lanes["right"].left_neighbors == {lanes["left"].id_}
    assert lanes["right"].successors == {lanes["connector"].id_}
    assert lanes["connector"].successors == {lanes["other"].id_}
    assert not lanes["left"].successors
    assert not lanes["straight"].predecessors


def test_roundabout_completes_via_without_creating_geometric_shortcuts():
    map_, lanes = _parse(SAMPLES / "roundabout.net.xml")
    entry, via, target = (lanes[name] for name in ("north_in_0", ":jn_0_0", "ring_ne_0"))
    assert entry.successors == {via.id_}
    assert via.successors == {target.id_}
    assert target.predecessors == {via.id_}
    junction = next(j for j in map_.junctions.values() if j.custom_tags["sumo_id"] == "jn")
    assert any(c.custom_tags["via"] == ":jn_0_0" for c in junction.connections.values())

    # These two internal lanes meet end-to-end but serve different movements.
    graph = GraphBuilder(close_gaps=True, include_neighbors=False).build(map_)
    index = graph.lane_id_to_index
    assert (index[via.id_], index[target.id_]) in graph.edge_relations
    assert (index[via.id_], index[lanes[":jn_1_0"].id_]) not in graph.edge_relations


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
    map_, lanes = _network(
        tmp_path, _edge("cycle", "0,0 30,0", 'type="highway.cycleway"', restriction)
    )
    query = SemanticMapQuery(map_)
    lane = lanes["cycle_0"].id_
    users = ("car", "bus", "emergency", "pedestrian", "bicycle")
    assert {user for user in users if query.can_pass(lane, user)} == expected
    assert query.can_pass(lane)


def test_lane_change_permissions_follow_the_departing_lane(ordered_network):
    map_, lanes = ordered_network
    query = SemanticMapQuery(map_)
    right, left = lanes["right"].id_, lanes["left"].id_

    for user in ("car", "bus", None):
        graph = GraphBuilder(participant=user).build(map_)
        index = graph.lane_id_to_index
        for src, dst, side, permitted in [
            (right, left, "left", "car"),
            (left, right, "right", "bus"),
        ]:
            allowed = user in (None, permitted)
            assert query.get_passable_neighbors(src, side, user) == ({dst} if allowed else set())
            assert ((index[src], index[dst]) in graph.edge_relations) == allowed


@pytest.mark.parametrize("algorithm", ["dijkstra", "a_star"])
def test_connection_filters_turns_without_closing_destination_lanes(tmp_path, algorithm):
    map_, lanes = _network(
        tmp_path,
        _edge("in", "0,0 10,0", 'from="start" to="fork"'),
        _edge("short", "10,0 30,0", 'from="fork" to="merge"'),
        _edge("detour", "10,0 20,10 30,0", 'from="fork" to="merge"'),
        _edge("out", "30,0 40,0", 'from="merge" to="end"'),
        """<junction id="fork" type="priority" x="10" y="0"/>
        <junction id="merge" type="priority" x="30" y="0"/>
        <connection from="in" to="short" fromLane="0" toLane="0" allow="bus"/>
        <connection from="in" to="detour" fromLane="0" toLane="0" disallow="bus emergency"/>
        <connection from="short" to="out" fromLane="0" toLane="0"/>
        <connection from="detour" to="out" fromLane="0" toLane="0"/>""",
    )
    query = SemanticMapQuery(map_)
    entry, short, detour, exit_ = (
        lanes[name].id_ for name in ("in_0", "short_0", "detour_0", "out_0")
    )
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


def test_gap_closing_cannot_bypass_restricted_or_missing_via(tmp_path):
    # Both gaps are below the default 2.5 m threshold.
    map_, lanes = _network(
        tmp_path,
        _edge("in", "0,0 10,0", 'from="start" to="j"'),
        _edge(":j_0", "10,0 12,0", 'function="internal"'),
        _edge("out", "12,0 22,0", 'from="j" to="end"'),
        _edge("dead", "11,1 21,1", 'from="j" to="other"'),
        """<junction id="j" type="priority" x="11" y="0"/>
        <connection from="in" to="out" fromLane="0" toLane="0" via=":j_0_0" allow="bus"/>
        <connection from=":j_0" to="out" fromLane="0" toLane="0"/>
        <connection from="in" to="dead" fromLane="0" toLane="0" via=":missing_0"/>""",
    )
    entry, via, exit_ = (lanes[name].id_ for name in ("in_0", ":j_0_0", "out_0"))
    query = SemanticMapQuery(map_)
    assert query.get_passable_successors(entry, "car") == set()
    assert query.get_passable_successors(entry, "bus") == {via}
    path = [entry, via, exit_]
    assert query.get_passable_route(entry, path, "car") == [entry]
    assert query.get_reference_path(entry, participant="bus").lane_ids == tuple(path)
    for participant, expected in [("car", []), ("bus", path), (None, path)]:
        for close_gaps in (False, True):
            router = Router(participant=participant, close_gaps=close_gaps)
            assert router.plan(map_, (5, 0), (17, 0)).lane_ids == expected

    missing = Router(participant="car", close_gaps=True).plan(map_, (5, 0), (16, 1))
    assert (missing.start_lane_id, missing.goal_lane_id) == (entry, lanes["dead_0"].id_)
    assert missing.is_empty


def test_pedestrian_connection_inherits_access_across_untagged_internal_lanes(tmp_path):
    map_, lanes = _network(
        tmp_path,
        _edge("a", "0,0 10,0", 'type="highway.footway"'),
        _edge(":j_0", "10,0 12,0", 'function="internal"'),
        _edge(":j_1", "12,0 14,0", 'function="internal"'),
        _edge("b", "14,0 24,0", 'type="highway.footway"'),
        """<connection from=":j_0" to="b" fromLane="0" toLane="0" via=":j_1_0"/>
        <connection from="a" to="b" fromLane="0" toLane="0" via=":j_0_0"/>""",
    )
    route = Router(participant="pedestrian").plan(map_, (5, 0), (19, 0))

    assert route.lane_ids == [lanes[name].id_ for name in ("a_0", ":j_0_0", ":j_1_0", "b_0")]
    assert Router(participant="car").plan(map_, (5, 0), (19, 0)).is_empty
