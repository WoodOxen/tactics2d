# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for SUMO lane topology."""

from pathlib import Path

import pytest
from shapely.geometry import Polygon

from tactics2d.map.element import Lane
from tactics2d.map.element.lane import link_lanes
from tactics2d.map.parser import NetXMLParser
from tactics2d.routing import Router
from tactics2d.routing.graph_builder import GraphBuilder, augment_lane_successors

pytestmark = pytest.mark.map_parser

SAMPLES = Path(__file__).parent / "cases" / "NetXMLSamples"


def _sample(name):
    map_ = NetXMLParser().parse(str(SAMPLES / name))
    return map_, {lane.custom_tags["sumo_id"]: lane for lane in map_.lanes.values()}


def test_link_lanes_records_both_integer_ids():
    entry, exit_lane = Lane(0), Lane(1)
    link_lanes(entry, exit_lane)

    assert entry.successors == {1}
    assert exit_lane.predecessors == {0}


def test_direct_connections_and_neighbors_use_lane_indices():
    _, lanes = _sample("net.net.xml")
    entry = lanes["1fi_0"]
    right, middle, left = (lanes[f"1si_{index}"] for index in range(3))

    assert entry.successors == {right.id_, middle.id_, left.id_}
    assert entry.id_ in middle.predecessors
    assert middle.successors == {lanes["2o_0"].id_}
    assert middle.right_neighbors == {right.id_}
    assert middle.left_neighbors == {left.id_}
    assert right.left_neighbors == left.right_neighbors == {middle.id_}


def test_lane_width_estimation_keeps_original_positions_for_malformed_shapes(tmp_path):
    path = tmp_path / "widths.net.xml"
    path.write_text(
        """<net>
        <edge id="valid">
            <lane id="estimated" shape="0,0 10,0"/>
            <lane id="explicit" width="3" shape="0,4 10,4"/>
        </edge>
        <edge id="damaged">
            <lane id="malformed" shape="0,10 invalid,10"/>
            <lane id="fallback" shape="0,14 10,14"/>
            <lane id="next" shape="0,18 10,18"/>
        </edge>
        </net>"""
    )

    map_ = NetXMLParser().parse(str(path))
    lanes = {lane.custom_tags["sumo_id"]: lane for lane in map_.lanes.values()}

    assert lanes["estimated"].get_width() == pytest.approx(4)
    assert lanes["explicit"].get_width() == pytest.approx(3)
    assert "malformed" not in lanes
    assert lanes["fallback"].get_width() == pytest.approx(3.2)
    assert lanes["fallback"].custom_tags["sumo_lane_index"] == 1
    assert lanes["fallback"].left_neighbors == {lanes["next"].id_}


def test_only_missing_junction_shapes_use_incoming_and_internal_endpoints(tmp_path):
    path = tmp_path / "junctions.net.xml"
    path.write_text(
        """<net>
        <edge id="in" to="missing">
            <lane id="in_0" width="2" shape="0,0 10,0"/>
        </edge>
        <edge id=":via" function="internal" from="missing">
            <lane id="via" width="2" shape="11,2 11,4"/>
        </edge>
        <edge id=":other" function="internal" from="explicit">
            <lane id="other" width="2" shape="21,2 21,4"/>
        </edge>
        <junction id="missing" type="priority"/>
        <junction id="explicit" type="priority" shape="20,0 22,0 21,5"/>
        </net>"""
    )

    map_ = NetXMLParser().parse(str(path))
    shapes = {j.custom_tags["sumo_id"]: j.custom_tags["shape"] for j in map_.junctions.values()}

    assert shapes["explicit"] == [(20, 0), (22, 0), (21, 5)]
    assert Polygon(shapes["missing"]).equals(Polygon([(10, -1), (12, 2), (12, 4), (10, 4)]))


def test_left_hand_network_follows_the_entire_internal_chain():
    map_, lanes = _sample("lefthand.net.xml")
    entry, first, second, exit_lane = (
        lanes[name] for name in ("SC_1", ":C_3_0", ":C_20_0", "CE_1")
    )
    assert entry.left_neighbors == {lanes["SC_0"].id_}
    assert lanes["SC_0"].right_neighbors == {entry.id_}
    assert first.id_ in entry.successors
    assert first.successors == {second.id_}
    assert second.successors == {exit_lane.id_}
    assert exit_lane.id_ not in entry.successors
    assert exit_lane.id_ not in first.successors
    assert second.id_ in exit_lane.predecessors

    route = Router(include_neighbors=False).plan(map_, (98.4, 45), (150, 101.6))
    assert route.lane_ids == [entry.id_, first.id_, second.id_, exit_lane.id_]


def test_skipped_uturn_does_not_create_a_direct_connection():
    _, lanes = _sample("lefthand.net.xml")
    assert ":E_0_0" not in lanes
    assert lanes["EC_1"].id_ not in lanes["CE_1"].successors
    assert lanes["CE_1"].id_ not in lanes["EC_1"].predecessors


def test_rebuilding_topology_preserves_explicit_movements_and_dead_ends(tmp_path):
    path = tmp_path / "ordered.net.xml"
    path.write_text(
        """<net>
        <edge id="west_in">
            <lane id="left" index="1" shape="0,3 10,3" width="3"/>
            <lane id="right" index="0" shape="0,0 10,0" width="3"/>
        </edge>
        <edge id="east_out">
            <lane id="straight" index="0" shape="10,0 20,0" width="3"/>
            <lane id="other" index="1" shape="10,3 20,3" width="3"/>
        </edge>
        <connection from="west_in" fromLane="0" to="east_out" toLane="1" via="connector"/>
        <edge id=":junction" function="internal">
            <lane id="connector" index="0" shape="10,0 10,3"/>
        </edge>
        </net>"""
    )
    map_ = NetXMLParser().parse(str(path))
    lanes = {lane.custom_tags["sumo_id"]: lane for lane in map_.lanes.values()}

    map_.build_lane_topology()
    augment_lane_successors(map_)

    assert lanes["right"].left_neighbors == {lanes["left"].id_}
    assert lanes["right"].successors == {lanes["connector"].id_}
    assert lanes["connector"].successors == {lanes["other"].id_}
    assert not lanes["left"].successors
    assert not lanes["straight"].predecessors


def test_roundabout_completes_via_without_creating_geometric_shortcuts():
    map_, lanes = _sample("roundabout.net.xml")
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


def test_missing_via_cannot_be_bypassed_by_closing_a_short_gap(tmp_path):
    path = tmp_path / "missing.net.xml"
    path.write_text(
        """<net>
        <edge id="a" from="start" to="j">
            <lane id="a_0" index="0" speed="10" length="10" shape="0,0 10,0"/>
        </edge>
        <edge id="b" from="j" to="end">
            <lane id="b_0" index="0" speed="10" length="10" shape="11,0 21,0"/>
        </edge>
        <junction id="j" type="priority" x="10" y="0"/>
        <connection from="a" to="b" fromLane="0" toLane="0" via=":missing_0"/>
        </net>"""
    )
    map_ = NetXMLParser().parse(str(path))
    route = Router(participant="car", close_gaps=True).plan(map_, (5, 0), (16, 0))

    assert route.start_lane_id != route.goal_lane_id
    assert route.is_empty
