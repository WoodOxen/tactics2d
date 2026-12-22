# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for OpenDRIVE travel direction and lane topology."""

from math import cos, pi, sin
from pathlib import Path

import pytest

from tactics2d.map.parser import XODRParser
from tactics2d.map.query import SemanticMapQuery
from tactics2d.routing import Router
from tactics2d.routing.graph_builder import augment_lane_successors

pytestmark = pytest.mark.map_parser


def _lane(id_, links="", direction="standard"):
    return f"""<lane id="{id_}" type="driving" level="false" direction="{direction}">
        <link>{links}</link>
        <width sOffset="0" a="3" b="0" c="0" d="0"/>
    </lane>"""


def _section(s, *, left="", right=""):
    center = '<center><lane id="0" type="none" level="false"/></center>'
    sides = (f"<left>{left}</left>" if left else "") + center
    if right:
        sides += f"<right>{right}</right>"
    return f'<laneSection s="{s}">{sides}</laneSection>'


def _road(id_, sections, links="", *, rule="RHT", x=0, heading=0, junction=-1):
    return f"""<road id="{id_}" length="20" junction="{junction}" rule="{rule}">
        <link>{links}</link>
        <planView>
            <geometry s="0" x="{x}" y="0" hdg="{heading}" length="20"><line/></geometry>
        </planView>
        <lanes>{sections}</lanes>
    </road>"""


def _parse(path):
    map_ = XODRParser().parse(str(path))
    lanes = {}
    for lane in map_.lanes.values():
        tags = lane.custom_tags
        lanes[tags["xodr_road_id"], tags["xodr_section_index"], tags["xodr_lane_id"]] = lane
    return map_, lanes


def _network(tmp_path, elements):
    path = tmp_path / "links.xodr"
    path.write_text(f"<OpenDRIVE>{elements}</OpenDRIVE>")
    return _parse(path)


@pytest.mark.parametrize("rule, forward", [("RHT", -1), ("LHT", 1)])
def test_lane_geometry_and_neighbors_follow_travel(tmp_path, rule, forward):
    section = _section(0, left=_lane(2) + _lane(1), right=_lane(-1) + _lane(-2))
    _, lanes = _network(tmp_path, _road(1, section, rule=rule))

    for side, start, end in [(forward, 0, 20), (-forward, 20, 0)]:
        inner, outer = lanes["1", 0, side], lanes["1", 0, 2 * side]
        center = inner.centerline()
        assert center is inner.explicit_centerline
        assert "centerline" not in inner.custom_tags
        assert center.coords[0] == pytest.approx((start, side * 1.5))
        assert center.coords[-1] == pytest.approx((end, side * 1.5))
        left_y, right_y = (0, side * 3) if rule == "RHT" else (side * 3, 0)
        assert inner.left_side.coords[0] == pytest.approx((start, left_y))
        assert inner.right_side.coords[0] == pytest.approx((start, right_y))
        left, right = (inner, outer) if rule == "RHT" else (outer, inner)
        assert left.right_neighbors == {right.id_}
        assert right.left_neighbors == {left.id_}
        assert not left.left_neighbors and not right.right_neighbors


def test_reversed_lane_is_not_a_neighbor_of_opposing_traffic(tmp_path):
    section = _section(0, right=_lane(-1) + _lane(-2, direction="reversed"))
    _, lanes = _network(tmp_path, _road(1, section))
    inner, outer = lanes["1", 0, -1], lanes["1", 0, -2]

    assert outer.centerline().coords[0] == pytest.approx((20, -4.5))
    assert outer.centerline().coords[-1] == pytest.approx((0, -4.5))
    assert not inner.right_neighbors
    assert not outer.left_neighbors and not outer.right_neighbors


def test_section_links_follow_ids_and_reverse_against_reference_line(tmp_path):
    first = _section(
        0, left=_lane(1, '<successor id="1"/>'), right=_lane(-1, '<successor id="-2"/>')
    )
    # The new inner lane widens from 0 to 3 m. The through lane becomes -2.
    emerging = """<lane id="-1" type="driving" level="false">
        <width sOffset="0" a="0" b="0" c="0.09" d="-0.006"/>
    </lane>"""
    second = _section(
        10,
        left=_lane(1, '<predecessor id="1"/>'),
        right=emerging + _lane(-2, '<predecessor id="-1"/>'),
    )
    map_, lanes = _network(tmp_path, _road(1, first + second))
    entry, exit_ = lanes["1", 0, -1], lanes["1", 1, -2]
    west, east = lanes["1", 0, 1], lanes["1", 1, 1]

    # The emerging lane starts within the 2.5 m gap-closing threshold.
    map_.build_lane_topology()
    augment_lane_successors(map_)
    assert entry.successors == {exit_.id_}
    assert exit_.predecessors == {entry.id_}
    assert not lanes["1", 1, -1].predecessors
    assert east.successors == {west.id_}
    assert west.predecessors == {east.id_}
    route = Router(close_gaps=True, include_neighbors=False).plan(map_, (5, -1.5), (15, -0.75))
    assert route.goal_lane_id == lanes["1", 1, -1].id_
    assert route.is_empty


@pytest.mark.parametrize("connection", ["road", "connectingRoad", "linkedRoad"])
def test_end_to_end_connection_selects_the_last_section(tmp_path, connection):
    if connection != "road":
        road_link = '<successor elementType="junction" elementId="3"/>'
        lane_link = ""
        kind = "direct" if connection == "linkedRoad" else "default"
        junction = f"""<junction id="3" name="turn" type="{kind}">
            <connection id="0" incomingRoad="1" {connection}="2" contactPoint="end">
                <laneLink from="-1" to="1"/>
            </connection>
        </junction>"""
    else:
        road_link = '<successor elementType="road" elementId="2" contactPoint="end"/>'
        lane_link = '<successor id="1"/>'
        junction = ""
    approach = _road(1, _section(0, right=_lane(-1, lane_link)), road_link)
    first = _section(0, left=_lane(1, '<successor id="1"/>'))
    last = _section(10, left=_lane(1, '<predecessor id="1"/>'))
    outgoing = _road(
        2, first + last, x=40, heading=pi, junction=3 if connection == "connectingRoad" else -1
    )
    map_, lanes = _network(tmp_path, outgoing + approach + junction)
    entry, middle, exit_ = lanes["1", 0, -1], lanes["2", 1, 1], lanes["2", 0, 1]

    assert entry.successors == {middle.id_}
    assert middle.predecessors == {entry.id_}
    assert middle.successors == {exit_.id_}
    if connection == "connectingRoad":
        assert SemanticMapQuery(map_).get_junction_by_lane(middle.id_) is not None
    route = Router(participant="car", close_gaps=False).plan(map_, (5, -1.5), (35, -1.5))
    assert route.lane_ids == [entry.id_, middle.id_, exit_.id_]


def test_four_way_stop_supports_routes_in_both_directions():
    path = Path(__file__).parent / "cases" / "XodrSamples" / "FourWayStop.xodr"
    map_, lanes = _parse(path)
    router = Router(participant="car", include_neighbors=False, close_gaps=False)
    for lane_id, roads in [(-1, ("0", "24", "1")), (1, ("1", "25", "0"))]:
        entry, connector, exit_ = (lanes[road, 0, lane_id] for road in roads)
        start = entry.centerline().interpolate(0.5, normalized=True)
        goal = exit_.centerline().interpolate(0.5, normalized=True)
        route = router.plan(map_, (start.x, start.y), (goal.x, goal.y))
        assert route.lane_ids == [entry.id_, connector.id_, exit_.id_]


@pytest.mark.parametrize("algorithm", ["dijkstra", "a_star"])
def test_bidirectional_lane_can_be_routed_from_either_end(tmp_path, algorithm):
    first = _section(0, right=_lane(-1, '<successor id="-1"/>', direction="both"))
    last = _section(10, right=_lane(-1, '<predecessor id="-1"/>', direction="both"))
    map_, _ = _network(tmp_path, _road(1, first + last))
    router = Router(algorithm=algorithm, participant="car")
    for start, goal in [(3, 16), (16, 3), (8, 2)]:
        route = router.plan(map_, (start, -1.5), (goal, -1.5))
        assert len(route.lane_ids) == (1 if start == 8 else 2)
        assert route.start_lane_id == route.lane_ids[0]
        assert route.goal_lane_id == route.lane_ids[-1]
        for segment in route.segments:
            assert (segment.centerline[-1, 0] - segment.centerline[0, 0]) * (goal - start) > 0


def test_short_connector_and_non_sampled_section_boundaries(tmp_path):
    first = _section(0, right=_lane(-1, '<successor id="-1"/>'))
    short = _section(10.03, right=_lane(-1, '<successor id="-1"/>'))
    last = _section(10.05, right=_lane(-1))
    map_, lanes = _network(tmp_path, _road(1, first + short + last))
    entry, connector, exit_ = (lanes["1", i, -1] for i in range(3))
    assert connector.length == pytest.approx(0.02)
    assert entry.ends == connector.starts
    assert connector.ends == exit_.starts
    route = Router(close_gaps=True).plan(map_, (1, -1.5), (19, -1.5))
    assert route.lane_ids == [entry.id_, connector.id_, exit_.id_]


def test_mixed_plan_view_preserves_stations_when_cleaning_boundaries(tmp_path):
    section = _section(0, right=_lane(-1))
    road = f"""<road id="1" length="5.01" junction="-1">
        <planView>
            <geometry s="0" x="0" y="0" hdg="0" length="1"><line/></geometry>
            <geometry s="1" x="1" y="0" hdg="0" length="0.01"><line/></geometry>
            <geometry s="1.01" x="1.01" y="0" hdg="0" length="1">
                <poly3 a="0" b="0" c="0" d="0"/>
            </geometry>
            <geometry s="2.01" x="2.01" y="0" hdg="0" length="1">
                <paramPoly3 aU="0" bU="1" cU="0" dU="0" aV="0" bV="0" cV="0" dV="0"/>
            </geometry>
            <geometry s="3.01" x="3.01" y="0" hdg="0" length="1">
                <spiral curvStart="0" curvEnd="0"/>
            </geometry>
            <geometry s="4.01" x="4.01" y="0" hdg="0" length="1">
                <arc curvature="0.5"/>
            </geometry>
        </planView>
        <lanes>{section}</lanes>
    </road>"""
    _, lanes = _network(tmp_path, road)
    lane = lanes["1", 0, -1]

    # The 1 cm segment is below the boundary cleanup tolerance. The centerline
    # retains that station and each shared endpoint occurs only once.
    assert lane.centerline().coords[11] == pytest.approx((1.01, -1.5))
    assert lane.left_side.coords[11] == pytest.approx((1.11, 0))
    assert lane.left_side.coords[40] == pytest.approx((4.01, 0))
    # A 0.4 m step along the 2 m radius arc covers 0.2 radians.
    assert lane.left_side.coords[44] == pytest.approx((4.01 + 2 * sin(0.2), 2 * (1 - cos(0.2))))


def test_section_offset_jump_preserves_the_through_lane():
    # Road 33 shifts its reference offset by 4 m when the through lane becomes -2.
    path = Path(__file__).parent / "cases" / "XodrSamples" / "T_Intersection.xodr"
    _, lanes = _parse(path)
    before, after = lanes["33", 0, -1], lanes["33", 1, -2]
    assert before.successors == {after.id_}
    assert before.centerline().coords[-1] == pytest.approx(after.centerline().coords[0])
