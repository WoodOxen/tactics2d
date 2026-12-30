# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for OpenDRIVE geometry, topology, and lane access."""

from math import cos, pi, sin
from pathlib import Path

import pytest

from tactics2d.map.parser import XODRParser
from tactics2d.map.query import SemanticMapQuery
from tactics2d.routing import Router
from tactics2d.routing.graph_builder import augment_lane_successors

pytestmark = pytest.mark.map_parser

SAMPLES = Path(__file__).parent / "cases" / "XodrSamples"


def _lane(id_, links="", direction="standard", rules=""):
    return f"""<lane id="{id_}" type="driving" level="false" direction="{direction}">
        <link>{links}</link>
        <width sOffset="0" a="3" b="0" c="0" d="0"/>{rules}
    </lane>"""


def _section(s, *, left="", right=""):
    center = '<center><lane id="0" type="none" level="false"/></center>'
    sides = (f"<left>{left}</left>" if left else "") + center
    if right:
        sides += f"<right>{right}</right>"
    return f'<laneSection s="{s}">{sides}</laneSection>'


def _road(id_, sections, links="", *, rule="RHT", x=0, heading=0, junction=-1, length=20):
    return f"""<road id="{id_}" length="{length}" junction="{junction}" rule="{rule}">
        <link>{links}</link>
        <planView>
            <geometry s="0" x="{x}" y="0" hdg="{heading}" length="{length}"><line/></geometry>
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


def test_parse_after_invalid_lane_preserves_ids_and_references(tmp_path):
    valid = tmp_path / "valid.xodr"
    invalid = tmp_path / "invalid.xodr"
    road = _road(1, _section(0, right=_lane(-1)))
    valid.write_text(f"<OpenDRIVE>{road}</OpenDRIVE>")
    # The second road fails after the parser has allocated IDs for the first road.
    bad_road = _road(2, _section(0, right=_lane(1)), x=20)
    invalid.write_text(f"<OpenDRIVE>{road}{bad_road}</OpenDRIVE>")

    parser = XODRParser()
    before = parser.parse(str(valid))
    with pytest.raises(ValueError):
        parser.parse(str(invalid))
    after = parser.parse(str(valid))

    (lane_id,) = before.lanes
    assert set(after.lanes) == {lane_id}
    assert after.roadlines.keys() == before.roadlines.keys()
    assert after.lanes[lane_id].line_ids == before.lanes[lane_id].line_ids


@pytest.mark.parametrize("rule, forward", [("RHT", -1), ("LHT", 1)])
def test_lane_geometry_and_neighbors_follow_travel(tmp_path, rule, forward):
    right_lanes = _lane(-1) + _lane(-2) + _lane(-3, direction="reversed")
    section = _section(0, left=_lane(2) + _lane(1), right=right_lanes)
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

    # Opposing lanes are not lane-change neighbors.
    reversed_lane = lanes["1", 0, -3]
    start, end = (20, 0) if rule == "RHT" else (0, 20)
    assert reversed_lane.centerline().coords[0] == pytest.approx((start, -7.5))
    assert reversed_lane.centerline().coords[-1] == pytest.approx((end, -7.5))
    assert not reversed_lane.left_neighbors and not reversed_lane.right_neighbors


def test_section_links_follow_lane_ids_in_both_directions(tmp_path):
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
    map_, lanes = _parse(SAMPLES / "FourWayStop.xodr")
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
    through = _lane(-1, '<successor id="-1"/>')
    sections = _section(0, right=through) + _section(10.03, right=through)
    map_, lanes = _network(tmp_path, _road(1, sections + _section(10.05, right=_lane(-1))))
    entry, connector, exit_ = (lanes["1", i, -1] for i in range(3))
    assert connector.length == pytest.approx(0.02)
    assert entry.ends == connector.starts
    assert connector.ends == exit_.starts
    route = Router(close_gaps=True).plan(map_, (1, -1.5), (19, -1.5))
    assert route.lane_ids == [entry.id_, connector.id_, exit_.id_]


@pytest.mark.parametrize("curvature", [0.1, -0.1])
@pytest.mark.parametrize("length", [0.08, 1.05])
def test_arc_reaches_its_signed_terminal_station(tmp_path, curvature, length):
    section = _section(0, right=_lane(-1))
    road = _road(1, section, length=length).replace("<line/>", f'<arc curvature="{curvature}"/>')
    _, lanes = _network(tmp_path, road)
    # The left side of lane -1 follows the reference arc, whose initial tangent points east.
    angle = curvature * length
    expected = sin(angle) / curvature, (1 - cos(angle)) / curvature
    assert lanes["1", 0, -1].left_side.coords[-1] == pytest.approx(expected, abs=1e-10)


def test_boundary_cleanup_preserves_curve_stations(tmp_path):
    section = _section(0, right=_lane(-1))
    parts = [
        (0, 1, "<line/>"),
        (1, 0.01, "<line/>"),
        (1.01, 1, '<poly3 a="0" b="0" c="0" d="0"/>'),
        (2.01, 1, '<paramPoly3 aU="0" bU="1" cU="0" dU="0" aV="0" bV="0" cV="0" dV="0"/>'),
        (3.01, 1, '<spiral curvStart="0" curvEnd="0"/>'),
        (4.01, 1, '<arc curvature="0.5"/>'),
    ]
    plan = "".join(
        f'<geometry s="{s}" x="{s}" y="0" hdg="0" length="{length}">{curve}</geometry>'
        for s, length, curve in parts
    )
    road = f"""<road id="1" length="5.01" junction="-1">
        <planView>{plan}</planView><lanes>{section}</lanes>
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
    _, lanes = _parse(SAMPLES / "T_Intersection.xodr")
    before, after = lanes["33", 0, -1], lanes["33", 1, -2]
    assert before.successors == {after.id_}
    assert before.centerline().coords[-1] == pytest.approx(after.centerline().coords[0])


def _permissions(tmp_path, sign, *, changes=(), access=""):
    """Build a 30 m lane and its outer neighbor when testing lane changes."""
    marks = "".join(
        f'<roadMark sOffset="{s}" type="broken" color="white" laneChange="{change}"/>'
        for s, change in changes
    )
    inner = _lane(sign, rules=marks + access)
    outer = _lane(2 * sign) if changes else ""
    section = _section(0, left=outer + inner) if sign > 0 else _section(0, right=inner + outer)
    header = '<header revMajor="1" revMinor="8"/>'
    map_, lanes = _network(tmp_path, header + _road(1, section, length=30))
    neighbor = lanes["1", 0, 2 * sign].id_ if changes else None
    return SemanticMapQuery(map_), lanes["1", 0, sign].id_, neighbor


@pytest.mark.parametrize("lane_change, allowed", [("none", False), ("both", True)])
def test_explicit_lane_change_on_broken_line(tmp_path, lane_change, allowed):
    query, inner, outer = _permissions(tmp_path, -1, changes=[(0, lane_change)])
    assert query.get_lane_change_permission(inner, "right", participant="car") == allowed
    assert query.get_lane_change_permission(outer, "left", participant="car") == allowed
    route = Router(participant="car").plan(query.map, (5, -1.5), (25, -4.5))
    assert route.lane_ids == ([inner, outer] if allowed else [])


@pytest.mark.parametrize("sign, outward, inward", [(-1, 15, 4), (1, 26, 15)])
def test_markings_follow_signed_lane_ids_and_travel_distance(tmp_path, sign, outward, inward):
    changes = [(0, "increase"), (8, "decrease"), (20, "none")]
    query, inner, outer = _permissions(tmp_path, sign, changes=changes)
    # Both inner lanes have a right neighbor. Positive IDs travel towards decreasing road s.
    for s in (4, 15, 26, None):
        assert query.get_lane_change_permission(inner, "right", s) == (s == outward)
        assert query.get_lane_change_permission(outer, "left", s) == (s == inward)


@pytest.mark.parametrize(
    "rule, restrictions, allowed",
    [
        ("allow", ["passengerCar", "bus"], {"car", "bus"}),
        ("allow", ["truck"], set()),
        ("deny", ["passengerCar"], {"bus", "emergency"}),
    ],
)
def test_access_rules_apply_to_vehicle_classes(tmp_path, rule, restrictions, allowed):
    access = "".join(
        f'<access sOffset="0" rule="{rule}" restriction="{kind}"/>' for kind in restrictions
    )
    query, lane, _ = _permissions(tmp_path, -1, access=access)
    vehicles = ("car", "bus", "emergency")

    assert {kind for kind in vehicles if query.can_pass(lane, kind)} == allowed
    assert query.can_pass(lane)


@pytest.mark.parametrize("sign", [-1, 1])
def test_routing_requires_access_along_the_whole_lane(tmp_path, sign):
    access = """<access sOffset="0" rule="allow">
        <restriction type="bus"/><restriction type="bicycle"/>
    </access>
    <access sOffset="12" rule="deny"><restriction type="bicycle"/></access>
    <access sOffset="20" rule="deny"><restriction type="none"/></access>"""
    query, lane_id, _ = _permissions(tmp_path, sign, access=access)
    distances = (5, 15, 25) if sign < 0 else (25, 15, 5)
    assert [query.can_pass(lane_id, "car", s=s) for s in distances] == [False, True, True]
    assert [query.can_pass(lane_id, "bicycle", s=s) for s in distances] == [True, False, True]
    assert not query.can_pass(lane_id, "car")
    assert not query.can_pass(lane_id, "bicycle")
    assert query.can_pass(lane_id, "bus")

    start, goal = ((5, -1.5), (25, -1.5)) if sign < 0 else ((25, 1.5), (5, 1.5))
    for participant, expected in [("car", []), ("bus", [lane_id]), (None, [lane_id])]:
        assert Router(participant=participant).plan(query.map, start, goal).lane_ids == expected


@pytest.mark.parametrize("sign, cut, before, after", [(-1, 12, 10, 15), (1, 18, 20, 15)])
def test_both_lanes_at_access_transition(tmp_path, sign, cut, before, after):
    query, inner, outer = _permissions(
        tmp_path,
        sign,
        changes=[(0, "none"), (12, "both")],
        access='<access sOffset="12" rule="allow" restriction="bus"/>',
    )
    assert query.can_pass(inner, "car", s=before)
    assert not query.can_pass(inner, "car", s=cut)
    assert not query.get_passable_neighbors(inner, "right", "bus", s=before)
    assert query.get_passable_neighbors(inner, "right", "bus", s=cut) == {outer}
    assert not query.get_passable_neighbors(inner, "right", "car", s=after)
    assert not query.get_passable_neighbors(outer, "left", "car", s=after)
    assert query.get_passable_neighbors(outer, "left", "bus", s=after) == {inner}
