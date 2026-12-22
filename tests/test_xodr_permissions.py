# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for OpenDRIVE lane access and lane changes."""

import pytest

from tactics2d.map.parser import XODRParser
from tactics2d.map.query import SemanticMapQuery
from tactics2d.routing import Router

pytestmark = pytest.mark.map_parser


def _road(tmp_path, sign, *, marks="", access=""):
    """Create a 30 m road with an optional second lane across the markings."""
    width = '<width sOffset="0" a="3" b="0" c="0" d="0"/>'
    inner = f'<lane id="{sign}" type="driving" level="false">{width}{marks}{access}</lane>'
    outer = f'<lane id="{2 * sign}" type="driving" level="false">{width}</lane>' if marks else ""
    center = '<center><lane id="0" type="none" level="false"/></center>'
    if sign > 0:
        section = f"<left>{outer}{inner}</left>{center}"
    else:
        section = f"{center}<right>{inner}{outer}</right>"

    path = tmp_path / "permissions.xodr"
    path.write_text(
        f"""<OpenDRIVE>
        <header revMajor="1" revMinor="8"/>
        <road id="1" length="30" junction="-1" rule="RHT">
            <planView>
                <geometry s="0" x="0" y="0" hdg="0" length="30"><line/></geometry>
            </planView>
            <lanes><laneSection s="0">{section}</laneSection></lanes>
        </road>
        </OpenDRIVE>"""
    )
    map_ = XODRParser().parse(str(path))
    ids = {lane.custom_tags["xodr_lane_id"]: lane.id_ for lane in map_.lanes.values()}
    return map_, ids


@pytest.mark.parametrize("lane_change, allowed", [("none", False), ("both", True)])
def test_explicit_lane_change_on_broken_line(tmp_path, lane_change, allowed):
    mark = f'<roadMark sOffset="0" type="broken" color="white" laneChange="{lane_change}"/>'
    map_, ids = _road(tmp_path, -1, marks=mark)
    inner, outer = ids[-1], ids[-2]
    query = SemanticMapQuery(map_)

    assert query.get_lane_change_permission(inner, "right", participant="car") == allowed
    assert query.get_lane_change_permission(outer, "left", participant="car") == allowed
    route = Router(participant="car").plan(map_, (5, -1.5), (25, -4.5))
    assert route.lane_ids == ([inner, outer] if allowed else [])


@pytest.mark.parametrize(
    "sign, outward, inward",
    [
        (-1, [False, True, False], [True, False, False]),
        (1, [False, False, True], [False, True, False]),
    ],
)
def test_markings_use_signed_lane_ids_and_distance_along_travel(tmp_path, sign, outward, inward):
    map_, ids = _road(
        tmp_path,
        sign,
        marks="""<roadMark sOffset="0" type="broken" color="white" laneChange="increase"/>
                 <roadMark sOffset="8" type="broken" color="white" laneChange="decrease"/>
                 <roadMark sOffset="20" type="broken" color="white" laneChange="none"/>""",
    )
    inner, outer = ids[sign], ids[2 * sign]
    query = SemanticMapQuery(map_)

    # Both inner lanes have a right neighbor. Positive IDs travel towards decreasing road s.
    for distance, can_exit, can_enter in zip((4, 15, 26), outward, inward):
        assert query.get_lane_change_permission(inner, "right", distance) == can_exit
        assert query.get_lane_change_permission(outer, "left", distance) == can_enter
    assert not query.get_lane_change_permission(inner, "right")
    assert not query.get_lane_change_permission(outer, "left")


@pytest.mark.parametrize(
    "access, allowed",
    [
        (
            """<access sOffset="0" rule="allow" restriction="passengerCar"/>
               <access sOffset="0" rule="allow" restriction="bus"/>""",
            {"car", "bus"},
        ),
        ('<access sOffset="0" rule="allow" restriction="truck"/>', set()),
        ('<access sOffset="0" rule="deny" restriction="passengerCar"/>', {"bus", "emergency"}),
    ],
)
def test_access_rules_apply_to_vehicle_classes(tmp_path, access, allowed):
    map_, ids = _road(tmp_path, -1, access=access)
    query = SemanticMapQuery(map_)
    vehicles = ("car", "bus", "emergency")

    assert {kind for kind in vehicles if query.can_pass(ids[-1], kind)} == allowed
    assert query.can_pass(ids[-1])


@pytest.mark.parametrize("sign", [-1, 1])
def test_access_changes_along_travel_and_routing_requires_the_whole_lane(tmp_path, sign):
    map_, ids = _road(
        tmp_path,
        sign,
        access="""<access sOffset="0" rule="allow">
                      <restriction type="bus"/><restriction type="bicycle"/>
                  </access>
                  <access sOffset="12" rule="deny"><restriction type="bicycle"/></access>
                  <access sOffset="20" rule="deny"><restriction type="none"/></access>""",
    )
    lane_id = ids[sign]
    query = SemanticMapQuery(map_)
    distances = (5, 15, 25) if sign < 0 else (25, 15, 5)
    assert [query.can_pass(lane_id, "car", s=s) for s in distances] == [False, True, True]
    assert [query.can_pass(lane_id, "bicycle", s=s) for s in distances] == [True, False, True]
    assert not query.can_pass(lane_id, "car")
    assert not query.can_pass(lane_id, "bicycle")
    assert query.can_pass(lane_id, "bus")

    start, goal = ((5, -1.5), (25, -1.5)) if sign < 0 else ((25, 1.5), (5, 1.5))
    assert Router(participant="car").plan(map_, start, goal).is_empty
    assert Router(participant="bus").plan(map_, start, goal).lane_ids == [lane_id]
    assert Router().plan(map_, start, goal).lane_ids == [lane_id]


@pytest.mark.parametrize("sign, cut, before, after", [(-1, 12, 10, 15), (1, 18, 20, 15)])
def test_local_lane_change_checks_both_lanes_and_exact_transition(
    tmp_path, sign, cut, before, after
):
    map_, ids = _road(
        tmp_path,
        sign,
        marks="""<roadMark sOffset="0" type="broken" laneChange="none"/>
                 <roadMark sOffset="12" type="broken" laneChange="both"/>""",
        access='<access sOffset="12" rule="allow" restriction="bus"/>',
    )
    query = SemanticMapQuery(map_)
    inner, outer = ids[sign], ids[2 * sign]
    assert query.can_pass(inner, "car", s=before)
    assert not query.can_pass(inner, "car", s=cut)
    assert not query.get_passable_neighbors(inner, "right", "bus", s=before)
    assert query.get_passable_neighbors(inner, "right", "bus", s=cut) == {outer}
    assert not query.get_passable_neighbors(inner, "right", "car", s=after)
    assert not query.get_passable_neighbors(outer, "left", "car", s=after)
    assert query.get_passable_neighbors(outer, "left", "bus", s=after) == {inner}
