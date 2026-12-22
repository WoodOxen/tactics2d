# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for Lanelet2 access and lane-change permissions."""

import pytest

from tactics2d.map.parser import OSMParser
from tactics2d.map.query import SemanticMapQuery
from tactics2d.routing.graph_builder import GraphBuilder

pytestmark = pytest.mark.map_parser


def _parse_lanes(tmp_path, marking, reverse=False, lane_tags=None):
    """Parse two eastbound lanes sharing way 12."""

    def tags(values):
        return "".join(f'<tag k="{k}" v="{v}"/>' for k, v in values.items())

    start, end = (4, 3) if reverse else (3, 4)
    path = tmp_path / "lanes.osm"
    path.write_text(
        f"""<osm version="0.6">
        <node id="1" lat="50.0002" lon="6.0"/><node id="2" lat="50.0002" lon="6.001"/>
        <node id="3" lat="50.0001" lon="6.0"/><node id="4" lat="50.0001" lon="6.001"/>
        <node id="5" lat="50.0000" lon="6.0"/><node id="6" lat="50.0000" lon="6.001"/>
        <way id="11"><nd ref="1"/><nd ref="2"/></way>
        <way id="12"><nd ref="{start}"/><nd ref="{end}"/>{tags(marking)}</way>
        <way id="13"><nd ref="5"/><nd ref="6"/></way>
        <relation id="21">
            <member type="way" ref="11" role="left"/>
            <member type="way" ref="12" role="right"/>
            <tag k="type" v="lanelet"/>{tags(lane_tags or {})}
        </relation>
        <relation id="22">
            <member type="way" ref="12" role="left"/>
            <member type="way" ref="13" role="right"/>
            <tag k="type" v="lanelet"/>
        </relation>
        </osm>"""
    )
    return OSMParser(lanelet2=True).parse(str(path))


@pytest.mark.parametrize(
    "marking, permissions",
    [
        ({"type": "line_thin", "subtype": "solid", "lane_change": "yes"}, (True, True)),
        ({"type": "line_thin", "subtype": "dashed", "lane_change": "no"}, (False, False)),
        ({"type": "line_thick", "subtype": "dashed"}, (True, True)),
        ({"type": "virtual"}, (False, False)),
        ({"type": "line_thin", "subtype": "unknown"}, (False, False)),
    ],
)
def test_boundary_permissions(tmp_path, marking, permissions):
    map_ = _parse_lanes(tmp_path, marking)
    assert map_.lanes[21].right_neighbors == {22}
    assert map_.lanes[22].left_neighbors == {21}
    if "lane_change" in marking:
        assert map_.roadlines[12].custom_tags["lane_change"] == permissions
    query = SemanticMapQuery(map_)
    assert query.get_lane_change_permission(21, "right") is permissions[0]
    assert query.get_lane_change_permission(22, "left") is permissions[1]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "marking, permissions",
    [
        ({"type": "line_thin", "subtype": "solid_dashed"}, (False, True)),
        ({"type": "line_thick", "subtype": "dashed_solid"}, (True, False)),
        ({"type": "virtual", "lane_change:left": "no", "lane_change:right": "yes"}, (True, False)),
        ({"type": "virtual", "lane_change:right": "no", "lane_change:left": "yes"}, (False, True)),
    ],
)
def test_directional_permissions_follow_lane_travel(tmp_path, marking, permissions, reverse):
    map_ = _parse_lanes(tmp_path, marking, reverse)
    line = map_.roadlines[12]
    assert line.lane_change == permissions
    if "lane_change:left" in marking:
        assert line.custom_tags["lane_change"] == permissions
    for lane in map_.lanes.values():
        assert lane.custom_tags.get("reversed_roadline_ids", []) == ([12] if reverse else [])
    right, left = permissions[::-1] if reverse else permissions
    query = SemanticMapQuery(map_)
    assert query.get_lane_change_permission(21, "right") is right
    assert query.get_lane_change_permission(22, "left") is left
    graph = GraphBuilder(participant="car").build(map_)
    i, j = graph.lane_id_to_index[21], graph.lane_id_to_index[22]
    assert ((i, j) in graph.edge_relations) is right
    assert ((j, i) in graph.edge_relations) is left


def test_lane_participants_and_access_tags(tmp_path):
    raw = {"participant:vehicle": "no", "vehicle": "no", "bicycle": "yes", "access": "private"}
    lane_tags = {"inferred_participants": "vehicle, bicycle; pedestrian", **raw}
    lane = _parse_lanes(tmp_path, {}, lane_tags=lane_tags).lanes[21]
    assert lane.inferred_participants == ["vehicle", "bicycle", "pedestrian"]
    assert lane.custom_tags == raw


@pytest.mark.parametrize(
    "tags, permitted",
    [
        ({"participant:vehicle:bus": "yes", "inferred_participants": "car"}, {"bus"}),
        ({"participant:vehicle": "yes", "participant:vehicle:car": "no"}, {"bus"}),
        ({"access": "no", "bicycle": "yes"}, {"bicycle"}),
        ({"inferred_participants": "bus;pedestrian"}, {"bus", "pedestrian"}),
        ({"inferred_participants": ""}, set()),
    ],
)
def test_explicit_access_overrides_inferred_participants_and_subtype(tmp_path, tags, permitted):
    map_ = _parse_lanes(tmp_path, {}, lane_tags={"subtype": "road", **tags})
    query = SemanticMapQuery(map_)
    users = ("car", "bus", "pedestrian", "bicycle")

    assert {user for user in users if query.can_pass(21, user)} == permitted
