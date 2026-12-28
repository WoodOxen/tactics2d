# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for map extraction independent of scenario construction."""

from pathlib import Path
from xml.etree import ElementTree

import pytest
from shapely.geometry import LineString, Point, box

from tactics2d.map.element import Lane, Map, Regulatory
from tactics2d.map.element.lane import link_lanes
from tactics2d.map.extraction import MapFilter, MapIndex, validate_map
from tactics2d.map.parser import NetXMLParser, OSMParser, XODRParser
from tactics2d.map.query import SemanticMapQuery
from tactics2d.routing import Router

pytestmark = pytest.mark.map_parser


def straight(key, x0, x1, subtype="road", **kwargs):
    return Lane(
        key,
        LineString([(x0, 1), (x1, 1)]),
        LineString([(x0, -1), (x1, -1)]),
        subtype=subtype,
        **kwargs,
    )


def test_local_rule_preserves_member_metadata():
    source = Map()
    source.add_lane(straight(1, 0, 10))
    source.add_lane(straight(2, 10, 20))
    ways = {1: "refers", 2: "refers"}
    source.add_regulatory(
        Regulatory("stop", ways=ways, subtype="stop_sign", custom_tags={"source_ways": ways})
    )
    local, _ = source.extract(box(1, -2, 9, 2))
    rule = local.regulations["stop"]
    assert rule.ways == {1: "refers"}
    assert rule.custom_tags["source_ways"] == ways == {1: "refers", 2: "refers"}


@pytest.mark.parametrize("mode", ["select", "clip"])
@pytest.mark.parametrize("tags", [{}, {"participant:car": "yes"}, {"access": "no"}])
def test_connector_access(mode, tags):
    source = Map()
    source.add_lane(straight(1, 0, 10))
    source.add_lane(straight(2, 10, 60, "lane_connector", custom_tags=tags))
    source.add_lane(straight(3, 60, 70, "bicycle_lane"))
    link_lanes(source.lanes[1], source.lanes[2])
    link_lanes(source.lanes[2], source.lanes[3])
    selected, external = source.extract(box(-1, -2, 55, 2), mode=mode)
    isolated, _ = selected.extract(box(20, -2, 30, 2), mode=mode)
    outgoing, _ = source.extract(box(20, -2, 75, 2), mode=mode)
    assert external == {2: {"successors": {3}}}
    assert set(isolated.lanes) == {2}
    for participant in ("car", "bus", "emergency", "bicycle", "pedestrian"):
        expected = SemanticMapQuery(source).can_pass(2, participant)
        for local in (selected, isolated, outgoing):
            assert SemanticMapQuery(local).can_pass(2, participant) == expected
    assert source.lanes[2].inferred_participants is None
    if not tags:
        assert Router(participant="car").plan(selected, (5, 0), (50, 0)).is_empty
        assert Router(participant="bicycle").plan(selected, (5, 0), (50, 0)).lane_ids == [1, 2]


@pytest.mark.parametrize("stop", [5, 10, 19, 20, 30])
@pytest.mark.parametrize("subtype", ["traffic_light", "stop_sign"])
def test_stop_position(stop, subtype):
    source = Map()
    source.add_lane(straight("A", 0, 50, regulatory_ids={"sign"}))
    tags = {"lane_id": "A", "lane_ids": ["A"]}
    position = Point(stop, 0)
    if subtype == "traffic_light":
        # A visible pole and its active stop point can lie on different sides of a cut.
        position = Point(30 if 10 <= stop <= 20 else 19, 0)
        tags["states"] = [{"time_ms": 0, "stop_point": (stop, 0), "state": "stop"}]
    source.add_regulatory(
        Regulatory(
            "sign", subtype=subtype, position=position, ways={"A": "refers"}, custom_tags=tags
        )
    )
    local, _ = source.extract(box(10, -2, 20, 2), mode="clip")
    assert not validate_map(local)
    line = SemanticMapQuery(local).get_stop_line_geometry("A")
    if 10 <= stop <= 20:
        assert line.centroid.x == pytest.approx(stop)
        assert local.lanes["A"].regulatory_ids == {"sign"}
    else:
        assert line is None
        assert not local.lanes["A"].regulatory_ids
        assert all(not rule.applies_to_lane("A") for rule in local.regulations.values())
    assert SemanticMapQuery(source).get_stop_line_geometry("A").centroid.x == pytest.approx(stop)
    assert source.lanes["A"].regulatory_ids == {"sign"}


def test_moving_stop_crosses_cut_only_outside_time_window():
    source = Map()
    source.add_lane(straight("A", 0, 50))
    states = [{"time_ms": t, "stop_point": (x, 0)} for t, x in [(0, 19), (100, 30)]]
    source.add_regulatory(
        Regulatory("light", subtype="traffic_light", custom_tags={"lane_id": "A", "states": states})
    )
    roi = box(-1, -2, 20, 2)
    with pytest.raises(ValueError, match="Stop changes"):
        source.extract(roi, mode="clip")
    with pytest.raises(ValueError, match="Inverted"):
        source.extract(roi, time_range=(100, 0))
    local, _ = source.extract(roi, mode="clip", time_range=(0, 100))
    assert SemanticMapQuery(local).get_stop_line_geometry("A").centroid.x == pytest.approx(19)
    assert len(states) == 2


@pytest.mark.parametrize("mode", ["select", "clip"])
@pytest.mark.parametrize("lanelet2", [True, False])
def test_regulations_follow_osm_members(tmp_path, lanelet2, mode):
    if lanelet2:
        members = """
        <member type="way" ref="11" role="ref_line"/><member type="way" ref="12" role="refers"/>
        <tag k="type" v="regulatory_element"/><tag k="subtype" v="traffic_light"/>"""
    else:
        members = """
        <member type="way" ref="11" role="from"/><member type="way" ref="12" role="to"/>
        <member type="node" ref="2" role="via"/>
        <tag k="type" v="restriction"/><tag k="restriction" v="no_left_turn"/>"""
    path = tmp_path / "turn.osm"
    path.write_text(
        f"""<osm version="0.6">
        <node id="1" lat="0" lon="0"/><node id="2" lat="0" lon="0.0001"/>
        <node id="3" lat="0.0001" lon="0.0001"/>
        <way id="11"><nd ref="1"/><nd ref="2"/><tag k="highway" v="residential"/></way>
        <way id="12"><nd ref="2"/><nd ref="3"/><tag k="highway" v="residential"/></way>
        <relation id="20">{members}</relation></osm>""",
        encoding="utf-8",
    )
    source = OSMParser(lanelet2=lanelet2).parse(str(path))
    local, _ = source.extract(box(-2, -2, 14, 14), mode=mode)
    assert not validate_map(local)
    assert local.nodes.keys() == source.nodes.keys()
    assert local.roadlines.keys() == source.roadlines.keys()
    assert set(local.regulations) == {20}
    assert local.regulations[20].custom_tags == source.regulations[20].custom_tags
    assert local.regulations[20].ways == source.regulations[20].ways
    bounds = source.boundary
    tight, _ = source.extract(box(bounds[0], bounds[2], bounds[1], bounds[3]), mode=mode)
    assert 20 in tight.regulations
    assert not validate_map(tight)
    if not lanelet2:
        part, _ = source.extract(box(-1, -1, 5, 1), mode=mode)
        assert 11 in part.roadlines and 12 not in part.roadlines
        assert not part.regulations
        assert not validate_map(part)
    elif mode == "clip":
        region = box(-1, -1, 5, 1)
        part, _ = source.extract(region, mode=mode)
        assert set(part.roadlines) == {11}
        assert not part.regulations
        assert not validate_map(part)
        source.add_lane(straight("local", 0, 4, regulatory_ids={20}))
        with pytest.raises(ValueError, match="Rule 20.*12.*select"):
            source.extract(region, mode=mode)
        selected, _ = source.extract(region)
        assert set(selected.regulations[20].ways) == {11, 12}
        assert not validate_map(selected)


def test_index_uses_local_queries_and_includes_unregistered_lanes(monkeypatch):
    source = Map()
    source.add_lane(straight(1, 0, 10))
    # Some generators populate the lane dictionary without building the native index.
    source.lanes[2] = straight(2, 10, 20)
    queries = []
    query = source.query_bbox

    def record(bounds):
        queries.append(bounds)
        return query(bounds)

    monkeypatch.setattr(source, "query_bbox", record)
    index = MapIndex(source)
    for x, expected in ((2, 1), (12, 2)):
        local, _ = MapFilter().extract(source, box(x, -0.5, x + 1, 0.5), index=index)
        assert list(local.lanes) == [expected]
    assert queries == [(2, 3, -0.5, 0.5), (12, 13, -0.5, 0.5)]


def test_centerline_only_updates_refresh_spatial_queries():
    source = Map()
    lane = Lane("line", centerline=LineString([(0, 0), (50, 0)]))
    with source.batch_load():
        source.add_lane(lane)
        source.add_lane(
            Lane("other", LineString([(0, 23), (50, 23)]), LineString([(0, 21), (50, 21)]))
        )
    assert source.boundary == (0, 50, 0, 23)
    assert source.query_point((10, 0)) == ["line"]

    lane.set_centerline(LineString([(0, 20), (50, 20)]))
    assert source.find_lane_at_pose(10, 20, 0) == ("line", 10.0)
    assert source.match_lane(10, 20, 0) == "line"
    assert source.query_bbox((8, 12, -1, 1)) == []
    assert source.boundary == (0, 50, 20, 23)
    region = box(8, 19, 12, 20.5)
    assert set(source.extract(region)[0].lanes) == {"line"}

    lane.set_centerline(None)
    assert source.boundary == (0, 50, 21, 23)
    assert not source.query_bbox((8, 12, 19, 20.5))
    assert not source.extract(region)[0].lanes
    lane.set_centerline(LineString([(0, 20), (50, 20)]))
    assert source.query_bbox((8, 12, 19, 20.5)) == ["line"]


def test_shared_lane_updates_each_map_and_survives_a_batch_clear():
    first, second = Map(), Map()
    lane = Lane("shared", centerline=LineString([(0, 0), (10, 0)]))
    first.add_lane(lane)
    assert first.query_bbox((0, 2, -1, 1)) == ["shared"]
    with second.batch_load():
        second.add_lane(lane)
        lane.set_centerline(None)
    for source in (first, second):
        assert not source.query_bbox((0, 2, -1, 1))
        assert source.boundary == (0, 0, 0, 0)
    lane.set_centerline(LineString([(0, 2), (10, 2)]))
    for source in (second, first):
        assert source.query_bbox((0, 2, 1, 3)) == ["shared"]
        assert source.boundary == (0, 10, 2, 2)


def test_centerline_only_lane_remains_matchable():
    source = Map()
    with source.batch_load():
        source.add_lane(Lane("other", LineString([(0, 3), (50, 3)]), LineString([(0, 1), (50, 1)])))
        source.add_lane(Lane("line", centerline=LineString([(0, 0), (50, 0)])))
    region = box(8, -0.5, 12, 0.5)
    assert source.query_bbox((8, 12, -0.5, 0.5)) == ["line"]
    index = MapIndex(source)
    for roi in (None, region, box(8, -1, 12, 4)):
        local, _ = MapFilter().extract(source, roi, index=index)
        assert not validate_map(local)
        assert local.match_lane(10, 0, 0) == "line"
    with pytest.raises(ValueError, match="source map"):
        MapFilter().extract(Map(), region, index=index)
    with pytest.raises(ValueError, match="no paired sides"):
        source.extract(region, mode="clip")


@pytest.mark.parametrize(
    "offset,start,connected",
    [(3.2, 0, True), (3.201, 0, True), (4.0, 0, False), (3.2, 20, False), (3.201, 20.001, False)],
)
def test_sumo_neighbor_requires_common_travel_interval(tmp_path, offset, start, connected):
    path = tmp_path / "pair.net.xml"
    path.write_text(
        f"""<net><edge id="x">
        <lane id="x_0" index="0" width="3.2" shape="0,0 20,0"/>
        <lane id="x_1" index="1" width="3.2" shape="{start},{offset} {start + 20},{offset}"/>
        </edge></net>"""
    )
    source = NetXMLParser().parse(str(path))
    first, second = source.lanes
    assert second in source.lanes[first].left_neighbors
    local, links = source.extract(box(2, -3, start + 18, 6), mode="clip")
    assert bool(local.lanes[first].left_neighbors) == connected
    assert bool(local.lanes[second].right_neighbors) == connected
    assert bool(links) != connected
    if start == 0:
        route = Router().plan(local, (4, 0), (16, offset))
        assert route.lane_ids == ([first, second] if connected else [])


def test_empty_segment_tables_allow_clipping():
    source = Map()
    tags = {"boundary_segments": {"left": [], "right": []}, "access_segments": []}
    source.add_lane(straight(1, 0, 20, custom_tags=tags))
    roi = box(1, -5, 18, 5)
    clipped, _ = source.extract(roi, mode="clip")
    assert clipped.lanes[1].centerline().length == pytest.approx(17)
    assert not validate_map(clipped)
    tags["boundary_segments"]["left"].append({"start_index": 0, "end_index": 1})
    with pytest.raises(ValueError, match="segmented"):
        source.extract(roi, mode="clip")


def test_missing_source_lines_are_diagnostic_only():
    source = Map()
    source.add_lane(straight(1, 0, 20, custom_tags={"missing_line_ids": {"left": ["099"]}}))
    assert "099" in validate_map(source)[0]
    source.lanes[1].line_ids = {"left": ["099"]}
    with pytest.raises(ValueError, match="missing map IDs"):
        validate_map(source)


def test_xodr_unresolved_links_are_traceable_but_not_traversable():
    path = Path(__file__).parent / "cases" / "XodrSamples" / "T_Intersection.xodr"
    source = XODRParser().parse(str(path))
    xml = ElementTree.parse(path)
    declarations = {
        (
            c.get("incomingRoad"),
            p.get("from"),
            c.get("connectingRoad"),
            p.get("to"),
            c.get("contactPoint"),
        )
        for c in xml.findall("junction/connection")
        for p in c.findall("laneLink")
    }
    x0, x1, y0, y1 = source.boundary
    roi = box(x0 - 5, y0 - 5, x1 + 5, y1 + 5)
    for local in (
        source,
        source.extract()[0],
        source.extract(roi)[0],
        source.extract(roi, mode="clip")[0],
    ):
        unresolved = {
            pair
            for j in local.junctions.values()
            for pair in j.custom_tags.get("unresolved_lane_links", ())
        }
        active = {
            (c.incoming_road, a, c.connecting_road, b, c.contact_point)
            for j in local.junctions.values()
            for c in j.connections.values()
            for a, b in c.lane_links
        }
        assert unresolved and active and not unresolved & active
        assert unresolved | active == declarations
        assert any("unresolved" in warning for warning in validate_map(local))
