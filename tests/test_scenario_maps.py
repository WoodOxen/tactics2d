# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Local-map regressions for native parser semantics and indexed extraction."""

import gzip
import json
from pathlib import Path

import pytest
from shapely.geometry import GeometryCollection, LineString, Point, box

from tactics2d.map.element import Junction, Lane, Map, Regulatory, RoadLine
from tactics2d.map.element.lane import link_lanes
from tactics2d.map.extraction.topology import Movements
from tactics2d.map.parser import NetXMLParser, OSMParser, XODRParser
from tactics2d.map.query import SemanticMapQuery
from tactics2d.map.writer.sumo_writer import SumoWriter
from tactics2d.participant.element import Vehicle
from tactics2d.participant.trajectory import State, Trajectory
from tactics2d.routing.graph_builder import GraphBuilder
from tactics2d.scenario import MapFilter, Scenario, ScenarioBuilder

pytestmark = pytest.mark.map_parser
CASES = Path(__file__).parent / "cases"


def builder(source):
    trajectory = Trajectory("AV", fps=10)
    for t in range(0, 400, 100):
        trajectory.add_state(State(t, x=1, y=0))
    return ScenarioBuilder({"AV": Vehicle("AV", trajectory=trajectory)}, source)


def roundtrip(source, region, tmp_path):
    scene = builder(source).build(
        start_time_ms=0, duration_s=0.2, fps=10, region=region, ego_id="AV"
    )
    path = tmp_path / "local.tactics"
    scene.save(path)
    return Scenario.load(path).map_


@pytest.mark.parametrize("suffix", [".tactics", ".pt"])
@pytest.mark.parametrize("mode", ["select", "clip"])
def test_local_access_and_stops_survive_roundtrip(tmp_path, suffix, mode):
    if suffix == ".pt":
        pytest.importorskip("torch")
    source = Map()
    for key, x0, x1, subtype in (
        (1, 0, 10, "road"),
        (2, 10, 60, "lane_connector"),
        (3, 60, 70, "bicycle_lane"),
    ):
        source.add_lane(
            Lane(
                key,
                LineString([(x0, 1), (x1, 1)]),
                LineString([(x0, -1), (x1, -1)]),
                subtype=subtype,
            )
        )
    link_lanes(source.lanes[1], source.lanes[2])
    link_lanes(source.lanes[2], source.lanes[3])
    source.add_regulatory(
        Regulatory("sign", subtype="stop_sign", position=Point(57, 0), ways={2: "refers"})
    )
    scene = builder(source).build(
        start_time_ms=0,
        duration_s=0.2,
        fps=10,
        region=box(-1, -2, 55, 2),
        map_filter=MapFilter(mode=mode),
    )
    path = tmp_path / ("connector" + suffix)
    scene.save(path)
    restored = Scenario.load(path)
    assert restored.external_links[2]["successors"] == {3}
    query = SemanticMapQuery(restored.map_)
    assert not query.can_pass(2, "car")
    assert query.can_pass(2, "bicycle")
    stop = query.get_stop_line_geometry(2)
    if mode == "clip":
        assert stop is None
    else:
        assert stop.centroid.x == pytest.approx(57)


@pytest.mark.parametrize("roi", [None, box(0, -1, 3, 1)])
def test_centerline_only_roundtrip(tmp_path, roi):
    source = Map()
    source.add_lane(Lane("line", centerline=LineString([(0, 0), (50, 0)])))
    local = roundtrip(source, roi, tmp_path)
    assert local.match_lane(1, 0, 0) == "line"
    assert local.boundary == pytest.approx((0, 50, 0, 0))


def test_reverse_native_contact_and_repeated_section_numbers():
    source = XODRParser().parse(str(CASES / "XodrSamples/FourWaySignal.xodr"))
    connection = next(
        c
        for j in source.junctions.values()
        for c in j.connections.values()
        if c.incoming_road == "1" and c.connecting_road == "58"
    )
    lanes = {
        (t["xodr_road_id"], t["xodr_section_index"], t["xodr_lane_id"]): lane
        for lane in source.lanes.values()
        for t in [lane.custom_tags]
    }
    connector = lanes["58", 0, 1]
    incoming = next(l for l in source.lanes.values() if l.id_ in connector.successors)
    interior = next(l for l in source.lanes.values() if l.id_ in incoming.successors)
    assert incoming.custom_tags["xodr_lane_id"] == interior.custom_tags["xodr_lane_id"] == -2
    assert incoming.custom_tags["xodr_section_index"] != interior.custom_tags["xodr_section_index"]
    cuts = {(incoming.id_, "end"), (connector.id_, "start")}
    movement = Movements({l.id_: l for l in (connector, incoming)}, cuts)
    assert movement.junction(connection).lane_links == [("-2", "1")]
    severed = Movements(movement.lanes, cuts | {(connector.id_, "end")})
    assert severed.junction(connection) is None
    other = Movements({l.id_: l for l in (connector, interior)})
    assert other.junction(connection) is None


def test_junction_membership_survives_partial_approach(tmp_path):
    source = XODRParser().parse(str(CASES / "XodrSamples/T_Intersection.xodr"))
    roi = Point(20.21, 26.48).buffer(15)
    result = roundtrip(source, roi, tmp_path)
    original = SemanticMapQuery(source)
    local = SemanticMapQuery(result)
    inside = [key for key in result.lanes if original.get_junction_by_lane(key)]
    assert inside
    for key in inside:
        junction = local.get_junction_by_lane(key)
        assert junction.id_ == original.get_junction_by_lane(key).id_
        assert set(junction.custom_tags["lane_ids"]) <= result.lanes.keys()


def test_sumo_via_requires_all_three_lanes(tmp_path):
    path = tmp_path / "junction.net.xml"
    path.write_text(
        """<net>
    <edge id="in" to="j"><lane id="start" index="0" shape="0,0 10,0"/></edge>
    <edge id=":j" function="internal" from="j"><lane id="middle" index="0" shape="10,0 20,0"/></edge>
    <edge id="out" from="j"><lane id="end" index="0" shape="20,0 30,0"/></edge>
    <junction id="j" type="priority" x="10" y="0"/>
    <connection from="in" to="out" fromLane="0" toLane="0" via="middle" dir="s"/>
    </net>"""
    )
    source = NetXMLParser().parse(str(path))
    result = roundtrip(source, box(-1, -5, 31, 5), tmp_path)
    junction = next(iter(result.junctions.values()))
    assert len(junction.connections) == 1
    assert next(iter(junction.connections.values())).custom_tags["via"] == "middle"
    without_via = box(-1, -5, 9, 5).union(box(21, -5, 31, 5))
    part, _ = MapFilter().extract(source, without_via)
    assert len(part.lanes) == 2
    assert not any(j.connections for j in part.junctions.values())


def test_nuplan_spatial_features_and_referenced_signals(tmp_path):
    source = Map()
    polygon = box(0, -1, 5, 1)
    source.add_junction(Junction("j", custom_tags={"shape": list(polygon.exterior.coords)}))
    for key, x in [("light", 1), ("linked", 10), ("outside", 11)]:
        source.add_regulatory(Regulatory(key, subtype="traffic_light", position=Point(x, 0)))
    source.add_regulatory(
        Regulatory(
            "stop",
            subtype="stop_line",
            position=Point(4, 0),
            custom_tags={"geometry": polygon, "traffic_light_ids": ["linked"]},
        )
    )
    result = roundtrip(source, box(0.5, -0.5, 1.5, 0.5), tmp_path)
    assert SemanticMapQuery(result).get_junction_area("j").equals(polygon)
    assert set(result.regulations) == {"light", "linked", "stop"}
    assert result.regulations["stop"].custom_tags["traffic_light_ids"] == ["linked"]


def test_batch_uses_index_and_preserves_source_order(monkeypatch):
    source = Map()
    for key in [9, 3, *range(20, 120)]:
        y = key if key >= 20 else 0
        source.add_lane(
            Lane(key, LineString([(0, y + 1), (10, y + 1)]), LineString([(0, y - 1), (10, y - 1)]))
        )
    from tactics2d.map.extraction import selection

    seen = []
    original = selection.lane_shape

    def count(lane):
        seen.append(lane.id_)
        return original(lane)

    monkeypatch.setattr(selection, "lane_shape", count)
    scenes = list(builder(source).windows(duration_s=0.2, fps=10, region=box(1, -1, 3, 1)))
    assert [list(s.map_.lanes) for s in scenes] == [[9, 3], [9, 3]]
    assert set(seen) == {9, 3}
    assert scenes[0].map_.lanes[9] is not scenes[1].map_.lanes[9]


def test_custom_map_filter_does_not_require_spatial_index(monkeypatch):
    source = Map()

    class FullMap:
        def extract(self, map_, region, interval):
            return map_.extract(time_range=interval)

    def unused(*args):
        pytest.fail("A custom map filter needs no default index")

    monkeypatch.setattr(source, "query_bbox", unused)
    scenes = builder(source).windows(
        duration_s=0.2, fps=10, region=box(0, -1, 2, 1), map_filter=FullMap()
    )
    assert [scene.num_frames for scene in scenes] == [2, 2]


def test_mixed_geometry_is_not_a_polygonal_region():
    region = GeometryCollection([box(0, -1, 2, 1), Point(5, 0)])
    with pytest.raises(ValueError, match="polygonal"):
        Map().extract(region)


def test_indexed_export_validates_each_sample_once(tmp_path, monkeypatch):
    source = Map()
    source.add_regulatory(Regulatory("light", subtype="traffic_light", position=Point(1, 0)))
    calls = []
    validate = Scenario.validate

    def record(scene):
        calls.append(scene.time_range)
        return validate(scene)

    monkeypatch.setattr(Scenario, "validate", record)
    batch = builder(source)
    batch.export(tmp_path, duration_s=0.2, fps=10, workers=2, region=box(0, -1, 2, 1))
    assert sorted(calls) == [(0, 200), (200, 400)]
    batch.build(start_time_ms=0, duration_s=0.2, fps=10)
    assert calls[2:] == [(0, 200)]
    assert "light" in Scenario.load(tmp_path / "scene_0.tactics").map_.regulations


def test_unregistered_lane_contains_roi(tmp_path):
    source = Map()
    source.lanes[7] = Lane(7, LineString([(0, 2), (10, 2)]), LineString([(0, -2), (10, -2)]))
    result = roundtrip(source, box(0.5, -0.5, 1.5, 0.5), tmp_path)
    assert result.lanes[7].geometry.equals(source.lanes[7].geometry)
    assert 7 not in source.ids


@pytest.mark.parametrize("reverse", [False, True])
def test_clipped_lateral_links_follow_retained_divider(reverse):
    source = Map()
    first = Lane(1, LineString([(0, 2), (10, 2)]), LineString([(0, 0), (10, 0)]))
    outer = LineString([(5, 4), (15, 4)])
    # Allow roundoff between independently sampled boundaries (metres).
    divider = LineString([(5, 2 + 1e-10), (15, 2 + 1e-10)])
    second = Lane(2, divider.reverse(), outer.reverse()) if reverse else Lane(2, outer, divider)
    first.left_neighbors.add(2)
    relation = "left_neighbors" if reverse else "right_neighbors"
    getattr(second, relation).add(1)
    source.add_lane(first)
    source.add_lane(second)

    disjoint = box(0, -1, 4, 5).union(box(11, -1, 15, 5))
    clipped, external = MapFilter(mode="clip").extract(source, disjoint)
    assert set(clipped.lanes) == {1, 2}
    assert not SemanticMapQuery(clipped).get_passable_neighbors(1, "left")
    assert not GraphBuilder(include_neighbors=True).build(clipped).edge_relations
    assert external == {1: {"left_neighbors": {2}}, 2: {relation: {1}}}

    for local, links in (
        MapFilter(mode="clip").extract(source, box(6, -1, 9, 5)),
        MapFilter().extract(source, disjoint),
    ):
        assert local.lanes[1].left_neighbors == {2}
        assert getattr(local.lanes[2], relation) == {1}
        assert not links
    assert first.left_neighbors == {2}
    assert getattr(second, relation) == {1}


def test_clipped_lateral_point_contact_is_not_passable():
    source = Map()
    first = Lane(1, LineString([(0, 2), (10, 2)]), LineString([(0, 0), (10, 0)]))
    second = Lane(2, LineString([(10, 4), (20, 4)]), LineString([(10, 2), (20, 2)]))
    first.left_neighbors.add(2)
    second.right_neighbors.add(1)
    source.add_lane(first)
    source.add_lane(second)
    local, links = MapFilter(mode="clip").extract(source, box(2, -1, 21, 5))
    assert not local.lanes[1].left_neighbors
    assert not local.lanes[2].right_neighbors
    assert links == {1: {"left_neighbors": {2}}, 2: {"right_neighbors": {1}}}


def test_sumo_multistage_turn_requires_every_internal_lane(tmp_path):
    source = NetXMLParser().parse(str(CASES / "NetXMLSamples/lefthand.net.xml"))
    # EC_1 -> :C_8_0 -> :C_22_0 -> CN_1. Omit just the second internal stage.
    roi = box(125, 98, 126, 99).union(box(107, 98, 108, 99)).union(box(98, 125, 99, 126))
    partial = roundtrip(source, roi, tmp_path)
    lanes = {lane.custom_tags["sumo_id"]: lane for lane in partial.lanes.values()}
    assert {"EC_1", ":C_8_0", "CN_1"} <= lanes.keys()
    assert ":C_22_0" not in lanes
    assert not lanes[":C_8_0"].successors
    turn = "./connection[@from='EC'][@fromLane='1'][@to='CN'][@toLane='1']"
    assert SumoWriter().build(partial).find(turn) is None

    complete = roundtrip(source, roi.union(box(100, 101, 102, 103)), tmp_path)
    assert SumoWriter().build(complete).find(turn) is not None
    assert SumoWriter().build(source).find(turn) is not None


def test_sumo_validation_rejects_broken_internal_path():
    source = NetXMLParser().parse(str(CASES / "NetXMLSamples/lefthand.net.xml"))
    scene = builder(source).build(start_time_ms=0, duration_s=0.2, fps=10)
    lanes = {lane.custom_tags["sumo_id"]: lane for lane in scene.map_.lanes.values()}
    second = lanes[":C_22_0"]
    second.successors = {lanes[":C_8_0"].id_}
    with pytest.raises(ValueError, match="SUMO.*:C_8_0"):
        scene.validate()


@pytest.mark.parametrize("suffix", [".tactics", ".pt"])
@pytest.mark.parametrize("signal_only", [False, True])
def test_explicit_map_boundary_roundtrip(tmp_path, suffix, signal_only):
    if suffix == ".pt":
        pytest.importorskip("torch")
    source = Map()
    source.add_regulatory(Regulatory("light", subtype="traffic_light", position=Point(1, 0)))
    if not signal_only:
        source.add_lane(Lane(1, LineString([(5, 1), (10, 1)]), LineString([(5, -1), (10, -1)])))
    bounds = (-50.25, 50.5, -20, 20)
    source.set_boundary(bounds)
    scene = builder(source).build(start_time_ms=0, duration_s=0.2, fps=10)
    path = tmp_path / ("bounds" + suffix)
    assert scene.save(path) == []
    restored = Scenario.load(path)
    assert restored.map_.boundary == pytest.approx(bounds)
    assert restored.validate() == scene.validate()
    assert source.boundary == bounds


def test_legacy_map_without_boundary_uses_geometry(tmp_path):
    source = Map()
    source.add_lane(Lane(1, LineString([(0, 1), (10, 1)]), LineString([(0, -1), (10, -1)])))
    path = tmp_path / "legacy.tactics"
    builder(source).build(start_time_ms=0, duration_s=0.2, fps=10).save(path)
    with gzip.open(path, "rt") as stream:
        record = json.load(stream)
    record.pop("map_boundary")
    with gzip.open(path, "wt") as stream:
        json.dump(record, stream)
    assert Scenario.load(path).map_.boundary == pytest.approx((0, 10, -1, 1))


def test_sumo_internal_path_blocks_cuts_and_ordinary_road_detours():
    source = NetXMLParser().parse(str(CASES / "NetXMLSamples/lefthand.net.xml"))
    tags = next(
        c.custom_tags
        for j in source.junctions.values()
        for c in j.connections.values()
        if c.custom_tags["via"] == ":C_8_0"
    )
    lanes = {lane.custom_tags["sumo_id"]: lane for lane in source.lanes.values()}
    second = lanes[":C_22_0"]
    assert Movements(source.lanes).has_sumo(tags)
    for end in ("start", "end"):
        assert not Movements(source.lanes, {(second.id_, end)}).has_sumo(tags)
    second.custom_tags["is_internal"] = False
    assert not Movements(source.lanes).has_sumo(tags)


@pytest.mark.parametrize("bounds", [(1, 0, 0, 1), (0, 1, 2), (0, 1, 0, float("inf"))])
def test_invalid_stored_map_boundary_is_rejected(tmp_path, bounds):
    path = tmp_path / "invalid.tactics"
    builder(Map()).build(start_time_ms=0, duration_s=0.2, fps=10).save(path)
    with gzip.open(path, "rt") as stream:
        record = json.load(stream)
    record["map_boundary"] = bounds
    with gzip.open(path, "wt") as stream:
        json.dump(record, stream)
    with pytest.raises(ValueError, match="Invalid map boundary"):
        Scenario.load(path)


@pytest.mark.parametrize("suffix", [".tactics", ".pt"])
def test_clipped_sumo_curve_keeps_native_lane_changes(tmp_path, suffix):
    if suffix == ".pt":
        pytest.importorskip("torch")
    path = tmp_path / "curve.net.xml"
    path.write_text(
        """<net><edge id="a">
        <lane id="a_0" index="0" width="3.2" shape="0,0 10,1 20,0"/>
        <lane id="a_1" index="1" width="3.2" shape="0,3.2 10,4.2 20,3.2"/>
        </edge></net>"""
    )
    source = NetXMLParser().parse(str(path))
    first, second = source.lanes.values()
    assert first.left_neighbors == {second.id_}
    assert first.left_side.intersection(second.right_side).length == 0
    scene = builder(source).build(
        start_time_ms=0,
        duration_s=0.2,
        fps=10,
        ego_id="AV",
        region=box(3, -8, 17, 9),
        map_filter=MapFilter(mode="clip"),
    )
    sample = tmp_path / ("curve" + suffix)
    scene.save(sample)
    restored = Scenario.load(sample)
    query = SemanticMapQuery(restored.map_)
    assert query.get_passable_neighbors(first.id_, "left") == {second.id_}
    assert query.get_passable_neighbors(second.id_, "right") == {first.id_}
    assert not restored.external_links
    graph = GraphBuilder(include_neighbors=True).build(restored.map_)
    assert graph.edge_relations == {(0, 1): "neighbor", (1, 0): "neighbor"}


@pytest.mark.parametrize(
    "start, gap, edge", [(10, 0.01, "a"), (10.01, 0.01, "a"), (5, 0.5, "a"), (5, 0.01, "b")]
)
def test_approximate_dividers_need_overlap_on_the_same_edge(start, gap, edge):
    source = Map()
    first = Lane(
        1,
        LineString([(0, 2), (10, 2)]),
        LineString([(0, 0), (10, 0)]),
        custom_tags={"sumo_edge_id": "a", "sumo_lane_index": 0, "sumo_id": "a_0"},
    )
    second = Lane(
        2,
        LineString([(start, 4), (20, 4)]),
        LineString([(start, 2 + gap), (20, 2 + gap)]),
        custom_tags={"sumo_edge_id": edge, "sumo_lane_index": 1, "sumo_id": f"{edge}_1"},
    )
    first.left_neighbors.add(2)
    second.right_neighbors.add(1)
    source.add_lane(first)
    source.add_lane(second)
    local, links = MapFilter(mode="clip").extract(source, box(2, -1, 19, 5))
    assert not local.lanes[1].left_neighbors
    assert not local.lanes[2].right_neighbors
    assert links == {1: {"left_neighbors": {2}}, 2: {"right_neighbors": {1}}}


@pytest.mark.parametrize("mode", ["select", "clip"])
def test_independent_osm_stop_line_keeps_rule_after_reload(tmp_path, mode):
    path = tmp_path / "sign.osm"
    path.write_text(
        """<osm version="0.6">
        <node id="1" lon="0" lat="0"/>
        <node id="2" lon="0" lat="0.0001"/>
        <way id="3"><nd ref="1"/><nd ref="2"/><tag k="type" v="stop_line"/></way>
        <relation id="4">
            <member type="way" ref="3" role="ref_line"/>
            <tag k="type" v="regulatory_element"/><tag k="subtype" v="stop_sign"/>
        </relation></osm>"""
    )
    source = OSMParser(lanelet2=True).parse(str(path))
    assert source.regulations[4].ways == {3: "ref_line"}
    scene = builder(source).build(
        start_time_ms=0,
        duration_s=0.2,
        fps=10,
        ego_id="AV",
        region=box(-1, 2, 1, 8),
        map_filter=MapFilter(mode=mode),
    )
    sample = tmp_path / "stop.tactics"
    scene.save(sample)
    local = Scenario.load(sample).map_
    assert set(local.roadlines) == {3}
    assert local.regulations[4].ways == {3: "ref_line"}
    assert local.regulations[4].is_stop_sign()
    expected = 6 if mode == "clip" else source.roadlines[3].geometry.length
    assert local.roadlines[3].geometry.length == pytest.approx(expected)
    assert source.roadlines[3].geometry.length > 10


@pytest.mark.parametrize("mode", ["select", "clip"])
def test_rule_discovery_uses_retained_lines_only(mode):
    source = Map()
    for key, points in {
        "inside": [(1, -1), (1, 3)],
        "outside": [(5, -1), (5, 3)],
        "touch": [(2, 1), (3, 1)],
        "miss": [(-1, 1), (-1, 3), (1, 3)],
    }.items():
        source.add_roadline(RoadLine(key, LineString(points)))
    source.add_regulatory(
        Regulatory("stop", subtype="stop_sign", ways={"inside": "ref_line", "outside": "refers"})
    )
    for key in ("touch", "miss"):
        source.add_regulatory(
            Regulatory(key + "_rule", subtype="stop_sign", ways={key: "ref_line"})
        )

    local, _ = MapFilter(mode=mode).extract(source, box(0, 0, 2, 2))
    if mode == "select":
        assert set(local.roadlines) == {"inside", "outside", "touch"}
        assert set(local.regulations) == {"stop", "touch_rule"}
        assert local.regulations["stop"].ways == source.regulations["stop"].ways
    else:
        assert set(local.roadlines) == {"inside"}
        assert not local.regulations
    assert "outside" in source.regulations["stop"].ways
