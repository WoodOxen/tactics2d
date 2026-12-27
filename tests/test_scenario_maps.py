# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Local-map regressions for native parser semantics and indexed extraction."""

from pathlib import Path

import pytest
from shapely.geometry import LineString, Point, box

from tactics2d.map.element import Junction, Lane, Map, Regulatory
from tactics2d.map.parser import NetXMLParser, XODRParser
from tactics2d.map.query import SemanticMapQuery
from tactics2d.participant.element import Vehicle
from tactics2d.participant.trajectory import State, Trajectory
from tactics2d.routing.graph_builder import GraphBuilder
from tactics2d.scenario import MapFilter, Scenario, ScenarioBuilder
from tactics2d.scenario.map_index import Movements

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
    from tactics2d.scenario import map_extraction

    seen = []
    original = map_extraction._shape

    def count(lane):
        seen.append(lane.id_)
        return original(lane)

    monkeypatch.setattr(map_extraction, "_shape", count)
    scenes = list(builder(source).windows(duration_s=0.2, fps=10, region=box(1, -1, 3, 1)))
    assert [list(s.map_.lanes) for s in scenes] == [[9, 3], [9, 3]]
    assert set(seen) == {9, 3}
    assert scenes[0].map_.lanes[9] is not scenes[1].map_.lanes[9]


def test_indexed_export_validates_each_sample_once(tmp_path, monkeypatch):
    source = Map()
    source.add_regulatory(Regulatory("light", subtype="traffic_light", position=Point(1, 0)))
    calls = []
    validate = Scenario.validate

    def record(scene):
        calls.append(scene.time_range)
        return validate(scene)

    monkeypatch.setattr(Scenario, "validate", record)
    builder(source).export(tmp_path, duration_s=0.2, fps=10, workers=2, region=box(0, -1, 2, 1))
    assert sorted(calls) == [(0, 200), (200, 400)]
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
