# Copyright (C) 2022, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for map parsers."""

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

import pytest
from pyproj import Proj
from shapely.geometry import LineString

from tactics2d.map.map_config import (
    DLP_MAP_CONFIG,
    EXID_MAP_CONFIG,
    HIGHD_MAP_CONFIG,
    IND_MAP_CONFIG,
    INTERACTION_MAP_CONFIG,
    ROUND_MAP_CONFIG,
)
from tactics2d.map.parser import OSMParser, XODRParser
from tactics2d.map.query import SemanticMapQuery
from tactics2d.routing.graph_builder import GraphBuilder

pytestmark = pytest.mark.map_parser
XODR_SAMPLES = Path(__file__).parent / "cases" / "XodrSamples"


@pytest.mark.integration
@pytest.mark.private_data
def test_osm_parser(trajectory_root, sample_path):
    path = sample_path(trajectory_root.parent / "map/SJTU/raw.osm")
    map_ = OSMParser().parse(str(path))
    assert map_.nodes and map_.roadlines
    assert any(area.type_ == "building" for area in map_.areas.values())


@pytest.mark.integration
@pytest.mark.private_data
@pytest.mark.parametrize(
    "map_folder, map_configs",
    [
        ("DLP", DLP_MAP_CONFIG),
        ("exiD", EXID_MAP_CONFIG),
        ("highD", HIGHD_MAP_CONFIG),
        ("inD", IND_MAP_CONFIG),
        ("INTERACTION", INTERACTION_MAP_CONFIG),
        ("rounD", ROUND_MAP_CONFIG),
    ],
)
def test_lanelet2_parser(trajectory_root, sample_path, map_folder, map_configs):
    """Check that each dataset's map catalog resolves to usable geometry."""
    parser = OSMParser(lanelet2=True)
    for config in map_configs.values():
        path = sample_path(trajectory_root.parent / "map" / map_folder / config["osm_file"])
        map_ = parser.parse(str(path), config)
        assert map_.name == config["name"], path
        assert map_.roadlines, path
        if map_folder == "DLP":
            assert map_.areas, path
        else:
            assert map_.lanes, path
            assert all(lane.centerline().length > 0 for lane in map_.lanes.values()), path


def test_xodr_header_exposes_metadata_and_crs_without_roads():
    header = ET.fromstring(
        '<header name="sample" revMajor="1" revMinor="8">'
        "<geoReference>+proj=utm +zone=32 +datum=WGS84 +units=m</geoReference></header>"
    )
    info, crs = XODRParser().load_header(header)
    assert (info["name"], info["revMajor"], info["revMinor"]) == ("sample", "1", "8")
    assert crs.to_epsg() == 32632


@pytest.mark.integration
def test_xodr_parking_spaces_are_searchable():
    map_ = XODRParser().parse(str(XODR_SAMPLES / "LargeParkingLot.xodr"))
    assert map_.lanes and map_.junctions
    spaces = [area for area in map_.areas.values() if area.subtype == "parkingspace"]
    assert spaces
    space = spaces[0]
    assert space.id_ in map_.query_point(space.geometry.representative_point())


@pytest.mark.integration
@pytest.mark.parametrize(
    "sample, subtypes",
    [
        ("ring.xodr", {"none"}),
        ("SimpleBankedRoad.xodr", {"driving", "shoulder", "onRamp"}),
        ("SimpleFreewayRamps.xodr", {"driving", "onRamp", "offRamp", "restricted"}),
    ],
)
def test_xodr_lane_types_and_centerlines(sample, subtypes):
    map_ = XODRParser().parse(str(XODR_SAMPLES / sample))
    assert subtypes <= {lane.subtype for lane in map_.lanes.values()}
    for lane in map_.lanes.values():
        line = lane.centerline()
        assert line.length > 0
        if sample == "ring.xodr":
            # The OpenDRIVE reference line is sampled every 0.1 m.
            assert math.dist(line.coords[0], line.coords[-1]) <= 0.1


@pytest.mark.parametrize(
    "project, complete, expected_bounds",
    [
        (False, True, (-10, 10, -12, 12)),
        (False, False, (0, 10, 0, 12)),
        (True, True, (0, 20, -1, 23)),
        (True, False, (9, 20, 10, 22)),
    ],
)
def test_osm_projects_active_nodes_and_bounds_together(
    tmp_path, project, complete, expected_bounds
):
    path = tmp_path / "nodes.osm"
    north = 'maxlat="30.0002"' if complete else ""
    path.write_text(
        f"""<osm version="0.6">
        <bounds minlon="120" maxlon="120.0002" minlat="30" {north}/>
        <node id="1" action="delete"/>
        <node id="7" lat="30.0001" lon="120.0001"/>
        <node id="2" action="delete" lat="51" lon="7"/>
        <node id="3" lat="30.0002" lon="120.0002"/>
        </osm>"""
    )
    if project:
        # The southeast UTM corner is south of the projected origin.
        rule = {"proj": "utm", "zone": 51, "ellps": "WGS84"}
        config = {"project_rule": rule, "gps_origin": (120, 30)}
        projector = Proj(**rule)
        x0, y0 = projector(*config["gps_origin"])
        expected = [
            (x - x0, y - y0)
            for x, y in (projector(120.0001, 30.0001), projector(120.0002, 30.0002))
        ]
    else:
        config = None
        expected = [(0, 0), (11.132 * math.cos(math.radians(30.0001)), 11.054)]

    map_ = OSMParser().parse(str(path), config)
    assert list(map_.nodes) == [7, 3]
    assert map_.boundary == expected_bounds
    for node, xy in zip(map_.nodes.values(), expected):
        assert (node.x, node.y) == pytest.approx(xy, abs=1e-8)


def _lanelet(id_, left, right, center_refs=(), **tags):
    members = [("way", left, "left"), ("way", right, "right")]
    members.extend(("way", ref, "centerline") for ref in center_refs)
    return id_, members, [("type", "lanelet"), *tags.items()]


def _parse_lanelets(tmp_path, nodes, ways, relations, way_tags=None, *, lanelet2=True):
    """Write and parse a network with independently numbered elements."""
    root = ET.Element("osm", version="0.6")
    for node_id, lat, lon in nodes:
        ET.SubElement(root, "node", id=str(node_id), lat=str(lat), lon=str(lon))
    for way_id, refs in ways:
        way = ET.SubElement(root, "way", id=str(way_id))
        for ref in refs:
            ET.SubElement(way, "nd", ref=str(ref))
        tags = (way_tags or {}).get(way_id, {"type": "line_thin"})
        for key, value in tags.items():
            ET.SubElement(way, "tag", k=key, v=value)
    for relation_id, members, tags in relations:
        relation = ET.SubElement(root, "relation", id=str(relation_id))
        for kind, ref, role in members:
            ET.SubElement(relation, "member", type=kind, ref=str(ref), role=role)
        for key, value in tags:
            ET.SubElement(relation, "tag", k=key, v=value)
    path = tmp_path / "lanes.osm"
    ET.ElementTree(root).write(path)
    return OSMParser(lanelet2=lanelet2).parse(str(path))


@pytest.mark.parametrize(
    "reverse_left, wider_middle, comparisons",
    [(False, False, 1), (True, False, 2), (False, True, 2)],
)
def test_lanelet2_dense_boundary_orientation(tmp_path, reverse_left, wider_middle, comparisons):
    left = [(i, 50.00003, 6 + i * 0.00001) for i in range(64)]
    right = [(i + 100, 50.0, lon) for i, _, lon in left]
    if wider_middle:
        # The maximum separation is now in the interior, so neither endpoint decides.
        right[32] = (132, 49.99999, right[32][2])
    ways = [(201, reversed(range(64)) if reverse_left else range(64)), (202, range(100, 164))]
    tags = {201: {"type": "line_thin", "subtype": "solid_dashed"}}
    with patch.object(
        LineString, "hausdorff_distance", autospec=True, side_effect=LineString.hausdorff_distance
    ) as distance:
        map_ = _parse_lanelets(tmp_path, left + right, ways, [_lanelet(301, 201, 202)], tags)

    lane = map_.lanes[301]
    assert distance.call_count == comparisons
    assert lane.left_side.coords[0][0] < lane.left_side.coords[-1][0]
    assert lane.right_side.coords[0][0] < lane.right_side.coords[-1][0]
    assert lane.custom_tags.get("reversed_roadline_ids", []) == ([201] if reverse_left else [])


def test_lanelet2_orients_perpendicular_boundaries(tmp_path):
    map_ = _parse_lanelets(
        tmp_path,
        nodes=[(1, 50.0001, 6), (2, 50.0001, 6.0001), (3, 50.0001, 6.0002), (4, 50, 6.0002)],
        ways=[(11, [1, 2]), (12, [3, 4])],
        relations=[_lanelet(21, 11, 12)],
    )

    lane = map_.lanes[21]

    assert lane.left_side is map_.roadlines[11].geometry
    assert list(lane.right_side.coords) == [(map_.nodes[i].x, map_.nodes[i].y) for i in (4, 3)]
    assert map_.roadlines[12].geometry.coords[0] == (map_.nodes[3].x, map_.nodes[3].y)


def _adjacent_nodes():
    coords = [(lat, lon) for lat in (50.0002, 50.0001, 50.0) for lon in (6, 6.0001)]
    return [(i, lat, lon) for i, (lat, lon) in enumerate(coords, 1)]


def test_lanelet2_dispatches_relations_by_type_only(tmp_path):
    ways = [(11, [1, 2]), (12, [3, 4])]
    # A name can look like a relation type, even when a route refers to a real lane.
    route = (
        31,
        [("relation", 21, "refers")],
        [
            ("name", "regulatory_element"),
            ("type", "route"),
            ("subtype", "speed_limit"),
            ("speed_limit", "36"),
        ],
    )
    untyped = (32, [("way", 11, "left"), ("way", 12, "right")], [("name", "lanelet")])
    lane = _lanelet(21, 11, 12)
    map_ = _parse_lanelets(tmp_path, _adjacent_nodes(), ways, [route, untyped, lane])

    assert not map_.regulations
    assert set(map_.lanes) == {21}
    assert not map_.lanes[21].regulatory_ids
    assert map_.lanes[21].speed_limit is None


@pytest.mark.smoke
def test_lanelet2_resolves_speed_members_and_respects_lane_tags(tmp_path):
    first = _lanelet(21, 11, 12)
    first[1].append(("relation", 3, "regulatory_element"))
    second = _lanelet(22, 12, 13, speed_limit="12", speed_limit_unit="m/s")
    # The lanelet lists the rule for lane 21. Older exports use the reverse link on 22.
    rule = (
        3,
        [("relation", 22, "refers"), ("relation", 999, "refers")],
        [
            ("type", "regulatory_element"),
            ("subtype", "speed_limit"),
            ("speed_limit", "10"),
            ("speed_limit_unit", "m/s"),
            ("speed_limit_mandatory", "no"),
        ],
    )
    ways = [(11, [1, 2]), (12, [3, 4]), (13, [5, 6])]
    map_ = _parse_lanelets(tmp_path, _adjacent_nodes(), ways, [rule, first, second])
    (rule_id,) = map_.regulations
    assert rule_id != 3  # Relation ID collides with a node.
    assert map_.lanes[21].regulatory_ids == map_.lanes[22].regulatory_ids == {rule_id}
    assert map_.lanes[21].speed_limit == 10
    assert map_.lanes[21].speed_limit_mandatory is False
    assert map_.lanes[22].speed_limit == 12
    assert map_.lanes[22].speed_limit_mandatory is True


@pytest.mark.parametrize("value", ["not-a-number", "nan", "-10"])
def test_lanelet2_ignores_invalid_speed_but_keeps_rule(tmp_path, value):
    tags = [("type", "regulatory_element"), ("subtype", "speed_limit"), ("speed_limit", value)]
    rule = (31, [("relation", 21, "refers")], tags)
    ways = [(11, [1, 2]), (12, [3, 4])]
    map_ = _parse_lanelets(tmp_path, _adjacent_nodes(), ways, [_lanelet(21, 11, 12), rule])
    assert map_.lanes[21].speed_limit is None
    assert map_.lanes[21].regulatory_ids == {31}


@pytest.mark.parametrize(
    "refs, explicit",
    [
        ([1], True),
        ([14, 13], True),
        ([], False),
        ([999], False),
        ([15, 16], False),
        ([15, 15], False),
    ],
)
def test_lanelet2_centerline_members(tmp_path, refs, explicit):
    # Way 1 collides with a node. Ways 13/14 split it and 15/16 are disconnected.
    nodes = _adjacent_nodes() + [(7, 50.00015, 6.00005)]
    ways = [(11, [1, 2]), (12, [5, 6]), (15, [1, 5]), (16, [2, 6])]
    ways += [(1, [4, 7, 3]), (13, [7, 3]), (14, [4, 7])]
    relation = _lanelet(21, 11, 12, refs, centerline="surveyed")
    map_ = _parse_lanelets(tmp_path, nodes, ways, [relation])
    lane = map_.lanes[21]
    assert lane.line_ids == {"left": [11], "right": [12]}
    assert lane.custom_tags["osm_tags"]["centerline"] == "surveyed"
    if explicit:
        assert lane.centerline() is lane.explicit_centerline
        assert list(lane.centerline().coords) == [
            map_.nodes[i].location.coords[0] for i in (3, 7, 4)
        ]
    else:
        assert lane.explicit_centerline is None
        assert lane.centerline().length == pytest.approx(lane.left_side.length)


def _adjacent_lanes(tmp_path, marking=None, reverse=False, **tags):
    ways = [(11, [1, 2]), (12, [4, 3] if reverse else [3, 4]), (13, [5, 6])]
    lanes = [_lanelet(21, 11, 12, **tags), _lanelet(22, 12, 13)]
    return _parse_lanelets(tmp_path, _adjacent_nodes(), ways, lanes, {12: marking or {}})


@pytest.mark.parametrize(
    "marking, permissions, reverse",
    [
        # Symmetric permissions do not depend on the way's orientation.
        ({"type": "line_thin", "subtype": "solid", "lane_change": "yes"}, (True, True), True),
        ({"type": "line_thin", "subtype": "dashed", "lane_change": "no"}, (False, False), False),
        ({"type": "line_thick", "subtype": "dashed"}, (True, True), False),
        ({"type": "virtual"}, (False, False), True),
        ({"type": "line_thin", "subtype": "unknown"}, (False, False), False),
        # Check both directions for permissions inferred from markings or explicitly tagged.
        ({"type": "line_thin", "subtype": "solid_dashed"}, (False, True), False),
        ({"type": "line_thin", "subtype": "solid_dashed"}, (False, True), True),
        ({"type": "line_thick", "subtype": "dashed_solid"}, (True, False), True),
        (
            {"type": "virtual", "lane_change:left": "no", "lane_change:right": "yes"},
            (True, False),
            False,
        ),
        (
            {"type": "virtual", "lane_change:left": "no", "lane_change:right": "yes"},
            (True, False),
            True,
        ),
        (
            {"type": "virtual", "lane_change:right": "no", "lane_change:left": "yes"},
            (False, True),
            True,
        ),
    ],
)
def test_lanelet2_boundary_permissions(tmp_path, marking, permissions, reverse):
    map_ = _adjacent_lanes(tmp_path, marking, reverse)
    assert map_.lanes[21].right_neighbors == {22}
    assert map_.lanes[22].left_neighbors == {21}
    line = map_.roadlines[12]
    assert line.lane_change == permissions
    if "lane_change" in marking or "lane_change:left" in marking:
        assert line.custom_tags["lane_change"] == permissions
    reversed_ids = [12] if reverse and permissions[0] != permissions[1] else []
    for lane in map_.lanes.values():
        assert lane.custom_tags.get("reversed_roadline_ids", []) == reversed_ids
    right, left = permissions[::-1] if reverse else permissions
    query = SemanticMapQuery(map_)
    assert query.get_lane_change_permission(21, "right") is right
    assert query.get_lane_change_permission(22, "left") is left
    graph = GraphBuilder(participant="car").build(map_)
    i, j = graph.lane_id_to_index[21], graph.lane_id_to_index[22]
    assert ((i, j) in graph.edge_relations) is right
    assert ((j, i) in graph.edge_relations) is left


@pytest.mark.parametrize(
    "raw, inferred, participants, permitted",
    [
        (
            {"participant:vehicle": "no", "vehicle": "no", "bicycle": "yes", "access": "private"},
            "vehicle, bicycle; pedestrian",
            ["vehicle", "bicycle", "pedestrian"],
            set(),
        ),
        ({"participant:vehicle:bus": "yes"}, "car", ["car"], {"bus"}),
        ({"participant:vehicle": "yes", "participant:vehicle:car": "no"}, None, None, {"bus"}),
        ({"access": "no", "bicycle": "yes"}, None, None, {"bicycle"}),
        ({}, "bus;pedestrian", ["bus", "pedestrian"], {"bus", "pedestrian"}),
        ({}, "", [], set()),
    ],
    ids=["private", "bus", "no-cars", "bicycles", "inferred", "empty"],
)
def test_lanelet2_participant_access(tmp_path, raw, inferred, participants, permitted):
    tags = {} if inferred is None else {"inferred_participants": inferred}
    map_ = _adjacent_lanes(tmp_path, subtype="road", **raw, **tags)
    lane = map_.lanes[21]
    assert lane.inferred_participants == participants
    assert lane.custom_tags == raw
    query = SemanticMapQuery(map_)
    users = ("car", "bus", "pedestrian", "bicycle")
    assert {user for user in users if query.can_pass(21, user)} == permitted


def test_lanelet2_parser_connects_lanes_by_geometry(tmp_path):
    # Separate reversed ways share a boundary. The continuation has distinct node IDs.
    nodes = _adjacent_nodes() + [
        (7, 50.0002, 6.0001),
        (8, 50.0001, 6.0001),
        (9, 50.0002, 6.0002),
        (10, 50.0001, 6.0002),
    ]
    ways = [(11, [1, 2]), (12, [3, 4]), (13, [4, 3]), (14, [5, 6]), (15, [7, 9]), (16, [8, 10])]
    relations = [_lanelet(21, 11, 12), _lanelet(22, 13, 14), _lanelet(23, 15, 16)]
    lanes = _parse_lanelets(tmp_path, nodes, ways, relations).lanes
    assert lanes[21].successors == {23}
    assert lanes[23].predecessors == {21}
    assert lanes[21].right_neighbors == {22}
    assert lanes[22].left_neighbors == {21}
    assert not lanes[22].successors


def test_lanelet2_parser_remaps_colliding_ids(tmp_path):
    """Node/way/relation ids live in independent OSM namespaces (issue #291)."""
    # Node 1, way 1 and relation 1 coexist.
    map_ = _parse_lanelets(
        tmp_path,
        nodes=[(1, 50.0, 6.0), (2, 50.0001, 6.0), (3, 50.0, 6.0002), (4, 50.0001, 6.0002)],
        ways=[(1, [1, 3]), (2, [2, 4])],
        relations=[
            (
                1,
                [("way", 1, "left"), ("way", 2, "right"), ("relation", 5, "regulatory_element")],
                [("type", "lanelet"), ("subtype", "road")],
            ),
            (
                5,
                [("relation", 1, "refers")],
                [("type", "regulatory_element"), ("subtype", "speed_limit")],
            ),
        ],
    )

    assert len(map_.roadlines) == 2
    assert len(map_.lanes) == 1
    assert len(map_.regulations) == 1
    lane = next(iter(map_.lanes.values()))
    # Member references follow the remapped way ids.
    assert all(
        line_id in map_.roadlines for side in ("left", "right") for line_id in lane.line_ids[side]
    )
    # The regulatory element still points at the (remapped) lane relation.
    regulatory = next(iter(map_.regulations.values()))
    assert set(regulatory.relations) == {lane.id_}
    assert lane.regulatory_ids == {regulatory.id_}


@pytest.mark.parametrize("way_20, reversed_ids", [([102, 103], [20, 10]), ([103, 102], [10])])
def test_lanelet2_parser_stitches_out_of_order_members(tmp_path, way_20, reversed_ids):
    """Relation members are not guaranteed head-to-tail; stitch by endpoints."""
    # Left side is split into two ways listed in reverse order: 20 then 10.
    map_ = _parse_lanelets(
        tmp_path,
        nodes=[
            (101, 50.0, 6.0),
            (102, 50.0, 6.0001),
            (103, 50.0, 6.0002),
            (104, 50.0001, 6.0),
            (105, 50.0001, 6.0002),
        ],
        ways=[(10, [101, 102]), (20, way_20), (30, [104, 105])],
        way_tags={
            10: {"type": "line_thin", "subtype": "solid_dashed"},
            20: {"type": "line_thin", "subtype": "dashed_solid"},
        },
        relations=[
            (
                40,
                [("way", 20, "left"), ("way", 10, "left"), ("way", 30, "right")],
                [("type", "lanelet"), ("subtype", "road")],
            )
        ],
    )

    assert len(map_.lanes) == 1
    lane = next(iter(map_.lanes.values()))
    # The lower boundary is on the left for westbound travel.
    assert list(lane.left_side.coords) == [
        (map_.nodes[i].x, map_.nodes[i].y) for i in (103, 102, 101)
    ]
    assert lane.custom_tags["reversed_roadline_ids"] == reversed_ids


def test_lanelet2_parser_skips_broken_elements(tmp_path):
    """Missing node references degrade to skipped elements, not a failed map."""
    map_ = _parse_lanelets(
        tmp_path,
        nodes=[
            (101, 50.0, 6.0),
            (102, 50.0, 6.0002),
            (103, 50.0001, 6.0),
            (104, 50.0001, 6.0002),
            (105, 50.0002, 6.0),
        ],
        ways=[(10, [101, 102]), (20, [103, 104]), (30, [105, 999999])],  # dangling node reference
        relations=[
            _lanelet(40, 10, 20, subtype="road"),
            _lanelet(41, 10, 30, subtype="road"),  # references the broken way
            (42, [], [("type", "lanelet"), ("subtype", "road")]),  # no members at all
        ],
    )

    # Way 30 degenerates to a single point and is skipped; lane 40 survives.
    assert 30 not in map_.roadlines
    assert set(map_.lanes) == {40}


@pytest.fixture
def multipolygon_network():
    nodes = [
        (101 + i, 50.0 + y * 1e-4, 6.0 + x * 1e-4)
        for i, (x, y) in enumerate([(0, 0), (5, 0), (5, 5), (0, 5), (1, 1), (2, 1), (2, 2), (1, 2)])
    ]
    ways = [
        (10, [101, 102]),
        (11, [102, 103]),
        (12, [103, 104]),
        (13, [104, 101]),
        (14, [105, 106, 107]),
        (15, [105, 108, 107]),
        (16, [101, 102, 103]),
        (17, [101, 104, 103]),
    ]

    def area(id_, outer, inner=()):
        members = [("way", ref, "outer") for ref in outer]
        members.extend(("way", ref, "inner") for ref in inner)
        return id_, members, [("type", "multipolygon")]

    # The second way of each ring runs opposite to traversal order.
    regulated = area(57, [16, 17], [14, 15])
    regulated[1].append(("relation", 70, "regulatory_element"))
    outer = [10, 11, 12, 13]
    relations = [
        area(50, []),
        area(51, [10, 12, 11, 13]),
        area(52, [999, *outer]),
        area(53, outer, [999, 14, 15]),
        area(54, outer, [14, 999, 15]),
        area(55, outer, [14, 10]),
        area(56, outer, [14, 15]),
        regulated,
    ]
    return nodes, ways, relations


@pytest.mark.parametrize("lanelet2", [False, True], ids=["osm", "lanelet2"])
def test_multipolygon_members(tmp_path, multipolygon_network, lanelet2):
    areas = _parse_lanelets(tmp_path, *multipolygon_network, lanelet2=lanelet2).areas
    area = areas[57]
    assert area.line_ids == {"outer": [16, 17], "inner": [14, 15]}
    assert area.regulatory_ids == {70}
    assert area.geometry.is_valid and len(area.geometry.interiors) == 1
    if lanelet2:
        assert set(areas) == {51, 56, 57}
        assert areas[51].geometry.exterior.equals(areas[56].geometry.exterior)
    else:
        assert set(areas) == {52, 54, 56, 57}
        assert areas[52].line_ids["outer"] == [999, 10, 11, 12, 13]
        assert areas[54].line_ids["inner"] == [14, 999, 15]
        assert areas[54].geometry.equals_exact(areas[56].geometry, 0)
