# Copyright (C) 2022, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for map parser."""


import sys

sys.path.append(".")
sys.path.append("..")

import logging
import math

import pytest
from pyproj import Proj
from shapely.geometry import LineString

from tactics2d.display.renderers import MatplotlibRenderer
from tactics2d.display.sensor import BEVCamera
from tactics2d.map.map_config import *
from tactics2d.map.parser import NetXMLParser, OSMParser, XODRParser
from tactics2d.utils.common import get_absolute_path

_MAX_IMG_PX = 8000


def _make_resolution(boundary, default_scale=100.0):
    """Compute an adaptive resolution that stays within safe pixel limits.

    Args:
        boundary (tuple): (x_min, x_max, y_min, y_max).
        default_scale (float): Pixels per metre when the map is small enough.
            Defaults to 100.0.

    Returns:
        tuple: (width_px, height_px).
    """
    w_m = boundary[1] - boundary[0]
    h_m = boundary[3] - boundary[2]
    scale = min(default_scale, _MAX_IMG_PX / max(w_m, h_m, 0.01))
    return (int(w_m * scale), int(h_m * scale))


@pytest.mark.map_parser
def test_osm_parser(runtime_dir):
    map_path = get_absolute_path("./tactics2d/data/map/SJTU/raw.osm")
    map_parser = OSMParser()

    map_ = map_parser.parse(map_path)

    boundary = map_.boundary
    camera = BEVCamera(1, map_)
    position = None
    geometry_data, _, _ = camera.update(0, None, None, None, None, position)

    matplotlib_renderer = MatplotlibRenderer(
        resolution=_make_resolution(boundary),
        xlim=(boundary[0], boundary[1]),
        ylim=(boundary[2], boundary[3]),
    )
    matplotlib_renderer.update(geometry_data)
    matplotlib_renderer.save_single_frame(save_to=runtime_dir / "raw.png")


@pytest.mark.map_parser
@pytest.mark.parametrize(
    "map_folder, map_configs",
    [
        ("./tactics2d/data/map/DLP", DLP_MAP_CONFIG),
        ("./tactics2d/data/map/exiD", EXID_MAP_CONFIG),
        ("./tactics2d/data/map/highD", HIGHD_MAP_CONFIG),
        ("./tactics2d/data/map/inD", IND_MAP_CONFIG),
        ("./tactics2d/data/map/INTERACTION", INTERACTION_MAP_CONFIG),
        ("./tactics2d/data/map/rounD", ROUND_MAP_CONFIG),
    ],
)
def test_lanelet2_parser(runtime_dir, map_folder, map_configs):
    """Test whether the current parser can manage to parse the provided maps.

    [TODO] split this test to two part:
        One for testing the correctness of the provided maps' notations;
        One for testing the parser's ability to parse the lanelet2 format maps.
    """
    map_parser = OSMParser(lanelet2=True)
    parsed_map_set = set()

    for map_name, map_config in map_configs.items():
        logging.info(f"Parsing map {map_name}.")

        try:
            file_name = map_config["osm_file"]
            map_path = get_absolute_path(f"{map_folder}/{file_name}")
            map_ = map_parser.parse(map_path, map_config)
            parsed_map_set.add(map_.name)

            boundary = map_.boundary
            camera = BEVCamera(1, map_)
            position = None
            geometry_data, _, _ = camera.update(0, None, None, None, None, position)

            matplotlib_renderer = MatplotlibRenderer(
                resolution=_make_resolution(boundary, default_scale=10.0),
                xlim=(boundary[0], boundary[1]),
                ylim=(boundary[2], boundary[3]),
            )

            matplotlib_renderer.update(geometry_data)
            matplotlib_renderer.save_single_frame(save_to=runtime_dir / f"{map_name}.png")

            matplotlib_renderer.destroy()

        except SyntaxError as err:
            logging.error(err)
        except KeyError as err:
            logging.error(err)
        except FileNotFoundError as err:
            raise err


@pytest.mark.map_parser
@pytest.mark.parametrize(
    "map_path, img_name",
    [
        ("./tests/cases/XodrSamples/cross.xodr", "cross.png"),
        ("./tests/cases/XodrSamples/ring.xodr", "ring.png"),
        ("./tests/cases/XodrSamples/LargeParkingLot.xodr", "LargeParkingLot.png"),
        ("./tests/cases/XodrSamples/FourWayStop.xodr", "FourWayStop.png"),
        ("./tests/cases/XodrSamples/SimpleBankedRoad.xodr", "SimpleBankedRoad.png"),
        ("./tests/cases/XodrSamples/SimpleFreewayRamps.xodr", "SimpleFreewayRamps.png"),
    ],
)
def test_xodr_parser(runtime_dir, map_path, img_name):
    map_path = get_absolute_path(map_path)
    map_parser = XODRParser()
    map_ = map_parser.parse(map_path)

    boundary = map_.boundary
    camera = BEVCamera(1, map_)
    position = None
    geometry_data, _, _ = camera.update(0, None, None, None, None, position)

    matplotlib_renderer = MatplotlibRenderer(
        resolution=_make_resolution(boundary, default_scale=10.0),
        xlim=(boundary[0], boundary[1]),
        ylim=(boundary[2], boundary[3]),
    )

    matplotlib_renderer.update(geometry_data)
    matplotlib_renderer.save_single_frame(save_to=runtime_dir / img_name)


@pytest.mark.map_parser
@pytest.mark.parametrize(
    "map_path, img_name",
    [
        ("./tests/cases/NetXMLSamples/net.net.xml", "net.png"),
        ("./tests/cases/NetXMLSamples/lefthand.net.xml", "lefthand.png"),
        ("./tests/cases/NetXMLSamples/roundabout.net.xml", "roundabout.png"),
    ],
)
def test_net_xml_parser(runtime_dir, map_path, img_name):
    map_path = get_absolute_path(map_path)
    map_parser = NetXMLParser()
    map_ = map_parser.parse(map_path)

    boundary = map_.boundary
    camera = BEVCamera(1, map_)
    position = None
    geometry_data, _, _ = camera.update(0, None, None, None, None, position)

    matplotlib_renderer = MatplotlibRenderer(
        resolution=_make_resolution(boundary, default_scale=10.0),
        xlim=(boundary[0], boundary[1]),
        ylim=(boundary[2], boundary[3]),
    )

    matplotlib_renderer.update(geometry_data)
    matplotlib_renderer.save_single_frame(save_to=runtime_dir / img_name)
    matplotlib_renderer.destroy()


@pytest.mark.map_parser
def test_sumo_keeps_original_centerline_samples(tmp_path):
    path = tmp_path / "curved.net.xml"
    path.write_text(
        """<net>
        <edge id="a" from="start" to="end">
            <lane id="a_0" index="0" shape="0,0,3 2,1,4 10,3,6"/>
        </edge>
        </net>"""
    )
    lane = next(iter(NetXMLParser().parse(str(path)).lanes.values()))

    assert "centerline" not in lane.custom_tags
    assert lane.centerline() is lane.explicit_centerline
    assert list(lane.centerline().coords) == [(0, 0), (2, 1), (10, 3)]


@pytest.mark.map_parser
@pytest.mark.parametrize("project", [False, True])
def test_osm_node_projection_skips_deleted_nodes(tmp_path, project):
    path = tmp_path / "nodes.osm"
    path.write_text(
        """<osm version="0.6">
        <node id="1" action="delete"/>
        <node id="7" lat="50.0" lon="6.0"/>
        <node id="2" action="delete" lat="51" lon="7"/>
        <node id="3" lat="50.0001" lon="5.9998"/>
        </osm>"""
    )
    config = None
    if project:
        rule = {"proj": "utm", "zone": 32, "ellps": "WGS84"}
        config = {"project_rule": rule, "gps_origin": (6.001, 49.999)}
        projector = Proj(**rule)
        x0, y0 = projector(*config["gps_origin"])
        projected = [projector(6.0, 50.0), projector(5.9998, 50.0001)]
        expected = [(x - x0, y - y0) for x, y in projected]
    else:
        expected = [(0, 0), (-0.0002 * 111320 * math.cos(math.radians(50)), 0.0001 * 110540)]

    nodes = OSMParser().parse(str(path), config).nodes

    assert list(nodes) == [7, 3]
    for node, xy in zip(nodes.values(), expected):
        assert (node.x, node.y) == pytest.approx(xy, abs=1e-8)


@pytest.mark.map_parser
@pytest.mark.parametrize(
    "project, complete, expected",
    [
        (False, True, (-10, 10, -12, 12)),
        (False, False, (0, 10, 0, 12)),
        (True, True, (0, 20, -1, 23)),
        (True, False, (9, 20, 10, 22)),
    ],
)
def test_osm_bounds_share_node_coordinates(tmp_path, project, complete, expected):
    path = tmp_path / "bounds.osm"
    north = 'maxlat="30.0002"' if complete else ""
    path.write_text(
        f"""<osm version="0.6">
        <bounds minlon="120" maxlon="120.0002" minlat="30" {north}/>
        <node id="1" lat="30.0001" lon="120.0001"/>
        <node id="2" lat="30.0002" lon="120.0002"/>
        </osm>"""
    )
    config = None
    if project:
        # In UTM zone 51 the southeast corner lies south of the projected origin.
        config = {
            "project_rule": {"proj": "utm", "zone": 51, "ellps": "WGS84"},
            "gps_origin": (120, 30),
        }

    map_ = OSMParser().parse(str(path), config)

    assert list(map_.nodes) == [1, 2]
    assert map_.boundary == expected


def _write_lanelet2_osm(path, nodes, ways, relations, markings=None):
    """Write a minimal lanelet2 OSM file from (id, ...) tuples."""
    lines = ['<?xml version="1.0" encoding="UTF-8"?>', '<osm version="0.6">']
    for node_id, lat, lon in nodes:
        lines.append(f'  <node id="{node_id}" lat="{lat}" lon="{lon}"/>')
    for way_id, node_ids in ways:
        lines.append(f'  <way id="{way_id}">')
        lines.extend(f'    <nd ref="{node_id}"/>' for node_id in node_ids)
        lines.append('    <tag k="type" v="line_thin"/>')
        if markings and way_id in markings:
            lines.append(f'    <tag k="subtype" v="{markings[way_id]}"/>')
        lines.append("  </way>")
    for relation_id, members, tags in relations:
        lines.append(f'  <relation id="{relation_id}">')
        for member_type, ref, role in members:
            lines.append(f'    <member type="{member_type}" ref="{ref}" role="{role}"/>')
        for key, value in tags:
            lines.append(f'    <tag k="{key}" v="{value}"/>')
        lines.append("  </relation>")
    lines.append("</osm>")
    path.write_text("\n".join(lines))


@pytest.mark.map_parser
@pytest.mark.parametrize(
    "reverse_left, wider_middle, comparisons",
    [(False, False, 1), (True, False, 2), (False, True, 2)],
)
def test_lanelet2_dense_boundary_orientation(
    tmp_path, monkeypatch, reverse_left, wider_middle, comparisons
):
    path = tmp_path / "dense.osm"
    left = [(i, 50.00003, 6 + i * 0.00001) for i in range(64)]
    right = [(i + 100, 50.0, lon) for i, _, lon in left]
    if wider_middle:
        # The maximum separation is now in the interior, so neither endpoint decides.
        right[32] = (132, 49.99999, right[32][2])
    _write_lanelet2_osm(
        path,
        nodes=left + right,
        ways=[(201, reversed(range(64)) if reverse_left else range(64)), (202, range(100, 164))],
        relations=[(301, [("way", 201, "left"), ("way", 202, "right")], [("type", "lanelet")])],
        markings={201: "solid_dashed"},
    )
    hausdorff_distance = LineString.hausdorff_distance
    calls = 0

    def count_comparisons(line, other):
        nonlocal calls
        calls += 1
        return hausdorff_distance(line, other)

    monkeypatch.setattr(LineString, "hausdorff_distance", count_comparisons)
    lane = OSMParser(lanelet2=True).parse(str(path)).lanes[301]

    assert calls == comparisons
    assert lane.left_side.coords[0][0] < lane.left_side.coords[-1][0]
    assert lane.right_side.coords[0][0] < lane.right_side.coords[-1][0]
    assert lane.custom_tags.get("reversed_roadline_ids", []) == ([201] if reverse_left else [])


@pytest.mark.map_parser
def test_lanelet2_perpendicular_endpoints_use_offset_for_right_side(tmp_path):
    path = tmp_path / "corner.osm"
    _write_lanelet2_osm(
        path,
        nodes=[(1, 50.0001, 6), (2, 50.0001, 6.0001), (3, 50.0001, 6.0002), (4, 50, 6.0002)],
        ways=[(11, [1, 2]), (12, [3, 4])],
        relations=[(21, [("way", 11, "left"), ("way", 12, "right")], [("type", "lanelet")])],
    )

    map_ = OSMParser(lanelet2=True).parse(str(path))
    lane = map_.lanes[21]

    assert lane.left_side is map_.roadlines[11].geometry
    assert list(lane.right_side.coords) == [(map_.nodes[i].x, map_.nodes[i].y) for i in (4, 3)]
    assert map_.roadlines[12].geometry.coords[0] == (map_.nodes[3].x, map_.nodes[3].y)


@pytest.mark.map_parser
@pytest.mark.parametrize("center_refs", [[1], [14, 13]])
def test_lanelet2_orients_centerline_members_along_travel(tmp_path, center_refs):
    osm = tmp_path / "centerline.osm"
    # The reversed centerline has an off-center sample. Way 1 collides with node 1.
    _write_lanelet2_osm(
        osm,
        nodes=[
            (1, 50.0002, 6.0),
            (2, 50.0002, 6.0002),
            (3, 50.0, 6.0),
            (4, 50.0, 6.0002),
            (5, 50.0001, 6.0),
            (6, 50.00015, 6.0001),
            (7, 50.0001, 6.0002),
        ],
        ways=[(11, [1, 2]), (12, [3, 4]), (1, [7, 6, 5]), (13, [6, 5]), (14, [7, 6])],
        relations=[
            (
                21,
                [("way", 11, "left"), ("way", 12, "right")]
                + [("way", ref, "centerline") for ref in center_refs],
                [("type", "lanelet")],
            )
        ],
    )
    map_ = OSMParser(lanelet2=True).parse(str(osm))
    lane = map_.lanes[21]

    assert lane.line_ids == {"left": [11], "right": [12]}
    assert lane.centerline() is lane.explicit_centerline
    assert list(lane.centerline().coords) == [(map_.nodes[i].x, map_.nodes[i].y) for i in (5, 6, 7)]


@pytest.mark.map_parser
@pytest.mark.parametrize("center_refs", [[], [999], [13, 14], [13, 13]])
def test_lanelet2_falls_back_when_centerline_is_unavailable(tmp_path, center_refs):
    osm = tmp_path / "missing.osm"
    _write_lanelet2_osm(
        osm,
        nodes=[(1, 50.0002, 6.0), (2, 50.0002, 6.0002), (3, 50.0, 6.0), (4, 50.0, 6.0002)],
        ways=[(11, [1, 2]), (12, [3, 4]), (13, [1, 3]), (14, [2, 4])],
        relations=[
            (
                21,
                [("way", 11, "left"), ("way", 12, "right")]
                + [("way", ref, "centerline") for ref in center_refs],
                [("type", "lanelet"), ("centerline", "surveyed")],
            )
        ],
    )
    lane = OSMParser(lanelet2=True).parse(str(osm)).lanes[21]

    assert lane.explicit_centerline is None
    assert lane.custom_tags["osm_tags"]["centerline"] == "surveyed"
    assert lane.centerline().length == pytest.approx(lane.left_side.length)


@pytest.mark.map_parser
def test_lanelet2_parser_connects_lanes_by_geometry(tmp_path):
    osm = tmp_path / "adjacent.osm"
    tags = [("type", "lanelet"), ("subtype", "road")]
    # Two eastbound lanes share a boundary represented by separate, reversed ways.
    # The upper lane continues through distinct nodes with identical coordinates.
    _write_lanelet2_osm(
        osm,
        nodes=[
            (1, 50.0002, 6.0),
            (2, 50.0002, 6.0001),
            (3, 50.0001, 6.0),
            (4, 50.0001, 6.0001),
            (5, 50.0, 6.0),
            (6, 50.0, 6.0001),
            (7, 50.0002, 6.0001),
            (8, 50.0001, 6.0001),
            (9, 50.0002, 6.0002),
            (10, 50.0001, 6.0002),
        ],
        ways=[(11, [1, 2]), (12, [3, 4]), (13, [4, 3]), (14, [5, 6]), (15, [7, 9]), (16, [8, 10])],
        relations=[
            (21, [("way", 11, "left"), ("way", 12, "right")], tags),
            (22, [("way", 13, "left"), ("way", 14, "right")], tags),
            (23, [("way", 15, "left"), ("way", 16, "right")], tags),
        ],
    )

    lanes = OSMParser(lanelet2=True).parse(str(osm)).lanes

    assert lanes[21].successors == {23}
    assert lanes[23].predecessors == {21}
    assert lanes[21].right_neighbors == {22}
    assert lanes[22].left_neighbors == {21}
    assert not lanes[22].successors


@pytest.mark.map_parser
def test_lanelet2_parser_remaps_colliding_ids(tmp_path):
    """Node/way/relation ids live in independent OSM namespaces (issue #291)."""
    osm = tmp_path / "collide.osm"
    # Node 1, way 1, and relation 1 coexist; ways 2/3 also collide with nodes.
    _write_lanelet2_osm(
        osm,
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

    map_ = OSMParser(lanelet2=True).parse(str(osm))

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


@pytest.mark.map_parser
@pytest.mark.parametrize("way_20, reversed_ids", [([102, 103], [20, 10]), ([103, 102], [10])])
def test_lanelet2_parser_stitches_out_of_order_members(tmp_path, way_20, reversed_ids):
    """Relation members are not guaranteed head-to-tail; stitch by endpoints."""
    osm = tmp_path / "unordered.osm"
    # Left side is split into two ways listed in reverse order: 20 then 10.
    _write_lanelet2_osm(
        osm,
        nodes=[
            (101, 50.0, 6.0),
            (102, 50.0, 6.0001),
            (103, 50.0, 6.0002),
            (104, 50.0001, 6.0),
            (105, 50.0001, 6.0002),
        ],
        ways=[(10, [101, 102]), (20, way_20), (30, [104, 105])],
        markings={10: "solid_dashed", 20: "dashed_solid"},
        relations=[
            (
                40,
                [("way", 20, "left"), ("way", 10, "left"), ("way", 30, "right")],
                [("type", "lanelet"), ("subtype", "road")],
            )
        ],
    )

    map_ = OSMParser(lanelet2=True).parse(str(osm))

    assert len(map_.lanes) == 1
    lane = next(iter(map_.lanes.values()))
    # The lower boundary is on the left for westbound travel.
    assert list(lane.left_side.coords) == [
        (map_.nodes[i].x, map_.nodes[i].y) for i in (103, 102, 101)
    ]
    assert lane.custom_tags["reversed_roadline_ids"] == reversed_ids


@pytest.mark.map_parser
def test_lanelet2_parser_skips_broken_elements(tmp_path):
    """Missing node references degrade to skipped elements, not a failed map."""
    osm = tmp_path / "broken.osm"
    _write_lanelet2_osm(
        osm,
        nodes=[
            (101, 50.0, 6.0),
            (102, 50.0, 6.0002),
            (103, 50.0001, 6.0),
            (104, 50.0001, 6.0002),
            (105, 50.0002, 6.0),
        ],
        ways=[(10, [101, 102]), (20, [103, 104]), (30, [105, 999999])],  # dangling node reference
        relations=[
            (
                40,
                [("way", 10, "left"), ("way", 20, "right")],
                [("type", "lanelet"), ("subtype", "road")],
            ),
            (
                41,
                [("way", 10, "left"), ("way", 30, "right")],  # references the broken way
                [("type", "lanelet"), ("subtype", "road")],
            ),
            (42, [], [("type", "lanelet"), ("subtype", "road")]),  # no members at all
        ],
    )

    map_ = OSMParser(lanelet2=True).parse(str(osm))

    # Way 30 degenerates to a single point and is skipped; lane 40 survives.
    assert 30 not in map_.roadlines
    assert set(map_.lanes) == {40}
