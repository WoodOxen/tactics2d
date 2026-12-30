# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for map format converters."""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import LineString

from tactics2d.map.converter import (
    Net2OsmConverter,
    Net2XodrConverter,
    Osm2NetConverter,
    Osm2XodrConverter,
    Xodr2NetConverter,
    Xodr2OsmConverter,
)
from tactics2d.map.element import Lane, Map
from tactics2d.map.parser import NetXMLParser, OSMParser, XODRParser
from tactics2d.map.writer import OsmWriter, SumoWriter, XodrWriter
from tactics2d.routing import TravelTimeCostBuilder

pytestmark = [pytest.mark.map_parser, pytest.mark.map_converter]
CASES = Path(__file__).parent / "cases"


@pytest.mark.smoke
@pytest.mark.parametrize(
    "speed, unit, mandatory", [(36, "km/h", True), (20, "mph", False), (0, "m/s", True)]
)
def test_osm_speed_limit_roundtrip(tmp_path, speed, unit, mandatory):
    lane = Lane(
        1,
        LineString([(0, 3.5), (100, 3.5)]),
        LineString([(0, 0), (100, 0)]),
        speed_limit=speed,
        speed_limit_unit=unit,
        speed_limit_mandatory=mandatory,
    )
    source = Map()
    source.add_lane(lane)
    path = tmp_path / "speed.osm"
    ET.ElementTree(OsmWriter().build(source)).write(path)
    restored = OSMParser(lanelet2=True).parse(str(path))
    (result,) = restored.lanes.values()
    (regulation,) = restored.regulations.values()
    assert result.regulatory_ids == {regulation.id_}
    assert regulation.custom_tags["speed_limit"] == pytest.approx(lane.speed_limit * 3.6, abs=0.001)
    assert result.speed_limit == pytest.approx(lane.speed_limit)
    assert result.speed_limit_mandatory is mandatory
    cost = TravelTimeCostBuilder().build()
    # OSM coordinates are rounded to seven decimal degrees.
    assert cost(restored, result, result, "successor") == pytest.approx(
        cost(source, lane, lane, "successor"), abs=0.002
    )


@pytest.mark.parametrize(
    "side, boundary",
    [
        ("left", None),
        ("left", LineString()),
        ("left", LineString([(0, 0), (0, 0)])),
        ("left", LineString([(0, 0), (1e-7, 0)])),
        ("left", LineString([(0, 0), (np.inf, 0)])),
        ("right", LineString([(0, 0), (0, 0)])),
    ],
    ids=["missing-left", "empty-left", "zero-left", "short-left", "infinite-left", "zero-right"],
)
def test_xodr_rejects_invalid_lane_boundaries(side, boundary):
    map_ = Map()
    writer = XodrWriter()
    left = LineString([(0, 2), (10, 2)])
    if side == "left":
        map_.add_lane(Lane("valid", left))
        lane = Lane("bad-road", boundary, centerline=LineString([(0, 0), (10, 0)]))
        assert writer.reference_line_points(lane).shape == (0, 2)
    else:
        lane = Lane(42, left, boundary)
    map_.add_lane(lane)
    with pytest.raises(ValueError, match=f"{lane.id_}.*{side} boundary"):
        writer.build(map_)


def test_xodr_writes_lanes_with_only_a_right_boundary():
    road = ET.Element("road")
    lane = Lane("right", right_side=LineString([(0, 0), (10, 0)]))
    XodrWriter().write_lanes(road, lane, Map())
    width = road.find("lanes/laneSection/right/lane/width")
    assert tuple(float(width.get(key)) for key in "abcd") == (3.5, 0, 0, 0)


def test_net2xodr_rejects_collapsed_reference(tmp_path):
    source = tmp_path / "input.net.xml"
    source.write_text('<net><edge id="e"><lane id="e_0" shape="0,0 0,0"/></edge></net>')
    output = tmp_path / "output.xodr"
    with pytest.raises(ValueError, match="e_0.*left boundary"):
        Net2XodrConverter().convert(str(source), str(output))
    assert not output.exists()


@pytest.mark.parametrize(
    "points, half_length, joint_x, end_x",
    [
        ([(0, 0), (4, 0), (14, 0), (17, 0)], 8.5, 8.5, 17),
        ([(0, 0), (1, 0), (1, 1), (3, 1), (3, 0), (6, 0), (14, 0)], 8, 6, 14),
    ],
)
def test_xodr_plan_view_preserves_reference_length_and_joints(points, half_length, joint_x, end_x):
    road = ET.Element("road")
    XodrWriter().write_plan_view(road, points)
    first, second = road.findall("planView/geometry")
    # Both chords point east. At p=0 and p=1 the local offsets are a and a+b+c+d.
    for geom, s, start, end in [(first, 0, 0, joint_x), (second, half_length, joint_x, end_x)]:
        assert float(geom.get("s")) == s
        assert float(geom.get("length")) == half_length
        assert float(geom.get("hdg")) == 0
        poly = geom.find("paramPoly3")
        for axis, key, lo, hi in [("U", "x", start, end), ("V", "y", 0, 0)]:
            origin = float(geom.get(key))
            coefficients = [float(poly.get(c + axis)) for c in "abcd"]
            assert origin + coefficients[0] == pytest.approx(lo, rel=0, abs=2e-6)
            assert origin + sum(coefficients) == pytest.approx(hi, rel=0, abs=2e-6)


@pytest.mark.parametrize(
    "right, expected", [(LineString([(12, 3), (14, 7)]), (2, 0.5, 0, 0)), (None, (3.5, 0, 0, 0))]
)
def test_xodr_lane_width_uses_left_boundary_distance(right, expected):
    left = LineString([(10, 3), (10, 4), (10, 7)])
    lane = Lane("1", left, right, centerline=LineString([(11, 3), (12, 7)]))
    map_ = Map()
    map_.add_lane(lane)
    writer = XodrWriter()
    reference = writer.reference_line_points(lane)
    np.testing.assert_allclose(reference[:, 0], 10)
    np.testing.assert_allclose(reference[:, 1], np.linspace(3, 7, 40))
    road = writer.build(map_).find("road")
    start = road.find("planView/geometry")
    assert (float(start.get("x")), float(start.get("y"))) == pytest.approx((10, 3))
    width = road.find("lanes/laneSection/right/lane/width")
    assert tuple(float(width.get(key)) for key in "abcd") == pytest.approx(expected)


def test_sumo_writer_preserves_centerline_sampling():
    map_ = Map()
    left = LineString([(0, 1), (1, 1), (4, 1)])
    right = LineString([(0, -1), (1, -1), (4, -1)])
    center = LineString([(0, 0), (2, 0.5), (4, 0)])
    map_.add_lane(Lane("explicit", left, right, centerline=center))
    map_.add_lane(Lane("paired", left, right))
    map_.add_lane(Lane("uneven", left, LineString([(0, -1), (4, -1)])))
    map_.add_lane(Lane("missing"))
    # Warming the runtime cache must not affect the exported samples.
    for lane in map_.lanes.values():
        lane.centerline()

    root = SumoWriter().build(map_)
    shapes = {lane.get("id"): lane.get("shape").split() for lane in root.findall("edge/lane")}
    assert shapes["explicit_0"] == ["0.00,0.00", "2.00,0.50", "4.00,0.00"]
    assert shapes["paired_0"] == ["0.00,0.00", "1.00,0.00", "4.00,0.00"]
    assert shapes["uneven_0"] == [f"{4 * i / 7:.2f},0.00" for i in range(8)]
    assert "missing_0" not in shapes


def _parse_map(path):
    if path.suffix == ".osm":
        parser = OSMParser(lanelet2=True)
    elif path.suffix == ".xodr":
        parser = XODRParser()
    else:
        parser = NetXMLParser()
    return parser.parse(str(path))


@pytest.mark.integration
@pytest.mark.parametrize(
    "sample, converter, output",
    [
        # SUMO to OpenDRIVE has its own junction writer.
        ("NetXMLSamples/net.net.xml", Net2XodrConverter, "map.xodr"),
        ("NetXMLSamples/lefthand.net.xml", Net2XodrConverter, "map.xodr"),
        ("NetXMLSamples/roundabout.net.xml", Net2XodrConverter, "map.xodr"),
        ("NetXMLSamples/lefthand.net.xml", Net2OsmConverter, "map.osm"),
        # FourWayStop supplies speed limits. Cross leaves them unspecified.
        ("XodrSamples/FourWayStop.xodr", Xodr2NetConverter, "map.net.xml"),
        ("XodrSamples/cross.xodr", Xodr2OsmConverter, "map.osm"),
        ("OsmSamples/cross.osm", Osm2NetConverter, "map.net.xml"),
        ("OsmSamples/FourWayStop.osm", Osm2XodrConverter, "map.xodr"),
    ],
)
def test_map_conversion(tmp_path, sample, converter, output):
    source, target = CASES / sample, tmp_path / output
    result = converter().convert(str(source), str(target))
    assert Path(result) == target

    original = _parse_map(source)
    converted = _parse_map(target)
    assert len(converted.lanes) == len(original.lanes) > 0
    assert all(lane.centerline().length > 0 for lane in converted.lanes.values())
    if ".osm" not in (source.suffix, target.suffix):
        assert len(converted.junctions) == len(original.junctions) > 0

    # SUMO supplies 50 km/h when no speed is given and writes two decimal places in m/s.
    expected = [lane.speed_limit for lane in original.lanes.values()]
    actual = [lane.speed_limit for lane in converted.lanes.values()]
    if target.suffix == ".xml":
        expected = [50 / 3.6 if limit is None else limit for limit in expected]
    if all(limit is None for limit in expected):
        assert actual == expected
    else:
        assert sorted(actual) == pytest.approx(sorted(expected), abs=0.005)
