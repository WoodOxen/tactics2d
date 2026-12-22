# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for GIS roadline parsing."""

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import GeometryCollection, LineString, MultiLineString, Point, Polygon

from tactics2d.map.parser import GISParser

pytestmark = pytest.mark.map_parser

FEET_CRS = "+proj=utm +zone=10 +datum=WGS84 +units=ft"


def test_shapefiles_preserve_feature_and_part_order_in_metres(tmp_path):
    first = tmp_path / "first.shp"
    second = tmp_path / "second.shp"
    single = LineString([(0, 0, 7), (10, 0, 8)])
    multi = MultiLineString([[(20, 5, 3), (10, 5, 2)], [(0, -5, 1), (5, -5, 0)]])
    last = LineString([(-5, 0), (-5, 10)])
    gpd.GeoDataFrame({"LINEWIDTH": [0, 4]}, geometry=[single, multi], crs=FEET_CRS).to_file(first)
    gpd.GeoDataFrame(geometry=[last], crs=FEET_CRS).to_file(second)

    map_ = GISParser().parse([str(first), str(second)])

    assert list(map_.roadlines) == ["0", "1", "2", "3"]
    for roadline, source in zip(map_.roadlines.values(), [single, *multi.geoms, last]):
        expected = np.asarray(source.coords)[:, :2] * 0.3048
        np.testing.assert_allclose(roadline.shape, expected)
        assert roadline.color == "black"
        assert roadline.width == 1.0
    assert map_.boundary == (-2, 7, -2, 4)
    assert map_.query_point((0, 0)) == ["0"]


def test_only_top_level_line_features_create_roadlines(tmp_path):
    path = tmp_path / "mixed.gpkg"
    nested = GeometryCollection([LineString([(30, 40), (40, 50)])])
    polygon = Polygon([(50, 50), (60, 50), (50, 60)])
    line = LineString([(0, 0), (10, 10)])
    features = [Point(100, 100), None, nested, polygon, line]
    gpd.GeoDataFrame(geometry=features, crs=FEET_CRS).to_file(path)

    map_ = GISParser().parse(str(path))

    assert list(map_.roadlines) == ["0"]
    np.testing.assert_allclose(map_.roadlines["0"].shape, [(0, 0), (3.048, 3.048)])


def test_individual_row_loaders_advance_ids_per_part():
    parser = GISParser()
    line = LineString([(0, 0), (10, 10)])
    rows = gpd.GeoDataFrame(geometry=[line, MultiLineString([line, line.reverse()])])

    single, next_id = parser.load_roadline(rows.iloc[0], 7)
    parts, lane, next_id = parser.load_lane(rows.iloc[1], next_id)

    assert [single.id_, parts[0].id_, parts[1].id_] == ["7", "8", "9"]
    assert next_id == 10
    assert lane is None
    np.testing.assert_allclose(parts[0].shape, single.shape)
    np.testing.assert_allclose(parts[1].shape, single.shape[::-1])
