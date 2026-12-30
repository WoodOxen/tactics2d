# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Test NuPlan map parsing with synthetic GeoPackage layers."""

import geopandas as gpd
import pandas as pd
import pyogrio
import pytest
import shapely
from shapely.geometry import LineString, Point, Polygon, box

from tactics2d.dataset_parser import NuPlanParser

pytestmark = pytest.mark.dataset_parser


_NUPLAN_LINK_POLYGONS = "gen_lane_connectors_scaled_width_polygons"
_NUPLAN_LINK_SHAPE = Polygon([(10, -5), (10, 5), (15, 3), (15, -3)])


def _write_nuplan(path, missing, *, invalid_outline=False, speeds=None):
    """Build a projected map with sparse polygon FIDs and a partial connector network."""
    meta = pd.DataFrame({"key": ["projectedCoordSystem"], "value": ["EPSG:3857"]})
    pyogrio.write_dataframe(meta, path, layer="meta")

    def write(layer, geometry, crs="EPSG:3857", **fields):
        frame = gpd.GeoDataFrame(geometry=geometry, crs=crs).assign(**fields)
        if layer in ("lanes_polygons", _NUPLAN_LINK_POLYGONS):
            frame = frame.to_crs("EPSG:4326")
        elif layer == "baseline_paths" and missing == "none":
            frame.geometry = shapely.force_2d(frame.geometry)
        elif missing == "all" and layer in ("stop_polygons", "traffic_lights"):
            frame = frame.iloc[:0]
        pyogrio.write_dataframe(frame, path, layer=layer)

    sides = [LineString([(0, y), (10, y)]) for y in (1, -1)]
    write("boundaries", sides, fid=[11, 12], boundary_type_fid=[0, 2])
    left, right = {
        "none": ([11, 11, 11], [12, 12, 12]),
        "some": ([11, 99, 11], [12, 12, 98]),
        "all": ([99, 99, 99], [98, 98, 98]),
    }[missing]
    keys = dict(fid=[21, 22, 23])
    if missing != "none":
        keys = dict(fid=[101, 205, 307], lane_fid=[21, 22, 23])
    if speeds is not None:
        keys["speed_limit_mps"] = speeds
    write(
        "lanes_polygons",
        [box(0, -y, 10, y) for y in (2, 3, 4)],
        lane_index=[0, 1, 2],
        lane_group_fid=1,
        left_boundary_fid=left,
        right_boundary_fid=right,
        from_edge_fid=1,
        to_edge_fid=2,
        **keys,
    )
    center = LineString([(5, 0, 7), (0, 0, 6)])
    write(
        "baseline_paths",
        [LineString([(10, 0, 9), (7, 0, 8), (5, 0, 7)]), center, center],
        lane_fid=[21, 21, None],
        lane_connector_fid=[None, None, 31],
    )
    write(
        "lane_connectors",
        [center] * 3,
        fid=[31, 33, 34],
        exit_lane_fid=[21, 21, 23],
        entry_lane_fid=[22, 22, 99],
        intersection_fid=41,
        turn_type_fid=0,
        traffic_light_stop_line_fids="51",
    )
    # Both polygons for 31 have the same bounds but only the last shape applies.
    # 32 has no connector, 33 has no polygon.
    polygon = box(0, -2, 10, 2)
    outline = None if invalid_outline else _NUPLAN_LINK_SHAPE
    write(
        _NUPLAN_LINK_POLYGONS,
        [_NUPLAN_LINK_SHAPE.envelope, polygon, outline, polygon],
        fid=[401, 503, 607, 701],
        lane_connector_fid=[31, 32, 31, 34],
        left_boundary_fid=[None, None, left[-1], 11],
        right_boundary_fid=[98, 98, right[-1], 12],
        from_edge_fid=2,
        to_edge_fid=3,
    )
    write("intersections", [polygon], fid=41)
    areas = ("generic_drivable_areas", "carpark_areas", "walkways", "road_segments")
    for fid, layer in enumerate(areas, 42):
        write(layer, [polygon], fid=fid)
    write("crosswalks", [polygon], fid=46, lane_fids="21, 99", is_marked=True)
    write("stop_polygons", [polygon], fid=51, lane_fids="21", lane_connector_fids="31")
    write("traffic_lights", [Point(0.0001, 0, 5)], fid=52, crs="EPSG:4326")


@pytest.fixture
def nuplan_file(tmp_path, monkeypatch):
    def make(missing, **options):
        path = tmp_path / "map.gpkg"
        # Skip per-layer disk sync only when creating this disposable test map.
        with monkeypatch.context() as patch:
            patch.setenv("OGR_SQLITE_SYNCHRONOUS", "OFF")
            _write_nuplan(path, missing, **options)
        return path

    return make


@pytest.mark.integration
@pytest.mark.parametrize(
    "missing, fids", [("none", []), ("some", [205, 307]), ("all", [101, 205, 307])]
)
def test_nuplan_projected_outlines_and_lane_links(nuplan_file, monkeypatch, missing, fids):
    path = nuplan_file(missing)
    reads = []
    read = pyogrio.read_dataframe

    def record_polygons(path, **kwargs):
        frame = read(path, **kwargs)
        layer = kwargs["layer"]
        if layer in ("lanes_polygons", _NUPLAN_LINK_POLYGONS):
            reads.append((layer, sorted(frame.index)))
            return frame.iloc[::-1]  # Match by polygon FID even if GDAL reorders rows.
        return frame

    monkeypatch.setattr(pyogrio, "read_dataframe", record_polygons)
    map_ = NuPlanParser().parse_map(path.name, str(path.parent))
    expected = [("lanes_polygons", fids), (_NUPLAN_LINK_POLYGONS, [607])]
    assert reads == (expected if fids else [])
    for i, fid in enumerate((101, 205, 307)):
        height = i + 2 if fid in fids else 1
        bounds = map_.lanes[str(21 + i)].geometry.bounds
        assert bounds == pytest.approx((0, -height, 10, height), abs=1e-8)

    assert set(map_.lanes) == {"21", "22", "23", "31", "34"}
    lane, right, link = (map_.lanes[key] for key in ("21", "22", "31"))
    expected_shape = _NUPLAN_LINK_SHAPE if fids else box(0, -1, 10, 1)
    assert link.geometry.hausdorff_distance(expected_shape.exterior) < 1e-8
    assert (link.right_side is None) == bool(fids)
    assert all(
        key in map_.roadlines
        for element in map_.lanes.values()
        for side in element.line_ids.values()
        for key in side
    )
    if fids:
        assert right.custom_tags["missing_line_ids"]["left"] == ["99"]
        assert link.custom_tags["missing_line_ids"]["right"] == ["98"]
    else:
        assert "missing_line_ids" not in link.custom_tags
    assert lane.subtype == "road"
    assert lane.speed_limit is None
    assert list(lane.explicit_centerline.coords) == [(10, 0), (7, 0), (5, 0)]
    assert right.explicit_centerline is None
    assert list(link.explicit_centerline.coords) == [(5, 0), (0, 0)]
    assert lane.right_neighbors == {"22"}
    assert right.left_neighbors == {"21"}
    assert lane.successors == {"31"}
    assert link.predecessors == {"21"}
    assert link.successors == {"22"}
    assert right.predecessors == {"31"}
    assert not map_.lanes["34"].successors
    assert link.custom_tags["traffic_light_stop_line_fids"] == ["51"]
    assert map_.areas["46"].custom_tags["lane_ids"] == ["21", "99"]
    assert map_.junctions["41"].custom_tags["intersection_type_fid"] == -1
    if missing == "all":
        assert not map_.regulations
    else:
        assert map_.regulations["51"].ways == {"21": "refers", "31": "refers"}
        assert map_.regulations["52"].position.coords[0] == pytest.approx((11.132, 0), abs=0.001)


@pytest.mark.integration
@pytest.mark.parametrize("suffix", [".tactics", ".pt"])
def test_nuplan_speed_and_boundary_roundtrip(tmp_path, nuplan_file, suffix, roundtrip_map):
    if suffix == ".pt":
        pytest.importorskip("torch")
    path = nuplan_file("some", speeds=[11.5, None, 12.5])
    map_ = NuPlanParser().parse_map(str(path))
    restored = roundtrip_map(map_, tmp_path / f"map{suffix}")
    assert restored.lanes["21"].speed_limit == 11.5
    lane = restored.lanes["22"]
    assert lane.speed_limit is None
    assert lane.line_ids == {"left": [], "right": ["12"]}
    assert lane.custom_tags["missing_line_ids"] == {"left": ["99"]}
    assert lane.geometry.equals(map_.lanes["22"].geometry)


@pytest.mark.integration
@pytest.mark.parametrize(
    "boundaries, options, error",
    [
        ("none", {"speeds": [11.5, -1.0, 12.5]}, "Invalid speed limit on lane '22'"),
        ("none", {"speeds": [11.5, float("inf"), 12.5]}, "Invalid speed limit on lane '22'"),
        ("some", {"invalid_outline": True}, "Missing polygon exterior.*FID 607"),
    ],
    ids=["negative-speed", "infinite-speed", "missing-exterior"],
)
def test_nuplan_rejects_invalid_lane_data(nuplan_file, boundaries, options, error):
    path = nuplan_file(boundaries, **options)
    with pytest.raises(ValueError, match=error):
        NuPlanParser().parse_map(str(path))
