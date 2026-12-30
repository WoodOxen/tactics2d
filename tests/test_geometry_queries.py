# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Test surface coverage and bounded route projection."""

import numpy as np
import pytest
from shapely.geometry import box
from shapely.ops import unary_union

from tactics2d.geometry.frenet import project_route_progress
from tactics2d.geometry.spatial import SurfaceIndex

LOOP = ([(0, 0), (10, 0), (10, 1), (0, 1)], [0, 10, 11, 21])
REPEATED_START = ([(0, 0), (0, 0), (10, 0)], [0, 0, 10])


@pytest.mark.parametrize("buffer_m", [0, 0.2])
@pytest.mark.parametrize("footprint", [box(1, 1, 2, 2), box(9, 1, 11, 2), box(20, 20, 21, 21)])
def test_local_surface_matches_union(buffer_m, footprint):
    polygons = [box(0, 0, 5, 5), box(5, 0, 10, 5)]
    index = SurfaceIndex(polygons, buffer_m)
    surface = unary_union(polygons)
    if buffer_m:
        surface = surface.buffer(buffer_m)
    expected = footprint.difference(surface).area / footprint.area
    assert index.outside_fraction(footprint) == pytest.approx(expected, abs=1e-14)
    assert index.polygons == polygons


def test_empty_surface_and_gap():
    footprint = box(4, 1, 6, 2)
    assert SurfaceIndex([], 0).outside_fraction(footprint) == 1
    assert SurfaceIndex([box(0, 0, 4, 5), box(6, 0, 10, 5)], 0).outside_fraction(footprint) == 1


@pytest.mark.parametrize(
    "route, point, current, expected",
    [
        pytest.param(LOOP, [5, 0.9], 4, 5, id="outbound"),
        pytest.param(LOOP, [5, 0.9], 16, 16, id="return"),
        pytest.param(REPEATED_START, [-1, 0], 4, 2, id="lower-bound"),
        pytest.param(REPEATED_START, [11, 0], 4, 7, id="upper-bound"),
        pytest.param(REPEATED_START, [5, 2], 4, 5, id="zero-length-segment"),
    ],
)
def test_route_projection_stays_in_window(route, point, current, expected):
    points, lengths = (np.array(values, dtype=float) for values in route)
    assert project_route_progress(point, points, lengths, current, 2, 3) == expected
    np.testing.assert_array_equal(lengths, route[1])
