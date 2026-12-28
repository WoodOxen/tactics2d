# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Test shared interface direction sampling."""

from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import LineString

from tactics2d.map.element import Lane
from tactics2d.map.generator.road_segment.interface import (
    fit_road_approach,
    iter_approach_segments,
    project_interface_station,
)
from tactics2d.map.generator.road_segment.lane_geometry import pin_lane_centerline
from tactics2d.map.generator.road_surface import road_cross_section, sample_interface_frame


def test_pinned_lane_centerline_preserves_boundaries_and_refreshes_sampling_modes():
    left, right = (LineString([(0, y), (10, y)]) for y in (1, -1))
    tags = {"centerline": [[0, 0], [2, 0], [8, 0.25], [10, 0.5]]}
    lane = Lane("entry", left_side=left, right_side=right, custom_tags=tags)
    assert lane.centerline(None).equals_exact(lane.centerline(2.0), 0)
    pin_lane_centerline(lane, {"end": ([10, 0], [1, 0])})

    assert tags["centerline"][-1] == [10, 0.5]
    assert lane.left_side is left and lane.right_side is right
    for spacing in (None, 2.0):
        np.testing.assert_array_equal(lane.centerline(spacing).coords[-2:], [[9.5, 0], [10, 0]])


@pytest.mark.parametrize("window", [0.125, 0.1, 0.05])
@pytest.mark.parametrize("points", [[(0, 0), (10, 0), (10, 10)], [(0, 0), (0.01, 0.02)]])
def test_interface_frame_windows(window, points):
    line = LineString(points)
    for station in (0, line.length / 2, line.length):
        point, heading = sample_interface_frame(line, station, half_window_m=window)
        delta = np.subtract(
            line.interpolate(min(line.length, station + window)).coords[0],
            line.interpolate(max(0, station - window)).coords[0],
        )
        np.testing.assert_array_equal(point, line.interpolate(station).coords[0])
        assert heading == float(np.arctan2(delta[1], delta[0]))
        if window == 0.125:
            default_point, default_heading = sample_interface_frame(line, station)
            np.testing.assert_array_equal(default_point, point)
            assert default_heading == heading


@pytest.mark.parametrize("window", [0, -1, np.nan, np.inf])
def test_invalid_sampling_window(window):
    with pytest.raises(ValueError, match="half_window_m"):
        sample_interface_frame(LineString([(0, 0), (1, 0)]), 0, half_window_m=window)


def test_road_cross_section_uses_travel_direction_at_bend_and_ends():
    line = LineString([(0, 0), (2, 0), (2, 2)])
    np.testing.assert_allclose(road_cross_section(line, 0, 1.5).coords, [(0, -1.5), (0, 1.5)])
    np.testing.assert_allclose(road_cross_section(line, 4, 1.5).coords, [(3.5, 2), (0.5, 2)])
    diagonal = 1.5 / np.sqrt(2)
    expected = [(2 + diagonal, -diagonal), (2 - diagonal, diagonal)]
    np.testing.assert_allclose(road_cross_section(line, 2, 1.5).coords, expected)
    reverse = LineString(list(line.coords)[::-1])
    np.testing.assert_allclose(road_cross_section(reverse, 2, 1.5).coords, expected[::-1])


@pytest.mark.parametrize("flow", ["in", "out"])
@pytest.mark.parametrize("at_end", [False, True])
def test_approach_heading_on_overlapping_reference(flow, at_end):
    line = LineString([(0, 0), (15, 0), (15, 2), (13, 2), (13, 0), (2, 0)])
    socket = SimpleNamespace(point=(6.0, -0.5), heading=0.3, flow=flow)
    station = project_interface_station(line, socket.point, at_end=at_end)
    curve, heading = fit_road_approach(line, socket, 2.0, at_end=at_end, station=station)
    implicit, implicit_heading = fit_road_approach(line, socket, 2.0, at_end=at_end)

    assert heading == implicit_heading == (np.pi if (flow == "in") != at_end else 0.0)
    np.testing.assert_array_equal(implicit, curve)
    np.testing.assert_allclose(curve[0 if flow == "in" else -1], (8.0, 0.0), atol=1e-12)
    np.testing.assert_allclose(curve[-1 if flow == "in" else 0], socket.point, atol=1e-12)


@pytest.mark.parametrize("at_end", [True, False])
def test_approach_tails_use_the_endpoint_half_on_a_folded_road(at_end):
    road = [(0, 0), (15, 0), (15, 2), (13, 2), (13, 0), (2, 0)]
    zero, short, long = iter_approach_segments(road, (6, -0.5), (0.0, 2.0, 7.0), at_end)
    np.testing.assert_array_equal(zero, [(6, 0), (6, 0)])
    if at_end:
        np.testing.assert_array_equal(short, [(8, 0), (6, 0)])
        np.testing.assert_array_equal(long, [(13, 0), (6, 0)])
    else:
        np.testing.assert_array_equal(short, [(6, 0), (8, 0)])
        np.testing.assert_array_equal(long, [(6, 0), (13, 0)])
