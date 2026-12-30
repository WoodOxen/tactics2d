# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for the polyline geometry utilities."""

import numpy as np
import pytest
from shapely.geometry import (
    GeometryCollection,
    LineString,
    MultiLineString,
    MultiPoint,
    Point,
    Polygon,
)

from tactics2d.geometry.polyline import (
    _intersection_points,
    arc_length,
    chaikin,
    concatenate,
    curvature_stats,
    cut,
    cut_at_fraction,
    end_pose,
    endpoint_heading,
    endpoint_pairing_distances,
    find_intersection_point,
    first_self_intersection_fraction,
    has_self_intersection,
    heading_at_arc_length,
    interpolate_centerline,
    left_normals,
    left_normals_batch,
    line_heading,
    offset,
    point_at_arc_length,
    project_arc_length,
    remove_repeated_vertices,
    resample,
    sample_line_distances,
    sample_uniformly,
    segment_lengths_and_abs_curvatures,
    segment_lengths_and_curvatures,
    segment_lengths_and_turns,
    signed_distance_to_polyline,
    smooth_joint,
)

STRAIGHT = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]])
ELBOW = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]])
BOWTIE = np.array([[0.0, 0.0], [2.0, 2.0], [2.0, 0.0], [0.0, 2.0]])
# The second visit to the crossing is halfway along the final diagonal.
BOWTIE_FRACTION = (1.5 * np.sqrt(8) + 2) / (2 * np.sqrt(8) + 2)


def test_paired_lines_follow_directed_xy_lengths():
    left = LineString([(0, 2, 6), (2, 2, 4), (2, 4, 0)])
    right = LineString([(0, 0, 9), (0, 0, 9), (6, 0, 9)])
    center = interpolate_centerline(left, right, 3)
    np.testing.assert_allclose(center.coords, [(0, 1), (2.5, 1), (4, 2)])
    np.testing.assert_allclose(sample_line_distances(left, right, 3), np.sqrt([4, 5, 32]))
    np.testing.assert_allclose(
        sample_line_distances(left, right.reverse(), 3), np.sqrt([40, 5, 20])
    )


def test_endpoint_pairings_measure_both_ends_and_preserve_ties():
    start, end = (3, 4), (10, 0)
    assert endpoint_pairing_distances(STRAIGHT, start, end) == pytest.approx((5, 10 + np.sqrt(65)))
    assert endpoint_pairing_distances(STRAIGHT[::-1], start, end) == pytest.approx(
        (10 + np.sqrt(65), 5)
    )
    assert endpoint_pairing_distances(STRAIGHT, (5, 0), (5, 0)) == (10, 10)
    reversed_uint = STRAIGHT[::-1].astype(np.uint8)
    assert endpoint_pairing_distances(reversed_uint, reversed_uint[-1], reversed_uint[0]) == (20, 0)


def test_vertex_filter_uses_original_spacing():
    points = np.column_stack(([0, 1e-7, 1.75e-7, 2.5e-7, 4e-7, 4e-7], np.zeros(6)))
    result = remove_repeated_vertices(points)
    np.testing.assert_array_equal(result, points[[0, 4]])
    assert not np.shares_memory(points, result)
    np.testing.assert_array_equal(remove_repeated_vertices(points[:1]), points[:1])


def test_segment_lengths_and_signed_vertex_curvatures():
    # Unequal segments, both turn directions, a repeated point, and the length floor.
    points = [[0, 0], [2, 0], [2, 4], [2, 4], [2, 4 - 1e-10]]
    lengths, curvature = segment_lengths_and_curvatures(points)
    np.testing.assert_allclose(lengths, [2, 4, 0, 1e-10], atol=1e-16)
    np.testing.assert_allclose(curvature, [np.pi / 6, -np.pi / 4, -np.pi / 2e-9])
    lengths, curvature = segment_lengths_and_curvatures(points[:2])
    np.testing.assert_array_equal(lengths, [2])
    assert curvature.size == 0
    unsigned = np.array([[2, 3], [2, 1], [1, 1]], dtype=np.uint8)
    lengths, curvature = segment_lengths_and_curvatures(unsigned)
    np.testing.assert_array_equal(lengths, [2, 1])
    np.testing.assert_allclose(curvature, [-np.pi / 3])


@pytest.mark.math
@pytest.mark.parametrize("bad", [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], [[0.0, 0.0]]])
def test_offset_rejects_malformed_polylines(bad):
    """Inputs that are not (N, 2) with N >= 2 are rejected."""
    with pytest.raises(ValueError):
        offset(np.asarray(bad), 1.0)


@pytest.mark.math
def test_normals_and_pointwise_offsets_share_polyline_geometry():
    """Scalar and pointwise offsets use the same unit left normals."""
    np.testing.assert_allclose(left_normals(STRAIGHT), [[0.0, 1.0]] * 3)
    assert left_normals(np.empty((0, 2))).shape == (0, 2)
    np.testing.assert_allclose(left_normals(np.array([[1.0, 2.0]])), [[0.0, 0.0]])
    np.testing.assert_allclose(
        offset(STRAIGHT, np.array([0.0, 1.0, 2.0])), [[0.0, 0.0], [5.0, 1.0], [10.0, 2.0]]
    )
    with pytest.raises(ValueError, match="pointwise offset must have shape"):
        offset(STRAIGHT, np.ones(2))


@pytest.mark.math
def test_batch_normals_preserve_polyline_axes_and_inputs():
    points = np.stack((ELBOW, ELBOW[::-1], STRAIGHT[[0, 0, 1]])).astype(np.int32)
    original = points.copy()
    expected = np.stack([left_normals(line) for line in points])
    np.testing.assert_array_equal(left_normals_batch(points), expected)
    np.testing.assert_array_equal(points, original)
    assert left_normals_batch(points[:, :0]).shape == (3, 0, 2)
    with pytest.raises(ValueError):
        left_normals(points)


@pytest.mark.math
def test_batch_normals_preserve_tiny_segments_and_zero_tangents():
    lines = np.array([[[0, 0], [0, 0]], [[0, 0], [3, 4]], [[0, 0], [0, 5e-13]]])
    lines.setflags(write=False)
    expected = np.array([[0, 0], [-0.8, 0.6], [-5e-13, 0]])
    np.testing.assert_allclose(
        left_normals_batch(lines), np.repeat(expected[:, None], 2, axis=1), rtol=1e-15, atol=0
    )


@pytest.mark.math
def test_arc_length_queries_clamp_and_follow_the_segment():
    """Projection and sampling report the arc-length coordinate, clamped to the extent."""
    assert project_arc_length(STRAIGHT, np.array([4.0, 3.0])) == pytest.approx(4.0)
    assert project_arc_length(STRAIGHT, np.array([-5.0, 0.0])) == pytest.approx(0.0)
    assert project_arc_length(ELBOW, np.array([12.0, 6.0])) == pytest.approx(16.0)

    np.testing.assert_allclose(point_at_arc_length(STRAIGHT, 5.0), [5.0, 0.0])
    np.testing.assert_allclose(point_at_arc_length(STRAIGHT, 99.0), [10.0, 0.0])
    assert heading_at_arc_length(ELBOW, 4.0) == pytest.approx(0.0)
    assert heading_at_arc_length(ELBOW, 15.0) == pytest.approx(np.pi / 2)

    with pytest.raises(ValueError, match="point must have shape"):
        project_arc_length(STRAIGHT, np.array([1.0, 2.0, 3.0]))


@pytest.mark.math
def test_endpoint_headings_and_end_pose():
    assert endpoint_heading(ELBOW) == pytest.approx(0.0)
    assert endpoint_heading(ELBOW, at_end=True) == pytest.approx(np.pi / 2)
    point, heading = end_pose(ELBOW)

    np.testing.assert_allclose(point, [10.0, 10.0])
    assert heading == pytest.approx(np.pi / 2)


@pytest.mark.math
def test_curvature_stats_report_zero_and_a_constant_radius_arc():
    """Straight runs carry no curvature; a quarter circle of radius 10 reports 1/10."""
    straight = curvature_stats(np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]))
    assert straight["max_abs_curvature"] == 0.0

    angles = np.linspace(0.0, np.pi / 2, 20)
    arc = np.column_stack([10.0 * np.sin(angles), 10.0 * (1.0 - np.cos(angles))])
    stats = curvature_stats(arc)
    assert stats["max_abs_curvature"] == pytest.approx(1.0 / 10.0, rel=0.02)
    assert stats["max_abs_curvature_rate"] < 1e-2


@pytest.mark.math
@pytest.mark.parametrize(
    "points, expected",
    [
        pytest.param(BOWTIE, BOWTIE_FRACTION, id="last-segment"),
        pytest.param(1e-6 * BOWTIE, BOWTIE_FRACTION, id="micrometers"),
        # After 12 m the path turns west, crossing x=2 before x=0.
        pytest.param(
            [(0, 0), (0, 2), (2, 2), (2, -2), (3, -2), (3, 1), (-1, 1), (-1, 0)],
            13 / 17,
            id="travel-order",
        ),
        pytest.param(ELBOW, None, id="corner"),
        pytest.param(ELBOW[[0, 1, 1, 2]], None, id="repeated-vertex"),
        pytest.param(ELBOW[[0, 1, 2, 0]], None, id="closed-triangle"),
    ],
)
def test_first_self_intersection_fraction(points, expected):
    assert has_self_intersection(points) is (expected is not None)
    fraction = first_self_intersection_fraction(points)
    if expected is None:
        assert fraction is None
    else:
        assert fraction == pytest.approx(expected)


@pytest.mark.math
def test_missing_vertex_does_not_create_a_crossing():
    points = [(0, 0), (2, 0), (1, 1), (np.nan, np.nan), (4, -1), (0, -1)]
    assert first_self_intersection_fraction(points) is None


@pytest.mark.math
def test_chaikin_rounds_the_corner_and_keeps_endpoints():
    smoothed = chaikin(ELBOW, iterations=2)
    np.testing.assert_allclose(smoothed[[0, -1]], ELBOW[[0, -1]])
    np.testing.assert_allclose(smoothed[5:7], [[8.125, 0.625], [9.375, 1.875]])


@pytest.mark.math
def test_fractional_cut_keeps_the_prefix():
    np.testing.assert_allclose(cut_at_fraction(STRAIGHT, 0.25), [[0, 0], [2.5, 0]])
    np.testing.assert_allclose(cut_at_fraction(ELBOW, 0.75), [[0, 0], [10, 0], [10, 5]])


@pytest.mark.math
def test_resample_spaces_the_requested_number_of_points():
    """Resampling returns exactly n points, evenly spaced by arc length."""
    points = resample(STRAIGHT, 5)

    assert points.shape == (5, 2)
    np.testing.assert_allclose(points[:, 0], np.linspace(0.0, 10.0, 5))


@pytest.mark.math
def test_resample_degenerate_inputs():
    assert resample(np.empty((0, 2)), 4).shape == (0, 2)
    np.testing.assert_array_equal(resample(STRAIGHT, 1), STRAIGHT[:1])
    np.testing.assert_array_equal(resample(STRAIGHT, 0), STRAIGHT[:1])
    np.testing.assert_array_equal(resample(STRAIGHT[:1], 3), STRAIGHT[:1])
    np.testing.assert_array_equal(resample([[1, 0], [1, 1e-10]], 4), [[1, 0]] * 4)
    with pytest.raises(ValueError, match="shape"):
        resample([[1, 0, 0], [2, 0, 0]], 4)


@pytest.mark.math
def test_resample_uneven_segments_with_repeated_vertices():
    points = np.column_stack((np.arange(52), np.arange(52) % 3)).astype(float)
    points[2:6] = points[1]
    points[-1] = points[-2]
    points.setflags(write=False)
    line = LineString(points)
    expected = [line.interpolate(s, normalized=True).coords[0] for s in np.linspace(0, 1, 37)]
    samples = resample(points, 37)
    np.testing.assert_allclose(samples, expected, atol=1e-12, rtol=0)
    # Both paths must use the exact same interpolation stations.
    positions, _, _ = sample_uniformly(points, 0.0, arc_length(points), 37)
    np.testing.assert_array_equal(samples, positions)


@pytest.mark.math
def test_find_intersection_point_picks_by_rule():
    """Overlaps expose two candidate points, chosen by the pick rule; a miss is None."""
    long_line = LineString([(0.0, 0.0), (10.0, 0.0)])
    overlap = LineString([(2.0, 0.0), (6.0, 0.0)])

    assert find_intersection_point(long_line, overlap).x == pytest.approx(2.0)
    assert find_intersection_point(long_line, overlap, pick="last_on_line1").x == pytest.approx(6.0)
    # The same two points, measured along the other line.
    assert find_intersection_point(overlap, long_line, pick="first_on_line2").x == pytest.approx(
        2.0
    )
    assert find_intersection_point(overlap, long_line, pick="last_on_line2").x == pytest.approx(6.0)
    # Crossing lines share one point whatever the rule; parallel ones share none.
    vertical = LineString([(5.0, -5.0), (5.0, 5.0)])
    assert find_intersection_point(long_line, vertical, pick="leftmost").x == pytest.approx(5.0)
    assert find_intersection_point(long_line, LineString([(0.0, 1.0), (10.0, 1.0)])) is None


@pytest.mark.math
def test_intersection_points_cover_the_shapely_geometry_types():
    """Points, lines and collections yield their corners; empty and polygon inputs do not."""
    multipoint = _intersection_points(MultiPoint([(0.0, 0.0), (1.0, 1.0)]))
    collection = _intersection_points(
        GeometryCollection([Point(0.0, 0.0), MultiLineString([[(0.0, 0.0), (1.0, 0.0)]])])
    )

    def coords(geometries):
        return [tuple(map(float, geometry.coords[0])) for geometry in geometries]

    assert coords(multipoint) == [(0.0, 0.0), (1.0, 1.0)]
    # A collection contributes the points of every member it holds.
    assert coords(collection) == [(0.0, 0.0), (0.0, 0.0), (1.0, 0.0)]
    assert _intersection_points(LineString()) == []
    assert _intersection_points(Polygon([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)])) == []


@pytest.mark.math
def test_cut_keeps_the_requested_side_of_the_cut_point():
    """Cutting returns one side of the projected point, which is inserted in the result."""
    line = LineString(ELBOW)

    np.testing.assert_allclose(
        cut(line, Point(10.0, 2.5), keep="before"), [[0.0, 0.0], [10.0, 0.0], [10.0, 2.5]]
    )
    np.testing.assert_allclose(
        cut(line, Point(10.0, 2.5), keep="after"), [[10.0, 2.5], [10.0, 10.0]]
    )

    with pytest.raises(ValueError, match="keep must be"):
        cut(line, Point(1.0, 0.0), keep="middle")


@pytest.mark.math
def test_smooth_joint_rounds_a_right_angle_and_skips_the_rest():
    """A perpendicular joint gets an arc; separated, smooth and degenerate ones get None."""
    incoming = np.array([[0.0, -4.0], [0.0, -2.0], [0.0, 0.0]])

    arc = smooth_joint(incoming, np.array([[0.0, 0.0], [2.0, 0.0], [4.0, 0.0]]))
    assert arc is not None
    assert np.all(np.linalg.norm(arc - np.array([0.0, 0.0]), axis=1) >= 0.01)

    assert smooth_joint(incoming, np.array([[1.0, 0.0], [3.0, 0.0]])) is None
    assert smooth_joint(incoming, np.array([[0.0, 0.0], [0.0, 2.0]])) is None


@pytest.mark.math
def test_concatenate_joins_touching_polylines():
    """Shared endpoints are merged, gapped polylines are stacked, a kink gains an arc."""
    merged = concatenate([np.array([[0.0, 0.0], [1.0, 0.0]]), np.array([[1.0, 0.0], [3.0, 0.0]])])
    np.testing.assert_allclose(merged, [[0.0, 0.0], [1.0, 0.0], [3.0, 0.0]])

    gapped = concatenate([np.array([[0.0, 0.0], [1.0, 0.0]]), np.array([[5.0, 0.0], [6.0, 0.0]])])
    assert gapped.shape == (4, 2)
    origin = np.array([500000, 5500000])
    shifted = concatenate([origin + gapped[:2], origin + gapped[2:]])
    np.testing.assert_allclose(shifted - origin, gapped)
    np.testing.assert_allclose(concatenate([merged[:2], merged[1:2], merged[1:]]), merged)

    kinked = concatenate([np.array([[0.0, -4.0], [0.0, 0.0]]), np.array([[0.0, 0.0], [4.0, 0.0]])])
    assert kinked.shape[0] > 3
    np.testing.assert_allclose(kinked[-1], [4.0, 0.0])
    assert concatenate([]) is None


@pytest.mark.math
def test_signed_distance_to_polyline_signs_by_side():
    """Distances are negative on the left of the direction and positive on the right."""
    distances = signed_distance_to_polyline(
        np.array([[5.0, 2.0], [5.0, -2.0], [5.0, 0.0]]), STRAIGHT
    )
    np.testing.assert_allclose(distances, [-2.0, 2.0, 0.0], atol=1e-12)

    # Inside a counter-clockwise ring is the left side, so distances are negative.
    ring = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    np.testing.assert_allclose(
        signed_distance_to_polyline(np.array([[0.5, 0.5]]), ring, cyclic=True), [-0.5]
    )

    with pytest.raises(ValueError, match="zero-length segment"):
        signed_distance_to_polyline(np.array([[1.0, 1.0]]), np.array([[0.0, 0.0], [0.0, 0.0]]))


def test_signed_turns_and_unsigned_curvature_batches():
    paths = np.array([ELBOW, ELBOW[::-1]])
    paths.setflags(write=False)
    lengths, curvature = segment_lengths_and_abs_curvatures(paths, min_spacing=1e-6)
    np.testing.assert_allclose(lengths, [[10, 10], [10, 10]])
    np.testing.assert_allclose(curvature, np.full((2, 1), np.pi / 20))
    for path, sign in zip(paths, (1, -1)):
        lengths, turns = segment_lengths_and_turns(path)
        np.testing.assert_allclose(lengths, [10, 10])
        np.testing.assert_allclose(turns, [sign * np.pi / 2])

    west = np.array([[1.0, -0.01], [0.0, 0.0], [-1.0, -0.01]])
    np.testing.assert_allclose(segment_lengths_and_turns(west)[1], [2 * np.arctan(0.01)])


def test_tiny_and_repeated_segments_preserve_stations():
    points = [[0, 0], [1e-9, 0], [1e-9, 1e-9], [1e-9, 1e-9]]
    lengths, curvature = segment_lengths_and_abs_curvatures(points, min_spacing=1e-6)
    np.testing.assert_allclose(lengths, [1e-9, 1e-9, 0])
    np.testing.assert_allclose(curvature, [np.pi / 2e-6, 0])
    with pytest.raises(ValueError, match="shape"):
        segment_lengths_and_abs_curvatures(np.ones((4, 3)), min_spacing=1e-6)
    with pytest.raises(ValueError, match="min_spacing"):
        segment_lengths_and_abs_curvatures(points, min_spacing=0)


def test_line_heading_uses_clipped_half_meter_offsets():
    line = LineString(ELBOW)
    assert line_heading(line, 0) == pytest.approx(0)
    assert line_heading(line, 9.75) == pytest.approx(np.arctan2(0.25, 0.75))
    assert line_heading(line, 10) == pytest.approx(np.pi / 4)
    assert line_heading(line, 20) == pytest.approx(np.pi / 2)
