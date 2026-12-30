# Copyright (C) 2025, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for curve interpolation and vehicle path sampling."""

import numpy as np
import pytest
from scipy.integrate import quad_vec
from scipy.special import comb

from tactics2d.interpolator import (
    Bezier,
    BSpline,
    CubicSpline,
    Dubins,
    DubinsPath,
    ParamPoly3,
    ReedsShepp,
    ReedsSheppPath,
    Spiral,
)
from tactics2d.interpolator.param_poly3 import split_polyline

pytestmark = pytest.mark.math


def test_param_poly3_sampling_keeps_the_default_and_endpoints():
    # The local u-axis points north. The two parameter ranges differ for a 2 m segment.
    args = dict(
        length=2.0,
        start_point=(2.0, 3.0),
        heading=np.pi / 2,
        aU=0,
        bU=1,
        cU=0,
        dU=0,
        aV=0,
        bV=0,
        cV=0,
        dV=0,
    )
    default = ParamPoly3.get_curve(**args)
    assert default.shape == (100, 2)
    np.testing.assert_allclose(default[[0, -1]], [[2, 3], [2, 4]])
    samples = ParamPoly3.get_curve(**args, p_range_type="arcLength", n_interpolation=3)
    np.testing.assert_allclose(samples, [[2, 3], [2, 4], [2, 5]])
    with pytest.raises(ValueError, match="n_interpolation must be at least 2"):
        ParamPoly3.get_curve(**args, n_interpolation=1)


def test_split_polyline_interpolates_cuts_and_keeps_corners():
    # Halfway along this 17 m path is 4.5 m up the vertical edge.
    points = np.array([[0, 0], [4, 0], [4, 10], [7, 10]])
    first, second = split_polyline(points, max_seg_length=10)
    np.testing.assert_array_equal(first, [[0, 0], [4, 0], [4, 4.5]])
    np.testing.assert_array_equal(second, [[4, 4.5], [4, 10], [7, 10]])


@pytest.mark.parametrize(
    "points, limit, cuts",
    [
        ([(0, 0), (6, 0), (6, 0), (6, 2)], 2, [(0, 0), (2, 0), (4, 0), (6, 0), (6, 2)]),
        # Repeated additions of sqrt(2) can move a cut just past an existing vertex.
        ([(i, i) for i in range(9)], 1.5, [(i, i) for i in range(9)]),
    ],
)
def test_split_polyline_keeps_one_copy_of_each_cut_per_segment(points, limit, cuts):
    segments = split_polyline(points, max_seg_length=limit)
    np.testing.assert_array_equal(segments, np.stack((cuts[:-1], cuts[1:]), axis=1))


def test_param_poly3_two_points_give_uniform_straight_line():
    x, y, hdg, length, *coeffs = ParamPoly3.fit(np.array([[1, 2], [1, 10]]))
    samples = ParamPoly3.get_curve(length, (x, y), hdg, *coeffs, n_interpolation=3)
    np.testing.assert_allclose(samples, [[1, 2], [1, 6], [1, 10]], rtol=0, atol=1e-12)


@pytest.mark.parametrize("count", [None, 2, 3], ids=["default", "endpoints", "midpoint"])
def test_two_point_b_spline(count):
    controls = np.array([[0.0, 1.0], [2.0, 5.0]])
    original = controls.copy()
    if count is None:
        # The default degree is zero, so each control point occupies half the samples.
        np.testing.assert_array_equal(BSpline.get_curve(controls), np.repeat(original, 50, axis=0))
    else:
        curve = BSpline.get_curve(
            control_points=controls,
            knot_vectors=np.array([0.0, 0.0, 1.0, 1.0]),
            degree=1,
            n_interpolation=count,
        )
        np.testing.assert_allclose(curve, np.linspace(original[0], original[1], count))
    np.testing.assert_array_equal(controls, original)


def test_b_spline_quadratic_with_repeated_knots():
    controls = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]])
    knots = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    curve = BSpline.get_curve(controls, knots, degree=2, n_interpolation=5)
    np.testing.assert_allclose(curve[:, 0], np.linspace(0, 2, 5))
    np.testing.assert_allclose(curve[:, 1], [0, 0.375, 0.5, 0.375, 0])


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"degree": -1}, "Degree must be non-negative"),
        ({"n_interpolation": 1}, "n_interpolation must be at least 2"),
        ({"knot_vectors": np.zeros(4)}, "Need at least two internal knots"),
        ({"knot_vectors": np.array([0.0, 2.0, 1.0, 3.0])}, "non-decreasing"),
        ({"knot_vectors": np.arange(5.0)}, "Expected 4 knots"),
    ],
)
def test_b_spline_invalid_inputs(kwargs, message):
    with pytest.raises(ValueError, match=message):
        BSpline.get_curve(np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]]), **kwargs)


@pytest.mark.smoke
def test_bezier_batch_matches_scalar_curves():
    controls = np.array(
        [[[0.0, 0.0], [1.0, 2.0], [3.0, 0.0]], [[1.0, -1.0], [2.0, 3.0], [4.0, 2.0]]]
    )
    batch = Bezier.get_curves(controls, n_interpolation=17)
    scalar = np.stack([Bezier.get_curve(control, n_interpolation=17) for control in controls])
    assert batch.shape == (2, 17, 2)
    np.testing.assert_allclose(batch, scalar)


@pytest.mark.parametrize(
    "points, count",
    [
        pytest.param([[1, 1], [3, 5]], 2, id="linear-endpoints"),
        pytest.param([[2, 3], [2, 3], [2, 3]], 7, id="constant"),
        pytest.param([[0, 0], [0.5, 100], [1, 0]], 17, id="high-curvature"),
        pytest.param([[0, 0], [1, 1], [-1, 1], [0, 0]], 17, id="closed"),
        pytest.param([[0, 0], [1, 2], [2, -1], [3, 1], [4, -2], [5, 0]], 100, id="quintic"),
    ],
)
def test_bezier_matches_bernstein_polynomial(points, count):
    controls = np.asarray(points)
    order = len(controls) - 1
    curve = Bezier.get_curve(control_points=controls, order=order, n_interpolation=count)

    # Comparing ordered samples also checks curve orientation and endpoint interpolation.
    t = np.linspace(0, 1, count)[:, None]
    i = np.arange(order + 1)
    weights = comb(order, i) * t**i * (1 - t) ** (order - i)
    np.testing.assert_allclose(curve, weights @ points, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "sample, shape, kwargs, message",
    [
        (Bezier.get_curve, (2, 2), {"order": 0}, "Order must be greater"),
        (Bezier.get_curve, (4, 2), {"order": 2}, "Number of control points"),
        (Bezier.get_curve, (4, 3), {}, "Control points should have shape"),
        (Bezier.get_curve, (3,), {}, "Control points should have shape"),
        (Bezier.get_curve, (3, 2), {"n_interpolation": 1}, "n_interpolation must be at least 2"),
        (Bezier.get_curves, (1, 1, 2), {}, "Control points should have shape"),
        (
            Bezier.get_curves,
            (1, 2, 2),
            {"n_interpolation": 1},
            "n_interpolation must be at least 2",
        ),
    ],
    ids=["zero-order", "wrong-order", "xyz", "flat", "one-sample", "batch-point", "batch-sample"],
)
def test_bezier_invalid_inputs(sample, shape, kwargs, message):
    with pytest.raises(ValueError, match=message):
        sample(np.zeros(shape), **kwargs)


@pytest.mark.parametrize(
    "options, heights",
    [
        pytest.param({}, 1 - abs(np.linspace(-1, 1, 100)), id="default"),
        pytest.param({"boundary_type": 1, "n_interpolation": 2}, [0, 0], id="endpoints"),
        # With zero second derivatives at the ends the first segment is (3x - x³) / 2.
        pytest.param(
            {
                "first_derivatives": (0.0, 0.0),
                "boundary_type": CubicSpline.BoundaryType.Natural,
                "n_interpolation": 5,
            },
            [0, 11 / 16, 1, 11 / 16, 0],
            id="natural",
        ),
    ],
)
def test_three_point_cubic_spline(options, heights):
    controls = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]])
    original = controls.copy()
    curve = CubicSpline.get_curve(control_points=controls, **options)
    expected = np.column_stack((np.linspace(0, 2, len(heights)), heights))
    np.testing.assert_allclose(curve, expected, atol=1e-12)
    np.testing.assert_array_equal(controls, original)


@pytest.mark.parametrize("boundary", [2, 3], ids=["clamped", "not-a-knot"])
def test_cubic_spline_polynomial(boundary):
    x = np.array([-2.0, 0.0, 1.0, 3.0])
    curve = CubicSpline.get_curve(np.column_stack((x, x**3)), (12, 27), boundary, n_interpolation=9)
    samples = np.linspace(x[0], x[-1], 9)
    np.testing.assert_allclose(curve, np.column_stack((samples, samples**3)), atol=1e-12)


@pytest.mark.parametrize(
    "controls, kwargs, message",
    [
        (np.zeros((3, 3)), {}, "Control points should have shape"),
        (np.zeros((2, 2)), {}, "Need at least 3 control points"),
        (np.array([[0.0, 0.0], [0.0, 1.0], [2.0, 0.0]]), {}, "strictly increasing"),
        (
            np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]]),
            {"boundary_type": 4},
            "Invalid boundary type",
        ),
        (np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]]), {"n_interpolation": 1}, "at least 2"),
    ],
)
def test_cubic_spline_invalid_inputs(controls, kwargs, message):
    with pytest.raises(ValueError, match=message):
        CubicSpline.get_curve(controls, **kwargs)


@pytest.mark.parametrize("planner_type", [Dubins, ReedsShepp])
@pytest.mark.parametrize("radius", [-7.5, 0.0])
def test_path_planners_require_positive_radius(planner_type, radius):
    with pytest.raises(ValueError, match="minimum turning radius must be positive"):
        planner_type(radius)


@pytest.mark.parametrize(
    "planner_type, start_heading, end_point, end_heading",
    [
        pytest.param(Dubins, 1, (-20, -10), 2, id="dubins-left-straight-right"),
        pytest.param(Dubins, 1, (-20, -10), -1, id="dubins-left-straight-left"),
        pytest.param(Dubins, -1, (-20, -10), 2, id="dubins-right-straight-right"),
        pytest.param(Dubins, -1, (-20, -10), -1, id="dubins-right-straight-left"),
        pytest.param(Dubins, 4, (15, 5), 2, id="dubins-three-turns"),
        pytest.param(Dubins, 0, (10, 10), np.pi, id="dubins-turnaround"),
        pytest.param(ReedsShepp, 7, (-20, -10), -3, id="reeds-shepp-wrapped-headings"),
        pytest.param(ReedsShepp, 0.5, (5, 5), 2, id="reeds-shepp-gear-change"),
        pytest.param(ReedsShepp, 0, (10, 10), np.pi, id="reeds-shepp-turnaround"),
        pytest.param(ReedsShepp, 0, (10.00001, 10.00001), 0, id="reeds-shepp-short-arcs"),
    ],
)
def test_path_sampling(planner_type, start_heading, end_point, end_heading):
    planner = planner_type(7.5)
    step_size = 0.01
    start = np.array([10.0, 10.0])
    goal = np.asarray(end_point)
    path = planner.get_curve(start, start_heading, goal, end_heading, step_size=step_size)

    candidates = planner.get_all_paths(start, start_heading, goal, end_heading)
    assert path.length == pytest.approx(min(p.length for p in candidates if p is not None))
    np.testing.assert_allclose(path.curve[0], start, atol=1e-12)
    assert path.yaw[0] == pytest.approx(start_heading)
    np.testing.assert_allclose(path.curve[-1], goal, rtol=0, atol=1e-9)
    assert np.all(np.linalg.norm(np.diff(path.curve, axis=0), axis=1) <= step_size + 1e-12)
    assert np.exp(1j * path.yaw[-1]) == pytest.approx(np.exp(1j * end_heading), abs=1e-10)
    measured = np.linalg.norm(np.diff(path.curve, axis=0), axis=1).sum()
    assert measured == pytest.approx(path.length, rel=0.01)


@pytest.mark.parametrize(
    "planner_type, heading, end_heading",
    [(Dubins, 0, 0), (ReedsShepp, 0, 0), (Dubins, 0.1, 0.1), (Dubins, 1.8, 1.8 + 2 * np.pi)],
)
def test_path_sampling_stationary_pose(planner_type, heading, end_heading):
    start = np.array([500000.0, 5500000.0])
    path = planner_type(7.5).get_curve(start, heading, start.copy(), end_heading)
    assert path.length == 0
    np.testing.assert_array_equal(path.curve, [start])
    np.testing.assert_array_equal(path.yaw, [heading])


@pytest.mark.parametrize("planner_type", [Dubins, ReedsShepp])
@pytest.mark.parametrize(
    "radius,distance,step_size", [(0.1, 0.01, 1e-6), (100, 10, 1.0), (2, 1e-8, 0.1)]
)
def test_straight_path_sampling(planner_type, radius, distance, step_size):
    # Exercise micrometer steps on a short segment to keep allocations bounded.
    path = planner_type(radius).get_curve(
        np.zeros(2), 10 * np.pi, np.array([distance, 0.0]), 20 * np.pi, step_size=step_size
    )
    assert path.length == pytest.approx(distance)
    assert np.max(np.diff(path.curve[:, 0])) <= step_size + 1e-12
    np.testing.assert_allclose(path.curve[:, 1], 0, atol=1e-12)
    np.testing.assert_allclose(path.curve[[0, -1], 0], [0, distance], atol=1e-12)
    assert np.all(np.diff(path.curve[:, 0]) >= -1e-12)


@pytest.mark.parametrize("direction", [1, -1])
def test_arc_positions_and_yaw_are_sampled_together(direction):
    # The rear axle starts at (0, 0), with the center of the left turn at (0, 2).
    # Reversing with the steering held fixed traverses the same circle clockwise.
    path = ReedsSheppPath((np.pi / 2, 0, 0), np.diag([direction, 1, 1]), "LSL", "CSC", 2)
    path.sample(np.zeros(2), 0, step_size=1)
    assert path.yaw[-1] == pytest.approx(direction * np.pi / 2)
    expected = np.column_stack((2 * np.sin(path.yaw), 2 - 2 * np.cos(path.yaw)))
    np.testing.assert_allclose(path.curve, expected, atol=1e-12)
    assert np.all(2 * np.abs(np.diff(path.yaw)) <= 1)


@pytest.mark.parametrize("planner", [Dubins, ReedsShepp])
@pytest.mark.parametrize("step_size", [0, -1, np.inf, np.nan])
def test_path_step_is_a_positive_distance(planner, step_size):
    with pytest.raises(ValueError, match="step_size"):
        planner(2).get_curve(np.zeros(2), 0, np.array([3, 0]), 0, step_size=step_size)


@pytest.mark.parametrize("planner", [Dubins, ReedsShepp])
@pytest.mark.parametrize(
    "goal, heading, end_heading", [((3, 1), 0, np.pi / 2), ((0, 0), 0.1, 0.1), ((1e-8, 0), 0, 0)]
)
def test_each_feasible_candidate_reaches_the_requested_pose(planner, goal, heading, end_heading):
    start = np.zeros(2)
    paths = planner(2).get_all_paths(start, heading, np.array(goal), end_heading)
    for path in paths:
        if path is None:
            continue
        path.sample(start, heading, step_size=0.25)
        np.testing.assert_allclose(path.curve[-1], goal, rtol=0, atol=1e-10)
        assert np.exp(1j * path.yaw[-1]) == pytest.approx(np.exp(1j * end_heading), abs=1e-10)
        assert np.all(np.linalg.norm(np.diff(path.curve, axis=0), axis=1) <= 0.25 + 1e-12)


def test_reeds_shepp_can_reverse():
    path = ReedsShepp(7.5).get_curve(np.zeros(2), np.pi, np.array([10.0, 0.0]), np.pi)
    assert path.length == pytest.approx(10)
    np.testing.assert_allclose(path.curve[-1], [10, 0], atol=1e-12)
    np.testing.assert_allclose(path.yaw, np.pi, atol=1e-12)


@pytest.mark.parametrize(
    "planner_type,path_type", [(Dubins, DubinsPath), (ReedsShepp, ReedsSheppPath)]
)
def test_path_planner_interface(planner_type, path_type):
    planner = planner_type(5.0)
    args = (np.array([0.0, 0.0]), 0.0, np.array([10.0, 2.0]), 0.25)

    unsampled = planner.get_path(*args)
    sampled = planner.get_curve(
        start_point=args[0],
        start_heading=args[1],
        end_point=args[2],
        end_heading=args[3],
        step_size=0.2,
    )
    assert isinstance(unsampled, path_type)
    assert isinstance(sampled, path_type)
    assert sampled.length == pytest.approx(unsampled.length)
    assert sampled.curve.ndim == 2 and sampled.curve.shape[1] == 2
    assert sampled.yaw.shape == (len(sampled.curve),)


@pytest.mark.parametrize("planner_type", [Dubins, ReedsShepp])
def test_path_planner_get_curve_allows_no_path(planner_type, monkeypatch):
    planner = planner_type(5.0)
    monkeypatch.setattr(planner, "get_path", lambda *args, **kwargs: None)

    assert planner.get_curve(np.array([0.0, 0.0]), 0.0, np.array([1.0, 0.0]), 0.0) is None


@pytest.mark.parametrize(
    "length, start, heading, curvature, count, end",
    [
        pytest.param(2.0, [1, 2], np.pi / 2, 0, 2, [1, 4], id="straight"),
        # A quarter turn of radius 0.1 m has arc length pi / 20.
        pytest.param(np.pi / 20, [0, 0], 0, 10, 3, [0.1, 0.1], id="left"),
        pytest.param(np.pi / 20, [0, 0], 0, -10, 3, [0.1, -0.1], id="right"),
    ],
)
def test_spiral_with_constant_curvature(length, start, heading, curvature, count, end):
    curve = Spiral.get_curve(
        length=length,
        start_point=np.asarray(start, dtype=float),
        heading=heading,
        start_curvature=curvature,
        gamma=0,
        n_interpolation=count,
    )
    assert curve.shape == (count, 2)
    np.testing.assert_allclose(curve[[0, -1]], [start, end])


@pytest.mark.smoke
def test_spirals_with_opposite_curvature_rates_are_mirrored():
    left = Spiral.get_curve(2.0, np.zeros(2), 0.0, 0.0, 0.1)
    right = Spiral.get_curve(2.0, np.zeros(2), 0.0, 0.0, -0.1)
    assert left[-1, 1] > 0
    np.testing.assert_allclose(right, left * [1, -1], atol=1e-12)


@pytest.mark.parametrize(
    "start_curvature, gamma",
    [
        pytest.param(0.2, -0.1, id="curvature-crosses-zero"),
        pytest.param(-0.2, 0.05, id="right-turn-exit"),
        pytest.param(0.2, 1e-12, id="nearly-circular"),
        pytest.param(1e-10, -1e-18, id="nearly-straight"),
    ],
)
def test_spiral_integrates_the_tangent(start_curvature, gamma):
    start = np.array([3.0, -2.0])
    heading = 0.25
    samples = np.linspace(0, 4, 5)
    curve = Spiral.get_curve(
        4.0, start, heading, start_curvature, gamma, n_interpolation=len(samples)
    )

    def tangent(s):
        angle = heading + start_curvature * s + gamma * s**2 / 2
        return np.array([np.cos(angle), np.sin(angle)])

    reference = start + np.array([quad_vec(tangent, 0, s)[0] for s in samples])
    np.testing.assert_allclose(curve, reference, rtol=0, atol=1e-11)


@pytest.mark.parametrize(
    "length, count, gamma, start_curvature",
    [
        (0.0, 2, 0.1, 0.0),
        (1e-6, 10, 0.1, 0.0),
        (1000.0, 10000, 0.001, 0.0),
        (10.0, 1000, 10.0, 0.0),
        (10.0, 1000, -10.0, 0.0),
    ],
)
def test_spiral_preserves_arc_length(length, count, gamma, start_curvature):
    start = np.array([1.0, 2.0])
    curve = Spiral.get_curve(length, start, 0.25, start_curvature, gamma, n_interpolation=count)
    assert curve.shape == (count, 2)
    np.testing.assert_allclose(curve[0], start)
    # Chords underestimate arc length more as the curvature increases.
    tolerance = 0.05 if abs(gamma) > 5 else 0.01
    measured = np.linalg.norm(np.diff(curve, axis=0), axis=1).sum()
    assert measured == pytest.approx(length, rel=tolerance, abs=1e-12)


@pytest.mark.parametrize(
    "length,count,message",
    [(-1, 10, "Length must be non-negative"), (1, 1, "n_interpolation must be at least 2")],
)
def test_spiral_invalid_inputs(length, count, message):
    with pytest.raises(ValueError, match=message):
        Spiral.get_curve(length, np.zeros(2), 0, 0, 0.1, n_interpolation=count)
