# Copyright (C) 2025, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for interpolator."""

import logging
import sys
import time

import numpy as np
import pytest
from scipy.spatial.distance import directed_hausdorff
from scipy.special import comb

sys.path.append(".")
sys.path.append("..")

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


@pytest.mark.math
def test_param_poly3_sampling_keeps_the_default_and_endpoints():
    args = (1.0, (2.0, 3.0), 0.0, 0, 1, 0, 0, 0, 0, 0, 0)
    assert ParamPoly3.get_curve(*args).shape == (100, 2)
    samples = ParamPoly3.get_curve(*args, n_interpolation=3)
    np.testing.assert_allclose(samples, [[2, 3], [2.5, 3], [3, 3]])
    with pytest.raises(ValueError, match="at least 2"):
        ParamPoly3.get_curve(*args, n_interpolation=1)


def compare_similarity(curve1: np.ndarray, curve2: np.ndarray, diff: float = 0.001) -> bool:
    """Compare similarity between two curves using length ratio and Hausdorff distance.

    Args:
        curve1: First curve as numpy array of shape (n_points, 2).
        curve2: Second curve as numpy array of shape (n_points, 2).
        diff: Maximum allowed relative difference for length and shape.

    Returns:
        True if both length difference ratio and Hausdorff distance ratio are less than diff.
    """
    len1 = np.linalg.norm(curve1[1:] - curve1[:-1], axis=1).sum()
    len2 = np.linalg.norm(curve2[1:] - curve2[:-1], axis=1).sum()
    len_diff = abs(len1 - len2)
    ratio_len_diff = len_diff / max(min(len1, len2), 1e-8)

    hausdorff_dist = max(
        directed_hausdorff(curve1, curve2)[0], directed_hausdorff(curve2, curve1)[0]
    )
    ratio_shape_diff = hausdorff_dist / max(min(len1, len2), 1e-8)

    if ratio_len_diff >= diff or ratio_shape_diff >= diff:
        logging.warning(f"Hausdorff dist: {hausdorff_dist}, Length diff: {len_diff}")
    return ratio_len_diff < diff and ratio_shape_diff < diff


@pytest.mark.parametrize("count", [2, 3, 17])
def test_b_spline_sampling(count):
    controls = np.array([[0.0, 1.0], [2.0, 5.0]])
    original = controls.copy()
    curve = BSpline.get_curve(controls, np.array([0.0, 0.0, 1.0, 1.0]), 1, n_interpolation=count)
    t = np.linspace(0.0, 1.0, count)
    np.testing.assert_allclose(curve, np.column_stack((2 * t, 1 + 4 * t)))
    np.testing.assert_array_equal(controls, original)


def test_b_spline_defaults():
    controls = np.array([[0.0, 1.0], [2.0, 5.0]])
    curve = BSpline.get_curve(controls)
    assert curve.shape == (100, 2)
    np.testing.assert_array_equal(curve[:50], np.tile(controls[0], (50, 1)))
    np.testing.assert_array_equal(curve[50:], np.tile(controls[1], (50, 1)))


def test_bezier_batch_matches_scalar_curves():
    controls = np.array(
        [[[0.0, 0.0], [1.0, 2.0], [3.0, 0.0]], [[1.0, -1.0], [2.0, 3.0], [4.0, 2.0]]]
    )

    batch = Bezier.get_curves(controls, n_interpolation=17)
    scalar = np.stack([Bezier.get_curve(control, n_interpolation=17) for control in controls])

    assert batch.shape == (2, 17, 2)
    np.testing.assert_allclose(batch, scalar)


def test_curve_evaluator_keyword_interfaces():
    controls = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]])

    bezier = Bezier.get_curve(control_points=controls, n_interpolation=5, order=2)
    b_spline = BSpline.get_curve(
        control_points=controls,
        knot_vectors=np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
        degree=2,
        n_interpolation=5,
    )
    cubic = CubicSpline.get_curve(
        control_points=controls,
        first_derivatives=(0.0, 0.0),
        n_interpolation=5,
        boundary_type=CubicSpline.BoundaryType.Natural,
    )
    spiral = Spiral.get_curve(
        length=2.0,
        start_point=np.array([0.0, 0.0]),
        heading=0.0,
        start_curvature=0.0,
        gamma=0.0,
        n_interpolation=5,
    )
    param_poly3 = ParamPoly3.get_curve(
        length=1.0,
        start_point=(0.0, 0.0),
        heading=0.0,
        aU=0.0,
        bU=1.0,
        cU=0.0,
        dU=0.0,
        aV=0.0,
        bV=0.0,
        cV=0.0,
        dV=0.0,
        n_interpolation=5,
    )

    assert bezier.shape == (5, 2)
    assert b_spline.shape == (5, 2)
    assert cubic.shape == (5, 2)
    assert spiral.shape == (5, 2)
    assert param_poly3.shape == (5, 2)
    np.testing.assert_array_equal(bezier[[0, -1]], controls[[0, -1]])
    np.testing.assert_array_equal(b_spline[[0, -1]], controls[[0, -1]])
    np.testing.assert_array_equal(cubic[[0, -1]], controls[[0, -1]])
    np.testing.assert_array_equal(spiral[[0, -1]], np.array([[0.0, 0.0], [2.0, 0.0]]))
    np.testing.assert_array_equal(param_poly3[[0, -1]], np.array([[0.0, 0.0], [1.0, 0.0]]))


def test_curve_evaluators_require_two_samples():
    controls = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]])
    calls = [
        lambda: Bezier.get_curve(controls, order=2, n_interpolation=1),
        lambda: BSpline.get_curve(
            controls, np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]), 2, n_interpolation=1
        ),
        lambda: CubicSpline.get_curve(controls, n_interpolation=1),
        lambda: Spiral.get_curve(1.0, np.array([0.0, 0.0]), 0.0, 0.0, 0.0, n_interpolation=1),
        lambda: ParamPoly3.get_curve(
            1.0, (0.0, 0.0), 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, n_interpolation=1
        ),
    ]

    for call in calls:
        with pytest.raises(ValueError, match="n_interpolation must be at least 2"):
            call()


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


@pytest.mark.math
@pytest.mark.parametrize(
    "order, control_points, n_interpolation",
    [
        (1, None, 100),
        (2, None, 1000),
        (3, np.random.uniform(1, 5, (5, 2)), 100),
        (3, np.random.uniform(1, 5, (4, 3)), 100),
        (4, None, 1000),
        (4, np.random.uniform(1, 5, (4, 2)), 100),
        (5, None, 1000),
        # Edge case test: all control points identical (zero-length curve)
        (2, np.array([[0, 0], [0, 0], [0, 0]]), 50),
        # Edge case test: first and last control points coincide (closed curve)
        (3, np.array([[0, 0], [1, 1], [-1, 1], [0, 0]]), 100),
        # Edge case test: extreme curvature control points
        (2, np.array([[0, 0], [0.5, 100], [1, 0]]), 100),
        # Edge case test: minimal interpolation points
        (2, np.array([[0, 0], [1, 0], [2, 1]]), 2),
        # Edge case test: single control point (order 0? actual order 1 requires at least 2 points)
        (1, np.array([[0, 0], [0, 0]]), 10),
        # Edge case test: invalid order (should raise error)
        (0, np.array([[0, 0], [1, 0]]), 100),
        # Edge case test: mismatched control points count and order
        (2, np.array([[0, 0], [1, 0], [2, 1], [3, 0]]), 100),  # 4 points correspond to order 3
        # Edge case test: 1D control points (should raise error)
        (2, np.array([0, 1, 2]), 100),
    ],
)
def test_bezier(order: int, control_points: np.ndarray, n_interpolation: int):
    """Test Bézier curve interpolation against reference Bernstein polynomial implementation.

    This test validates Bézier curve generation for various orders and control points.
    It checks endpoint interpolation, convex hull property, and compares with
    a reference implementation using Bernstein polynomials.

    Args:
        order: Order of the Bézier curve (degree = order).
        control_points: Control points as numpy array of shape (n, 2).
        n_interpolation: Number of interpolation points.
    """
    if control_points is None:
        control_points = np.zeros((order + 1, 2))
        for i in range(1, order + 1):
            control_points[i, 0] = control_points[i - 1, 0] + np.random.uniform(0, 1)
            control_points[i, 1] = np.random.uniform(-1, 1)

    # Test curve generation
    try:
        t1 = time.time()
        my_curve = Bezier.get_curve(control_points, order=order, n_interpolation=n_interpolation)
        t2 = time.time()

    except ValueError as err:
        if order < 1:
            assert (
                err.args[0] == "Order must be greater than or equal to one."
            ), "Test failed: error handling for invalid order."

        elif len(control_points.shape) != 2 or control_points.shape[1] != 2:
            assert (
                err.args[0] == "Control points should have shape (n, 2)."
            ), "Test failed: error handling for invalid shape of control points."

        elif len(control_points) != order + 1:
            assert (
                err.args[0] == "Number of control points must be equal to order plus one."
            ), "Test failed: error handling for invalid number of control points."

        else:
            raise err
        return

    # Mathematical properties verification
    # 1. Endpoint interpolation
    np.testing.assert_allclose(
        my_curve[0],
        control_points[0],
        atol=1e-10,
        err_msg="Bezier curve must interpolate first control point",
    )
    np.testing.assert_allclose(
        my_curve[-1],
        control_points[-1],
        atol=1e-10,
        err_msg="Bezier curve must interpolate last control point",
    )

    # 2. Convex hull property (simplified: check bounding box)
    min_ctrl = control_points.min(axis=0)
    max_ctrl = control_points.max(axis=0)
    # All curve points should be within the bounding box of control points (with small tolerance)
    assert np.all(
        my_curve >= min_ctrl - 1e-10
    ), "Curve point outside control points bounding box (min)"
    assert np.all(
        my_curve <= max_ctrl + 1e-10
    ), "Curve point outside control points bounding box (max)"

    # 3. Reference implementation using Bernstein polynomials
    n = order  # degree of Bezier curve
    t = np.linspace(0, 1, n_interpolation)
    t3 = time.time()
    reference_curve = np.zeros((n_interpolation, 2))

    for i in range(n + 1):
        # Bernstein polynomial: B_{i,n}(t) = C(n,i) * t^i * (1-t)^{n-i}
        bernstein = comb(n, i) * (t**i) * ((1 - t) ** (n - i))
        reference_curve += bernstein[:, np.newaxis] * control_points[i]

    t4 = time.time()

    # Verify against reference implementation
    assert compare_similarity(
        my_curve, reference_curve
    ), "Bezier curve implementation differs from reference Bernstein polynomial implementation"

    t_custom = t2 - t1
    t_reference = t4 - t3

    if t_custom > t_reference:
        logging.warning(
            f"Our Bezier is ~{t_custom/(t_reference + 1e-8):.2f}x slower than reference implementation"
        )


@pytest.mark.parametrize("boundary", [1, 2, 3, *CubicSpline.BoundaryType])
@pytest.mark.parametrize("count", [2, 7])
def test_cubic_spline_sampling(boundary, count):
    x = np.array([-2.0, 0.0, 1.0, 4.0])
    controls = np.column_stack((x, 2 * x + 1))
    original = controls.copy()
    curve = CubicSpline.get_curve(controls, (2, 2), boundary, n_interpolation=count)
    assert curve.shape == (count, 2)
    np.testing.assert_allclose(curve[:, 1], 2 * curve[:, 0] + 1, atol=1e-12)
    np.testing.assert_array_equal(curve[[0, -1]], controls[[0, -1]])
    np.testing.assert_array_equal(controls, original)


@pytest.mark.parametrize("boundary", [2, 3])
def test_cubic_spline_polynomial(boundary):
    x = np.array([-2.0, 0.0, 1.0, 3.0])
    curve = CubicSpline.get_curve(np.column_stack((x, x**3)), (12, 27), boundary, n_interpolation=9)
    np.testing.assert_allclose(curve[:, 1], curve[:, 0] ** 3, atol=1e-12)


def test_cubic_spline_three_point_default():
    curve = CubicSpline.get_curve(np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]]))
    assert curve.shape == (100, 2)
    np.testing.assert_allclose(curve[:, 1], 1 - abs(curve[:, 0] - 1), atol=1e-12)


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


@pytest.mark.math
@pytest.mark.parametrize(
    "radius, start_point, start_heading, end_point, end_heading, step_size",
    [
        (7.5, np.array([10, 10]), 1, np.array([-20, -10]), 2, 0.01),
        (7.5, np.array([10, 10]), 1, np.array([-20, -10]), -1, 0.01),
        (7.5, np.array([10, 10]), -1, np.array([-20, -10]), 2, 0.01),
        (7.5, np.array([10, 10]), -1, np.array([-20, -10]), -1, 0.01),
        (7.5, np.array([10, 10]), 4, np.array([15, 5]), 2, 0.01),
        (7.5, np.array([10, 10]), 0.5, np.array([5, 5]), 2, 0.01),
        (-7.5, np.array([10, 10]), 4, np.array([15, 5]), 2, 0.01),
        # Edge case test: same start and end points, same heading (zero length)
        (7.5, np.array([0, 0]), 0, np.array([0, 0]), 0, 0.01),
        # Edge case test: same start and end points, different heading (in-place turn)
        (7.5, np.array([0, 0]), 0, np.array([0, 0]), np.pi / 2, 0.01),
        # Edge case test: same start and end points, opposite heading
        (7.5, np.array([0, 0]), 0, np.array([0, 0]), np.pi, 0.01),
        # Edge case test: minimal turning radius
        (0.1, np.array([0, 0]), 0, np.array([10, 0]), 0, 0.001),
        # Edge case test: maximal turning radius
        (100.0, np.array([0, 0]), 0, np.array([10, 0]), 0, 0.1),
        # Edge case test: zero radius (should raise error)
        (0.0, np.array([0, 0]), 0, np.array([10, 0]), 0, 0.01),
        # Edge case test: minimal step size
        (7.5, np.array([0, 0]), 0, np.array([10, 0]), 0, 1e-6),
        # Edge case test: maximal step size
        (7.5, np.array([0, 0]), 0, np.array([10, 0]), 0, 1.0),
        # Edge case test: extreme heading values (beyond 2π)
        (7.5, np.array([0, 0]), 10 * np.pi, np.array([10, 0]), 20 * np.pi, 0.01),
    ],
)
def test_dubins(radius, start_point, start_heading, end_point, end_heading, step_size):
    """Test Dubins path generation for basic correctness.

    This test validates Dubins path generation for various start/end configurations
    and radius values. It checks that the computed curve length matches the
    reported path length within tolerance.

    Args:
        radius: Minimum turning radius (positive for forward, negative for backward).
        start_point: Starting position as numpy array (x, y).
        start_heading: Starting heading angle in radians.
        end_point: Ending position as numpy array (x, y).
        end_heading: Ending heading angle in radians.
        step_size: Step size for curve discretization.
    """
    # t1 = time.time()
    try:
        dubins = Dubins(radius)
    except ValueError as err:
        if radius <= 0:
            assert (
                err.args[0] == "The minimum turning radius must be positive."
            ), "Test failed: error handling for invalid radius."
        else:
            raise err
        return

    path = dubins.get_curve(start_point, start_heading, end_point, end_heading, step_size=step_size)
    curve = path.curve

    curve_length = np.linalg.norm(curve[1:] - curve[:-1], axis=1).sum()
    if min(path.length, curve_length) == 0:
        assert abs(path.length - curve_length) < 1e-10
    else:
        assert abs(path.length - curve_length) / min(path.length, curve_length) < 0.01


@pytest.mark.math
@pytest.mark.parametrize(
    "radius, start_point, start_heading, end_point, end_heading, step_size",
    [
        (7.5, np.array([10, 10]), 1, np.array([-20, -10]), 2, 0.01),
        (7.5, np.array([10, 10]), 1, np.array([-20, -10]), -1, 0.01),
        (7.5, np.array([10, 10]), -1, np.array([-20, -10]), 2, 0.01),
        (7.5, np.array([10, 10]), -1, np.array([-20, -10]), -1, 0.01),
        (7.5, np.array([10, 10]), 4, np.array([15, 5]), 2, 0.01),
        (7.5, np.array([10, 10]), 0.5, np.array([5, 5]), 2, 0.01),
        (-7.5, np.array([10, 10]), 4, np.array([15, 5]), 2, 0.01),
        (7.5, np.array([0, 0]), 0, np.array([0, 0]), np.pi, 0.01),  # Same point, flipped heading
        (7.5, np.array([0, 0]), 0, np.array([1e-5, 1e-5]), 0, 0.01),  # Near-zero displacement
        (7.5, np.array([10, 10]), 7.0, np.array([-20, -10]), -3.0, 0.01),  # Out-of-range angles
        # Edge case test: same start and end points, same heading (zero length)
        (7.5, np.array([0, 0]), 0, np.array([0, 0]), 0, 0.01),
        # Edge case test: same start and end points, different heading (in-place turn)
        (7.5, np.array([0, 0]), 0, np.array([0, 0]), np.pi / 2, 0.01),
        # Edge case test: minimal turning radius
        (0.1, np.array([0, 0]), 0, np.array([10, 0]), 0, 0.001),
        # Edge case test: maximal turning radius
        (100.0, np.array([0, 0]), 0, np.array([10, 0]), 0, 0.1),
        # Edge case test: zero radius (should raise error)
        (0.0, np.array([0, 0]), 0, np.array([10, 0]), 0, 0.01),
        # Edge case test: minimal step size
        (7.5, np.array([0, 0]), 0, np.array([10, 0]), 0, 1e-6),
        # Edge case test: maximal step size
        (7.5, np.array([0, 0]), 0, np.array([10, 0]), 0, 1.0),
        # Edge case test: extreme heading values (beyond 2π)
        (7.5, np.array([0, 0]), 10 * np.pi, np.array([10, 0]), 20 * np.pi, 0.01),
        # Edge case test: reverse driving scenario (specific to ReedsShepp)
        (7.5, np.array([0, 0]), np.pi, np.array([10, 0]), np.pi, 0.01),  # reverse driving
        # Edge case test: minimal negative radius (should raise error)
        (-0.1, np.array([0, 0]), 0, np.array([10, 0]), 0, 0.01),
    ],
)
def test_reeds_shepp(radius, start_point, start_heading, end_point, end_heading, step_size):
    try:
        rs = ReedsShepp(radius)
    except ValueError as err:
        if radius <= 0:
            assert (
                err.args[0] == "The minimum turning radius must be positive."
            ), "Test failed: error handling for invalid radius."
        else:
            raise err
        return

    path = rs.get_curve(start_point, start_heading, end_point, end_heading, step_size=step_size)
    curve = path.curve

    curve_length = np.linalg.norm(curve[1:] - curve[:-1], axis=1).sum()
    if min(path.length, curve_length) == 0:
        assert abs(path.length - curve_length) < 1e-10
    else:
        assert abs(path.length - curve_length) / min(path.length, curve_length) < 0.01


@pytest.mark.parametrize("planner_type", [Dubins, ReedsShepp])
def test_path_planner_interface(planner_type):
    planner = planner_type(5.0)
    args = (np.array([0.0, 0.0]), 0.0, np.array([10.0, 2.0]), 0.25)

    paths = planner.get_all_paths(*args)
    assert paths

    unsampled = planner.get_path(*args)
    sampled = planner.get_curve(
        start_point=args[0],
        start_heading=args[1],
        end_point=args[2],
        end_heading=args[3],
        step_size=0.2,
    )
    assert unsampled is not None
    assert sampled is not None
    assert sampled.curve.ndim == 2 and sampled.curve.shape[1] == 2
    assert sampled.yaw.shape == (len(sampled.curve),)


def test_path_types_are_public():
    assert isinstance(Dubins(5.0).get_path(np.zeros(2), 0.0, np.ones(2), 0.0), DubinsPath)
    assert isinstance(ReedsShepp(5.0).get_path(np.zeros(2), 0.0, np.ones(2), 0.0), ReedsSheppPath)


@pytest.mark.parametrize("planner_type", [Dubins, ReedsShepp])
def test_path_planner_get_curve_allows_no_path(planner_type, monkeypatch):
    planner = planner_type(5.0)
    monkeypatch.setattr(planner, "get_path", lambda *args, **kwargs: None)

    assert planner.get_curve(np.array([0.0, 0.0]), 0.0, np.array([1.0, 0.0]), 0.0) is None


@pytest.mark.math
@pytest.mark.parametrize(
    "length, n_interpolation, gamma, start_curvature",
    [
        (5.0, 500, 0.1, 0.0),  # normal spiral
        (10.0, 1000, 0.0, 0.1),  # circular arc
        (8.0, 800, 0.0, 0.0),  # straight line
        (105.0, 10000, 0.05, 0.05),  # long curve
        (2.0, 200, -0.1, 0.2),  # negative gamma (reverse spiral)
        # Edge case test: zero length
        (0.0, 10, 0.1, 0.0),
        # Edge case test: minimal length
        (1e-6, 10, 0.1, 0.0),
        # Edge case test: maximal length
        (1000.0, 10000, 0.001, 0.0),
        # Edge case test: extreme curvature values
        (10.0, 1000, 10.0, 0.0),  # large gamma
        (10.0, 1000, -10.0, 0.0),  # small gamma
        (10.0, 1000, 0.0, 10.0),  # large start curvature
        (10.0, 1000, 0.0, -10.0),  # small start curvature
        # Edge case test: minimal interpolation points
        (5.0, 2, 0.1, 0.0),
        # Edge case test: negative length (should raise error?)
        (-5.0, 500, 0.1, 0.0),
        # Edge case test: zero interpolation points (should raise error?)
        (5.0, 0, 0.1, 0.0),
        # Edge case test: both gamma and start curvature zero (straight line)
        (10.0, 1000, 0.0, 0.0),
    ],
)
def test_spiral(length, n_interpolation, gamma, start_curvature):
    spiral = Spiral()
    start_point = np.array([0.0, 0.0])
    heading = np.random.uniform(0, 2 * np.pi)

    # Handle negative length (should raise ValueError)
    if length < 0:
        with pytest.raises(ValueError, match="Length must be non-negative."):
            spiral.get_curve(
                length,
                start_point,
                heading,
                start_curvature,
                gamma,
                n_interpolation=n_interpolation,
            )
        return

    if n_interpolation < 2:
        with pytest.raises(ValueError, match="n_interpolation must be at least 2"):
            spiral.get_curve(
                length,
                start_point,
                heading,
                start_curvature,
                gamma,
                n_interpolation=n_interpolation,
            )
        return

    t1 = time.time()
    curve = spiral.get_curve(
        length, start_point, heading, start_curvature, gamma, n_interpolation=n_interpolation
    )
    t2 = time.time()

    # Ensure correct number of points
    assert len(curve) == n_interpolation, f"Expected {n_interpolation}, got {len(curve)}"

    # Check that the start point matches
    np.testing.assert_allclose(curve[0], start_point, atol=1e-6, err_msg="Start point mismatch")

    # Check curve length
    segment_lengths = np.linalg.norm(curve[1:] - curve[:-1], axis=1)
    curve_length = segment_lengths.sum()

    # Handle zero-length case to avoid division by zero
    if max(length, curve_length) == 0:
        rel_error = 0.0
    else:
        rel_error = abs(curve_length - length) / max(length, curve_length)

    # Use larger tolerance for extreme gamma values due to numerical stability issues
    if abs(gamma) > 5.0:
        max_error = 0.05  # 5% tolerance for extreme gamma values
    elif n_interpolation <= 2:
        # Very few interpolation points cannot accurately represent curves
        max_error = 0.2  # 20% tolerance for minimal interpolation points
    else:
        max_error = 0.01  # 1% tolerance for normal cases

    assert (
        rel_error < max_error
    ), f"Length error too high: {rel_error:.4f} (max allowed: {max_error})"

    logging.info(
        f"Spiral test (len={length}, gamma={gamma}) passed in {t2 - t1:.4f}s. "
        f"Computed len={curve_length:.3f}, err={rel_error:.4%}"
    )
