# Copyright (C) 2025, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""B-spline implementation."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import BSpline as SciPyBSpline


class BSpline:
    """This class implements a B-spline curve interpolator."""

    @staticmethod
    def get_curve(
        control_points: np.ndarray,
        knot_vectors: np.ndarray | None = None,
        degree: int = 0,
        *,
        n_interpolation: int = 100,
    ) -> np.ndarray:
        r"""Sample a B-spline curve, including both domain endpoints.

        Args:
            control_points (np.ndarray): The control points of the curve. Usually denoted as $P_0, P_1, \dots, P_n$ in literature. The shape is $(n + 1, 2)$.
            knot_vectors (np.ndarray, optional): The knots of the curve. Usually denoted as $u_0, u_1, \dots, u_t$ in literature. The shape is $(t + 1, )$. Defaults to None.
            degree (int, optional): The degree of the B-spline curve. Usually denoted as p in the literature. Defaults to 0.
            n_interpolation (int, optional): The total number of samples, including both endpoints. Defaults to 100.

        Returns:
            curve_points (np.ndarray): The interpolation points of the curve. The shape is (n_interpolation, 2).
        """

        n = len(control_points) - 1
        if knot_vectors is None:
            knot_vectors = np.linspace(0, 1, n + degree + 2)

        # Check the validity of the inputs
        degree = int(degree)
        if degree < 0:
            raise ValueError("Degree must be non-negative.")

        if control_points.ndim != 2 or control_points.shape[1] != 2:
            raise ValueError("Control points should have shape (n, 2).")

        expected_knots = len(control_points) + degree + 1
        if knot_vectors.ndim != 1 or len(knot_vectors) != expected_knots:
            raise ValueError(f"Expected {expected_knots} knots, got {len(knot_vectors)}.")

        if np.any(np.diff(knot_vectors) < 0):
            raise ValueError("Knot vector must be non-decreasing.")

        internal_knots = knot_vectors[degree : len(control_points) + 1]
        if len(np.unique(internal_knots)) < 2:
            raise ValueError("Need at least two internal knots.")

        n_interpolation = int(n_interpolation)
        if n_interpolation < 2:
            raise ValueError("n_interpolation must be at least 2.")
        parameters = np.linspace(
            knot_vectors[degree], knot_vectors[len(control_points)], n_interpolation
        )
        return SciPyBSpline(knot_vectors, control_points, degree)(parameters)
