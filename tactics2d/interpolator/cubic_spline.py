# Copyright (C) 2025, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Cubic spline implementation."""

from __future__ import annotations

from enum import Enum

import numpy as np
from scipy.interpolate import CubicSpline as SciPyCubicSpline


class CubicSpline:
    """This class implements a cubic spline interpolator.

    Attributes:
        boundary_type (int): Boundary condition type. The cubic spline interpolator offers three distinct boundary condition options: Natural (1), Clamped (2), and NotAKnot (3). By default, the not-a-knot boundary condition is applied, serving as a wise choice when specific boundary condition information is unavailable.
    """

    class BoundaryType(Enum):
        """The boundary condition type of the cubic spline interpolator.

        Attributes:
            Natural (int): Natural boundary condition. The second derivative of the curve at the first and the last control points is set to 0.
            Clamped (int): Clamped boundary condition. The first derivative of the curve at the first and the last control points is set to the given values.
            NotAKnot (int): Not-a-knot boundary condition. The first and the second cubic functions are connected at the second and the third control points, and the last and the second-to-last cubic functions are connected at the last and the second-to-last control points.
        """

        Natural = 1
        Clamped = 2
        NotAKnot = 3

    @staticmethod
    def get_curve(
        control_points: np.ndarray,
        first_derivatives: tuple[float, float] = (0, 0),
        boundary_type: int | BoundaryType = BoundaryType.NotAKnot,
        *,
        n_interpolation: int = 100,
    ) -> np.ndarray:
        """Sample a cubic spline curve across its complete domain.

        Args:
            control_points (np.ndarray): The control points of the curve. The shape is (n + 1, 2).
            first_derivatives (tuple[float, float]): The first derivatives (f'(x₀), f'(xₙ)) at the first and last control points.
                                       Only used for Clamped boundary condition. Defaults to (0, 0).
            boundary_type (int | BoundaryType): The boundary condition type. It can be an integer value from 1 to 3 or a BoundaryType enum value. Defaults to NotAKnot.
            n_interpolation (int): The total number of samples, including both endpoints. Defaults to 100.

        Returns:
            curve_points (np.ndarray): The interpolation points of the curve. The shape is (n_interpolation, 2). Three-point NotAKnot curves use linear segments.
        """

        # Check the validity of the inputs
        if isinstance(boundary_type, int):
            try:
                boundary_type = CubicSpline.BoundaryType(boundary_type)
            except ValueError:
                raise ValueError(
                    f"Invalid boundary type: {boundary_type}. Available options are: {', '.join(CubicSpline.BoundaryType.__members__.keys())} or an integer value from 1 to {len(CubicSpline.BoundaryType.__members__)}."
                )
        if boundary_type not in CubicSpline.BoundaryType.__members__.values():
            raise ValueError(
                f"Invalid boundary type: {boundary_type}. Available options are: {', '.join(CubicSpline.BoundaryType.__members__.keys())} or an integer value from 1 to {len(CubicSpline.BoundaryType.__members__)}."
            )

        if control_points.ndim != 2 or control_points.shape[1] != 2:
            raise ValueError("Control points should have shape (n, 2).")

        if len(control_points) < 3:
            raise ValueError("Need at least 3 control points.")

        if np.any(np.diff(control_points[:, 0]) <= 0):
            raise ValueError("x-values must be strictly increasing.")

        n_interpolation = int(n_interpolation)
        if n_interpolation < 2:
            raise ValueError("n_interpolation must be at least 2.")

        x, y = control_points.T
        samples = np.linspace(x[0], x[-1], n_interpolation)
        if boundary_type == CubicSpline.BoundaryType.NotAKnot and len(control_points) == 3:
            # The three-point contract uses straight segments between controls.
            values = np.interp(samples, x, y)
        else:
            if boundary_type == CubicSpline.BoundaryType.Clamped:
                boundary = ((1, first_derivatives[0]), (1, first_derivatives[1]))
            elif boundary_type == CubicSpline.BoundaryType.Natural:
                boundary = "natural"
            else:
                boundary = "not-a-knot"
            values = SciPyCubicSpline(x, y, bc_type=boundary)(samples)
        return np.column_stack((samples, values))
