# Copyright (C) 2025, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Bezier implementation."""

from __future__ import annotations

import numpy as np

from cpp_interpolator import Bezier as cpp_Bezier


class Bezier:
    """This class implements a Bezier curve interpolator."""

    @staticmethod
    def get_curve(
        control_points: np.ndarray, order: int | None = None, *, n_interpolation: int = 100
    ) -> np.ndarray:
        """Sample one Bezier curve, including both endpoints.

        Args:
            control_points (np.ndarray): The control points of the curve. The shape is (order + 1, 2).
            order (int, optional): The order of the Bezier curve. If not provided, it will be set to the number of control points minus one.
            n_interpolation (int): The total number of samples, including both endpoints. Defaults to 100.

        Returns:
            curve_points (np.ndarray): The interpolated points of the curve. The shape is (n_interpolation, 2).
        """
        # Check the validity of the inputs
        if len(control_points.shape) != 2 or control_points.shape[1] != 2:
            raise ValueError("Control points should have shape (n, 2).")

        if order is None:
            order = len(control_points) - 1
        order = int(order)
        if order < 1:
            raise ValueError("Order must be greater than or equal to one.")

        if len(control_points) != order + 1:
            raise ValueError("Number of control points must be equal to order plus one.")

        n_interpolation = int(n_interpolation)
        if n_interpolation < 2:
            raise ValueError("n_interpolation must be at least 2.")

        # Compute the Bezier curve points using the C++ implementation
        controls = np.ascontiguousarray(control_points, dtype=float)
        return cpp_Bezier.get_curve(controls, n_interpolation)

    @staticmethod
    def get_curves(control_points: np.ndarray, *, n_interpolation: int = 100) -> np.ndarray:
        """Interpolate equal-order Bezier curves in one batch.

        Args:
            control_points: Control polygons with shape ``(N, K, 2)``.
            n_interpolation: Number of samples per curve, including endpoints. Defaults to 100.

        Returns:
            Curve points with shape ``(N, n_interpolation, 2)``.
        """
        controls = np.asarray(control_points, dtype=float)
        if controls.ndim != 3 or controls.shape[1] < 2 or controls.shape[2] != 2:
            raise ValueError("Control points should have shape (N, K, 2) with K >= 2.")
        n_interpolation = int(n_interpolation)
        if n_interpolation < 2:
            raise ValueError("n_interpolation must be at least 2.")
        return cpp_Bezier.get_curves(np.ascontiguousarray(controls), n_interpolation)
