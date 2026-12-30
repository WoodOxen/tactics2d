# Copyright (C) 2025, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Spiral implementation."""

from __future__ import annotations

import numpy as np
from scipy.integrate import fixed_quad
from scipy.special import erfcx, fresnel


def _spiral_offsets(s, start_curvature, gamma):
    """Integrate the unit tangent in the starting frame at arc lengths s."""

    def tangent(distance):
        return np.exp(1j * distance * (start_curvature + 0.5 * gamma * distance))

    # For turns below one milliradian, integrate the smooth tangent directly
    # to avoid cancellation between two almost identical primitive values.
    if s[-1] * (abs(start_curvature) + 0.5 * abs(gamma) * s[-1]) < 1e-3:
        return s * fixed_quad(lambda t: tangent(s[:, None] * t), 0, 1, n=4)[0]

    # Completing the square shifts the Fresnel origin by k(0) / gamma.
    sign = np.sign(gamma)
    scale = np.sqrt(abs(gamma))
    u0 = sign * start_curvature / scale
    u = u0 + scale * s
    if abs(u0) > 1 and u0 * u[-1] > 0:
        # Near a circular arc, subtracting two saturated Fresnel values and
        # rotating by a large phase loses precision. Use the scaled Gaussian
        # tails instead, choosing the root that keeps their real arguments positive.
        root = np.copysign(0.5, u0) * (1 - 1j * sign)
        tail = erfcx(root * u)
        return np.sqrt(np.pi) / (2 * root * scale) * (tail[0] - tangent(s) * tail)

    sine, cosine = fresnel(u / np.sqrt(np.pi))
    primitive = cosine + 1j * sign * sine
    phase = np.exp(-0.5j * sign * u0**2)
    return np.sqrt(np.pi) / scale * phase * (primitive - primitive[0])


class Spiral:
    """This class implements a spiral interpolation."""

    @staticmethod
    def get_curve(
        length: float,
        start_point: np.ndarray,
        heading: float,
        start_curvature: float,
        gamma: float,
        *,
        n_interpolation: int = 100,
    ) -> np.ndarray:
        """Sample a spiral curve, including both endpoints.

        At arc length s the signed curvature is start_curvature + gamma * s.

        Args:
            length (float): The length of the spiral in meters.
            start_point (np.ndarray): The start point of the spiral. The shape is (2,).
            heading (float): The heading of the start point in radians.
            start_curvature (float): The curvature of the start point in inverse meters.
            gamma (float): The rate of curvature change in inverse square meters.
            n_interpolation (int): The total number of samples, including both endpoints. Defaults to 100.

        Returns:
            np.ndarray: The points on the spiral curve line. The shape is (n_interpolation, 2).
        """

        # Start
        x_start, y_start = start_point

        # Input validation
        if length < 0:
            raise ValueError("Length must be non-negative.")
        n_interpolation = int(n_interpolation)
        if n_interpolation < 2:
            raise ValueError("n_interpolation must be at least 2.")

        # Interpolation
        interpolations = np.linspace(0, length, n_interpolation)

        if gamma == 0 and start_curvature == 0:
            # Straight line
            x_interpolated = x_start + interpolations * np.cos(heading)
            y_interpolated = y_start + interpolations * np.sin(heading)

        elif gamma == 0 and start_curvature != 0:
            # Arc
            x_interpolated = x_start + (1 / start_curvature) * (
                np.sin(heading + start_curvature * interpolations) - np.sin(heading)
            )
            y_interpolated = y_start + (1 / start_curvature) * (
                np.cos(heading) - np.cos(heading + start_curvature * interpolations)
            )

        else:
            offsets = _spiral_offsets(interpolations, start_curvature, gamma)
            spiral_points = offsets * np.exp(1j * heading)
            x_interpolated = x_start + spiral_points.real
            y_interpolated = y_start + spiral_points.imag

        return np.array([x_interpolated, y_interpolated]).T
