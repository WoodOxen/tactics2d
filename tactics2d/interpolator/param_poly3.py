# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Parametric cubic polynomial curve interpolation implementation."""


from __future__ import annotations

import numpy as np


def _polyline_stations(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Keep one vertex per arc-length coordinate, including on paths that double back."""
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    keep = lengths != 0
    if not keep.all():
        points = points[np.r_[True, keep]]
        lengths = lengths[keep]
    return points, np.r_[0.0, np.cumsum(lengths)]


class ParamPoly3:
    """This class implements a parametric cubic polynomial curve interpolation."""

    @staticmethod
    def get_curve(
        length: float,
        start_point: tuple[float, float] | np.ndarray,
        heading: float,
        aU: float,
        bU: float,
        cU: float,
        dU: float,
        aV: float,
        bV: float,
        cV: float,
        dV: float,
        p_range_type: str = "normalized",
        *,
        n_interpolation: int = 100,
    ) -> np.ndarray:
        """Get the points on a paramPoly3 curve defined in the OpenDRIVE standard.

        Args:
            length (float): The arc length of the curve segment in meters.
            start_point (tuple | np.ndarray): The (x, y) world coordinates of the curve start.
            heading (float): The heading angle at the start point in radians.
            aU (float): Constant coefficient of the U polynomial.
            bU (float): Linear coefficient of the U polynomial.
            cU (float): Quadratic coefficient of the U polynomial.
            dU (float): Cubic coefficient of the U polynomial.
            aV (float): Constant coefficient of the V polynomial.
            bV (float): Linear coefficient of the V polynomial.
            cV (float): Quadratic coefficient of the V polynomial.
            dV (float): Cubic coefficient of the V polynomial.
            p_range_type (str): Parameter range type as specified in OpenDRIVE.
                "normalized" maps p in [0, 1]; "arcLength" maps p in [0, length].
                Defaults to "normalized".
            n_interpolation (int): The total number of samples, including both endpoints.
                Defaults to 100.

        Returns:
            np.ndarray: World-coordinate points on the curve, including both endpoints.
                Shape is (n_interpolation, 2).
        """
        p_max = length if p_range_type == "arcLength" else 1.0
        n_interpolation = int(n_interpolation)
        if n_interpolation < 2:
            raise ValueError("n_interpolation must be at least 2.")
        p = np.linspace(0, p_max, n_interpolation)

        u = aU + bU * p + cU * p**2 + dU * p**3
        v = aV + bV * p + cV * p**2 + dV * p**3
        coords_uv = np.array([u, v]).T

        transform = np.array(
            [[np.cos(heading), -np.sin(heading)], [np.sin(heading), np.cos(heading)]]
        )

        coords_xy = np.dot(coords_uv, transform.T) + np.array(start_point)
        return coords_xy

    @staticmethod
    def fit(pts: np.ndarray) -> tuple | None:
        """Fit a paramPoly3 curve to a polyline segment.

        Fit in a local frame with the x-axis along the endpoint chord. Both
        endpoints are fixed so adjacent segments meet. The parameter p is the
        normalised polyline arc length in [0, 1].

        Args:
            pts (np.ndarray): Polyline points in world coordinates. Shape (N, 2).

        Returns:
            tuple | None: A tuple of
                (x, y, hdg, length, aU, bU, cU, dU, aV, bV, cV, dV).
                Returns None if the segment is degenerate.

        Example:
            >>> import numpy as np
            >>> from tactics2d.interpolator.param_poly3 import ParamPoly3
            >>> pts = np.array([[0., 0.], [10., 1.], [20., 0.]])
            >>> result = ParamPoly3.fit(pts)
            >>> x, y, hdg, length, aU, bU, cU, dU, aV, bV, cV, dV = result
            >>> length > 0
            True
        """
        if len(pts) < 2:
            return None

        pts, stations = _polyline_stations(pts)
        total = float(stations[-1])
        if total < 1e-6:
            return None

        x0, y0 = float(pts[0, 0]), float(pts[0, 1])
        dx = float(pts[-1, 0] - pts[0, 0])
        dy = float(pts[-1, 1] - pts[0, 1])
        hdg = float(np.arctan2(dy, dx)) if (abs(dx) + abs(dy)) > 1e-9 else 0.0

        cos_h, sin_h = np.cos(hdg), np.sin(hdg)
        uv = (pts - pts[0]) @ np.array([[cos_h, -sin_h], [sin_h, cos_h]])

        # Both corrections in p * end + p(1-p) * (a + p*b) vanish at the
        # endpoints. Two vertices give a line and three determine a quadratic.
        corrections = np.zeros((2, 2))
        terms = min(len(pts) - 2, 2)
        if terms:
            p = stations[1:-1, None] / total
            weight = p * (1 - p)
            basis = np.hstack((weight, p * weight))[:, :terms]
            corrections[:terms] = np.linalg.lstsq(basis, uv[1:-1] - p * uv[-1], rcond=None)[0]
        a, b = corrections
        coefficients = np.vstack((np.zeros(2), uv[-1] + a, b - a, -b))
        return (x0, y0, hdg, total, *coefficients.T.ravel().tolist())


def split_polyline(pts: list | np.ndarray, max_seg_length: float = 20.0) -> list[np.ndarray]:
    """Split a polyline into segments no longer than *max_seg_length*.

    Adjacent segments share a boundary point interpolated along the polyline.

    Args:
        pts (list | np.ndarray): Polyline points. Shape (N, 2).
        max_seg_length (float): Maximum segment length in metres. Defaults to 20.0.

    Returns:
        list[np.ndarray]: List of segment arrays, each shape (M, 2).

    Example:
        >>> import numpy as np
        >>> from tactics2d.interpolator.param_poly3 import split_polyline
        >>> pts = [(0, 0), (30, 0), (60, 0)]
        >>> segs = split_polyline(pts, max_seg_length=25)
        >>> len(segs)
        3
    """
    arr = np.asarray(pts, dtype=float)
    if len(arr) < 2:
        return [arr]

    vertices, stations = _polyline_stations(arr)
    total = stations[-1]

    if total <= max_seg_length:
        return [arr]

    n_segs = max(1, int(np.ceil(total / max_seg_length)))
    breaks = np.linspace(0, total, n_segs + 1)

    # Accumulated roundoff can put a cut just beside a vertex, leaving an
    # almost-zero edge that makes the polynomial fit ill-conditioned.
    midpoints = (stations[:-1] + stations[1:]) / 2
    nearest = stations[np.searchsorted(midpoints, breaks)]
    tolerance = len(stations) * np.spacing(total)
    breaks = np.where(np.abs(breaks - nearest) <= tolerance, nearest, breaks)
    cuts = np.column_stack([np.interp(breaks, stations, coord) for coord in vertices.T])

    # Keep only strictly interior vertices so cuts on existing vertices occur once.
    starts = np.searchsorted(stations, breaks[:-1], side="right")
    stops = np.searchsorted(stations, breaks[1:], side="left")
    return [
        np.vstack((cuts[i], vertices[start:stop], cuts[i + 1]))
        for i, (start, stop) in enumerate(zip(starts, stops))
    ]
