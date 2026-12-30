# Copyright (C) 2025, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Dubins implementation."""

from __future__ import annotations

import numpy as np

from .path_sampling import _sample_segments


class DubinsPath:
    """This class implements a Dubins path."""

    def __init__(self, segments: tuple[float, float, float], curve_type: str, radius: float):
        """Initialize the Dubins path.
        Args:
            segments (tuple[float, float, float]): The normalized segment lengths.
            curve_type (str): The curve type of the Dubins path, which should be a string made up of "S", "L", and "R".
            radius (float): The minimum turning radius in meters.
        """
        self.segments = segments
        self.curve_type = curve_type
        self.radius = float(radius)
        self.length = np.abs(segments).sum() * self.radius

    def sample(
        self, start_point: np.ndarray, start_heading: float, *, step_size: float = 0.1
    ) -> None:
        """Sample this path in place and populate ``curve`` and ``yaw``.

        Args:
            start_point (np.ndarray): The start point of the curve. The shape is (2,).
            start_heading (float): The heading of the start point in radians.
            step_size (float, optional): The maximum sampling step in meters. Defaults to 0.1.

        Raises:
            ValueError: If step_size is not a positive finite distance.
        """
        self.curve, self.yaw = _sample_segments(
            start_point,
            start_heading,
            self.radius,
            self.curve_type,
            np.abs(self.segments),
            step_size,
        )


class Dubins:
    """
    This class implements a Dubins curve interpolator.

    The curve comprises a sequence of three segments: RSR, RSL, LSL, LSR, RLR, and LRL. R stands for the right turn, L for the left turn, and S for the straight line. A Dubins path planner operates within the constraints of forward actions exclusively.

    Attributes:
        radius (float): The minimum turning radius.
    """

    def __init__(self, radius: float) -> None:
        """Initialize the Dubins curve interpolator.

        Args:
            radius (float): The minimum turning radius.

        Raises:
            ValueError: The minimum turning radius must be positive.
        """
        self.radius = radius
        if not np.isfinite(self.radius) or self.radius <= 0:
            raise ValueError("The minimum turning radius must be positive.")

    def _RSR(self, alpha, beta, dist):
        discriminant = (
            2 + dist**2 - 2 * np.cos(alpha - beta) + 2 * dist * (-np.sin(alpha) + np.sin(beta))
        )

        if discriminant < 0:
            return None

        tmp = np.arctan2(np.cos(alpha) - np.cos(beta), dist - np.sin(alpha) + np.sin(beta))

        t = np.mod(alpha - tmp, 2 * np.pi)
        p = np.sqrt(discriminant)
        q = np.mod(-(beta - tmp), 2 * np.pi)

        return t, p, q

    def _RSL(self, alpha, beta, dist):
        discriminant = (
            -2 + dist**2 + 2 * np.cos(alpha - beta) - 2 * dist * (np.sin(alpha) + np.sin(beta))
        )

        if discriminant < 0:
            return None

        p = np.sqrt(discriminant)

        tmp = np.arctan2(
            np.cos(alpha) + np.cos(beta), dist - np.sin(alpha) - np.sin(beta)
        ) - np.arctan2(2, p)

        t = np.mod(alpha - tmp, 2 * np.pi)
        q = np.mod(beta - tmp, 2 * np.pi)

        return t, p, q

    def _LSL(self, alpha, beta, dist):
        discriminant = (
            2 + dist**2 - 2 * np.cos(alpha - beta) + 2 * dist * (np.sin(alpha) - np.sin(beta))
        )

        if discriminant < 0:
            return None

        tmp = np.arctan2(-np.cos(alpha) + np.cos(beta), dist + np.sin(alpha) - np.sin(beta))

        t = np.mod(-(alpha - tmp), 2 * np.pi)
        p = np.sqrt(discriminant)
        q = np.mod(beta - tmp, 2 * np.pi)

        return t, p, q

    def _LSR(self, alpha, beta, dist):
        discriminant = (
            -2 + dist**2 + 2 * np.cos(alpha - beta) + 2 * dist * (np.sin(alpha) + np.sin(beta))
        )

        if discriminant < 0:
            return None

        p = np.sqrt(discriminant)

        tmp = -np.arctan2(
            np.cos(alpha) + np.cos(beta), dist + np.sin(alpha) + np.sin(beta)
        ) + np.arctan2(2, p)

        t = np.mod(-alpha + tmp, 2 * np.pi)
        q = np.mod(-beta + tmp, 2 * np.pi)

        return t, p, q

    def _RLR(self, alpha, beta, dist):
        discriminant = (
            6 - dist**2 + 2 * np.cos(alpha - beta) + 2 * dist * (np.sin(alpha) - np.sin(beta))
        ) / 8

        if abs(discriminant) > 1:
            return None

        tmp = np.arctan2(np.cos(alpha) - np.cos(beta), dist - np.sin(alpha) + np.sin(beta))

        p = np.mod(2 * np.pi - np.arccos(discriminant), 2 * np.pi)
        t = np.mod(alpha - tmp + p / 2, 2 * np.pi)
        q = np.mod(alpha - beta - t + p, 2 * np.pi)

        return t, p, q

    def _LRL(self, alpha, beta, dist):
        discriminant = (
            6 - dist**2 + 2 * np.cos(alpha - beta) + 2 * dist * (-np.sin(alpha) + np.sin(beta))
        ) / 8

        if abs(discriminant) > 1:
            return None

        p = np.mod(2 * np.pi - np.arccos(discriminant), 2 * np.pi)

        # The left circle centers are (-sin α, cos α) and (d - sin β, cos β).
        # Their bearing changes sign when reflecting the RLR construction.
        tmp = np.arctan2(np.cos(beta) - np.cos(alpha), dist + np.sin(alpha) - np.sin(beta))

        t = np.mod(-alpha + tmp + p / 2, 2 * np.pi)
        q = np.mod(beta - alpha - t + p, 2 * np.pi)

        return t, p, q

    def _set_path(self, segments, curve_type):
        if segments is None:
            return None

        path = DubinsPath(segments, curve_type, self.radius)
        return path

    def get_all_paths(
        self,
        start_point: np.ndarray,
        start_heading: float,
        end_point: np.ndarray,
        end_heading: float,
    ) -> list[DubinsPath | None]:
        """Return all candidate Dubins paths connecting two poses.

        Args:
            start_point (np.ndarray): The start point of the curve. The shape is (2,).
            start_heading (float): The heading of the start point in radians.
            end_point (np.ndarray): The end point of the curve. The shape is (2,).
            end_heading (float): The heading of the end point in radians.

        Returns:
            paths (list): Candidate paths, with ``None`` for infeasible curve types.
        """
        dx, dy = end_point - start_point
        d = np.hypot(dx, dy) / self.radius
        if dx == dy == 0:
            # The chord has no bearing. Align the frame with the starting heading
            # so a stationary pose cannot acquire a full turn from angle wraparound.
            alpha = 0.0
            beta = end_heading - start_heading
            turns = np.rint(beta / (2 * np.pi))
            if turns and abs(beta - turns * 2 * np.pi) <= np.spacing(abs(beta)):
                beta = 0.0
        else:
            theta = np.arctan2(dy, dx)
            alpha = np.mod(start_heading - theta, 2 * np.pi)
            beta = np.mod(end_heading - theta, 2 * np.pi)

        families = (
            ("LRL", self._LRL),
            ("RLR", self._RLR),
            ("LSL", self._LSL),
            ("RSL", self._RSL),
            ("RSR", self._RSR),
            ("LSR", self._LSR),
        )
        if alpha == beta == 0:
            # Keep even very short forward motions distinct from a stationary
            # pose. The general formulas can round 2 + d**2 back to 2.
            straight = (0.0, d, 0.0)
            three_turns = None
            if d <= 4:
                # The middle turn center is two radii from each outer center.
                # The resulting isosceles triangle has half-base d/2.
                turn = np.pi - np.arcsin(d / 4) if d else 0.0
                three_turns = (turn, 2 * turn, turn)
            return [
                self._set_path(straight if "S" in kind else three_turns, kind)
                for kind, _ in families
            ]

        return [self._set_path(solve(alpha, beta, d), kind) for kind, solve in families]

    def get_path(
        self,
        start_point: np.ndarray,
        start_heading: float,
        end_point: np.ndarray,
        end_heading: float,
    ) -> DubinsPath | None:
        """Return the shortest unsampled Dubins path connecting two poses.

        Args:
            start_point (np.ndarray): The start point of the curve. The shape is (2,).
            start_heading (float): The heading of the start point in radians.
            end_point (np.ndarray): The end point of the curve. The shape is (2,).
            end_heading (float): The heading of the end point in radians.

        Returns:
            shortest_path (DubinsPath | None): The shortest path, or ``None`` if no path exists.
        """
        candidate_paths = self.get_all_paths(start_point, start_heading, end_point, end_heading)

        shortest_path = None
        shortest_length = np.inf
        for path in candidate_paths:
            if path is None or path.length > shortest_length:
                continue
            else:
                shortest_length = path.length
                shortest_path = path

        return shortest_path

    def get_curve(
        self,
        start_point: np.ndarray,
        start_heading: float,
        end_point: np.ndarray,
        end_heading: float,
        *,
        step_size: float = 0.1,
    ) -> DubinsPath | None:
        """Return the shortest Dubins path after sampling it in place.

        Args:
            start_point (np.ndarray): The start point of the curve. The shape is (2,).
            start_heading (float): The heading of the start point in radians.
            end_point (np.ndarray): The end point of the curve. The shape is (2,).
            end_heading (float): The heading of the end point in radians.
            step_size (float, optional): The maximum sampling step in meters. Defaults to 0.1.

        Returns:
            shortest_path (DubinsPath | None): The sampled shortest path, or ``None`` if no path exists.
        """

        shortest_path = self.get_path(start_point, start_heading, end_point, end_heading)
        if shortest_path is not None:
            shortest_path.sample(start_point, start_heading, step_size=step_size)

        return shortest_path
