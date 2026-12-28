# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Fit reference lines for road segment generators."""

from __future__ import annotations

import numpy as np

from tactics2d.geometry import spatial
from tactics2d.interpolator import Bezier, Spiral


def _sample_count(length: float, step_size: float) -> int:
    """Return an endpoint-inclusive sample count for a curve length."""
    length = float(length)
    step_size = float(step_size)
    if length < 0.0:
        raise ValueError("length must be non-negative")
    if step_size <= 0.0:
        raise ValueError("step_size must be positive")
    return max(2, int(np.ceil(length / step_size)) + 1)


def connect_bezier(
    p0: np.ndarray, h0: float, p3: np.ndarray, h3: float, step_size: float, min_tangent: float = 6.0
) -> np.ndarray:
    """Sample a cubic Bezier connection between two oriented points."""
    p0 = spatial.as_point(p0, "p0")
    p3 = spatial.as_point(p3, "p3")
    chord = float(np.linalg.norm(p3 - p0))
    if chord < 1e-6:
        return np.vstack([p0, p3])
    direction = (p3 - p0) / chord
    delta_heading = abs(spatial.normalize_angle(float(h3) - float(h0)))
    handle = max(float(min_tangent), chord * (1.0 / 3.0 + 0.2 * delta_heading / np.pi))
    start_projection = float(np.dot(spatial.heading_unit(h0), direction))
    end_projection = float(np.dot(spatial.heading_unit(h3), direction))
    if start_projection > 0.0 and end_projection > 0.0:
        handle = min(handle, chord / (start_projection + end_projection))
    controls = np.asarray(
        [p0, p0 + handle * spatial.heading_unit(h0), p3 - handle * spatial.heading_unit(h3), p3]
    )
    return Bezier.get_curve(
        controls, order=3, n_interpolation=max(8, _sample_count(chord, step_size))
    )


def sample_constant_curvature(
    start: np.ndarray, heading: float, length: float, curvature: float = 0.0, step_size: float = 0.1
) -> np.ndarray:
    """Sample a straight or constant-curvature road reference."""
    return Spiral.get_curve(
        float(length),
        spatial.as_point(start, "start"),
        float(heading),
        float(curvature),
        0.0,
        n_interpolation=_sample_count(length, step_size),
    )


def sample_arc(start_point, start_heading, angle, radius, clockwise, step_size=0.1):
    """Sample a circular arc and return its final heading."""
    angle = float(angle)
    radius = float(radius)
    if angle < 0.0:
        raise ValueError("angle must be non-negative")
    if radius <= 0.0:
        raise ValueError("radius must be positive")
    sign = -1.0 if clockwise else 1.0
    points = sample_constant_curvature(
        start_point, start_heading, radius * angle, sign / radius, step_size
    )
    return points, float(start_heading + sign * angle)


def connect_fillet(p0, h0, p1, h1, step_size):
    """Join oriented points with forward tangents and one circular arc."""
    p0, p1 = np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
    first_direction, last_direction = spatial.heading_unit(h0), spatial.heading_unit(h1)
    turn = float(spatial.normalize_angle(h1 - h0))
    if step_size <= 0 or abs(np.sin(turn)) < 1e-8:
        raise ValueError("tangent fillet requires positive sampling and nonparallel tangents")
    first, last = np.linalg.solve(np.column_stack((first_direction, last_direction)), p1 - p0)
    if min(first, last) <= 0:
        raise ValueError("tangent fillet requires a forward tangent intersection")
    tangent = min(first, last)
    radius = tangent / np.tan(abs(turn) / 2)
    entry = p0 + (first - tangent) * first_direction
    exit_ = p1 - (last - tangent) * last_direction
    normal = np.array([-first_direction[1], first_direction[0]])
    center = entry + np.sign(turn) * radius * normal
    start_angle = np.arctan2(*(entry - center)[::-1])
    angles = np.linspace(
        start_angle, start_angle + turn, _sample_count(radius * abs(turn), step_size)
    )
    arc = center + radius * np.column_stack((np.cos(angles), np.sin(angles)))
    parts = []
    if first - tangent > 1e-8:
        parts.append(np.linspace(p0, entry, _sample_count(first - tangent, step_size))[:-1])
    parts.append(arc)
    if last - tangent > 1e-8:
        parts.append(np.linspace(exit_, p1, _sample_count(last - tangent, step_size))[1:])
    points = np.vstack(parts)
    points[0], points[-1] = p0, p1
    return points


def fit_reference_line(
    start_point: np.ndarray,
    start_heading: float,
    end_point: np.ndarray,
    end_heading: float,
    step_size: float,
) -> np.ndarray:
    """Fit a reference line between two oriented road-module interfaces.

    If both endpoint headings align with the chord direction, a straight line is
    used. Otherwise a cubic Bezier connection is generated.

    Args:
        start_point: Start point ``(x, y)``.
        start_heading: Start heading in radians.
        end_point: End point ``(x, y)``.
        end_heading: End heading in radians.
        step_size: Desired sampling interval in metres.

    Returns:
        Reference-line points with shape ``(N, 2)``.
    """
    p0 = spatial.as_point(start_point, "start_point")
    p1 = spatial.as_point(end_point, "end_point")
    start_heading = float(start_heading)
    end_heading = float(end_heading)
    step_size = float(step_size)

    if step_size <= 0.0:
        raise ValueError("step_size must be positive.")

    chord = p1 - p0
    length = float(np.linalg.norm(chord))
    if length < 1e-6:
        raise ValueError("start and end points must be distinct.")

    chord_heading = float(np.arctan2(chord[1], chord[0]))
    aligned = (
        abs(spatial.normalize_angle(start_heading - chord_heading)) < 1e-3
        and abs(spatial.normalize_angle(end_heading - chord_heading)) < 1e-3
    )

    if aligned:
        n_interpolation = _sample_count(length, step_size)
        s = np.linspace(0.0, length, n_interpolation)
        return p0 + np.outer(s, chord / length)

    return connect_bezier(p0=p0, h0=start_heading, p3=p1, h3=end_heading, step_size=step_size)
