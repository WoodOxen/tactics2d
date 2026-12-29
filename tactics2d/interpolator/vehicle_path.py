# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Shared sampling and path selection for Dubins and Reeds-Shepp curves."""

import numpy as np

from tactics2d.geometry.circle import Circle


def _shortest_path(paths):
    """Keep the last candidate when several paths have the same minimum length."""
    shortest = None
    shortest_length = np.inf
    for path in paths:
        if path is None or path.length > shortest_length:
            continue
        shortest = path
        shortest_length = path.length
    return shortest


def _sample_path(point, heading, radius, actions, segments, step_size, *, signs=None):
    """Sample normalized turns and straight segments, with optional travel directions."""
    # Reeds-Shepp keeps both ends of short segments to represent gear changes.
    min_points = 1 if signs is None else 2
    curves = []
    yaws = []
    for i, action in enumerate(actions):
        direction = 1 if signs is None else signs[i]
        length = abs(segments[i]) if signs is None else segments[i]
        # A zero-length straight or turn contributes one sample at the incoming pose.
        if abs(length) < 1e-15:
            curve = np.array([point])
            yaw = np.array([heading])
            point = point.copy()
        elif action == "S":
            # Straight lengths are normalized by the turning radius. Restore metres here.
            end_point = (
                point + np.array([np.cos(heading), np.sin(heading)]) * radius * length * direction
            )
            distance = np.linalg.norm(end_point - point)
            count = max(min_points, int(np.ceil(distance / step_size)))
            x = np.linspace(point[0], end_point[0], count)
            y = np.linspace(point[1], end_point[1], count)
            curve = np.vstack((x, y)).T
            yaw = np.ones_like(x) * heading
            point = end_point
        else:
            angle = abs(length)
            center, _ = Circle.get_circle(
                tangent_point=point, tangent_heading=heading, radius=radius, side=action
            )
            start_angle = heading + np.pi / 2 if action == "R" else heading - np.pi / 2
            # Reversing the car reverses the sweep for the same steering direction.
            clockwise = (action == "R" and direction > 0) or (action == "L" and direction < 0)
            curve = Circle.get_arc(center, radius, angle, start_angle, clockwise, step_size)
            # get_arc samples a half-open interval. Start the next segment at the exact
            # endpoint even when the last sample falls short of it.
            end_angle = start_angle - angle if clockwise else start_angle + angle
            end_point = center + np.array([np.cos(end_angle), np.sin(end_angle)]) * radius
            end_heading = heading - angle if clockwise else heading + angle
            if len(curve) == 0:
                # A tiny sweep can round back to the start angle.
                curve = np.array([point])
            if len(curve) < min_points and angle > 1e-15:
                # A Reeds-Shepp arc shorter than one step still needs both endpoint poses.
                curve = np.array([point, end_point])
                yaw = np.array([heading, end_heading])
            else:
                yaw = np.linspace(heading, end_heading, len(curve))
            point, heading = end_point, end_heading
        curves.append(curve)
        yaws.append(yaw)

    return np.concatenate(curves), np.concatenate(yaws)
