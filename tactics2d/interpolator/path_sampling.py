# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Sample straight lines and circular turns of Dubins and Reeds-Shepp paths."""

import numpy as np


def _sample_segments(start_point, start_heading, radius, actions, segments, step_size):
    """Lengths are signed multiples of the turning radius. A negative length means reverse."""
    if not np.isfinite(step_size) or step_size <= 0:
        raise ValueError("step_size must be a positive finite distance in metres.")

    points = [np.asarray(start_point, dtype=float).reshape(1, 2)]
    headings = [np.array([start_heading], dtype=float)]
    for action, length in zip(actions, segments):
        if length == 0:
            continue
        # N intervals need N + 1 points. The previous segment already supplied
        # the first point, even when the car changes gear at this joint.
        n = int(np.ceil(abs(length) * radius / step_size))
        s = np.linspace(0, length * radius, n + 1)[1:]
        heading = headings[-1][-1]
        if action == "S":
            displacement = s[:, None] * [np.cos(heading), np.sin(heading)]
            yaw = np.full(n, heading)
        else:
            # The chord points along the bisector of the two tangent headings.
            # Its signed length is 2 R sin(Δψ/2) for a left turn. Writing this
            # as s sinc(Δψ/2) also handles right turns and very short arcs.
            turn = s / radius if action == "L" else -s / radius
            chord = s * np.sinc(turn / (2 * np.pi))
            tangent = heading + turn / 2
            displacement = chord[:, None] * np.column_stack((np.cos(tangent), np.sin(tangent)))
            yaw = heading + turn
        points.append(points[-1][-1] + displacement)
        headings.append(yaw)

    return np.concatenate(points), np.concatenate(headings)
