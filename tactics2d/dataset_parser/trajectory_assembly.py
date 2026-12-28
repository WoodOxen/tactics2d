# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Assemble trajectories from columnar observations."""

from math import inf

import polars as pl

from tactics2d.participant.trajectory import State, Trajectory
from tactics2d.participant.trajectory.state import state_from_observation


def observation_range(frames: pl.Series) -> tuple[float, float]:
    """Return inclusive bounds for the selected millisecond timestamps."""
    return (frames.min(), frames.max()) if len(frames) else (inf, -inf)


def assemble_trajectories(
    observations: pl.DataFrame, *, fps: float, stable_freq: bool = True
) -> dict:
    """Build tracks in source order using milliseconds, metres and radians.

    Position and heading are required. Preserve scalar speed and vector
    measurements separately so State can derive missing quantities on demand.
    """
    motion = [
        name if name in observations else pl.lit(None).alias(name)
        for name in ("vx", "vy", "speed", "ax", "ay")
    ]
    rows = observations.select("track_id", "frame", "x", "y", "heading", *motion)
    # Polars returns Python int, float or None for these columns. Other
    # schemas still need State's scalar conversions and error messages.
    _, frame_type, *measurements = rows.dtypes
    typed = frame_type.is_integer() and all(t.is_float() or t == pl.Null for t in measurements)
    build_state = state_from_observation if typed else State
    trajectories = {}
    for track_id, frame, x, y, heading, vx, vy, speed, ax, ay in rows.iter_rows():
        if track_id not in trajectories:
            trajectories[track_id] = Trajectory(track_id, fps=fps, stable_freq=stable_freq)
        trajectories[track_id].add_state(build_state(frame, x, y, heading, vx, vy, speed, ax, ay))
    return trajectories
