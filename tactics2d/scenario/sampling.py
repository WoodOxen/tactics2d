# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Integer millisecond time grids and strictly window-local resampling."""

from bisect import bisect_left
from copy import deepcopy
from fractions import Fraction
from math import atan2, ceil, cos, sin
from numbers import Integral

from tactics2d.participant.trajectory import State, Trajectory


def _integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


def milliseconds(seconds):
    value = Fraction(str(seconds)) * 1000
    if value <= 0 or value.denominator != 1:
        raise ValueError("Expected a positive whole number of milliseconds")
    return int(value)


def grid(start, stop, fps):
    start = _integer(start, "start")
    stop = _integer(stop, "stop")
    rate = Fraction(str(fps))
    count = (stop - start) * rate / 1000
    if not 0 < rate <= 1000 or count <= 0 or count.denominator != 1:
        raise ValueError("Choose 0 < fps <= 1000 and a duration containing whole sample periods")
    # Calculate each offset from the origin to avoid accumulating rounding errors at 30 Hz.
    return [start + (i * 1000 * rate.denominator) // rate.numerator for i in range(int(count))]


def _between(a, b, t):
    fraction = (t - a.frame) / (b.frame - a.frame)
    values = {}
    for field in State.__annotations__:
        if field == "frame":
            continue
        x, y = getattr(a, field), getattr(b, field)
        value = None
        if x is not None and y is not None:
            delta = y - x
            if field == "heading":
                delta = atan2(sin(delta), cos(delta))
            value = x + fraction * delta
        values[field.lstrip("_")] = value
    return State(t, **values)


def resample(actor, frames, stop, fps, max_gap_ms):
    source = actor.trajectory
    first = bisect_left(source.frames, frames[0])
    last = bisect_left(source.frames, stop)
    if first == last:
        return None, []
    limit = max_gap_ms
    if limit is None:
        # Unknown source frequency: exact observations only.
        limit = ceil(1000 / source.fps) if source.fps else 0
    result = {}
    interpolated = []
    for t in frames:
        i = bisect_left(source.frames, t, first, last)
        if i == last:
            break
        right = source.get_state(source.frames[i])
        if right.frame == t:
            result[t] = deepcopy(right)
        elif i > first:
            left = source.get_state(source.frames[i - 1])
            if right.frame - left.frame <= limit:
                result[t] = _between(left, right, t)
                interpolated.append(t)
    if not result:
        return None, []
    traj = Trajectory(actor.id_, fps=fps)
    traj.replace_states(result)
    traj.stable_freq = len({b - a for a, b in zip(traj.frames, traj.frames[1:])}) <= 1
    # Avoid copying the entire source recording or reusing cached poses.
    local = deepcopy(actor, {id(source): traj})
    if hasattr(local, "_pose_cache"):
        local._pose_cache = None
    return local, interpolated
