# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Sample trajectory observations and poses in the source clock."""

from bisect import bisect_left
from collections.abc import Sequence
from copy import deepcopy
from fractions import Fraction
from math import atan2, ceil, cos, sin
from numbers import Integral

import numpy as np

from .state import State


def integer(value, name):
    """Return a native integer, rejecting booleans and fractional values."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


def _aligned_grid(start, stop, step_ms, origin):
    first = start + (origin - start) % step_ms
    return list(range(first, stop, step_ms))


def frame_grid(start: int, stop: int, fps: float) -> list[int]:
    """Return absolute millisecond timestamps for a half-open interval.

    Args:
        start: First output timestamp in milliseconds.
        stop: Exclusive end timestamp in milliseconds.
        fps: Output frequency in Hz, up to 1000 Hz.

    Raises:
        ValueError: If the interval does not contain a positive whole number
            of periods, the rate is invalid, or the bounds are not integers.
    """
    return _window_grid(start, stop, fps)[0]


def _window_grid(start, stop, fps, clock=None):
    """Keep the source (fps, origin_ms) when the window starts on its grid."""
    start = integer(start, "start")
    stop = integer(stop, "stop")
    span = stop - start
    rate = Fraction(str(fps))
    count = round(span * rate / 1000)
    # A serialized rate such as 30000/1001 has only a floating-point
    # representation. Require the exact grid rate to round to that same float.
    if not 0 < rate <= 1000 or count <= 0 or 1000 * count / span != float(rate):
        raise ValueError("Choose 0 < fps <= 1000 and a duration containing whole sample periods")
    source_fps, origin_ms = clock or (None, None)
    if span % count == 0:
        return _aligned_grid(start, stop, span // count, start), start
    if (
        origin_ms is not None
        and source_fps is not None
        and float(Fraction(str(source_fps))) == float(rate)
    ):
        origin_ms = integer(origin_ms, "grid_origin_ms")
        # Invert floor(i * period) exactly. A 30 Hz window at 33 ms must
        # contain 100 ms. Starting the rounding again would yield 99 ms.
        index = -((origin_ms - start) * count // span)
        if origin_ms + index * span // count == start:
            return [origin_ms + i * span // count for i in range(index, index + count)], origin_ms
    return [start + i * span // count for i in range(count)], start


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


def sample_states(source, frames, stop, max_gap_ms, *, copy_states=True):
    """Return states and interpolation timestamps on a precomputed window grid.

    Only observations in [frames[0], stop) can contribute. A caller that defers
    copying exact observations must isolate them before exposing its results.
    """
    times = source.frames
    first = bisect_left(times, frames[0])
    last = bisect_left(times, stop, first)
    if first == last:
        return {}, []
    limit = max_gap_ms
    if limit is None:
        limit = ceil(1000 / source.fps) if source.fps else 0
    observed = source.history_states
    result = {}
    interpolated = []
    for t in frames:
        if t >= stop:
            break
        if t in observed:
            result[t] = deepcopy(observed[t]) if copy_states else observed[t]
        elif limit:
            i = bisect_left(times, t, first, last)
            if i == last:
                break
            if i > first and times[i] - times[i - 1] <= limit:
                result[t] = _between(observed[times[i - 1]], observed[times[i]], t)
                interpolated.append(t)
    return result, interpolated


def sample_poses_us(
    times_us: Sequence[int],
    poses: Sequence[Sequence[float]],
    grid_us: Sequence[int],
    *,
    max_gap_us: int,
    sample_indices: Sequence[int] | None = None,
) -> tuple[dict[int, State], list[int]]:
    """Sample planar poses offline, comparing timestamps before millisecond conversion.

    Args:
        times_us: Strictly increasing observation timestamps in microseconds.
        poses: Corresponding rows of x, y (metres) and heading (radians).
        grid_us: Requested microseconds, increasing and distinct in milliseconds.
        max_gap_us: Largest interval to interpolate across. Zero keeps exact matches.
        sample_indices: Optional source sequence numbers. Missing indices break a track.

    Returns:
        states: States keyed by absolute milliseconds. Within each segment,
            headings follow the shortest turn and world velocities (m/s) use
            finite differences. Velocities are unset for isolated poses.
        interpolated_frames: Times of linearly interpolated states in milliseconds.

    Raises:
        ValueError: Invalid clocks, negative gap, or mismatched or invalid inputs.
    """
    limit = integer(max_gap_us, "max_gap_us")
    if limit < 0:
        raise ValueError("max_gap_us must be non-negative")
    times = np.asarray([integer(t, "times_us") for t in times_us], dtype=np.int64)
    grid = np.asarray([integer(t, "grid_us") for t in grid_us], dtype=np.int64)
    if np.any(np.diff(times) <= 0) or np.any(np.diff(grid // 1000) <= 0):
        raise ValueError("Expected increasing source timestamps and distinct output milliseconds")
    breaks = np.diff(times) > limit
    if sample_indices is not None:
        indices = [integer(i, "sample_indices") for i in sample_indices]
        if len(indices) != len(times) or np.any(np.diff(indices) <= 0):
            raise ValueError("Expected one increasing sample index per pose")
        breaks |= np.diff(indices) != 1
    if not len(times) and not len(poses):
        return {}, []
    coordinates = np.asarray(poses, dtype=float)
    if coordinates.shape != (len(times), 3) or not np.isfinite(coordinates).all():
        raise ValueError("Expected one finite (x, y, heading) pose per timestamp")

    states, estimates = {}, []
    measured = set(times)
    for segment in np.split(np.arange(len(times)), np.flatnonzero(breaks) + 1):
        ticks = times[segment]
        first = grid.searchsorted(ticks[0])
        stop = grid.searchsorted(ticks[-1], side="right")
        targets = grid[first:stop]
        if not len(targets):
            continue
        xyh = coordinates[segment]
        if len(ticks) == 1:
            frame = int(ticks[0]) // 1000
            states[frame] = State(frame, *xyh[0].tolist())
            continue
        # Subtract the origin before floating-point operations on epoch timestamps.
        offsets = ticks - ticks[0]
        xyh[:, 2] = np.unwrap(xyh[:, 2])
        velocities = np.gradient(xyh[:, :2], offsets / 1e6, axis=0)
        values = np.column_stack((xyh, velocities))
        rows = np.column_stack([np.interp(targets - ticks[0], offsets, v) for v in values.T])
        rows[:, 2] = np.arctan2(np.sin(rows[:, 2]), np.cos(rows[:, 2]))
        for t, row in zip(targets, rows.tolist()):
            frame = int(t) // 1000
            states[frame] = State(frame, *row)
            if t not in measured:
                estimates.append(frame)
    return states, estimates


def sample_poses(trajectory, step_ms, origin_ms):
    """Interpolate dense XY and heading arrays for full-track pose playback.

    Align the grid to origin_ms and include the last observation when aligned.
    Unlike windowed state sampling, playback bridges all observed gaps. Return
    None when fewer than two grid points lie on the trajectory.
    """
    if step_ms <= 0:
        raise ValueError("step_ms must be positive.")
    if len(trajectory) < 2:
        return None
    origin = trajectory.first_frame if origin_ms is None else int(origin_ms)
    grid = _aligned_grid(trajectory.first_frame, trajectory.last_frame + 1, step_ms, origin)
    if len(grid) < 2:
        return None
    states = trajectory.history_states.values()
    times = np.asarray(trajectory.frames, dtype=float)
    xs = np.interp(grid, times, [state.x for state in states])
    ys = np.interp(grid, times, [state.y for state in states])
    headings = np.interp(grid, times, np.unwrap([state.heading for state in states]))
    return grid, np.column_stack((xs, ys)), headings
