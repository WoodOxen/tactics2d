# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Build participants for one scenario window."""

from copy import copy, deepcopy
from fractions import Fraction

from tactics2d.participant.trajectory import Trajectory
from tactics2d.participant.trajectory.sampling import sample_states


def milliseconds(seconds):
    value = Fraction(str(seconds)) * 1000
    if value <= 0 or value.denominator != 1:
        raise ValueError("Expected a positive whole number of milliseconds")
    return int(value)


def resample(actor, frames, stop, fps, max_gap_ms, *, defer_copy=False):
    """Return a window-local participant and its interpolated timestamps.

    The built-in filters can borrow source observations until selection. Callers
    using defer_copy must deep-copy retained participants before exposing them.
    """
    source = actor.trajectory
    states, interpolated = sample_states(
        source, frames, stop, max_gap_ms, copy_states=not defer_copy
    )
    if not states:
        return None, []
    trajectory = Trajectory(actor.id_, fps=fps)
    trajectory.replace_states(states)
    if defer_copy:
        local = copy(actor)
        local.trajectory = trajectory
    else:
        local = deepcopy(actor, {id(source): trajectory})
    if hasattr(local, "_pose_cache"):
        local._pose_cache = None
    return local, interpolated
