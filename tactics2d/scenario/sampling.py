# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Build participants for one scenario window."""

from copy import copy, deepcopy
from fractions import Fraction

from tactics2d.participant.element import Obstacle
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
    lifetime = actor.static_time_range if isinstance(actor, Obstacle) else None
    if lifetime is None:
        states, interpolated = sample_states(
            source, frames, stop, max_gap_ms, copy_states=not defer_copy
        )
    else:
        lifetime = max(frames[0], lifetime[0]), min(stop - 1, lifetime[1])
        states = {}
        for t in frames:
            if lifetime[0] <= t <= lifetime[1] and source:
                state = copy(source.initial_state) if defer_copy else deepcopy(source.initial_state)
                state.frame = t
                states[t] = state
        interpolated = []
    if not states:
        return None, []
    local = _sampled_participant(actor, states, fps, defer_copy=defer_copy)
    if lifetime is not None:
        local.static_time_range = lifetime
    return local, interpolated


def _sampled_participant(participant, states, fps, *, stable_freq=True, defer_copy=False):
    """Build a window-local participant without copying its source trajectory."""
    trajectory = Trajectory(participant.id_, fps=fps, stable_freq=stable_freq)
    trajectory.replace_states(states)
    if defer_copy:
        local = copy(participant)
        local.trajectory = trajectory
    else:
        local = deepcopy(participant, {id(participant.trajectory): trajectory})
    if hasattr(local, "_pose_cache"):
        local._pose_cache = None
    return local
