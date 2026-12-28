# Copyright (C) 2025, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Obstacle implementation."""

from __future__ import annotations

from bisect import bisect_left
from copy import deepcopy

from tactics2d.participant.trajectory import State
from tactics2d.participant.trajectory.sampling import integer

from .other import Other


class Obstacle(Other):
    """Obstacle with an optional inclusive static lifetime in milliseconds."""

    static_time_range = None

    def __init__(self, id_, type_="unknown", trajectory=None, *, static_time_range=None, **kwargs):
        """Enable a constant pose on the inclusive static_time_range if supplied.

        Raise ValueError for inverted bounds or non-integer timestamps.
        """
        super().__init__(id_, type_, trajectory, **kwargs)
        if static_time_range is not None:
            start, end = (integer(t, "static_time_range") for t in static_time_range)
            if end < start:
                raise ValueError("The static lifetime cannot end before it starts")
            self.static_time_range = start, end

    def is_active(self, frame: int | None) -> bool:
        """Check exact observations or an explicitly recorded static lifetime."""
        if self.static_time_range is None or frame is None:
            return super().is_active(frame)
        first, last = self.static_time_range
        return bool(self.trajectory) and first <= frame <= last

    def _static_frame(self, frame):
        if not self.is_active(frame):
            raise KeyError(f"Obstacle {self.id_!r} is inactive at {frame} ms")
        return frame if self.trajectory.has_state(frame) else self.trajectory.first_frame

    def get_state(self, frame: int = None) -> State | None:
        """Return the nearest observation or a static state at the requested time.

        A timestamp outside a declared static lifetime raises KeyError. Pass
        None for the current state, including None on an empty trajectory.
        """
        if frame is None:
            return self.trajectory.get_state(frame)
        if self.static_time_range is not None:
            observed = self._static_frame(frame)
            if frame == observed:
                return self.trajectory.get_state(frame)
            state = deepcopy(self.trajectory.get_state(observed))
            state.frame = frame
            return state
        if not self.trajectory:
            raise KeyError(f"Obstacle {self.id_!r} has no observations")
        if self.trajectory.has_state(frame):
            return self.trajectory.get_state(frame)
        frames = self.trajectory.frames
        right = bisect_left(frames, frame)
        closest_frame = min(frames[max(0, right - 1) : right + 1], key=lambda t: abs(t - frame))
        return self.trajectory.get_state(closest_frame)

    def get_states(self, frame_range=None, frames=None) -> list[State]:
        """Return recorded states or sample a static pose at explicit timestamps in ms.

        A request outside the declared static lifetime raises KeyError. A frame
        range selects only recorded observations, as for other participants.
        """
        if self.static_time_range is not None and frame_range is None and frames is not None:
            return [self.get_state(t) for t in sorted(frames)]
        return super().get_states(frame_range=frame_range, frames=frames)

    def get_pose(self, frame: int = None):
        """Return the obstacle footprint at a timestamp in milliseconds."""
        if self.static_time_range is not None and frame is not None:
            frame = self._static_frame(frame)
        return super().get_pose(frame)
