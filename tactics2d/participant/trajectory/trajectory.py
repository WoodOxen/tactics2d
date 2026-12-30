# Copyright (C) 2024, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Trajectory implementation."""


import logging
from math import isclose
from typing import Any, List, Mapping, Optional, Tuple

import numpy as np

from .sampling import _window_grid, integer, sample_states
from .state import State


class Trajectory:
    """This class defines a trajectory data structure.

    Attributes:
        id_ (Any): The unique identifier of the trajectory.
        fps (float): The frequency of the trajectory.
        stable_freq (bool): Whether the observed intervals are uniform and agree with the declared frequency when known.
        frames (List[int]): The list of time stamps of the trajectory. This attribute is **read-only**.
        initial_state (State): The initial state of the trajectory. If the trajectory is empty, it will be None. This attribute is **read-only**.
        history_states (dict): The dictionary of the states of the trajectory. The key is the time stamp and the value is the state. This attribute is **read-only**.
        last_state (State): The last state of the trajectory. If the trajectory is empty, it will be None. This attribute is **read-only**.
        first_frame (int): The first frame of the trajectory. The unit is millisecond (ms). If the trajectory is empty, it will be None. This attribute is **read-only**.
        last_frame (int): The last frame of the trajectory. The unit is millisecond (ms). If the trajectory is empty, it will be None. This attribute is **read-only**.
        average_speed (float): Mean of the available speed observations in m/s.
            Returns NaN if no speed was observed.
    """

    def __init__(
        self,
        id_: Any,
        fps: float = None,
        stable_freq: bool = True,
        *,
        grid_origin_ms: int | None = None,
    ):
        """Initialize the trajectory.

        Args:
            id_ (Any): The unique identifier of the trajectory.
            fps (float, optional): The frequency of the trajectory.
            stable_freq (bool, optional): The flag indicating whether the trajectory has a stable frequency.
            grid_origin_ms: Time of frame zero in milliseconds for an indexed
                recording. Leave unset for observations without a known grid.
        """
        self.id_ = id_
        self.fps = fps
        self.stable_freq = stable_freq
        self.grid_origin_ms = (
            None if grid_origin_ms is None else integer(grid_origin_ms, "grid_origin_ms")
        )

        self._history_states = {}
        self._frames = []
        self._current_state = None

    def __len__(self):
        return len(self._frames)

    @property
    def frames(self) -> List[int]:
        return self._frames

    @property
    def history_states(self):
        return self._history_states

    @property
    def initial_state(self):
        if len(self) == 0:
            return None
        return self._history_states[self._frames[0]]

    @property
    def last_state(self):
        if len(self) == 0:
            return None
        return self._history_states[self._frames[-1]]

    @property
    def first_frame(self):
        if len(self) == 0:
            return None
        return self._frames[0]

    @property
    def last_frame(self):
        if len(self) == 0:
            return None
        return self._frames[-1]

    @property
    def average_speed(self):
        speeds = [s.speed for s in self._history_states.values() if s.speed is not None]
        return np.mean(speeds) if speeds else np.nan

    def has_state(self, frame: int) -> bool:
        """This function checks if the trajectory has a state at the requested frame.

        Args:
            frame (int, optional): The time stamp of the requested state. The unit is millisecond (ms).

        Returns:
            bool: True if the trajectory has a state at the requested frame, False otherwise.
        """
        return frame in self._history_states

    def get_state(self, frame: int = None) -> State:
        """This function get the object's state at the requested frame.

        Args:
            frame (int, optional): The time stamp of the requested state. The unit is millisecond (ms).

        Returns:
            The state of the object at the requested frame. If the frame is None, the current state will be returned.

        Raises:
            KeyError: If the requested frame is not found in the trajectory.
        """
        if frame is None:
            return self._current_state
        if frame not in self._history_states:
            raise KeyError(f"Time stamp {frame} is not found in the trajectory {self.id_}.")
        return self._history_states[frame]

    def _expected_interval(self):
        if self.fps:
            return 1000 / self.fps
        if len(self._frames) >= 2:
            return self._frames[1] - self._frames[0]
        return None

    def add_state(self, state: State):
        """This function adds a state to the trajectory.

        Args:
            state (State): The state to be added to the trajectory.

        Raises:
            ValueError: If the input state is not a valid State object.
            KeyError: If the time stamp of the state is earlier than the last time stamp in the trajectory.
        """
        # check input type first
        if not isinstance(state, State):
            raise ValueError("The input state is not a valid State object.")

        if self._frames and state.frame < self._frames[-1]:
            raise KeyError(
                f"Trying to insert an early time stamp {state.frame} happening \
                    before the last stamp {self._frames[-1]} in trajectory {self.id_}"
            )

        if state.frame in self._history_states:
            logging.warning(
                f"State at time stamp {state.frame} is already in trajectory {self.id_}. It will be overwritten."
            )
        else:
            if self.stable_freq and self._frames:
                interval = self._expected_interval()
                if interval is not None and not isclose(state.frame - self._frames[-1], interval):
                    self.stable_freq = False
            self._frames.append(state.frame)
        self._history_states[state.frame] = state
        self._current_state = state

    def replace_states(self, states: Mapping[int, State]) -> None:
        """Replace the trajectory contents with a timestamp-to-state mapping.

        Args:
            states: States keyed by their millisecond timestamps. Every key
                must equal the corresponding state's ``frame`` value.

        Raises:
            ValueError: If a value is not a `State` or its frame does
                not match the mapping key.
        """

        ordered = sorted(states.items())
        for frame, state in ordered:
            if not isinstance(state, State):
                raise ValueError("Trajectory states must be State instances.")
            if frame != state.frame:
                raise ValueError(f"State frame {state.frame} does not match mapping key {frame}.")
        self._history_states = dict(ordered)
        self._frames = [frame for frame, _ in ordered]
        self._current_state = ordered[-1][1] if ordered else None
        if self.stable_freq and len(self._frames) > 1:
            interval = self._expected_interval()
            self.stable_freq = all(
                isclose(self._frames[i] - self._frames[i - 1], interval)
                for i in range(1, len(self._frames))
            )

    def resample(
        self, time_range: tuple[int, int], fps: float, max_gap_ms: Optional[int] = None
    ) -> "Trajectory":
        """Return an independent trajectory sampled inside a half-open time window.

        Args:
            time_range: Absolute (start, stop) timestamps in milliseconds. The grid
                starts at start. Same-rate windows on an indexed recording
                round offsets from its original clock, preserving exact timestamps.
            fps: Output grid rate in Hz. The window must span whole periods.
            max_gap_ms: Largest gap in milliseconds across which to interpolate.
                Defaults to one source period rounded up. Zero disables interpolation,
                as does an unknown source rate without an explicit limit.

        Returns:
            Trajectory: Exact observations retain all recorded fields. Interpolation
                uses only observations inside the window and takes the shortest
                angular path in radians. Missing grid points are omitted, so the
                returned trajectory can be empty.

        Raises:
            ValueError: If the time grid is invalid or max_gap_ms is not a
                non-negative integer.
        """
        start, stop = time_range
        frames, origin = _window_grid(start, stop, fps, (self.fps, self.grid_origin_ms))
        if max_gap_ms is not None and integer(max_gap_ms, "max_gap_ms") < 0:
            raise ValueError("max_gap_ms cannot be negative")
        states, _ = sample_states(self, frames, stop, max_gap_ms)
        result = Trajectory(
            self.id_, fps=1000 * len(frames) / (stop - start), grid_origin_ms=origin
        )
        result.replace_states(states)
        return result

    def truncate(self, frame: int, *, inclusive: bool = True) -> None:
        """Discard states after ``frame`` in place.

        Args:
            frame: Cutoff timestamp in milliseconds.
            inclusive: Keep the state at ``frame`` when true. Defaults to true.
        """

        if inclusive:
            kept = {key: value for key, value in self._history_states.items() if key <= frame}
        else:
            kept = {key: value for key, value in self._history_states.items() if key < frame}
        self.replace_states(kept)

    def get_trace(self, frame_range: Tuple[int, int] = None) -> list:
        """This function gets the trace of the trajectory within the requested frame range.

        Args:
            frame_range (Tuple[int, int], optional): The requested frame range. The first element is the start frame, and the second element is the end frame. The unit is millisecond (ms).

        Returns:
            trace (list): A list of locations. If the frame range is None, the trace of the whole trajectory will be returned. If the trajectory is empty, an empty list will be returned.
        """
        start_frame = self.first_frame if frame_range is None else frame_range[0]
        end_frame = self.last_frame if frame_range is None else frame_range[1]
        trace = []

        for frame in self.frames:
            if start_frame <= frame <= end_frame:
                trace.append(self.get_state(frame).location)

        return trace

    def reset(self, state: State = None, keep_history: bool = False):
        """This function resets the trajectory.

        Args:
            state (State, optional): The state to be set as the current state. If it is None, the history initial state will be set as the current state.
            keep_history (bool, optional): Keep history when returning to the initial state.
                An empty trajectory stays empty. An explicit state starts a new trajectory.

        Raises:
            ValueError: If a supplied initial state is not a State.
        """
        if state is None:
            state = self.initial_state
            if keep_history or state is None:
                self._current_state = state
                return
        if not isinstance(state, State):
            raise ValueError("The input state is not a valid State object.")
        self._history_states.clear()
        self._frames.clear()
        self.add_state(state)
