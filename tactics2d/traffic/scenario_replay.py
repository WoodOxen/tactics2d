# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Replay standalone scenarios on their recorded time grid."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

from tactics2d.participant.trajectory import State, Trajectory
from tactics2d.scenario import Scenario

from .scenario_manager import ScenarioManager
from .status import ScenarioStatus, TrafficStatus


class ScenarioReplay(ScenarioManager):
    """Replay a scenario on its recorded grid with optional ego state replacement.

    Read the initial states with `get_observation()`, then call `update()` until
    `scenario_status` reaches `ScenarioStatus.COMPLETED` at the last grid point.
    The replay shares the scenario's map. Treat it as read-only.
    """

    def __init__(self, scenario: Scenario):
        scenario.validate()
        self.scenario = scenario
        self.frames = scenario.frames
        super().__init__(max_step=len(self.frames) - 1, render_fps=scenario.fps)
        self.map_ = scenario.map_
        self.reset()

    @property
    def frame(self) -> int:
        """Current absolute timestamp in milliseconds."""
        return self.frames[self.cnt_step]

    def reset(self, *, start_time_ms: int | None = None) -> dict:
        """Clear participant histories and return the observation at the starting frame.

        Omit `start_time_ms` to start at the first frame. An absolute timestamp in
        milliseconds outside the scenario's grid raises `ValueError`.
        """
        self.cnt_step = 0 if start_time_ms is None else self.frames.index(start_time_ms)
        self._participants_by_id = {}
        origin = self.scenario.grid_origin_ms
        if origin is None:
            origin = self.frames[0]
        for key, original in self.scenario.participants.items():
            track = Trajectory(key, fps=self.scenario.fps, grid_origin_ms=origin)
            participant = deepcopy(original, {id(original.trajectory): track})
            if hasattr(participant, "_pose_cache"):
                participant._pose_cache = None
            self._participants_by_id[key] = participant
        self.participants = list(self._participants_by_id.values())
        self.agent = self._participants_by_id.get(self.scenario.ego_id)
        self.traffic_status = TrafficStatus.UNKNOWN
        return self._record_frame(None)

    def _record_frame(self, ego_state):
        for key, original in self.scenario.participants.items():
            if ego_state is not None and key == self.scenario.ego_id:
                state = ego_state
            elif original.is_active(self.frame):
                state = original.get_state(self.frame)
            else:
                continue
            self._participants_by_id[key].trajectory.add_state(deepcopy(state))
        if self.cnt_step == self.max_step:
            self.scenario_status = ScenarioStatus.COMPLETED
            self.step_size = 0
        else:
            self.scenario_status = ScenarioStatus.NORMAL
            self.step_size = self.frames[self.cnt_step + 1] - self.frame
        return self.get_observation()

    def update(self, action: State | None = None) -> dict:
        """Advance by one recorded interval.

        Args:
            action: Optional state for the annotated ego at the next absolute
                timestamp in milliseconds. It overrides the recording for one
                step. Omit it to resume recorded playback.

        Returns:
            Active states keyed by participant ID, including any static obstacles.

        Raises:
            RuntimeError: If the last grid point has already been reached.
            ValueError: If an override is supplied without an annotated ego or
                is not a `State` for the next grid point.
        """
        if self.scenario_status == ScenarioStatus.COMPLETED:
            raise RuntimeError("The replay is complete. Call reset() to start again.")
        if action is not None:
            if self.agent is None:
                raise ValueError("An ego override requires an annotated ego")
            if not isinstance(action, State):
                raise ValueError("An ego override must be a State")
            if action.frame != self.frame + self.step_size:
                raise ValueError(f"Expected ego state at {self.frame + self.step_size} ms")
        self.cnt_step += 1
        return self._record_frame(action)

    def get_observation(self) -> dict:
        """Return independent state copies keyed by active participant ID at `frame`.

        Moving participants with a missing state are absent from this observation.
        Static obstacles remain visible throughout their declared lifetimes, even
        after a reset.
        """
        return {
            key: deepcopy(participant.trajectory.get_state(self.frame))
            for key, participant in self._participants_by_id.items()
            if participant.trajectory.has_state(self.frame)
        }

    def check_status(self) -> tuple[ScenarioStatus, TrafficStatus]:
        """Return scenario and traffic status.

        Replay leaves traffic status at `TrafficStatus.UNKNOWN`. Evaluate traffic
        events separately.
        """
        return self.scenario_status, self.traffic_status

    def render(self, ax=None):
        """Plot just the replayed histories on the sample map and return the axes."""
        return replace(self.scenario, participants=self._participants_by_id).visualize(ax=ax)
