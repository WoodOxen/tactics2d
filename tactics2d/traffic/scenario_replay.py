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
    """Replay a sample in absolute milliseconds with optional ego state replacement.

    The recorded map is shared read-only. Each reset builds independent participant
    histories. Observations include only participants with a state at the current grid point.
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
        """Start a new replay at a grid point, defaulting to the first one."""
        self.cnt_step = 0 if start_time_ms is None else self.frames.index(start_time_ms)
        self._actors = {}
        for key, original in self.scenario.participants.items():
            track = Trajectory(key, fps=self.scenario.fps)
            actor = deepcopy(original, {id(original.trajectory): track})
            if hasattr(actor, "_pose_cache"):
                actor._pose_cache = None
            self._actors[key] = actor
        self.participants = list(self._actors.values())
        self.agent = self._actors.get(self.scenario.ego_id)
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
            self._actors[key].trajectory.add_state(deepcopy(state))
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
            action: Optional ego state at the next absolute timestamp in milliseconds.
                If omitted, use the recorded state.

        Returns:
            Active states keyed by participant ID, including any static obstacles.

        Raises:
            RuntimeError: If the last grid point has already been reached.
            ValueError: If the override has no matching ego or next timestamp.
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
        """Return copies of the active states, indexed by native participant ID."""
        return {
            key: deepcopy(actor.trajectory.get_state(self.frame))
            for key, actor in self._actors.items()
            if actor.trajectory.has_state(self.frame)
        }

    def check_status(self) -> tuple[ScenarioStatus, TrafficStatus]:
        """Report grid completion. Replay alone does not classify traffic events."""
        return self.scenario_status, self.traffic_status

    def render(self, ax=None):
        """Plot just the replayed histories on the sample map and return the axes."""
        return replace(self.scenario, participants=self._actors).visualize(ax=ax)
