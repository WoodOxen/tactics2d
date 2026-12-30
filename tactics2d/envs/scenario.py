# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Control an ego vehicle alongside recorded traffic."""

from __future__ import annotations

from math import hypot

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.error import InvalidAction, ResetNeeded

from tactics2d.participant.element import Vehicle
from tactics2d.physics import VehicleControl
from tactics2d.scenario import Scenario
from tactics2d.traffic import ScenarioReplay, ScenarioStatus


class ScenarioEnv(gym.Env):
    """Drive the annotated vehicle on a sample's time grid.

    Actions are steering in radians and acceleration in m/s². Observations hold
    ego (x, y, heading, speed) in metres, radians and m/s, all participant XY
    positions, and an active mask. Row order is given by info["participant_ids"].
    Recorded background traffic follows the sample, including gaps.

    Reward is negative distance in metres to the recorded ego position, or zero
    when no reference is available. The final grid point ends the episode.
    This tracking task does not impose collision or lane-departure penalties.
    """

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, scenario: Scenario, render_mode: str | None = None):
        """Use a sample with an ego vehicle, a measured start pose and a later frame."""
        if render_mode not in (None, "rgb_array"):
            raise ValueError(f"Unsupported render mode {render_mode!r}")
        if not isinstance(scenario.ego, Vehicle):
            raise ValueError("ScenarioEnv requires an annotated ego vehicle")
        ego = scenario.ego
        self.scenario_manager = ScenarioReplay(scenario)
        self._start = ego.trajectory.first_frame
        if self._start >= self.scenario_manager.frames[-1]:
            raise ValueError("ScenarioEnv needs a grid point after the first ego state")
        initial = ego.trajectory.initial_state
        if initial.heading is None or initial.speed is None:
            raise ValueError("The first ego state must have a heading and speed")
        self._model = ego.build_physics_model()
        self._ids = tuple(scenario.participants)
        self._ready = False
        self.render_mode = render_mode
        self.metadata = {**self.metadata, "render_fps": scenario.fps}
        self.action_space = spaces.Box(
            low=np.array([ego.steer_range[0], ego.accel_range[0]], dtype=np.float32),
            high=np.array([ego.steer_range[1], ego.accel_range[1]], dtype=np.float32),
        )
        self.observation_space = spaces.Dict(
            {
                "ego": spaces.Box(-np.inf, np.inf, shape=(4,), dtype=np.float64),
                "positions": spaces.Box(
                    -np.inf, np.inf, shape=(len(self._ids), 2), dtype=np.float64
                ),
                "active": spaces.MultiBinary(len(self._ids)),
            }
        )

    def _observation(self, states):
        manager = self.scenario_manager
        ego = states[manager.agent.id_]
        positions = np.zeros((len(self._ids), 2))
        active = np.zeros(len(self._ids), dtype=np.int8)
        for i, key in enumerate(self._ids):
            if key in states:
                positions[i] = states[key].location
                active[i] = 1
        observation = {
            "ego": np.array([ego.x, ego.y, ego.heading, ego.speed], dtype=np.float64),
            "positions": positions,
            "active": active,
        }
        reference = manager.scenario.ego.trajectory.history_states.get(manager.frame)
        error = None if reference is None else hypot(ego.x - reference.x, ego.y - reference.y)
        info = {
            "frame": manager.frame,
            "participant_ids": self._ids,
            "scenario_status": manager.scenario_status,
            "position_error_m": error,
        }
        return observation, info

    def reset(self, *, seed=None, options=None):
        """Return the first ego observation and the row-to-ID mapping."""
        super().reset(seed=seed)
        states = self.scenario_manager.reset(start_time_ms=self._start)
        self._ready = True
        return self._observation(states)

    def step(self, action):
        """Integrate steering and acceleration using the actual next grid interval."""
        if not self._ready:
            raise ResetNeeded("Call reset() before stepping ScenarioEnv")
        if not self.action_space.contains(action):
            raise InvalidAction(f"Expected (steering, acceleration), got {action!r}")
        manager = self.scenario_manager
        control = VehicleControl(*map(float, action))
        step = self._model.step(manager.agent.current_state, control, interval=manager.step_size)
        observation, info = self._observation(manager.update(step.next_state))
        done = manager.scenario_status == ScenarioStatus.COMPLETED
        self._ready = not done
        return observation, -(info["position_error_m"] or 0.0), done, False, info

    def render(self):
        """Return an RGB view of the replayed histories when requested."""
        if self.render_mode is None:
            return None
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        figure = Figure()
        canvas = FigureCanvasAgg(figure)
        self.scenario_manager.render(figure.subplots())
        canvas.draw()
        return np.asarray(canvas.buffer_rgba())[:, :, :3].copy()
