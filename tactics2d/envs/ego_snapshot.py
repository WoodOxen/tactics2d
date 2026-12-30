# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Shared observation and display handling for parking and racing."""

import logging

import gymnasium as gym
import numpy as np
from gymnasium.error import InvalidAction

from tactics2d.display import CameraMetadata, ParticipantElement, SceneSnapshot
from tactics2d.physics import VehicleControl


def build_ego_snapshot(manager, *, perception_range: float) -> SceneSnapshot:
    """Capture a single-vehicle environment with a camera range in metres."""
    agent = manager.agent
    state = agent.current_state
    position = (state.x, state.y)
    participants = {
        pid: ParticipantElement(
            id_=pid,
            shape="polygon",
            geometry=list(p.geometry.coords),
            position=position,
            rotation=state.heading,
            type_="vehicle",
            velocity=(state.vx, state.vy),
            length=p.length,
            width=p.width,
        )
        for pid, p in manager.participants.items()
    }
    camera = CameraMetadata(
        id_="ego-camera", position=position, yaw=state.heading, perception_range=perception_range
    )
    return SceneSnapshot(
        frame=manager.cnt_step,
        timestamp_ms=state.frame,
        participants=participants,
        cameras=[camera],
        ego_participant_id=0,
    )


class _EgoEnv(gym.Env):
    """Single-vehicle environment with a bird's-eye camera and an optional display."""

    _render_modes = ("human", "rgb_array", "browser", "matplotlib", "none")
    _max_fps = 200
    _perception_range: float

    def __init__(self, render_mode, render_fps, max_step, continuous):
        super().__init__()
        if render_mode is None:
            render_mode = "none"
        if render_mode not in self._render_modes:
            raise NotImplementedError(f"Render mode {render_mode} is not supported.")
        self.render_mode = render_mode
        self.render_fps = np.clip(render_fps, 1, self._max_fps)
        if self.render_fps != render_fps:
            logging.warning(f"Render FPS {render_fps} is not supported. Set to {self.render_fps}.")

        self.max_step = max_step
        self.continuous = continuous
        self.observation_space = gym.spaces.Box(0, 255, shape=(200, 200, 3), dtype=np.uint8)

    def _control(self, action) -> VehicleControl:
        if not self.action_space.contains(action):
            raise InvalidAction(f"Action {action} is not in the action space.")
        steering, acceleration = action if self.continuous else self._discrete_actions[action]
        return VehicleControl(float(steering), float(acceleration))

    def _build_snapshot(self) -> SceneSnapshot:
        return build_ego_snapshot(self.scenario_manager, perception_range=self._perception_range)

    def render(self):
        if self.render_mode in ("human", "rgb_array"):
            self.scenario_manager.render()
            if self.render_mode == "rgb_array":
                return self.scenario_manager.get_observation()[0]
        elif self.render_mode in ("browser", "matplotlib"):
            return self._display.render(self._build_snapshot())

    def close(self):
        """Close the sensor renderer and the display backend."""
        self.scenario_manager.render_manager.close()
        self._display.close()
        super().close()
