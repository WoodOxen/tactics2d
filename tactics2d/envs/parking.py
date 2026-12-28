# Copyright (C) 2023, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Parking environment implementation."""


import logging
from typing import Union

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.error import InvalidAction
from shapely.geometry import Polygon

from tactics2d.display import create_display_backend
from tactics2d.display.renderers import RenderManager
from tactics2d.display.sensor import BEVCamera, SingleLineLidar
from tactics2d.map.element import Map
from tactics2d.map.generator import ParkingLotGenerator
from tactics2d.participant.element import Vehicle
from tactics2d.physics import SingleTrackKinematics
from tactics2d.traffic import ScenarioManager, ScenarioStatus, TrafficStatus
from tactics2d.traffic.event_detection import (
    Arrival,
    NoAction,
    OutBound,
    StaticCollision,
    TimeExceed,
)

from .ego_snapshot import build_ego_snapshot
from .episode_status import check_scenario_limits, episode_flags

MAX_STEER = 0.524  # 0.75
MAX_ACCEL = 2.0


def truncate_angle(angle: float):
    """Truncate angle to [-pi, pi]"""
    while angle > np.pi:
        angle -= 2 * np.pi
    while angle < -np.pi:
        angle += 2 * np.pi

    return angle


class ParkingEnv(gym.Env):
    """Park a vehicle in a generated bay or parallel parking space.

    ## Observation

    The camera provides a `(200, 200, 3)` bird's-eye image. The single-line
    LiDAR reports 360 distances over a full turn, with a range of 20 metres.
    Read its scan from `info["lidar"]`.

    ## Action

    Use continuous control with a `float32` array of shape `(2,)`. Steering
    ranges from −0.524 to 0.524 radians and acceleration from −2 to 2 m/s².
    With `continuous=False`, actions 0 through 4 select the (steering,
    acceleration) pairs `(0, 0)`, `(-0.5, 0)`, `(0.5, 0)`, `(0, 1)` and
    `(0, -1)`, respectively.

    ## Status and Reward

    Completing the task earns 5 when the intersection over union (IoU) of
    the vehicle footprint and target area reaches 0.95. A static collision
    or leaving the map costs 5. Exceeding the step or inactivity limit costs 1.

    While parking, the reward includes a time penalty, the difference between
    the current IoU and the best previous IoU, and a bonus for reducing the
    closest distance to the target center.

    Read the current `state`, `target_area`, `target_heading`, `traffic_status`
    and `scenario_status` from the info dictionary. A successful episode sets
    `terminated`. An abnormal status sets `truncated`.
    """

    _metadata = {"render_modes": ["human", "rgb_array", "browser", "matplotlib", "none"]}
    _max_fps = 200
    _max_steer = MAX_STEER
    _max_accel = MAX_ACCEL
    _discrete_actions = ((0, 0), (-0.5, 0), (0.5, 0), (0, 1), (0, -1))

    def __init__(
        self,
        type_proportion: float = 0.5,
        render_mode: str = "human",
        render_fps: int = 60,
        max_step: int = int(2e4),
        continuous: bool = True,
    ):
        """Initialize the parking environment.

        Args:
            type_proportion (float, optional): The proportion of "bay" parking scenario in all generated scenarios. It should be in the range of [0, 1]. If the input is out of the range, it will be clipped to the range. When it is 0, the generator only generates "parallel" parking scenarios. When it is 1, the generator only generates "bay" parking scenarios.
            render_mode (str, optional): The mode of the rendering. It can be "human", "rgb_array", "browser", "matplotlib", "none" or None.
            render_fps (int, optional): The frame rate of the rendering.
            max_step (int, optional): The maximum time step of the scenario.
            continuous (bool, optional): Whether to use continuous action space.

        Raises:
            NotImplementedError: If the render mode is not supported.
        """
        super().__init__()

        if render_mode is None:
            render_mode = "none"

        if render_mode not in self._metadata["render_modes"]:
            raise NotImplementedError(f"Render mode {render_mode} is not supported.")
        self.render_mode = render_mode

        self.render_fps = np.clip(render_fps, 1, self._max_fps)
        if self.render_fps != render_fps:
            logging.warning(f"Render FPS {render_fps} is not supported. Set to {self.render_fps}.")

        self.max_step = max_step
        self.continuous = continuous

        self.observation_space = spaces.Box(0, 255, shape=(200, 200, 3), dtype=np.uint8)

        if self.continuous:
            self.action_space = spaces.Box(
                np.array([-self._max_steer, -self._max_accel]),
                np.array([self._max_steer, self._max_accel]),
                dtype=np.float32,
            )
        else:
            self.action_space = spaces.Discrete(len(self._discrete_actions))

        self._max_iou = -np.inf
        self._min_dist_to_target = np.inf

        self.scenario_manager = self._ParkingScenarioManager(
            type_proportion, self.max_step, 100, self.render_fps, self.render_mode != "human"
        )

        # Create the unified display backend for browser/matplotlib modes.
        # For human/rgb_array the scenario_manager's built-in renderer is used.
        self._display = create_display_backend(self.render_mode)

    def _get_reward(
        self, scenario_status: ScenarioStatus, traffic_status: TrafficStatus, iou: float
    ):
        if (
            traffic_status is TrafficStatus.COLLISION_STATIC
            or scenario_status is ScenarioStatus.OUT_BOUND
        ):
            reward = -5
        elif (
            scenario_status is ScenarioStatus.TIME_EXCEEDED
            or scenario_status is ScenarioStatus.NO_ACTION
        ):
            reward = -1
        elif scenario_status is ScenarioStatus.COMPLETED:
            reward = 5
        else:
            time_penalty = -np.tanh(self.scenario_manager.cnt_step / self.max_step) * 0.001
            if self._max_iou == -np.inf:
                iou_reward = iou if iou is not None else 0
            else:
                iou_reward = iou - self._max_iou if iou is not None else 0

            reward = time_penalty + iou_reward
            self._max_iou = max(self._max_iou, iou) if iou is not None else self._max_iou

            curr_dist_to_target = np.linalg.norm(
                np.array(
                    [
                        self.scenario_manager.agent.current_state.x,
                        self.scenario_manager.agent.current_state.y,
                    ]
                )
                - np.array(
                    [
                        self.scenario_manager.target_area.geometry.centroid.x,
                        self.scenario_manager.target_area.geometry.centroid.y,
                    ]
                )
            )
            if curr_dist_to_target < self._min_dist_to_target:
                reward += (self._min_dist_to_target - curr_dist_to_target) * 0.1
                self._min_dist_to_target = curr_dist_to_target

        return reward

    def _get_relative_pose(self, state):
        target_pose = np.array(
            [
                self.scenario_manager.target_area.geometry.centroid.x,
                self.scenario_manager.target_area.geometry.centroid.y,
            ]
        )
        target_heading = self.scenario_manager.target_heading
        diff_position = np.linalg.norm(target_pose - np.array(state.location))
        diff_angle = np.arctan2(target_pose[1] - state.y, target_pose[0] - state.x) - state.heading
        diff_heading = target_heading - state.heading

        return diff_position, diff_angle, diff_heading

    def _get_infos(self, state, observations, scenario_status, traffic_status):
        state_infos = dict()
        state_infos["lidar"] = observations[1]
        state_infos["state"] = state
        state_infos["target_area"] = self.scenario_manager.target_area
        state_infos["target_heading"] = self.scenario_manager.target_heading
        state_infos["traffic_status"] = traffic_status
        state_infos["scenario_status"] = scenario_status
        (state_infos["diff_position"], state_infos["diff_angle"], state_infos["diff_heading"]) = (
            self._get_relative_pose(state)
        )
        return state_infos

    def step(self, action: Union[np.ndarray, int]):
        """This function takes a step in the environment.

        Args:
            action (Union[np.ndarray, int]): The action command for the agent vehicle.

        Raises:
            InvalidAction: If the action is not in the action space.

        Returns:
            observation (np.array): The BEV image observation of the environment.
            reward (float): The reward of the environment.
            terminated (bool): Whether the scenario is terminated. If the agent has completed the scenario, the scenario is terminated.
            truncated (bool): Whether the scenario is truncated. If the scenario status goes abnormal or the traffic status goes abnormal, the scenario is truncated.
            infos (dict): The information of the environment.
        """
        if not self.action_space.contains(action):
            raise InvalidAction(f"Action {action} is not in the action space.")
        if not self.continuous:
            action = self._discrete_actions[action]

        steering, accel = action
        observations = self.scenario_manager.update(steering, accel)
        scenario_status, traffic_status, iou = self.scenario_manager.check_status(action)

        terminated, truncated = episode_flags(scenario_status, traffic_status)

        reward = self._get_reward(scenario_status, traffic_status, iou)

        infos = self._get_infos(
            self.scenario_manager.agent.current_state, observations, scenario_status, traffic_status
        )

        return observations[0], reward, terminated, truncated, infos

    def render(self):
        if self.render_mode == "human":
            self.scenario_manager.render()
        elif self.render_mode == "rgb_array":
            self.scenario_manager.render()
            return self.scenario_manager.get_observation()[0]
        elif self.render_mode in ("browser", "matplotlib"):
            return self._display.render(self._build_snapshot())

    def reset(self, seed: int = None, options: dict = None):
        """This function resets the environment.

        Args:
            seed (int, optional): The random seed.
            options (dict, optional): The options for the environment.

        Returns:
            observation (np.array): The BEV image observation of the environment.
            infos (dict): The information of the environment.
        """
        super().reset(seed=seed, options=options)
        self._max_iou = -np.inf
        self.scenario_manager.reset()

        self._display.reset(self._build_snapshot())

        observations = self.scenario_manager.get_observation()
        infos = self._get_infos(
            self.scenario_manager.agent.current_state,
            observations,
            self.scenario_manager.scenario_status,
            self.scenario_manager.traffic_status,
        )
        self._min_dist_to_target = np.linalg.norm(
            np.array(
                [
                    self.scenario_manager.agent.current_state.x,
                    self.scenario_manager.agent.current_state.y,
                ]
            )
            - np.array(
                [
                    self.scenario_manager.target_area.geometry.centroid.x,
                    self.scenario_manager.target_area.geometry.centroid.y,
                ]
            )
        )

        return observations[0], infos

    class _ParkingScenarioManager(ScenarioManager):
        _max_steer = MAX_STEER
        _max_accel = MAX_ACCEL
        _lidar_range = 20
        _lidar_line = 360
        _window_size = (500, 500)
        _state_size = (200, 200)

        def __init__(
            self,
            type_proportion: float = 0.5,
            max_step: int = None,
            step_size: int = None,
            render_fps: int = 60,
            off_screen: bool = False,
        ):
            super().__init__(max_step, step_size, render_fps, off_screen)

            self.agent = Vehicle(id_=0)
            self.agent.load_from_template("medium_car")
            self.agent.physics_model = SingleTrackKinematics(
                lf=self.agent.length / 2 - self.agent.front_overhang,
                lr=self.agent.length / 2 - self.agent.rear_overhang,
                steer_range=(-self._max_steer, self._max_steer),
                speed_range=(-0.5, 0.5),
                accel_range=(-self._max_accel, self._max_accel),
                interval=self.step_size,
            )
            self.participants = {self.agent.id_: self.agent}

            self.map_ = Map(name="ParkingLot", scenario_type="parking")
            self.map_generator = ParkingLotGenerator(
                (self.agent.length, self.agent.width), type_proportion
            )
            self.start_state = None
            self.target_area = None
            self.target_heading = None
            self.cnt_step = 0

            self.render_manager = RenderManager(
                fps=self.render_fps, windows_size=self._window_size, off_screen=self.off_screen
            )

            # traffic event detectors
            self.status_checklist = {
                "time_exceed": TimeExceed(self.max_step),
                "no_action": NoAction(100),
                "out_bound": OutBound(),
                "collision": StaticCollision(),
                "completed": Arrival(),
            }

        def update(self, steering: float, accel: float):
            self.cnt_step += 1
            current_state = self.agent.current_state
            next_state, _, _ = self.agent.physics_model.step(current_state, accel, steering)
            self.agent.add_state(next_state)
            self.render_manager.update(self.participants, [0], self.agent.current_state.frame)

            return self.get_observation()

        def check_status(self, action: np.ndarray):
            agent_pose = Polygon(self.agent.get_pose())
            self.scenario_status = check_scenario_limits(self.status_checklist, agent_pose)
            self.traffic_status = TrafficStatus.NORMAL
            iou = None
            if self.scenario_status is ScenarioStatus.NORMAL:
                if self.status_checklist["collision"].update(agent_pose):
                    self.scenario_status = ScenarioStatus.FAILED
                    self.traffic_status = TrafficStatus.COLLISION_STATIC
                else:
                    completed, iou = self.status_checklist["completed"].update(agent_pose)
                    if completed:
                        self.scenario_status = ScenarioStatus.COMPLETED
            return self.scenario_status, self.traffic_status, iou

        def render(self):
            self.render_manager.render()

        def reset(self):
            self.cnt_step = 0
            self.scenario_status = ScenarioStatus.NORMAL
            self.traffic_status = TrafficStatus.NORMAL

            # reset map
            self.map_.reset()
            (self.start_state, self.target_area, self.target_heading) = self.map_generator.generate(
                self.map_
            )

            # reset agent
            self.agent.reset(self.start_state)

            # reset the sensors
            self.render_manager.reset()

            camera = BEVCamera(id_=0, map_=self.map_, perception_range=(20, 20, 20, 20))
            self.render_manager.add_sensor(
                camera, window_size=self._state_size, off_screen=self.off_screen, main_sensor=True
            )
            self.render_manager.bind(0, 0)

            lidar = SingleLineLidar(
                id_=1,
                map_=self.map_,
                perception_range=self._lidar_range,
                freq_detect=self._lidar_line * 10,
            )
            self.render_manager.add_sensor(
                lidar, window_size=self._state_size, off_screen=self.off_screen
            )
            self.render_manager.bind(1, 0)
            self.render_manager.update(self.participants, [0], self.agent.current_state.frame)

            # reset the status check list
            self.status_checklist["time_exceed"].reset()
            self.status_checklist["no_action"].reset()
            self.status_checklist["out_bound"].reset(self.map_.boundary)
            self.status_checklist["collision"].reset(
                [wall for wall in self.map_.areas.values() if wall.subtype != "target_area"]
            )
            self.status_checklist["completed"].reset(self.target_area)

    def close(self):
        """This function closes the environment."""
        self.scenario_manager.render_manager.close()
        self._display.close()
        super().close()

    def _build_snapshot(self) -> "SceneSnapshot":
        return build_ego_snapshot(self.scenario_manager, perception_range=20.0)
