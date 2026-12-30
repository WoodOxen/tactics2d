# Copyright (C) 2022, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Racing environment implementation."""


import logging
from typing import Union

import numpy as np
from gymnasium import spaces
from shapely import STRtree, make_valid
from shapely.geometry import GeometryCollection, Polygon

from tactics2d.display import create_display_backend
from tactics2d.display.renderers import RenderManager
from tactics2d.display.sensor import BEVCamera
from tactics2d.map.element import Map
from tactics2d.map.generator import RacingTrackGenerator
from tactics2d.participant.element import Vehicle
from tactics2d.participant.trajectory import State
from tactics2d.physics import SingleTrackKinematics, VehicleControl
from tactics2d.traffic import ScenarioManager, ScenarioStatus, TrafficStatus
from tactics2d.traffic.event_detection import NoAction, OffLane, OutBound, TimeExceed

from .ego_snapshot import _EgoEnv
from .episode_status import check_scenario_limits, episode_flags

MAX_STEER = 0.5
MAX_ACCEL = 2.0
MIN_ACCEL = -4.0


class RacingEnv(_EgoEnv):
    """Drive a vehicle around a generated racing track.

    ## Observation

    Each bird's-eye image is a `(200, 200, 3)` array. The first return value
    of both `reset()` and `step()` is the image itself.

    ## Action

    A continuous action contains steering in radians (−0.5 to 0.5) and
    acceleration in m/s² (−4 to 2). Discrete indices 0 through 142 select
    from 11 steering angles spaced by 0.1 radians and 13 acceleration values
    spaced by 0.5 m/s².

    ## Status and Reward

    The car completes the track by visiting all its tiles. The completion
    reward is `100 * (1 - 0.1 * steps / total_tiles)`. Exceeding the step or
    inactivity limit costs 1. Leaving the map sets `ScenarioStatus.OUT_BOUND`.
    Leaving the track within the map sets `TrafficStatus.OFF_LANE`. Both truncate
    the episode with a reward of −5. During normal driving the reward is
    `0.1 * (visited_tiles - steps)`.

    A successful episode sets `terminated`. An abnormal status sets
    `truncated`. Read `state`, `traffic_status` and `scenario_status` from
    the info dictionary.
    """

    _perception_range = 30.0
    _max_steer = MAX_STEER
    _max_accel = MAX_ACCEL
    _min_accel = MIN_ACCEL

    def __init__(
        self,
        render_mode: str = "human",
        render_fps: int = 60,
        max_step: int = int(1e5),
        continuous: bool = True,
    ):
        """Initialize the racing environment.

        Args:
            render_mode (str, optional): The mode of the rendering. It can be "human", "rgb_array", "browser", "matplotlib", "none" or None. Defaults to "human".
            render_fps (int, optional): The frame rate of the rendering.
            max_step (int, optional): The maximum time step of the scenario. Defaults to 100000.
            continuous (bool, optional): Whether to use continuous action space. Defaults to True.

        Raises:
            NotImplementedError: If the render mode is not supported.
        """
        super().__init__(render_mode, render_fps, max_step, continuous)

        if self.continuous:
            self.action_space = spaces.Box(
                np.array([-self._max_steer, self._min_accel]),
                np.array([self._max_steer, self._max_accel]),
                dtype=np.float32,
            )
        else:
            x = np.linspace(-self._max_steer, self._max_steer, 11)
            y = np.linspace(self._min_accel, self._max_accel, 13)
            xx, yy = np.meshgrid(x, y)
            self._discrete_actions = np.vstack([xx.ravel(), yy.ravel()]).T
            self.action_space = spaces.Discrete(len(self._discrete_actions))

        self.scenario_manager = self._RacingScenarioManager(
            self.max_step, 100, self.render_fps, off_screen=self.render_mode != "human"
        )

        # Create the unified display backend for browser/matplotlib modes.
        self._display = create_display_backend(self.render_mode)

    def _get_reward(self, scenario_status: ScenarioStatus, traffic_status: TrafficStatus):
        num_tiles = self.scenario_manager.num_tile
        num_steps = self.scenario_manager.cnt_step

        if (
            scenario_status is ScenarioStatus.TIME_EXCEEDED
            or scenario_status is ScenarioStatus.NO_ACTION
        ):
            reward = -1
        elif (
            scenario_status is ScenarioStatus.OUT_BOUND or traffic_status is TrafficStatus.OFF_LANE
        ):
            reward = -5
        elif scenario_status is ScenarioStatus.COMPLETED:
            reward = (num_tiles - 0.1 * num_steps) / num_tiles * 100
        else:
            time_penalty = -0.1 * num_steps
            tile_reward = 0.1 * self.scenario_manager.num_visited_tile
            reward = time_penalty + tile_reward

        return reward

    def step(self, action: Union[tuple, int]):
        """This function takes a step in the environment.

        Args:
            action (Union[tuple, int]): The action command for the agent vehicle. If the action space is continuous, the input should be a tuple, whose first element controls the steering value and the second controls the acceleration. If the action space is discrete, the input should be an index that points to a pre-defined control command.

        Raises:
            InvalidAction: If the action is not in the action space.

        Returns:
            observation (np.ndarray): The bird's-eye image.
            reward (float): The reward of the environment.
            terminated (bool): Whether the scenario is terminated. If the agent has completed the scenario, the scenario is terminated.
            truncated (bool): Whether the scenario is truncated. If the scenario status goes abnormal or the traffic status goes abnormal, the scenario is truncated.
            info (dict): Additional state and status information.
        """
        observations = self.scenario_manager.update(self._control(action))
        scenario_status, traffic_status = self.scenario_manager.check_status()

        terminated, truncated = episode_flags(scenario_status, traffic_status)

        reward = self._get_reward(scenario_status, traffic_status)

        info = {
            "state": self.scenario_manager.agent.current_state,
            "traffic_status": traffic_status,
            "scenario_status": scenario_status,
        }

        return observations[0], reward, terminated, truncated, info

    def reset(self, seed: int = None, options: dict = None):
        super().reset(seed=seed, options=options)
        self.scenario_manager.reset()
        self._display.reset(self._build_snapshot())
        observations = self.scenario_manager.get_observation()
        observation = observations[0]

        info = {
            "state": self.scenario_manager.agent.current_state,
            "traffic_status": self.scenario_manager.traffic_status,
            "scenario_status": self.scenario_manager.scenario_status,
        }

        return observation, info

    class _RacingScenarioManager(ScenarioManager):
        _max_steer = MAX_STEER
        _max_accel = MAX_ACCEL
        _min_accel = MIN_ACCEL
        _window_size = (500, 500)
        _state_size = (200, 200)

        def __init__(
            self,
            max_step: int,
            step_size: float = None,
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
                speed_range=self.agent.speed_range,
                accel_range=(self._min_accel, self._max_accel),
                interval=self.step_size,
            )
            self.participants = {self.agent.id_: self.agent}

            self.map_ = Map(name="racing_track", scenario_type="racing")
            self.map_generator = RacingTrackGenerator()

            self.render_manager = RenderManager(
                fps=self.render_fps, windows_size=self._window_size, off_screen=self.off_screen
            )

            self.tile_visited = dict()
            self.tile_visiting = None
            self.start_line = None
            self.end_line = None
            self.cnt_step = 0

            # traffic event detectors
            self.status_checklist = {
                "time_exceed": TimeExceed(max_step),
                "no_action": NoAction(100),
                "out_bound": OutBound(),
                "off_road": OffLane(),
            }

        @property
        def num_tile(self):
            return len(self.map_.lanes)

        @property
        def num_visited_tile(self):
            return sum(self.tile_visited.values())

        def _locate_agent(self) -> None:
            # Approximate the swept footprint between observations. Following
            # successors around a closed track would count a lap in reverse.
            pose = Polygon(self.agent.get_pose())
            swept = GeometryCollection([self._previous_pose, pose]).convex_hull
            for index in self._tile_index.query(swept, predicate="intersects"):
                self.tile_visited[self._tile_ids[index]] = True
            self.tile_visiting = self._tile_ids[self._tile_index.nearest(pose.centroid)]
            self._previous_pose = pose

        def _reset_map(self):
            self.map_.reset()
            self.map_generator.generate(self.map_)

            start_tile = self.map_.lanes["0000"]
            # A lane outline alone misses vehicles entirely inside the tile.
            self._tile_ids = list(self.map_.lanes)
            self._tile_index = STRtree(
                make_valid([Polygon(lane.geometry) for lane in self.map_.lanes.values()])
            )
            self.tile_visited = dict.fromkeys(self._tile_ids, False)
            self.tile_visiting = start_tile.id_
            self.tile_visited[start_tile.id_] = True
            self.n_tile = len(self.map_.lanes)

        def _reset_agent(self):
            start_line = np.array(self.map_.roadlines["start_line"].shape)
            vec = start_line[1] - start_line[0]
            heading = np.arctan2(vec[0], -vec[1])
            start_loc = np.mean(start_line, axis=0)
            start_loc -= self.agent.length / 2 / np.linalg.norm(vec) * np.array([-vec[1], vec[0]])
            state = State(0, heading=heading, x=start_loc[0], y=start_loc[1], vx=0, vy=0, accel=0)

            self.agent.reset(state)
            self._previous_pose = Polygon(self.agent.get_pose())
            logging.info(
                "The racing car starts at (%.3f, %.3f), heading to %.3f rad."
                % (start_loc[0], start_loc[1], heading)
            )

        def update(self, action: VehicleControl):
            self.cnt_step += 1
            step = self.agent.physics_model.step(self.agent.current_state, action)
            self.agent.add_state(step.next_state)

            self._locate_agent()
            self.render_manager.update(self.participants, [0], self.agent.current_state.frame)

            return self.get_observation()

        def check_status(self):
            agent_pose = Polygon(self.agent.get_pose())
            self.scenario_status = check_scenario_limits(self.status_checklist, agent_pose)
            self.traffic_status = TrafficStatus.NORMAL
            if self.scenario_status is ScenarioStatus.NORMAL:
                if self.status_checklist["off_road"].update(agent_pose):
                    self.scenario_status = ScenarioStatus.FAILED
                    self.traffic_status = TrafficStatus.OFF_LANE
                elif all(self.tile_visited.values()):
                    self.scenario_status = ScenarioStatus.COMPLETED
            return self.scenario_status, self.traffic_status

        def render(self):
            self.render_manager.render()

        def reset(self):
            self.tile_visited.clear()
            self.scenario_status = ScenarioStatus.NORMAL
            self.traffic_status = TrafficStatus.NORMAL
            self.tile_visiting = None
            self.start_line = None
            self.end_line = None
            self.cnt_step = 0

            self._reset_map()
            self._reset_agent()
            self.render_manager.reset()

            # reset the sensors
            camera = BEVCamera(id_=0, map_=self.map_, perception_range=(30, 30, 50, 10))
            self.render_manager.add_sensor(
                camera, window_size=self._state_size, off_screen=self.off_screen, main_sensor=True
            )
            self.render_manager.bind(0, 0)
            self.render_manager.update(self.participants, [0], self.agent.current_state.frame)

            # reset the status check list
            self.status_checklist["time_exceed"].reset()
            self.status_checklist["no_action"].reset()
            self.status_checklist["out_bound"].reset(self.map_.boundary)
            self.status_checklist["off_road"].reset(self.map_.lanes)

            return self.scenario_status, self.traffic_status
