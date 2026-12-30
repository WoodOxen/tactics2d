# Copyright (C) 2025, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Pure pursuit controller implementation."""


import numpy as np
from shapely.geometry import LineString, Point

from tactics2d.participant.trajectory import State
from tactics2d.physics import VehicleControl

from .acceleration_controller import AccelerationController
from .controller_base import ControllerBase


class PurePursuitController(ControllerBase):
    """This class implements a pure pursuit controller to output steering and acceleration commands of the vehicle.

    The controller combines lateral control (pure pursuit algorithm) with longitudinal control
    (via an AccelerationController). It tracks a path defined by waypoints and computes steering
    angle to follow a look-ahead point.

    Attributes:
        interval (float, optional): Look-ahead time in seconds. The distance along the
            reference path is the greater of speed times interval and min_pre_aiming_distance.
            The default value is 1.0. It can be adjusted by `update_driving_style`.
    """

    interval = 1.0

    def __init__(self, min_pre_aiming_distance: float = 10.0, target_speed: float = 5.0):
        if min_pre_aiming_distance <= 0:
            raise ValueError("min_pre_aiming_distance must be positive")
        if target_speed < 0:
            raise ValueError("target_speed must be non-negative")
        self.min_pre_aiming_distance = min_pre_aiming_distance

        self._interval_interpolator = self._create_style_interpolator(2.0, 1.0)

        self._longitudinal_control = AccelerationController(target_speed)

    def update_driving_style(self, style_id: float) -> None:
        """Adjust the look-ahead time and longitudinal controller for the driving style.

        Args:
            style_id (float): The driving style index, typically in range [-1.0, 1.0].
                Values outside this range are clamped at the endpoints.

        Raises:
            TypeError: If style_id is not int or float.
        """
        if not isinstance(style_id, (int, float)):
            raise TypeError("style_id must be int or float")
        self._longitudinal_control.update_driving_style(style_id)
        self.interval = float(self._interval_interpolator(style_id))

    def _lateral_control(self, ego_state: State, pre_aiming_point: Point, wheel_base: float):
        """Compute steering command using pure pursuit algorithm.

        Args:
            ego_state (State): Current state of the ego vehicle.
            pre_aiming_point (Point): Look-ahead point on the path.
            wheel_base (float): Wheelbase of the vehicle in meters.

        Returns:
            float: Steering angle in radians.
        """
        # The steering circle passes through the vehicle and the pre-aiming point.
        # Its chord, unlike the look-ahead distance along the path, can vanish at the goal.
        dx = pre_aiming_point.x - ego_state.x
        dy = pre_aiming_point.y - ego_state.y
        distance = np.hypot(dx, dy)
        if distance < 1e-9:
            return 0.0

        pre_aiming_angle = np.arctan2(dy, dx)
        steering = np.arctan(
            2.0 * wheel_base * np.sin(pre_aiming_angle - ego_state.heading) / distance
        )

        return steering

    def step(
        self,
        ego_state: State,
        waypoints: LineString,
        wheel_base: float = 2.637,
        *,
        leading_state: State | None = None,
    ) -> VehicleControl:
        """Track a path with pure pursuit and optionally follow a leading vehicle.

        Args:
            ego_state (State): Vehicle position and heading, speed in m/s and optional
                acceleration in m/s². With no measurement, assume zero prior acceleration.
            waypoints (LineString): Full path or remaining path in metres, ordered in the
                direction of travel. Look ahead from the nearest point to the vehicle.
                At a crossing, supply the intended branch if the projection is ambiguous.
            wheel_base (float, optional): The wheelbase of the ego vehicle in meters.
                Defaults to 2.637 (medium car).
            leading_state (State, optional): Position, speed and acceleration of the
                leading vehicle for adaptive cruise control. Omit it to track the target speed.

        Returns:
            VehicleControl: Steering angle in radians and longitudinal acceleration in m/s².
                At the end of an open path, a coincident target gives zero steering.
                Speed control remains independent of the path length.

        Raises:
            ValueError: If waypoints is empty, invalid or has no length.
        """
        length = waypoints.length
        if not np.isfinite(length) or length <= 0 or not waypoints.is_valid:
            raise ValueError("waypoints must be a valid path of positive finite length")

        # Both distances are arc lengths measured along the reference path. On a
        # racing circuit the finish line is also the start of the next lap.
        s = waypoints.project(Point(ego_state.location))
        pre_aiming_distance = max(ego_state.speed * self.interval, self.min_pre_aiming_distance)
        target_s = s + pre_aiming_distance
        if waypoints.is_closed:
            target_s %= length
        pre_aiming_point = waypoints.interpolate(min(target_s, length))

        control = self._longitudinal_control.step(ego_state, leading_state=leading_state)
        steering = self._lateral_control(ego_state, pre_aiming_point, wheel_base)
        return VehicleControl(steering, control.acceleration)
