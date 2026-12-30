# Copyright (C) 2025, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Acceleration controller implementation."""


import numpy as np

from tactics2d.participant.trajectory import State
from tactics2d.physics import VehicleControl

from .controller_base import ControllerBase


class AccelerationController(ControllerBase):
    """This class defines a controller that outputs acceleration command of the vehicle.
    The acceleration is calculated based on proportional control.

    The controller supports two modes:
    - Cruise control: maintains a target speed using proportional gain.
    - Adaptive cruise control (ACC): adjusts speed based on leading vehicle state.

    Attributes:
        kp (float): The proportional gain for speed error adjustment. The default value is 3.5. It can be adjusted by `update_driving_style`.
        speed_factor (float): Speed factor set by `update_driving_style`. Defaults to 1.0.
            Cruise control uses `target_speed` directly.
        accel_change_rate (float): Maximum rate of change of acceleration in m/s³. Defaults to 3.0.
        max_accel (float): Maximum acceleration in m/s². Defaults to 1.5.
        min_accel (float): Minimum acceleration in m/s². Defaults to -4.0.
        interval (float): Desired following time in seconds. Defaults to 2.0.
        delta_t (float): Time step for limiting acceleration changes in seconds. Defaults to 0.05.
    """

    kp = 3.5
    speed_factor = 1.0
    accel_change_rate = 3.0
    max_accel = 1.5
    min_accel = -4.0
    interval = 2.0
    delta_t = 0.05

    # Constants for adaptive cruise control
    DEFAULT_SAFETY_DISTANCE = 5.0
    MIN_TARGET_DISTANCE = 7.0
    MAX_TARGET_DISTANCE = 80.0

    def __init__(self, target_speed: float = 5.0):
        if target_speed < 0:
            raise ValueError("target_speed must be non-negative")
        self.target_speed = target_speed

        self._kp_interpolator = self._create_style_interpolator(4.5, 2.5)
        self._speed_factor_interpolator = self._create_style_interpolator(0.8, 1.2)
        self._accel_change_rate_interpolator = self._create_style_interpolator(3.0, 6.0)
        self._max_accel_interpolator = self._create_style_interpolator(1.5, 2.5)
        self._min_accel_interpolator = self._create_style_interpolator(-3.0, -5.0)
        self._interval_interpolator = self._create_style_interpolator(3.5, 1.5)

    def update_driving_style(self, style_id: float) -> None:
        """Adjust cruise control parameters based on the driving style.

        Args:
            style_id (float): The driving style index, typically in range [-1.0, 1.0].
                Values outside this range are clamped at the endpoints.

        Raises:
            TypeError: If style_id is not int or float.
        """
        if not isinstance(style_id, (int, float)):
            raise TypeError("style_id must be int or float")
        self.kp = float(self._kp_interpolator(style_id))
        self.speed_factor = float(self._speed_factor_interpolator(style_id))
        self.accel_change_rate = float(self._accel_change_rate_interpolator(style_id))
        self.max_accel = float(self._max_accel_interpolator(style_id))
        self.min_accel = float(self._min_accel_interpolator(style_id))
        self.interval = float(self._interval_interpolator(style_id))

    def _cruise_control(self, ego_state: State) -> float:
        """Compute acceleration command using cruise control (speed tracking).

        Args:
            ego_state (State): Current state of the ego vehicle.

        Returns:
            float: Acceleration in m/s² before applying vehicle limits.
        """
        speed = ego_state.speed
        return (self.target_speed - speed) / self.kp

    @staticmethod
    def _longitudinal_accel(state: State) -> float:
        # A measured acceleration can be entirely lateral during a steady turn.
        # Only the component along the vehicle heading enters longitudinal control.
        if state.ax is not None and state.ay is not None:
            return state.ax * np.cos(state.heading) + state.ay * np.sin(state.heading)
        return state.accel if state.accel is not None else 0.0

    def _adaptive_cruise_control(self, ego_state: State, leading_state: State) -> float:
        """Compute acceleration command using adaptive cruise control.

        Args:
            ego_state (State): Current state of the ego vehicle.
            leading_state (State): State of the leading vehicle.

        Returns:
            float: Acceleration in m/s² before applying vehicle limits.
        """
        distance_front = np.hypot(ego_state.x - leading_state.x, ego_state.y - leading_state.y)
        distance_target = ego_state.speed * self.interval + self.DEFAULT_SAFETY_DISTANCE
        distance_target = np.clip(
            distance_target, self.MIN_TARGET_DISTANCE, self.MAX_TARGET_DISTANCE
        )

        relative_speed = leading_state.speed - ego_state.speed
        relative_target_speed = (distance_target - distance_front) / self.kp
        relative_accel = (relative_target_speed - relative_speed) / self.kp

        return self._longitudinal_accel(leading_state) - relative_accel

    def step(self, ego_state: State, *, leading_state: State | None = None) -> VehicleControl:
        """Compute the acceleration and steering command for the ego vehicle.

        Assume zero longitudinal acceleration when no measurement is available.

        Args:
            ego_state (State): The current state of the vehicle.
            leading_state (State, optional): State of the leading vehicle for adaptive
                cruise control. Omit it to track the target speed.

        Returns:
            VehicleControl: Zero steering and longitudinal acceleration in m/s².

        Raises:
            TypeError: If a supplied leading_state is not a State.
        """
        if leading_state is not None:
            if not isinstance(leading_state, State):
                raise TypeError("leading_state must be a State instance")
            accel = self._adaptive_cruise_control(ego_state, leading_state)
        else:
            accel = self._cruise_control(ego_state)

        # Jerk (m/s³) times delta_t (s) limits the change in acceleration per step.
        # The separate interval parameter sets the desired following gap.
        accel_last = self._longitudinal_accel(ego_state)
        max_change = self.accel_change_rate * self.delta_t
        accel = np.clip(accel, accel_last - max_change, accel_last + max_change)
        return VehicleControl(0.0, np.clip(accel, self.min_accel, self.max_accel))
