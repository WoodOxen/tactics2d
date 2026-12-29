# Copyright (C) 2025, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Acceleration controller implementation."""


import numpy as np

from tactics2d.participant.trajectory import State
from tactics2d.physics import VehicleControl

from .controller_base import ControllerBase, _style_value


class AccelerationController(ControllerBase):
    """This class defines a controller that outputs acceleration command of the vehicle.
    The acceleration is calculated based on proportional control.

    The controller supports two modes:
    - Cruise control: maintains a target speed using proportional gain.
    - Adaptive cruise control (ACC): adjusts speed based on leading vehicle state.

    Attributes:
        kp (float): The proportional gain for speed error adjustment. The default value is 3.5. It can be adjusted by `update_driving_style`.
        speed_factor (float): The factor to adjust the target speed based on the driving style. The default value is 1.0. It can be adjusted by `update_driving_style`.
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

    def update_driving_style(self, style_id: float) -> None:
        """Adjust cruise control, clamping the style from conservative (-1) to aggressive (+1)."""
        self.kp = _style_value(style_id, 4.5, 2.5)
        self.speed_factor = _style_value(style_id, 0.8, 1.2)
        self.accel_change_rate = _style_value(style_id, 3.0, 6.0)
        self.max_accel = _style_value(style_id, 1.5, 2.5)
        self.min_accel = _style_value(style_id, -3.0, -5.0)
        self.interval = _style_value(style_id, 3.5, 1.5)

    def _adaptive_cruise_control(self, ego_state: State, leading_state: State) -> float:
        """Calculate the desired acceleration before applying the vehicle limits."""
        distance_front = np.hypot(ego_state.x - leading_state.x, ego_state.y - leading_state.y)
        distance_target = ego_state.speed * self.interval + self.DEFAULT_SAFETY_DISTANCE
        distance_target = np.clip(
            distance_target, self.MIN_TARGET_DISTANCE, self.MAX_TARGET_DISTANCE
        )

        relative_speed = leading_state.speed - ego_state.speed
        relative_target_speed = (distance_target - distance_front) / self.kp
        relative_accel = (relative_target_speed - relative_speed) / self.kp

        return leading_state.accel - relative_accel

    def step(self, ego_state: State, *, leading_state: State | None = None) -> VehicleControl:
        """Return zero steering and cruise-control acceleration.

        Supply `leading_state` to follow a vehicle, or omit it to track the target speed.
        """
        if leading_state is not None:
            if not isinstance(leading_state, State):
                raise TypeError("leading_state must be a State instance")
            accel = self._adaptive_cruise_control(ego_state, leading_state)
        else:
            accel = (self.target_speed - ego_state.speed) / self.kp

        # Jerk (m/s³) times delta_t (s) limits the change in acceleration per step.
        # The separate interval parameter sets the desired following gap.
        accel_last = ego_state.accel
        max_change = self.accel_change_rate * self.delta_t
        accel = np.clip(accel, accel_last - max_change, accel_last + max_change)
        return VehicleControl(0.0, np.clip(accel, self.min_accel, self.max_accel))
