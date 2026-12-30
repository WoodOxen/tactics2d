# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""PID controller implementation."""

from math import isfinite
from numbers import Real
from typing import Optional, Tuple

import numpy as np

from tactics2d.participant.trajectory import State
from tactics2d.physics import VehicleControl

from .controller_base import ControllerBase


class PIDController(ControllerBase):
    """PID controller for combined lateral and longitudinal vehicle control.

    This controller implements PID control for both steering (lateral) and
    acceleration (longitudinal) control. It supports driving style adjustment
    through linear interpolation of PID parameters.

    The controller supports three control modes:
    - 'combined': Both lateral and longitudinal control (default)
    - 'lateral': Only steering control (acceleration = 0)
    - 'longitudinal': Only acceleration control (steering = 0)

    Attributes:
        dt (float): Control time step in seconds.
        control_mode (str): Control mode - 'combined', 'lateral', or 'longitudinal'.
        kp_lat (float): Proportional gain for lateral control.
        ki_lat (float): Integral gain for lateral control.
        kd_lat (float): Derivative gain for lateral control.
        max_steering (float): Maximum steering angle in radians.
        kp_lon (float): Proportional gain for longitudinal control.
        ki_lon (float): Integral gain for longitudinal control.
        kd_lon (float): Derivative gain for longitudinal control.
        max_accel (float): Maximum acceleration in m/s².
        min_accel (float): Minimum acceleration (maximum deceleration) in m/s².
        derivative_filter_alpha (float): Low-pass filter coefficient in (0, 1].
            Smaller values filter more of the derivative term.
    """

    def __init__(
        self,
        dt: float = 0.05,
        control_mode: str = "combined",
        # Lateral control parameters
        kp_lat: float = 1.5,
        ki_lat: float = 0.2,
        kd_lat: float = 0.5,
        max_steering: float = 0.5,  # ~28.6 degrees
        # Longitudinal control parameters
        kp_lon: float = 2.0,
        ki_lon: float = 0.3,
        kd_lon: float = 0.4,
        max_accel: float = 3.0,
        min_accel: float = -5.0,
        # Optional advanced parameters
        derivative_filter_alpha: float = 0.1,
    ):
        """Initialize PID controller with parameters.

        Args:
            dt: Control time step in seconds. Default 0.05.
            control_mode: Control mode - 'combined', 'lateral', or 'longitudinal'.
                Default 'combined'.
            kp_lat: Proportional gain for lateral control. Default 1.5.
            ki_lat: Integral gain for lateral control. Default 0.2.
            kd_lat: Derivative gain for lateral control. Default 0.5.
            max_steering: Maximum steering angle in radians. Default 0.5 (~28.6°).
            kp_lon: Proportional gain for longitudinal control. Default 2.0.
            ki_lon: Integral gain for longitudinal control. Default 0.3.
            kd_lon: Derivative gain for longitudinal control. Default 0.4.
            max_accel: Maximum acceleration in m/s². Default 3.0.
            min_accel: Minimum acceleration (maximum deceleration) in m/s².
                Default -5.0.
            derivative_filter_alpha: Low-pass filter coefficient for derivative term.
                Range (0, 1]. Smaller values = more filtering. Default 0.1.

        Raises:
            ValueError: If control_mode is invalid or parameters are out of valid ranges.
        """
        self._validate_limits(
            dt, control_mode, max_steering, max_accel, min_accel, derivative_filter_alpha
        )
        # Store parameters
        self.dt = dt
        self.control_mode = control_mode
        self.kp_lat = kp_lat
        self.ki_lat = ki_lat
        self.kd_lat = kd_lat
        self.max_steering = max_steering
        self.kp_lon = kp_lon
        self.ki_lon = ki_lon
        self.kd_lon = kd_lon
        self.max_accel = max_accel
        self.min_accel = min_accel
        self.derivative_filter_alpha = derivative_filter_alpha

        # Create driving style interpolators (minimal configuration)
        # Conservative to aggressive ranges
        self._kp_lat_interpolator = self._create_style_interpolator(1.0, 2.0)
        self._kp_lon_interpolator = self._create_style_interpolator(1.5, 2.5)
        self._max_steering_interpolator = self._create_style_interpolator(0.4, 0.6)
        self._max_accel_interpolator = self._create_style_interpolator(2.5, 3.5)
        self._min_accel_interpolator = self._create_style_interpolator(-4.0, -6.0)

        # Start with the same integral and derivative history as a reset.
        self.reset()

    @staticmethod
    def _validate_limits(
        dt, control_mode, max_steering, max_accel, min_accel, derivative_filter_alpha
    ):
        if control_mode not in ("combined", "lateral", "longitudinal"):
            raise ValueError("control_mode must be one of combined, lateral or longitudinal")
        for name, value in (("dt", dt), ("max_steering", max_steering), ("max_accel", max_accel)):
            if not value > 0:
                raise ValueError(f"{name} must be positive, got {value}")
        if not min_accel < 0:
            raise ValueError(f"min_accel must be negative, got {min_accel}")
        if not 0 < derivative_filter_alpha <= 1:
            raise ValueError("derivative_filter_alpha must be in range (0, 1]")

    def update_driving_style(self, style_id: float) -> None:
        """Update controller parameters based on driving style.

        Args:
            style_id: Driving style index in range [-1.0, 1.0].
                -1.0: Conservative driving style (smooth, cautious)
                0.0: Normal driving style (default parameters)
                1.0: Aggressive driving style (responsive, aggressive)
                Values outside this range are clamped at the endpoints.

        Raises:
            TypeError: If style_id is not int or float.
        """
        if not isinstance(style_id, (int, float)):
            raise TypeError("style_id must be int or float")

        # Update parameters using interpolators
        self.kp_lat = float(self._kp_lat_interpolator(style_id))
        self.kp_lon = float(self._kp_lon_interpolator(style_id))
        self.max_steering = float(self._max_steering_interpolator(style_id))
        self.max_accel = float(self._max_accel_interpolator(style_id))
        self.min_accel = float(self._min_accel_interpolator(style_id))

    def _compute_pid(
        self,
        error: float,
        integral: float,
        prev_error: float,
        prev_derivative: float,
        kp: float,
        ki: float,
        kd: float,
        output_limits: Optional[Tuple[float, float]] = None,
    ) -> Tuple[float, float, float, float]:
        """Compute PID control output with anti-windup and filtered derivative.

        Args:
            error: Current error signal.
            integral: Current integral accumulator.
            prev_error: Previous error for derivative calculation.
            prev_derivative: Previous filtered derivative value.
            kp: Proportional gain.
            ki: Integral gain.
            kd: Derivative gain.
            output_limits: Optional tuple (min, max) for output clamping.
                If provided, anti-windup adjusts integral when output saturates.

        Returns:
            Tuple[float, float, float, float]:
                output: PID control output.
                new_integral: Updated integral accumulator.
                new_prev_error: Updated previous error.
                new_derivative: Updated filtered derivative.
        """
        # Proportional term
        p_term = kp * error

        # Derivative term with low-pass filtering
        raw_derivative = (error - prev_error) / self.dt if self.dt > 0 else 0.0
        derivative = (
            self.derivative_filter_alpha * raw_derivative
            + (1 - self.derivative_filter_alpha) * prev_derivative
        )
        d_term = kd * derivative

        # Calculate output without integral term (for anti-windup check)
        output_no_integral = p_term + d_term

        # Apply output limits if provided for anti-windup
        saturated = False
        if output_limits is not None:
            min_output, max_output = output_limits
            # Check if output would saturate even without integral term
            if output_no_integral > max_output:
                saturated = True
                output_no_integral = max_output
            elif output_no_integral < min_output:
                saturated = True
                output_no_integral = min_output

        # Integral term with anti-windup
        if not saturated:
            # Only integrate if output is not saturated
            integral += error * self.dt
        else:
            # Leaky integration to prevent windup when saturated
            integral *= 0.99

        i_term = ki * integral

        # Final output
        output = output_no_integral + i_term

        # Apply limits again in case i_term pushed output beyond limits
        if output_limits is not None:
            min_output, max_output = output_limits
            output = np.clip(output, min_output, max_output)

        return output, integral, error, derivative

    @staticmethod
    def _target(name, value):
        if not isinstance(value, Real):
            raise TypeError(f"{name} must be numeric")
        if not isfinite(value):
            raise ValueError(f"{name} must be finite")
        return float(value)

    def _compute_lateral_error(
        self, ego_state: State, target_heading: float | None, cross_track_error: float | None
    ) -> float:
        """Compute lateral control error.

        Args:
            ego_state: Current ego vehicle state.
            target_heading: Desired heading in radians.
            cross_track_error: Signed lateral distance from the reference path in metres.

        Returns:
            Lateral error in radians (for heading error) or metres (for cross-track error).

        Raises:
            ValueError: If both targets or neither target are provided.
        """
        if target_heading is not None:
            if cross_track_error is not None:
                raise ValueError("Supply only one of target_heading and cross_track_error")
            error = self._target("target_heading", target_heading) - ego_state.heading
            # Normalize angle difference to [-pi, pi] so +179° to -179° gives a +2° error.
            return float(np.arctan2(np.sin(error), np.cos(error)))
        if cross_track_error is not None:
            return self._target("cross_track_error", cross_track_error)
        raise ValueError("Lateral control requires target_heading or cross_track_error")

    def _compute_longitudinal_error(self, ego_state: State, target_speed: float) -> float:
        """Compute longitudinal control error.

        Args:
            ego_state: Current ego vehicle state.
            target_speed: Desired speed in m/s.

        Returns:
            Speed error in m/s (target_speed - current_speed).
        """
        current_speed = ego_state.speed if ego_state.speed is not None else 0.0
        return float(self._target("target_speed", target_speed) - current_speed)

    def step(
        self,
        ego_state: State,
        *,
        target_heading: float | None = None,
        cross_track_error: float | None = None,
        wheel_base: float = 2.637,  # Wheelbase of the medium_car template in metres.
        target_speed: float | None = None,
    ) -> VehicleControl:
        """Compute PID control commands for combined lateral and longitudinal control.

        In combined mode a missing target leaves its command at zero and preserves
        that channel's integral and derivative history.

        Args:
            ego_state: Current state of the ego vehicle.
            target_heading: Desired heading in radians for lateral control.
            cross_track_error: Signed lateral error in metres, as an alternative to a heading.
            wheel_base: Distance between axles in metres, used for cross-track control.
            target_speed: Desired speed in m/s for longitudinal control.

        Returns:
            VehicleControl: Steering angle in radians and longitudinal acceleration in m/s².

        Raises:
            ValueError: If a required target is missing, targets conflict with each other
                or the control mode, a target is non-finite, or the wheelbase is invalid.
            TypeError: If a target or the wheelbase is not numeric.
        """
        # Validate both targets before updating either channel's control history.
        lat_error = lon_error = None
        has_lateral = target_heading is not None or cross_track_error is not None
        if self.control_mode == "longitudinal" and has_lateral:
            raise ValueError("A longitudinal controller cannot use a lateral target")
        if self.control_mode == "lateral" and target_speed is not None:
            raise ValueError("A lateral controller cannot use target_speed")

        if has_lateral or self.control_mode == "lateral":
            lat_error = self._compute_lateral_error(ego_state, target_heading, cross_track_error)
            if cross_track_error is not None:
                wheel_base = self._target("wheel_base", wheel_base)
                if wheel_base <= 0:
                    raise ValueError(f"wheel_base must be positive, got {wheel_base}")

        if target_speed is not None:
            lon_error = self._compute_longitudinal_error(ego_state, target_speed)
        elif self.control_mode == "longitudinal":
            raise ValueError("Longitudinal control requires target_speed")

        steering = acceleration = 0.0

        # Lateral control (if enabled)
        if lat_error is not None:
            lat_output, self._lat_integral, self._lat_prev_error, self._lat_prev_derivative = (
                self._compute_pid(
                    lat_error,
                    self._lat_integral,
                    self._lat_prev_error,
                    self._lat_prev_derivative,
                    self.kp_lat,
                    self.ki_lat,
                    self.kd_lat,
                )
            )
            # Convert lateral output to steering angle.
            if cross_track_error is not None:
                # For small errors, approximate the steering angle as the lateral
                # correction in metres divided by half the wheelbase.
                steering = lat_output * (2.0 / wheel_base)
            else:
                # Heading error control: output is already a steering angle in radians.
                steering = lat_output

            # Clamp steering to physical limits.
            steering = np.clip(steering, -self.max_steering, self.max_steering)

        # Longitudinal control (if enabled)
        if lon_error is not None:
            acceleration, self._lon_integral, self._lon_prev_error, self._lon_prev_derivative = (
                self._compute_pid(
                    lon_error,
                    self._lon_integral,
                    self._lon_prev_error,
                    self._lon_prev_derivative,
                    self.kp_lon,
                    self.ki_lon,
                    self.kd_lon,
                    output_limits=(self.min_accel, self.max_accel),
                )
            )

        return VehicleControl(steering, acceleration)

    def reset(self) -> None:
        """Reset the controller's internal state.

        Clears integral accumulators and previous error values.
        """
        self._lat_integral = 0.0
        self._lat_prev_error = 0.0
        self._lat_prev_derivative = 0.0
        self._lon_integral = 0.0
        self._lon_prev_error = 0.0
        self._lon_prev_derivative = 0.0

    def configure(self, **kwargs) -> None:
        """Configure controller parameters.

        Updating parameters preserves the integral and derivative history. All
        names and limits are checked before any changes are applied.

        Args:
            **kwargs (dict): Parameter names and values to update.
                Supported parameters: dt, control_mode, kp_lat, ki_lat, kd_lat,
                max_steering, kp_lon, ki_lon, kd_lon, max_accel, min_accel,
                derivative_filter_alpha.

        Raises:
            AttributeError: If parameter name is not recognized.
            ValueError: If the time step, mode, limits or filter coefficient is invalid.
        """
        self._validate_limits(
            kwargs.get("dt", self.dt),
            kwargs.get("control_mode", self.control_mode),
            kwargs.get("max_steering", self.max_steering),
            kwargs.get("max_accel", self.max_accel),
            kwargs.get("min_accel", self.min_accel),
            kwargs.get("derivative_filter_alpha", self.derivative_filter_alpha),
        )
        super().configure(**kwargs)
