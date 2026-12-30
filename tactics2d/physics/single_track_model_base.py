# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Share limits and reachability checks across single-track models."""

import math
from itertools import chain, repeat
from typing import NamedTuple

import numpy as np

from tactics2d.participant.trajectory import State

from .physics_model_base import PhysicsModelBase, StepResultT


class VehicleControl(NamedTuple):
    """Steering angle in radians and longitudinal acceleration in m/s²."""

    steering: float
    acceleration: float


class SingleTrackStep(NamedTuple):
    """Next state and the control applied after steering and acceleration limits."""

    next_state: State
    control: VehicleControl


def _single_track_range(value):
    """Keep ordered bounds or interpret a float as a symmetric limit."""
    if isinstance(value, (int, float)):
        return None if value < 0 else [-value, value]
    if hasattr(value, "__len__") and len(value) == 2:
        return None if value[0] >= value[1] else value
    return None


class SingleTrackModelBase(PhysicsModelBase[StepResultT]):
    """Abstract base for single-track vehicle models.

    The kinematic, dynamic and drift models share steering limits (rad), speed limits
    (m/s), acceleration limits (m/s²) and integration timing (ms). They use the axle
    distances and these limits to check whether a state transition is plausible.
    """

    def _configure_single_track(self, steer_range, speed_range, accel_range, interval, delta_t):
        """Set steering, speed and acceleration limits and the integration step in ms."""
        self.steer_range = _single_track_range(steer_range)
        self.speed_range = _single_track_range(speed_range)
        self.accel_range = _single_track_range(accel_range)
        self.interval = interval
        if delta_t is None:
            self.delta_t = self._DELTA_T
        else:
            self.delta_t = max(delta_t, self._MIN_DELTA_T)
            if self.interval is not None:
                self.delta_t = min(self.delta_t, self.interval)

    def _step_inputs(self, control: VehicleControl, interval: int | None):
        """Apply control limits and choose the elapsed time in milliseconds."""
        if not isinstance(control, VehicleControl):
            raise TypeError("control must be a VehicleControl")
        steering, acceleration = control
        if self.steer_range is not None:
            steering = np.clip(steering, *self.steer_range)
        if self.accel_range is not None:
            acceleration = np.clip(acceleration, *self.accel_range)
        interval = self.interval if interval is None else interval
        return VehicleControl(steering, acceleration), interval

    def _integration_steps(self, interval):
        """Iterate substep durations in seconds, including any fractional final step."""
        count, remainder = divmod(interval, self.delta_t)
        steps = repeat(float(self.delta_t) / 1000, count)
        return chain(steps, (float(remainder) / 1000,)) if remainder > 0 else steps

    def _limit_speed(self, speed):
        """Apply the speed limit after each complete integration substep."""
        bounds = self.speed_range
        if bounds is not None:
            if speed < bounds[0]:
                return bounds[0]
            if speed > bounds[1]:
                return bounds[1]
        return speed

    def _acceleration_bounds(self):
        return self.accel_range

    def _heading_change_bounds(self, last_state, state, dt):
        # A first estimate uses the yaw rate carried over from the previous
        # step and the starting rates at either steering limit.
        rates = [
            v * math.tan(delta) / self.wheel_base
            for v in (last_state.speed, state.speed)
            for delta in self.steer_range
        ]
        if last_state.yaw_rate is not None:
            rates.append(last_state.yaw_rate)
        return min(rates) * dt, max(rates) * dt

    def verify_state(self, state: State, last_state: State, interval: int = None) -> bool:
        """Check whether the change in speed, position and heading is plausible.

        Args:
            state (State): Current observation.
            last_state (State): Previous observation.
            interval (int, optional): Elapsed time in milliseconds. By default use
                the difference between the two frame timestamps.

        Returns:
            True if the transition passes the bounds. For models with tire slip,
            the steering angles and previous yaw rate give an approximate range
            of heading changes. A speed limit applies independently. Acceleration
            bounds enable the distance check and, with steering bounds, the
            heading check.
        """
        interval = state.frame - last_state.frame if interval is None else interval
        if interval < 0:
            return False
        # Repeated RK4 additions and a single v + a*dt differ by roundoff at
        # the limits. Allow 1e-9 in the respective SI units (m/s, m and rad).
        tol = 1e-9
        if self.speed_range is not None:
            low, high = self.speed_range
            if state.speed is None or not low - tol <= state.speed <= high + tol:
                return False
        if self.accel_range is None:
            return True

        for observation in (last_state, state):
            for value in (observation.yaw_rate, observation.slip_angle):
                if value is not None and not math.isfinite(value):
                    return False
            for value in (observation.speed, observation.heading, *observation.location):
                if value is None or not math.isfinite(value):
                    return False

        dt = interval / 1000
        v = last_state.speed
        a_min, a_max = self._acceleration_bounds()
        v_min, v_max = v + a_min * dt, v + a_max * dt
        if not self._limit_speed(v_min) - tol <= state.speed <= self._limit_speed(v_max) + tol:
            return False

        # The chord cannot exceed the distance travelled. The envelope of
        # |v + a*t| is convex, so the trapezoid also bounds a reversal.
        travel = (abs(v) + max(abs(v_min), abs(v_max))) * dt / 2
        # At a speed limit acceleration can still act for one integration
        # substep before the speed is clipped again.
        if self.speed_range is not None:
            h = min(dt, self.delta_t / 1000)
            fastest = max(abs(v), abs(self.speed_range[0]), abs(self.speed_range[1]))
            travel = min(travel, (fastest + max(abs(a_min), abs(a_max)) * h / 2) * dt)
        if math.dist(state.location, last_state.location) > travel + tol:
            return False
        if self.steer_range is None:
            return True

        # Compare angles about the middle of the reachable interval. Wrapping
        # the endpoints separately would lose the direction at 0 and 2*pi.
        low, high = self._heading_change_bounds(last_state, state, dt)
        change = state.heading - last_state.heading
        error = math.remainder(change - (low + high) / 2, 2 * math.pi)
        return bool(abs(error) <= (high - low) / 2 + tol)
