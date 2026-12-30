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
    if isinstance(value, float):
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

    def verify_state(self, state: State, last_state: State, interval: int = None) -> bool:
        """Check reachability from last_state over interval (ms), defaulting to the frame gap."""
        return self._verify_kinematic_state(state, last_state, interval)

    def _verify_kinematic_state(
        self, state: State, last_state: State, interval: int = None, *, grip: float = None
    ) -> bool:
        """Shared "very rough" reachability check for the single-track models.

        Checks that a proposed state is consistent with a one-step transition of a bicycle
        model given the steer/speed/accel ranges:

        - the heading advance is within what the extreme steering angles can produce
          (optionally grip-limited by ``grip`` = ``mu * g`` in m/s^2, as used by the kinematics
          grip cap);
        - the speed is reachable within one step of the acceleration range (speed-clamped);
        - the travel distance is plausible. Steering only changes the direction, not the arc
          length, and the Euclidean displacement (chord) never exceeds the straight-line travel
          distance, so the position is bounded by the max straight travel of the step
          instead of an axis-aligned box that wrongly paired the max speed with the extreme
          steering angle (which rejected legitimate accelerating near-straight steps).

        Args:
            state (State): The candidate state to check.
            last_state (State): The previous state.
            interval (int, optional): Time between the two states in ms; derived from the
                frame difference when None.
            grip (float, optional): Grip-limit ``mu * g`` (m/s^2). When set and the vehicle
                moves forward, the extreme-steer heading advance is capped like the model's
                ``_step`` does.

        Returns:
            True if the transition looks reachable, False otherwise.
        """
        interval = state.frame - last_state.frame if interval is None else interval
        # Handle zero interval case
        if interval == 0:
            return True  # No time elapsed, state should be valid
        dt = float(interval) / 1000
        if None in [self.steer_range, self.speed_range, self.accel_range]:
            return True
        last_speed = last_state.speed
        if None in (last_speed, state.speed, last_state.heading, state.heading):
            return False

        steer_range = np.array(self.steer_range)
        beta_range = np.arctan(self.lr / self.wheel_base * steer_range)

        # Per-step yaw advance for the extreme steering angles. When a grip limit (grip) is
        # set, cap the yaw magnitude like _step does (|phi_dot| <= grip / v).
        yaw_step = last_speed / self.wheel_base * np.sin(beta_range) * dt
        if grip is not None and last_speed > 0:
            yaw_limit = grip / last_speed * dt
            yaw_step = np.clip(yaw_step, -yaw_limit, yaw_limit)

        # check that heading is in the range. heading_range may be larger than 2 * np.pi
        heading_range = np.mod(last_state.heading + yaw_step, 2 * np.pi)
        if (
            heading_range[0] < heading_range[1]
            and not heading_range[0] <= state.heading <= heading_range[1]
        ):
            return False
        if heading_range[0] > heading_range[1] and not (
            heading_range[0] <= state.heading or state.heading <= heading_range[1]
        ):
            return False

        # check that speed is reachable within one step of the accel range (speed-clamped)
        speed_end = np.clip(last_speed + np.array(self.accel_range) * dt, *self.speed_range)
        if not speed_end[0] <= state.speed <= speed_end[1]:
            return False

        # check that the travel distance is plausible: the straight-line travel distance of
        # a step (arc length) bounds the Euclidean displacement (chord <= arc), independent of
        # steering.
        d_lo = 0.5 * (last_speed + speed_end[0]) * dt
        d_hi = 0.5 * (last_speed + speed_end[1]) * dt
        travel_max = max(abs(last_speed * dt), abs(d_lo), abs(d_hi))
        if math.hypot(state.x - last_state.x, state.y - last_state.y) > travel_max:
            return False

        return True
