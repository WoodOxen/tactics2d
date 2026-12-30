# Copyright (C) 2023, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Point mass implementation."""


import logging
import math
from typing import Optional, Tuple, Union

from tactics2d.participant.trajectory import State

from .physics_model_base import PhysicsModelBase


class PointMass(PhysicsModelBase[State]):
    """This class implements a point mass model for a traffic participant. The point mass model supposes that the mass of the object is concentrated at the center of the object. The state of the object is represented by its center position, velocity, and heading. The object is assumed to be operating in a 2D plane (x-y).

    !!! warning
        This model is recommended to be used for pedestrians. Because the point mass model ignores that vehicles have a minimum turning circle, if this model is used for bicycle and vehicles, the results will not be accurate.

    Attributes:
        speed_range (Union[float, Tuple[float, float]]: The range of speed. The valid input is a float or a tuple of two floats represents (min speed, max speed). The unit is meter per second (m/s). The default value is None, which means no constraint on the speed. When the speed_range is negative or the min speed is not less than the max speed, the speed_range is set to None.
        accel_range (Union[float, Tuple[float, float]]: The range of acceleration. The valid input is a float or a tuple of two floats represents (min acceleration, max acceleration). The unit is meter per second squared (m/s$^2$). The default value is None, which means no constraint on the acceleration. When the accel_range is negative or the min acceleration is not less than the max acceleration, the accel_range is set to None.
        interval (int): The time interval between the current state and the new state. The unit is millisecond. Defaults to None.
        delta_t (int): The discrete time step for the simulation. The unit is millisecond. Defaults to `_DELTA_T`(5 ms). The expected value is between `_MIN_DELTA_T`(1 ms) and `interval`. It is recommended to keep delta_t smaller than 5 ms.
        backend (str): The backend for the simulation. The default value is `newton`. The available choices are `newton` and `euler`. The `newton` backend is recommended because it is faster and handles speed constraints via a closed-form two-phase update. The `euler` backend integrates each sub-step exactly for the constant-acceleration ODE (equivalent to a 4th-order Runge-Kutta step, which is exact for this linear system), so it is equally insensitive to the time step; it is kept for comparison and testing.
    """

    backends = ["newton", "euler"]

    def __init__(
        self,
        speed_range: Union[float, Tuple[float, float]] = None,
        accel_range: Union[float, Tuple[float, float]] = None,
        interval: int = 100,
        delta_t: int = None,
        backend: str = "newton",
    ):
        """Initialize the point mass model.

        Args:
            speed_range (Union[float, Tuple[float, float]], optional): The range of speed. The valid input is a positive float or a tuple of two floats represents (min speed, max speed). The unit is meter per second (m/s).
            accel_range (Union[float, Tuple[float, float]], optional): The range of acceleration. The valid input is a positive float or a tuple of two floats represents (min acceleration, max acceleration). The unit is meter per second squared (m/s$^2$).
            interval (int, optional): The time interval between the current state and the new state. The unit is millisecond.
            delta_t (int, optional): The discrete time step for the simulation. The unit is millisecond.
            backend (str, optional): The backend for the simulation. The available choices are `newton` and `euler`.
        """
        if isinstance(speed_range, (int, float)):
            self.speed_range = None if speed_range < 0 else [0, speed_range]
        elif hasattr(speed_range, "__len__") and len(speed_range) == 2:
            self.speed_range = [max(0, speed_range[0]), max(0, speed_range[1])]
            if self.speed_range[0] >= self.speed_range[1]:
                self.speed_range = None
        else:
            self.speed_range = None

        if isinstance(accel_range, (int, float)):
            self.accel_range = None if accel_range < 0 else [0, accel_range]
        elif hasattr(accel_range, "__len__") and len(accel_range) == 2:
            self.accel_range = [max(0, accel_range[0]), max(0, accel_range[1])]
            if self.accel_range[0] >= self.accel_range[1]:
                self.accel_range = None
        else:
            self.accel_range = None

        self.interval = interval

        if delta_t is None:
            self.delta_t = self._DELTA_T
        else:
            self.delta_t = max(delta_t, self._MIN_DELTA_T)
            if self.interval is not None:
                self.delta_t = min(self.delta_t, self.interval)

        if backend not in self.backends:
            logging.warning(f"Unsupported backend {backend}. Using `newton` instead.")
            self.backend = "newton"
        else:
            self.backend = backend

    def _acceleration_duration(self, vx, vy, ax, ay, dt):
        """Time in seconds until the velocity first leaves the allowed speed range."""
        a = ax * ax + ay * ay
        if self.speed_range is None or a == 0:
            return dt

        # In velocity space, v(t) = v0 + a*t traces a straight line. The two
        # speed limits are concentric circles. At a crossing of radius r,
        # |a|² t² + 2 (v0 · a) t + |v0|² - r² = 0.
        lower, upper = self.speed_range
        b = vx * ax + vy * ay
        speed_sq = vx * vx + vy * vy

        # A braking trajectory can enter and leave the inner circle within one
        # step. Take the earlier root, even if the final speed looks admissible.
        if lower > 0 and b < 0:
            c = speed_sq - lower**2
            discriminant = b * b - a * c
            if discriminant > 0:
                t = c / (-b + math.sqrt(discriminant))
                return min(dt, max(0.0, t))

        # Exit from the outer circle occurs at the later root.
        if math.hypot(vx + ax * dt, vy + ay * dt) > upper:
            c = speed_sq - upper**2
            root = math.sqrt(max(0.0, b * b - a * c))
            t = -c / (b + root) if b > 0 else (root - b) / a
            return min(dt, max(0.0, t))
        return dt

    def _step_newton(self, state: State, accel: Tuple[float, float], interval: int) -> State:
        ax, ay = accel
        vx, vy = state.velocity
        dt = interval / 1000
        t = self._acceleration_duration(vx, vy, ax, ay, dt)
        next_vx, next_vy = vx + ax * t, vy + ay * t
        # Accelerate for t seconds, then coast at the velocity reached at the limit.
        return State(
            frame=state.frame + interval,
            x=state.x + vx * t + 0.5 * ax * t**2 + next_vx * (dt - t),
            y=state.y + vy * t + 0.5 * ay * t**2 + next_vy * (dt - t),
            heading=math.atan2(next_vy, next_vx),
            vx=next_vx,
            vy=next_vy,
            ax=ax if t == dt else 0.0,
            ay=ay if t == dt else 0.0,
        )

    def _step_euler(self, state: State, accel: Tuple[float, float], interval: int) -> State:
        ax, ay = accel
        vx, vy = state.velocity
        # Sum the short displacements locally before adding the map origin.
        x, y = 0.0, 0.0
        for start_ms in range(0, interval, self.delta_t):
            dt = min(self.delta_t, interval - start_ms) / 1000
            t = self._acceleration_duration(vx, vy, ax, ay, dt)
            next_vx, next_vy = vx + ax * t, vy + ay * t
            # The trapezoid integrates a linearly changing velocity exactly.
            x += 0.5 * (vx + next_vx) * t
            y += 0.5 * (vy + next_vy) * t
            vx, vy = next_vx, next_vy
            if t < dt:
                remaining = (interval - start_ms) / 1000 - t
                x += vx * remaining
                y += vy * remaining
                ax = ay = 0.0
                break

        return State(
            frame=state.frame + interval,
            x=state.x + x,
            y=state.y + y,
            heading=math.atan2(vy, vx),
            vx=vx,
            vy=vy,
            ax=ax,
            ay=ay,
        )

    def step(
        self, state: State, accel: Tuple[float, float], interval: Optional[int] = None
    ) -> State:
        """This function updates the state of the traffic participant based on the point mass model.

        The acceleration limits apply to the vector length in the map plane.
        A zero command means coasting and has no direction to rescale.

        Args:
            state (State): The current state of the traffic participant.
            accel (Tuple[float, float]): The acceleration vector ($a_x$, $a_y$). The unit of the acceleration is meter per second squared (m/s$^2$).
            interval (int): The time interval between the current state and the new state. The unit is millisecond.

        Returns:
            next_state (State): A new state of the traffic participant.
        """
        interval = interval if interval is not None else self.interval

        if self.accel_range is not None:
            ax, ay = accel
            magnitude = math.hypot(ax, ay)
            if magnitude > 0:
                limited = max(self.accel_range[0], min(magnitude, self.accel_range[1]))
                accel = (ax * limited / magnitude, ay * limited / magnitude)

        if self.backend == "newton":
            next_state = self._step_newton(state, accel, interval)
        elif self.backend == "euler":
            next_state = self._step_euler(state, accel, interval)

        return next_state

    def verify_state(self, state: State, last_state: State, interval: int = None) -> bool:
        """Check the acceleration implied by displacement and the previous velocity.

        A constrained transition requires velocity components or a speed and heading.

        Args:
            state (State): The new state of the traffic participant.
            last_state (State): The last state of the traffic participant.
            interval (int): The time interval between the last state and the new state. The unit is millisecond.

        Returns:
            True if the new state is valid, False otherwise.
        """
        interval = state.frame - last_state.frame if interval is None else interval
        if interval < 0:
            return False
        dt = interval / 1000
        if self.speed_range is not None:
            low, high = self.speed_range
            if state.speed is not None and not low - 1e-9 <= state.speed <= high + 1e-9:
                return False
            if math.dist(state.location, last_state.location) > high * dt + 1e-8:
                return False
        if self.accel_range is None:
            return True
        velocity = last_state.velocity
        if velocity is None:
            return False

        vx, vy = velocity
        # Compare with free motion in metres. Dividing a UTM position error by
        # dt² would amplify roundoff at millisecond intervals. Speed saturation
        # can shorten the time during which the commanded acceleration acts.
        dx = state.x - last_state.x - vx * dt
        dy = state.y - last_state.y - vy * dt
        a_min, a_max = self.accel_range
        displacement = math.hypot(dx, dy)
        if not displacement <= 0.5 * a_max * dt**2 + 1e-8:
            return False
        if self.speed_range is None and 1e-8 < displacement < 0.5 * a_min * dt**2 - 1e-8:
            return False
        return state.velocity is None or math.dist(state.velocity, velocity) <= a_max * dt + 1e-9
