# Copyright (C) 2023, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Single track kinematics implementation."""


import math
from typing import Tuple, Union

from tactics2d.participant.trajectory import State

from .single_track_model_base import SingleTrackModelBase, SingleTrackStep, VehicleControl


class SingleTrackKinematics(SingleTrackModelBase[SingleTrackStep]):
    r"""This class implements a kinematic single-track bicycle model for a traffic participant.

    The is a simplified model to simulate the traffic participant's physics. The assumptions in this implementation include:

    1. The traffic participant is operating in a 2D plane (x-y).
    2. The left and right wheels always have the same steering angle and speed, so they can be regarded as a single wheel.
    3. The traffic participant is a rigid body, so its geometry does not change during the simulation.
    4. The traffic participant is Front-Wheel Drive (FWD).

    This implementation version is based on the following paper. It regard the geometry center as the reference point.

    ![Kinematic Single Track Model](https://cdn.jsdelivr.net/gh/MotacillaAlba/image-storage@main/img/kinematic_bicycle_model.png)

    ![Demo of the implementation (interval=100 ms, $\Delta t$=5 ms)](https://cdn.jsdelivr.net/gh/MotacillaAlba/image-storage@main/img/tactics2d-single_track_kinematics.gif)

    !!! quote "Reference"
        Kong, Jason, et al. "Kinematic and dynamic vehicle models for autonomous driving control design." *2015 IEEE intelligent vehicles symposium* (IV). IEEE, 2015.

    !!! warning
        This model integrates the equations of motion with a 4th-order Runge-Kutta scheme, so the
        discretization error stays negligible for delta_t up to about 50 ms. Use a smaller delta_t
        (the default 5 ms) when maximum fidelity to the continuous model is required.

    Attributes:
        lf (float): The distance from the geometry center to the front axle center. The unit is meter.
        lr (float): The distance from the geometry center to the rear axle center. The unit is meter.
        mu (float, optional): The tire-road friction coefficient. Defaults to None. It is a dimensionless quantity.

            - When `mu` is None (default), the model is the pure no-slip kinematic bicycle: it assumes unlimited grip and reproduces the CommonRoad kinematic single-track reference exactly.
            - When `mu` is set (e.g. 0.85 for dry asphalt), the turn rate is capped so the demanded lateral acceleration `a_y = v * phi_dot` stays within `mu * g`, i.e. the curvature is reduced to the grip-limit value and the vehicle understeers once the friction limit is reached. This removes the kinematic model's "unlimited grip" assumption at the cost of an extra piecewise (soft) nonlinearity; use a smaller `delta_t` for fine accuracy near the limit.

        steer_range (Union[float, Tuple[float, float]], optional): The steering angle range. The valid input is a float or a tuple of two floats represents (min steering angle, max steering angle). The unit is radian.

            - When the steer_range is a non-negative float, the steering angle is constrained to be within the range [-steer_range, steer_range].
            - When the steer_range is a tuple, the steering angle is constrained to be within the range [min steering angle, max steering angle].
            - When the steer_range is negative or the min steering angle is not less than the max steering angle, the steer_range is set to None.

        speed_range (Union[float, Tuple[float, float]], optional): The speed range. The valid input is a float or a tuple of two floats represents (min speed, max speed). The unit is meter per second (m/s).
            - When the speed_range is a non-negative float, the speed is constrained to be within the range [-speed_range, speed_range].
            - When the speed_range is a tuple, the speed is constrained to be within the range [min speed, max speed].
            - When the speed_range is negative or the min speed is not less than the max speed, the speed_range is set to None.

        accel_range (Union[float, Tuple[float, float]], optional): The acceleration range. The valid input is a float or a tuple of two floats represents (min acceleration, max acceleration). The unit is meter per second squared (m/s$^2$).

            - When the accel_range is a non-negative float, the acceleration is constrained to be within the range [-accel_range, accel_range].
            - When the accel_range is a tuple, the acceleration is constrained to be within the range [min acceleration, max acceleration].
            - When the accel_range is negative or the min acceleration is not less than the max acceleration, the accel_range is set to None.

        interval (int, optional): The time interval between the current state and the new state. The unit is millisecond. Defaults to None.
        delta_t (int, optional): The time step for the simulation. The unit is millisecond. Defaults to `_DELTA_T`(5 ms). The expected value is between `_MIN_DELTA_T`(1 ms) and `interval`. The model integrates with a 4th-order Runge-Kutta scheme, so discretization error stays negligible up to ~50 ms; the default 5 ms is retained for backward compatibility.
    """

    def __init__(
        self,
        lf: float,
        lr: float,
        mu: float = None,
        steer_range: Union[float, Tuple[float, float]] = None,
        speed_range: Union[float, Tuple[float, float]] = None,
        accel_range: Union[float, Tuple[float, float]] = None,
        interval: int = 100,
        delta_t: int = None,
    ):
        """Initialize the kinematic single-track model.

        Args:
            lf (float): The distance from the center of mass to the front axle center. The unit is meter.
            lr (float): The distance from the center of mass to the rear axle center. The unit is meter.
            mu (float, optional): The tire-road friction coefficient. It is a dimensionless quantity. Defaults to None. When set, the turn rate is capped so the lateral acceleration stays within `mu * g` (grip limit); when None (default), the pure no-slip kinematic model is used (unlimited grip, matches the CommonRoad reference exactly).
            steer_range (Union[float, Tuple[float, float]], optional): The range of steering angle. The valid input is a positive float or a tuple of two floats represents (min steering angle, max steering angle). The unit is radian.
            speed_range (Union[float, Tuple[float, float]], optional): The range of speed. The valid input is a positive float or a tuple of two floats represents (min speed, max speed). The unit is meter per second (m/s).
            accel_range (Union[float, Tuple[float, float]], optional): The range of acceleration. The valid input is a positive float or a tuple of two floats represents (min acceleration, max acceleration). The unit is meter per second squared (m/s$^2$).
            interval (int, optional): The time interval between the current state and the new state. The unit is millisecond.
            delta_t (int, optional): The discrete time step for the simulation. The unit is millisecond.
        """
        self.lf = lf
        self.lr = lr
        self.wheel_base = lf + lr
        self.mu = mu

        self._configure_single_track(steer_range, speed_range, accel_range, interval, delta_t)

    def _steering_geometry(self, delta):
        # The reference point is the vehicle center, lr metres ahead of the
        # rear axle. Only v*cos(beta) is parallel to the vehicle's heading.
        tan_delta = math.tan(delta)
        beta = math.atan(self.lr / self.wheel_base * tan_delta)
        curvature = tan_delta * math.cos(beta) / self.wheel_base
        return beta, curvature

    def _step(self, state: State, control: VehicleControl, interval: int) -> State:
        delta, accel = control
        beta, k_phi = self._steering_geometry(delta)
        dts = self._integration_steps(interval)

        # Grip limit (mu * g) in m/s^2, if a friction coefficient was supplied.
        mu_g = None if self.mu is None else self.mu * self._G

        def _turn_rate(v):
            """Yaw rate at speed ``v``, capped so the lateral acceleration v * phi_dot
            stays within mu * g when a grip limit is set. Without a limit (mu=None) or at
            zero/negative speed this is the pure geometric rate v * k_phi, so the default
            model reproduces the reference kinematics exactly.
            """
            rate = v * k_phi
            if mu_g is None or v <= 0.0:
                return rate
            limit = mu_g / v
            if rate > limit:
                return limit
            if rate < -limit:
                return -limit
            return rate

        def _rk4_step(x, y, phi, v, h):
            """Advance one sub-step of time h with a 4th-order Runge-Kutta scheme.

            The equations of motion are
                dx/dt = v * cos(phi + beta), dy/dt = v * sin(phi + beta),
                dphi/dt = turn_rate(v), dv/dt = accel.
            Since dv/dt is constant, its stage slopes are identical and the velocity
            update reduces to v += accel * h (integrated exactly).
            """
            # Stage 1
            k1x = v * math.cos(phi + beta)
            k1y = v * math.sin(phi + beta)
            k1p = v * k_phi if mu_g is None else _turn_rate(v)
            # Stage 2
            v2 = v + 0.5 * h * accel
            p2 = phi + 0.5 * h * k1p
            k2x = v2 * math.cos(p2 + beta)
            k2y = v2 * math.sin(p2 + beta)
            k2p = v2 * k_phi if mu_g is None else _turn_rate(v2)
            # With constant acceleration, stages 2 and 3 share speed and turn rate.
            p3 = phi + 0.5 * h * k2p
            k3x = v2 * math.cos(p3 + beta)
            k3y = v2 * math.sin(p3 + beta)
            # Stage 4
            v4 = v + h * accel
            p4 = phi + h * k2p
            k4x = v4 * math.cos(p4 + beta)
            k4y = v4 * math.sin(p4 + beta)
            k4p = v4 * k_phi if mu_g is None else _turn_rate(v4)

            x += h / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x)
            y += h / 6.0 * (k1y + 2 * k2y + 2 * k3y + k4y)
            # Add the two midpoint contributions separately to retain RK4 rounding.
            phi += h / 6.0 * (k1p + 2 * k2p + 2 * k2p + k4p)
            return x, y, phi, v4

        x, y = state.location
        phi = state.heading
        v = state.speed

        for dt in dts:
            x, y, phi, v = _rk4_step(x, y, phi, v, dt)
            v = self._limit_speed(v)

        state = State(
            frame=state.frame + interval,
            x=x,
            y=y,
            heading=phi % (2 * math.pi),
            vx=v * math.cos(phi),
            vy=v * math.sin(phi),
            speed=v,
            accel=accel,
        )

        return state

    def step(
        self, state: State, control: VehicleControl, *, interval: int | None = None
    ) -> SingleTrackStep:
        """Advance the state by the given interval in ms or the model's default.

        Supply steering in radians and longitudinal acceleration in m/s² as a VehicleControl.
        Return the next state and the applied controls after clipping.
        """
        control, interval = self._step_inputs(control, interval)
        return SingleTrackStep(self._step(state, control, interval), control)

    def _heading_change_bounds(self, last_state, state, dt):
        # A constant longitudinal acceleration gives a signed distance of
        # (v0 + v1) * dt / 2. In reverse the same steering turns the other way.
        v0, v1 = last_state.speed, state.speed
        lower = upper = (v0 + v1) / 2

        # Speed is clipped at the END of each integration substep. If the car
        # has reached a limit, its final speed no longer tells us when it did so.
        h = min(dt, self.delta_t / 1000)
        slowest = min(v0, v1)
        if self.speed_range is not None and v1 == self.speed_range[0]:
            slowest = v1 + min(0, self.accel_range[0]) * h
            lower = (v1 + slowest) / 2
        if self.speed_range is not None and v1 == self.speed_range[1]:
            upper = v1 + max(0, self.accel_range[1]) * h / 2

        curvatures = [self._steering_geometry(delta)[1] for delta in self.steer_range]
        rates = [v * k for v in (lower, upper) for k in curvatures]
        if self.mu is not None and max(v0, v1) > 0:
            # At positive speed the grip limit is mu*g/v. Braking increases
            # this limit. A step crossing zero can also contain reverse motion,
            # for which the forward grip cap does not apply.
            if slowest <= 0:
                rates.extend(v * k for v in (slowest, max(v0, v1)) for k in curvatures)
            else:
                limit = self.mu * self._G / slowest
                rates = [max(-limit, min(rate, limit)) for rate in rates]
            rates.append(0.0)

        return min(rates) * dt, max(rates) * dt
