# Copyright (C) 2023, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for physics."""


import math
from typing import get_type_hints

import numpy as np
import pytest
from shapely import hausdorff_distance
from shapely.geometry import LineString

from docs.tutorial.physics_diagnostics import VEHICLE_ACTION_LIST
from tactics2d.participant.element import Vehicle
from tactics2d.participant.trajectory import State
from tactics2d.physics import (
    DriftStep,
    PhysicsModelBase,
    PointMass,
    SingleTrackDrift,
    SingleTrackDynamics,
    SingleTrackKinematics,
    SingleTrackModelBase,
    SingleTrackStep,
    VehicleControl,
)

pytestmark = pytest.mark.physics

# fmt: off
# Pedestrian actions for point mass model testing
# Format: ((accel_x, accel_y), duration_ms)
# Accelerations are in m/s², durations in milliseconds
PEDESTRIAN_ACTION_LIST = [
    ((0, 0), 100), # stop for 0.1 second
    ((1, 0), 500), # accelerate for 0.5 second along x-axis, expected to reach 0.5 m/s
    ((-1, 0), 500), # decelerate for 0.5 second along x-axis, expected to reach 0 m/s
    ((1, 0), 500), # accelerate for 0.5 second along x-axis, expected to reach 0.5 m/s
    ((0, 1), 500), # accelerate for 0.5 second along y-axis, expected to reach  0.707 m/s
    ((0, -1), 500), # accelerate for 0.5 second along y-axis, expected to reach  0.5 m/s
    ((1, 1), 500), ((2, 2), 500), ((-2, -2), 2000), ((-1, 2), 500), ((2, -1), 500)
]

# fmt: on


@pytest.mark.parametrize(
    "speed_range, accel_range, interval, delta_t",
    [(None, None, 100, 5), ([-5, 5], [-2, 2], 9, 5), ([0, 5], [0, 2], 100, 5)],
)
def test_point_mass(speed_range, accel_range, interval, delta_t):
    """The newton and euler backends must agree on the same trajectory (within tolerance)."""
    model_newton = PointMass(speed_range, accel_range, interval, delta_t, "newton")
    model_euler = PointMass(speed_range, accel_range, interval, delta_t, "euler")
    initial_state = State(frame=0, x=10, y=10, heading=0, speed=0)

    state = initial_state
    line_newton = [[state.x, state.y]]
    for action, duration in PEDESTRIAN_ACTION_LIST:
        for _ in np.arange(0, duration, interval):
            last = state
            state = model_newton.step(state, action, interval)
            assert model_newton.verify_state(state, last)
            line_newton.append([state.x, state.y])

    state = initial_state
    line_euler = [[state.x, state.y]]
    for action, duration in PEDESTRIAN_ACTION_LIST:
        for _ in np.arange(0, duration, interval):
            last = state
            state = model_euler.step(state, action, interval)
            assert model_euler.verify_state(state, last)
            line_euler.append([state.x, state.y])

    distance = hausdorff_distance(LineString(line_newton), LineString(line_euler))
    assert distance < 0.01, f"Hausdorff distance {distance:.6f} exceeds threshold 0.01"


@pytest.mark.parametrize("backend", ["newton", "euler"])
def test_point_mass_limits_acceleration_along_the_requested_direction(backend):
    model = PointMass(accel_range=2.0, backend=backend)
    last = State(0, x=500000, y=5500000, speed=0)
    state = model.step(last, (3, -4), interval=100)
    assert state.velocity == pytest.approx((0.12, -0.16))
    assert state.location == pytest.approx((500000.006, 5499999.992), abs=1e-8)
    assert model.verify_state(state, last)
    state.vx = 2
    assert not model.verify_state(state, last)


@pytest.mark.parametrize("backend", ["newton", "euler"])
def test_point_mass_at_the_speed_limit_uses_velocity_direction(backend):
    # A pedestrian can face east while moving north.
    model = PointMass(speed_range=5, accel_range=2, backend=backend)
    last = State(0, vx=0, vy=5, heading=0)
    state = model.step(last, (0, 1))
    assert state.location == pytest.approx((0, 0.5))
    assert state.velocity == pytest.approx((0, 5))
    assert model.verify_state(state, last)


@pytest.mark.parametrize("backend", ["newton", "euler"])
def test_point_mass_stops_braking_at_minimum_speed(backend):
    # Free motion would go from 2 to -2 m/s, so checking just the final
    # magnitude misses the entire interval below the lower limit.
    model = PointMass(speed_range=(1, 3), accel_range=4, backend=backend, delta_t=60)
    last = State(0, vx=2, vy=0)
    end = model.step(last, (-4, 0), interval=1000)
    assert end.velocity == pytest.approx((1, 0))
    # Brake for 0.25 s at an average of 1.5 m/s, then coast for 0.75 s.
    assert end.location == pytest.approx((1.125, 0))
    assert model.verify_state(end, last)


def test_single_track_honors_individually_configured_limits():
    last = State(0, speed=5)
    speed_limited = SingleTrackKinematics(1, 1, speed_range=6)
    assert not speed_limited.verify_state(State(100, speed=7), last)
    accel_limited = SingleTrackKinematics(1, 1, accel_range=1)
    assert not accel_limited.verify_state(State(100, speed=5.5), last)
    assert not accel_limited.verify_state(State(100, x=1, speed=5), last)
    assert accel_limited.verify_state(State(100, x=0.505, speed=5.1), last)


def test_step_size_insensitivity():
    """RK4-based models must produce nearly identical trajectories regardless of delta_t.

    A step-size-dependent integrator (e.g. the previous first-order Euler) would drift by
    several centimeters to meters here, so this guards against regressing the integrators.
    """
    vehicle = Vehicle(0)
    vehicle.load_from_template("medium_car")
    lf = vehicle.length / 2 - vehicle.front_overhang
    lr = vehicle.length / 2 - vehicle.rear_overhang

    def simulate(model, action_list):
        state = State(frame=0, x=10, y=10, heading=0, speed=0)
        trajectory = [(state.x, state.y)]
        for action, duration in action_list:
            for _ in np.arange(0, duration, 100):
                if isinstance(model, PointMass):
                    state = model.step(state, action, 100)
                else:
                    state = model.step(state, action, interval=100).next_state
                trajectory.append((state.x, state.y))
        return state, trajectory

    def make(model_cls, delta_t, **extra):
        if model_cls is PointMass:
            return model_cls(interval=100, delta_t=delta_t, backend="euler")
        return model_cls(lf=lf, lr=lr, interval=100, delta_t=delta_t, **extra)

    # (model, action list, extra kwargs, delta_ts to compare against the delta_t=5 baseline)
    specs = [
        (SingleTrackKinematics, VEHICLE_ACTION_LIST, {}, (20, 50)),
        (
            SingleTrackDynamics,
            VEHICLE_ACTION_LIST,
            dict(mass=vehicle.kerb_weight, mass_height=vehicle.height / 2),
            (20,),
        ),
        (PointMass, PEDESTRIAN_ACTION_LIST, {}, (20, 50)),
    ]

    for model_cls, actions, extra, delta_ts in specs:
        ref_state, ref_traj = simulate(make(model_cls, 5, **extra), actions)
        for delta_t in delta_ts:
            state, trajectory = simulate(make(model_cls, delta_t, **extra), actions)
            dist = hausdorff_distance(LineString(ref_traj), LineString(trajectory))
            end_dist = math.hypot(state.x - ref_state.x, state.y - ref_state.y)
            assert dist < 1e-2, (
                f"{model_cls.__name__} delta_t={delta_t} vs 5: Hausdorff distance "
                f"{dist:.6f} exceeds 1e-2"
            )
            assert end_dist < 1e-2, (
                f"{model_cls.__name__} delta_t={delta_t} vs 5: endpoint distance "
                f"{end_dist:.6f} exceeds 1e-2"
            )


def test_interval_invariance():
    """With delta_t=5, the trajectory must not depend on how the horizon is split into step() calls."""
    vehicle = Vehicle(0)
    vehicle.load_from_template("medium_car")
    lf = vehicle.length / 2 - vehicle.front_overhang
    lr = vehicle.length / 2 - vehicle.rear_overhang
    total_ms = 600
    control = VehicleControl(steering=0.4, acceleration=2.0)

    def simulate(interval):
        model = SingleTrackKinematics(lf=lf, lr=lr, interval=interval, delta_t=5)
        state = State(frame=0, x=0, y=0, heading=0, speed=5.0)
        t = 0
        while t < total_ms:
            state = model.step(state, control, interval=interval).next_state
            t += interval
        return state

    ref = simulate(5)
    for interval in (10, 50, 100, 300, 600):
        state = simulate(interval)
        assert abs(state.x - ref.x) < 1e-12, f"interval={interval} vs 5: x {state.x} != {ref.x}"
        assert abs(state.y - ref.y) < 1e-12, f"interval={interval} vs 5: y {state.y} != {ref.y}"
        assert (
            abs(state.heading - ref.heading) < 1e-12
        ), f"interval={interval} vs 5: heading {state.heading} != {ref.heading}"


def test_drift_converges_at_fine_step():
    """SingleTrackDrift is numerically stiff (a fast mode around 800 s^-1 makes explicit RK4
    stable only below ~3.5 ms), so only fine step sizes converge. This guards the persistent
    yaw-rate/slip-angle state and the RK4 integrator: before the fix, even delta_t=1 ms
    integrated the wrong (per-step-reset) dynamics and diverged ~6 m from the true ODE over 5 s.
    """
    vehicle = Vehicle(0)
    vehicle.load_from_template("medium_car")
    lf = vehicle.length / 2 - vehicle.front_overhang
    lr = vehicle.length / 2 - vehicle.rear_overhang

    def simulate(delta_t):
        model = SingleTrackDrift(
            lf=lf,
            lr=lr,
            mass=vehicle.kerb_weight,
            mass_height=vehicle.height / 2,
            interval=100,
            delta_t=delta_t,
        )
        state = State(frame=0, x=0, y=0, heading=0, speed=10.0, vx=10.0, vy=0)
        omega_wf = omega_wr = 10.0 / model.radius
        control = VehicleControl(steering=0.2, acceleration=1.0)
        for _ in range(50):
            result = model.step(state, control, omega_wf=omega_wf, omega_wr=omega_wr)
            state = result.next_state
            omega_wf, omega_wr = result.next_omega_wf, result.next_omega_wr
        return state

    ref = simulate(1)
    state = simulate(2)
    dist = math.hypot(state.x - ref.x, state.y - ref.y)
    assert dist < 0.2, f"drift delta_t=2 vs 1: endpoint distance {dist:.4f} exceeds 0.2"


@pytest.mark.parametrize(
    "model_cls", [SingleTrackKinematics, SingleTrackDynamics, SingleTrackDrift]
)
def test_single_track_smoke(model_cls):
    """Every step of the diagnostic drive must pass the model's own reachability check."""
    vehicle = Vehicle(0)
    vehicle.load_from_template("medium_car")
    lf = vehicle.length / 2 - vehicle.front_overhang
    lr = vehicle.length / 2 - vehicle.rear_overhang

    extra = {}
    if issubclass(model_cls, (SingleTrackDynamics, SingleTrackDrift)):
        extra = dict(mass=vehicle.kerb_weight, mass_height=vehicle.height / 2)

    model = model_cls(
        lf=lf,
        lr=lr,
        steer_range=vehicle.steer_range,
        speed_range=vehicle.speed_range,
        accel_range=vehicle.accel_range,
        interval=100,
        delta_t=5,
        **extra,
    )

    state = State(frame=0, x=10, y=10, heading=0, speed=0)
    frame = state.frame
    wheels = dict(omega_wf=0, omega_wr=0) if isinstance(model, SingleTrackDrift) else {}
    for control, duration in VEHICLE_ACTION_LIST:
        for _ in range(0, duration, 100):
            result = model.step(state, control, interval=100, **wheels)
            assert model.verify_state(result.next_state, state), (
                state.frame,
                control,
                result.control,
            )
            if isinstance(result, DriftStep):
                wheels = dict(omega_wf=result.next_omega_wf, omega_wr=result.next_omega_wr)
            state = result.next_state
            assert state.frame == frame + 100
            assert math.isfinite(state.x) and math.isfinite(state.y)
            assert math.isfinite(state.speed) and math.isfinite(state.heading)
            frame = state.frame

    # A 5 ms sub-step plus the remaining 4 ms.
    last = state
    state = model.step(state, VehicleControl(0.1, 1.0), interval=9, **wheels).next_state
    assert model.verify_state(state, last)
    assert state.frame == frame + 9
    assert math.isfinite(state.x) and math.isfinite(state.y) and math.isfinite(state.speed)


@pytest.mark.parametrize("model_cls", [SingleTrackKinematics, SingleTrackDynamics])
def test_verify_state_rejects_out_of_range(model_cls):
    """verify_state must reject a step pushed beyond the steer/accel range but accept an in-range one."""
    vehicle = Vehicle(0)
    vehicle.load_from_template("medium_car")
    lf = vehicle.length / 2 - vehicle.front_overhang
    lr = vehicle.length / 2 - vehicle.rear_overhang

    extra = {}
    if model_cls is SingleTrackDynamics:
        extra = dict(mass=vehicle.kerb_weight, mass_height=vehicle.height / 2)
    ranges = dict(
        steer_range=vehicle.steer_range,
        speed_range=vehicle.speed_range,
        accel_range=vehicle.accel_range,
    )
    constrained = model_cls(lf=lf, lr=lr, interval=100, delta_t=5, **ranges, **extra)
    free = model_cls(lf=lf, lr=lr, interval=100, delta_t=5, **extra)

    last = State(frame=0, x=10, y=10, heading=0, speed=5.0, vx=5.0, vy=0)

    # Steering far beyond max_steer (pi/6 ~= 0.52 rad) must be rejected by verify_state.
    bad = free.step(last, VehicleControl(1.2, 0.0), interval=100).next_state
    assert constrained.verify_state(bad, last) is False

    # Regression: an accelerating near-straight step at speed used to be rejected because the
    # reachability box paired the max speed with the extreme steering angle. With a straight
    # travel bound (Euclidean displacement <= arc length) it is accepted.
    fast_last = State(frame=0, x=0, y=0, heading=0, speed=10.0, vx=10.0, vy=0)
    for steer in (0.1, 0.3, -0.3):
        control = VehicleControl(steer, 1.0)
        good = constrained.step(fast_last, control, interval=100)
        assert good.control == control
        assert constrained.verify_state(good.next_state, fast_last) is True

    # A teleport far beyond one step of travel is still rejected by the distance bound.
    teleport = State(
        frame=fast_last.frame + 100,
        x=fast_last.x + 100.0,
        y=fast_last.y,
        heading=fast_last.heading,
        speed=fast_last.speed,
    )
    assert constrained.verify_state(teleport, fast_last) is False


@pytest.mark.parametrize("speed", [10, -10])
def test_kinematic_heading_at_the_steering_limits(speed):
    # With a 3 m wheelbase, tan(delta) = 3/4 and lr = 1 m, tan(beta) = 1/4.
    # At the vehicle center this gives curvature 1/sqrt(17) per metre.
    delta = math.atan(3 / 4)
    model = SingleTrackKinematics(
        2, 1, steer_range=(-0.1, delta), speed_range=12.0, accel_range=2.0
    )
    last = State(0, heading=2 * math.pi - 0.1, speed=speed)
    turn = model.step(last, VehicleControl(delta, 0)).next_state
    yaw = math.remainder(turn.heading - last.heading, 2 * math.pi)
    assert yaw == pytest.approx(speed * 0.1 / math.sqrt(17))
    assert model.verify_state(turn, last)
    # Reversing the yaw would require the same steering angle to the right.
    turn.heading = (last.heading - yaw) % (2 * math.pi)
    assert not model.verify_state(turn, last)


@pytest.mark.parametrize("speed", [10, 20])
def test_kinematic_turn_with_braking_and_grip(speed):
    model = SingleTrackKinematics(
        1.2, 1.4, mu=0.5, steer_range=0.5, speed_range=(10, 20), accel_range=(-8, 3)
    )
    last = State(0, speed=speed)
    turn = model.step(last, VehicleControl(0.5, -8), interval=103).next_state
    # As the car slows down, the grip-limited yaw rate mu*g/v increases.
    assert turn.heading > 0.5 * 9.81 / speed * 0.103
    assert model.verify_state(turn, last)
    turn.heading = 0.1
    assert not model.verify_state(turn, last)


def test_displacement_is_bounded_even_at_the_speed_limit():
    model = SingleTrackKinematics(
        1.2, 1.4, steer_range=0.5, speed_range=(-2, 4), accel_range=(-8, 3)
    )
    last = State(0, speed=4)
    end = model.step(last, VehicleControl(0, 3), interval=2000).next_state
    assert end.speed == 4
    assert model.verify_state(end, last)
    end.x = 11  # Would require accelerating for two seconds without a speed limit.
    assert not model.verify_state(end, last)


def test_drift_rejects_an_impossible_speed_or_spin():
    vehicle = Vehicle(0)
    vehicle.load_from_template("medium_car")
    model = vehicle.build_physics_model(SingleTrackDrift)
    last = State(0, speed=10, yaw_rate=0)
    assert not model.verify_state(State(100, speed=20), last)
    assert not model.verify_state(State(100, speed=10, heading=math.pi), last)
    assert not model.verify_state(State(100, speed=10, yaw_rate=math.inf), last)


@pytest.mark.parametrize("speed,accel,interval", [(10, 3, 5), (18, -3, 100), (0.05, 0, 100)])
def test_dynamic_turn_at_full_lock(speed, accel, interval):
    # A tire force can increase the yaw rate beyond the initial kinematic value.
    vehicle = Vehicle(0)
    vehicle.load_from_template("medium_car")
    model = vehicle.build_physics_model(SingleTrackDynamics)
    last = State(0, speed=speed, heading=2 * math.pi - 0.01)
    for angle in vehicle.steer_range:
        turn = model.step(last, VehicleControl(angle, accel), interval=interval).next_state
        assert model.verify_state(turn, last)


def test_dynamic_reverse_turn():
    # With equal axle distances and loads, reversing at constant speed reverses
    # the yaw rate. A small initial yaw disturbance must decay in both directions.
    model = SingleTrackDynamics(
        1.25, 1.25, 1500, 0.5, steer_range=0.5, speed_range=10.0, accel_range=3.0
    )
    for speed in (-1, 1):
        state = State(0, speed=speed, yaw_rate=0.05, slip_angle=0)
        turn = model.step(state, VehicleControl(0.3, 0)).next_state
        assert turn.yaw_rate == pytest.approx(speed * 0.3 / 2.5, abs=1e-5)
        assert model.verify_state(turn, state)


def test_dynamic_turn_from_rest():
    # The first 100 ms cross from the low-speed approximation to tire forces.
    # The yaw rate should stay close to the fine-step solution across that change.
    vehicle = Vehicle(0)
    vehicle.load_from_template("medium_car")
    model = vehicle.build_physics_model(SingleTrackDynamics)
    fine = vehicle.build_physics_model(SingleTrackDynamics, delta_t=1)
    last = State(0, speed=0)
    control = VehicleControl(0.3, 3.0)
    turn = model.step(last, control, interval=100).next_state
    reference = fine.step(last, control, interval=100).next_state
    assert turn.yaw_rate == pytest.approx(reference.yaw_rate, abs=1e-4)
    assert turn.heading == pytest.approx(reference.heading, abs=1e-4)
    assert model.verify_state(turn, last)


def test_grip_cap():
    """SingleTrackKinematics.mu is an opt-in grip limit.

    When mu is None (default) the model stays the pure no-slip kinematic reference. When mu is
    set, the yaw rate is capped so the lateral acceleration v * phi_dot stays within mu * g,
    i.e. the vehicle understeers once the grip limit is reached instead of keeping an
    unlimited-grip turn.
    """
    vehicle = Vehicle(0)
    vehicle.load_from_template("medium_car")
    lf = vehicle.length / 2 - vehicle.front_overhang
    lr = vehicle.length / 2 - vehicle.rear_overhang
    g = 9.81

    # Opt-in: the default model carries no friction limit.
    model_default = SingleTrackKinematics(lf=lf, lr=lr)
    assert model_default.mu is None

    mu = 0.85
    mu_g = mu * g

    def simulate(mu_, v0=20.0, accel=0.0, steer=0.3, seconds=5.0, delta_t=5):
        """Return (final state, max measured |yaw rate| over one step)."""
        model = SingleTrackKinematics(lf=lf, lr=lr, mu=mu_, interval=100, delta_t=delta_t)
        state = State(frame=0, x=0, y=0, heading=0, speed=v0, vx=v0, vy=0)
        max_yaw = 0.0
        for _ in range(int(seconds * 1000 / 100)):
            prev = state.heading
            state = model.step(state, VehicleControl(steer, accel), interval=100).next_state
            dh = (state.heading - prev + math.pi) % (2 * math.pi) - math.pi
            max_yaw = max(max_yaw, abs(dh) / 0.1)
        return state, max_yaw

    # v=20, delta=0.3 demands a_y ~= 46 m/s^2 >> mu*g=8.34: the turn rate must be capped.
    state_capped, max_yaw_capped = simulate(mu)
    state_free, max_yaw_free = simulate(None)

    # The lateral acceleration v * phi_dot never exceeds mu * g (v stays 20 here).
    assert max_yaw_capped * 20.0 <= mu_g + 1e-6
    # The geometric (unlimited-grip) model turns far faster in the same corner.
    assert max_yaw_free > 2.0
    assert max_yaw_capped < 0.5
    # The capped vehicle follows a wider arc, so the two endpoints differ by tens of meters.
    assert math.hypot(state_capped.x - state_free.x, state_capped.y - state_free.y) > 30.0

    # Below the grip limit (a_y ~= 0.95 m/s^2 here) the cap is inactive: identical to mu=None.
    state_low_cap, _ = simulate(mu, v0=5.0, steer=0.1, seconds=2.0)
    state_low_free, _ = simulate(None, v0=5.0, steer=0.1, seconds=2.0)
    assert math.hypot(state_low_cap.x - state_low_free.x, state_low_cap.y - state_low_free.y) < 1e-6

    # Step-size invariance is preserved even in the (piecewise) capped regime: the only
    # non-smooth point is the moment the demand crosses mu*g, so keep a loose bound.
    state_cap5, _ = simulate(mu, v0=5.0, accel=1.5, steer=0.3, seconds=5.0, delta_t=5)
    state_cap20, _ = simulate(mu, v0=5.0, accel=1.5, steer=0.3, seconds=5.0, delta_t=20)
    assert math.hypot(state_cap5.x - state_cap20.x, state_cap5.y - state_cap20.y) < 0.2


def test_friction_ellipse():
    """SingleTrackDynamics.friction_ellipse couples longitudinal and lateral grip.

    Off by default (no behaviour change). When enabled, braking/acceleration reduces the
    lateral-response coefficient, so a braking-and-turning vehicle accumulates less yaw than
    without the ellipse; at zero longitudinal acceleration the two are identical.
    """
    vehicle = Vehicle(0)
    vehicle.load_from_template("medium_car")
    lf = vehicle.length / 2 - vehicle.front_overhang
    lr = vehicle.length / 2 - vehicle.rear_overhang

    def make_model(flag):
        return SingleTrackDynamics(
            lf=lf,
            lr=lr,
            mass=vehicle.kerb_weight,
            mass_height=vehicle.height / 2,
            interval=100,
            delta_t=2,
            friction_ellipse=flag,
        )

    base = make_model(False)
    assert base.friction_ellipse is False

    def simulate(flag, accel, steer=0.0, seconds=3.0):
        model = make_model(flag)
        state = State(frame=0, x=0, y=0, heading=0, speed=20.0, vx=20.0, vy=0)
        for _ in range(int(seconds * 1000 / 100)):
            state = model.step(state, VehicleControl(steer, accel), interval=100).next_state
        return state

    # accel = 0: the ellipse reduces mu_lat to mu, so the flag must not change the trajectory.
    s_off = simulate(False, accel=0.0, steer=0.3)
    s_on = simulate(True, accel=0.0, steer=0.3)
    assert math.hypot(s_off.x - s_on.x, s_off.y - s_on.y) < 1e-12

    # Braking (-6 m/s^2, well within mu*g) while cornering: the ellipse leaves less lateral
    # capability, so the yaw build-up (and thus the lateral drift) is smaller.
    s_off_brk = simulate(False, accel=-6.0, steer=0.3)
    s_on_brk = simulate(True, accel=-6.0, steer=0.3)
    assert math.hypot(s_off_brk.x - s_on_brk.x, s_off_brk.y - s_on_brk.y) > 1.0
    assert abs(s_on_brk.heading) < abs(s_off_brk.heading)


def test_build_physics_model():
    """Vehicle.build_physics_model wires the template geometry/mass into a physics model."""
    vehicle = Vehicle(0)
    vehicle.load_from_template("medium_car")
    expected_lf = vehicle.length / 2 - vehicle.front_overhang
    expected_lr = vehicle.length / 2 - vehicle.rear_overhang

    # Kinematics: geometry + ranges (+ optional mu), no mass parameters needed.
    kin = vehicle.build_physics_model(SingleTrackKinematics, mu=0.85)
    assert isinstance(kin, SingleTrackKinematics)
    assert kin.lf == expected_lf
    assert kin.lr == expected_lr
    assert kin.mu == 0.85
    assert kin.steer_range == vehicle.steer_range
    assert kin.speed_range == vehicle.speed_range
    assert kin.accel_range == vehicle.accel_range

    kin_default = vehicle.build_physics_model(SingleTrackKinematics)
    assert kin_default.mu is None

    # Dynamics: geometry + mass + optional mu / friction_ellipse; I_z keeps the class default.
    dyn = vehicle.build_physics_model(SingleTrackDynamics, mu=0.85, friction_ellipse=True)
    assert isinstance(dyn, SingleTrackDynamics)
    assert dyn.lf == expected_lf and dyn.lr == expected_lr
    assert dyn.mass == vehicle.kerb_weight
    assert dyn.mass_height == vehicle.height / 2
    assert dyn.mu == 0.85
    assert dyn.friction_ellipse is True
    assert dyn.I_z == SingleTrackDynamics(lf=1, lr=1, mass=1, mass_height=0.5).I_z

    # Drift: geometry + mass + wheel radius / I_z overrides.
    drift = vehicle.build_physics_model(SingleTrackDrift, I_z=2000.0, radius=0.33)
    assert isinstance(drift, SingleTrackDrift)
    assert drift.lf == expected_lf and drift.lr == expected_lr
    assert drift.mass == vehicle.kerb_weight
    assert drift.mass_height == vehicle.height / 2
    assert drift.I_z == 2000.0
    assert drift.radius == 0.33


def test_braking_respects_the_reverse_speed_limit():
    model = SingleTrackKinematics(1.2, 1.4, speed_range=(-2, 4))
    state = State(frame=0, heading=0, speed=-2)
    result = model.step(state, VehicleControl(0, -1), interval=100)
    assert result.next_state.speed == pytest.approx(-2)


def test_point_mass_step_returns_a_state_for_vector_acceleration():
    model = PointMass()
    assert isinstance(model, PhysicsModelBase)
    result = model.step(State(frame=100, speed=0.0), accel=(1.0, -2.0), interval=100)
    assert get_type_hints(model.step)["return"] is State
    assert isinstance(result, State)
    assert result.frame == 200
    assert result.velocity == pytest.approx((0.1, -0.2))


@pytest.mark.smoke
@pytest.mark.parametrize(
    "model", [SingleTrackKinematics(1.2, 1.4), SingleTrackDynamics(1.2, 1.4, 1500, 0.6)]
)
def test_single_track_step_reports_applied_control(model):
    start = State(frame=10, speed=3.0)
    command = VehicleControl(steering=0.05, acceleration=1.0)
    result = model.step(start, command, interval=20)
    assert get_type_hints(model.step)["return"] is SingleTrackStep
    assert isinstance(result, SingleTrackStep)
    state, control = result
    assert result.next_state is state and state.frame == 30
    assert isinstance(result.control, VehicleControl)
    assert result.control == control == command
    assert state.speed == pytest.approx(3.02)
    assert state.heading > 0
    with pytest.raises(TypeError, match="VehicleControl"):
        model.step(start, tuple(command))
    with pytest.raises(TypeError):
        model.step(start, command, 20)


@pytest.mark.smoke
def test_drift_step_reports_clipped_control():
    model = SingleTrackDrift(1.2, 1.4, 1500, 0.6, steer_range=0.1, accel_range=2.0)
    start = State(frame=10, speed=4.0)
    command = VehicleControl(steering=0.2, acceleration=3.0)
    result = model.step(start, command, omega_wf=12, omega_wr=13, interval=20)
    assert get_type_hints(model.step)["return"] is DriftStep
    assert isinstance(result, DriftStep)
    state, control, front, rear = result
    assert result.next_state is state and state.frame == 30
    assert (result.next_omega_wf, result.next_omega_wr) == (front, rear)
    assert result.control == control == VehicleControl(steering=0.1, acceleration=2.0)
    with pytest.raises(TypeError):
        model.step(start, command, 12, 13)
    with pytest.raises(TypeError, match="omega_wr"):
        model.step(start, command, omega_wf=12)


@pytest.mark.smoke
def test_drift_wheel_speeds_at_low_speed():
    model = SingleTrackDrift(1.2, 1.4, 1500, 0.6)
    command = VehicleControl(steering=0, acceleration=2)
    result = model.step(State(frame=0, speed=0), command, omega_wf=0, omega_wr=0.1, interval=20)
    # Both wheels gain the same angular speed in 20 ms of straight motion.
    delta = 2 * 0.020 / model.radius
    assert result.next_omega_wf == pytest.approx(delta)
    assert result.next_omega_wr == pytest.approx(0.1 + delta)


@pytest.mark.parametrize(
    "model,args",
    [
        (SingleTrackKinematics, (1.2, 1.4)),
        (SingleTrackDynamics, (1.2, 1.4, 1500, 0.6)),
        (SingleTrackDrift, (1.2, 1.4, 1500, 0.6)),
    ],
)
def test_single_track_ranges_and_timing(model, args):
    bounds = (-2.0, 4.0)
    vehicle = model(
        *args, steer_range=0.5, speed_range=-1.0, accel_range=bounds, interval=2, delta_t=10
    )
    assert isinstance(vehicle, SingleTrackModelBase)
    assert isinstance(vehicle, PhysicsModelBase)
    assert vehicle.steer_range == [-0.5, 0.5]
    assert vehicle.speed_range is None
    assert vehicle.accel_range is bounds
    assert (vehicle.interval, vehicle.delta_t) == (2, 2)
    assert model(*args, interval=2).delta_t == 5
    assert model(*args, interval=None, delta_t=0).delta_t == 1
    assert model(*args, speed_range=(2.0, 2.0)).speed_range is None


@pytest.mark.parametrize(
    "model,args",
    [
        (SingleTrackKinematics, (1.2, 1.4)),
        (SingleTrackDynamics, (1.2, 1.4, 1500, 0.6)),
        (SingleTrackDrift, (1.2, 1.4, 1500, 0.6)),
    ],
)
def test_single_track_remainder_with_speed_limit(model, args):
    vehicle = model(
        *args, interval=12, delta_t=5, speed_range=4.0, accel_range=2.0, steer_range=0.1
    )
    start = State(frame=100, speed=4.0)
    control = VehicleControl(steering=0.2, acceleration=3.0)
    wheels = {}
    if model is SingleTrackDrift:
        omega = 4.0 / vehicle.radius
        wheels = dict(omega_wf=omega, omega_wr=omega)
    result = vehicle.step(start, control, **wheels)
    whole = result.next_state
    assert whole.frame == 112
    assert result.control == VehicleControl(steering=0.1, acceleration=2.0)
    assert whole.speed <= 4.0

    split = start
    for interval in (5, 5, 2):
        result = vehicle.step(split, control, interval=interval, **wheels)
        split = result.next_state
        if isinstance(result, DriftStep):
            wheels = dict(omega_wf=result.next_omega_wf, omega_wr=result.next_omega_wr)
    # The split run stores the intermediate state between integration steps.
    assert whole.location == pytest.approx(split.location, abs=1e-12)
    assert whole.speed == pytest.approx(split.speed, abs=1e-12)
