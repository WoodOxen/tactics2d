# Copyright (C) 2024, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for participant."""


import pytest
from shapely.geometry import LinearRing, LineString, Point

from tactics2d.participant.element import (
    Cyclist,
    Obstacle,
    Other,
    Pedestrian,
    Vehicle,
    list_cyclist_templates,
    list_pedestrian_templates,
    list_vehicle_templates,
)
from tactics2d.participant.guess_type import GuessType
from tactics2d.participant.trajectory import State, Trajectory

pytestmark = pytest.mark.participant


def test_template_tables(capsys):
    list_vehicle_templates()
    list_cyclist_templates()
    list_pedestrian_templates()
    tables = capsys.readouterr().out
    assert "Vehicle Type" in tables
    assert "Cyclist Type" in tables
    assert "Pedestrian Type" in tables
    assert tables.count("Max Speed (m/s)") == 3
    rows = [line.split() for line in tables.splitlines()]
    assert ["cyclist", "1.8", "0.65", "1.7", "22.78", "1.05", "5.8", "7.8"] in rows
    assert ["adult_male", "0.24", "0.4", "1.75", "7", "1.5"] in rows


def test_trajectory_reset_keeps_only_the_initial_state():
    track = Trajectory(0)
    initial = State(0, 5, 6, speed=1)
    track.add_state(initial)
    track.add_state(State(100, 6, 8, speed=3))
    assert track.get_trace() == [(5, 6), (6, 8)]
    assert track.average_speed == pytest.approx(2)
    track.reset()
    assert track.frames == [0]
    assert track.initial_state is track.last_state is track.get_state(0) is initial
    assert track.average_speed == pytest.approx(1)


@pytest.mark.parametrize(
    "class_, type_name, overwrite, attributes",
    [
        (Vehicle, "small_car", True, {"max_speed": 52.78}),
        (Vehicle, "small_car", False, {"max_speed": 55.56}),
        (Vehicle, "S", True, {"max_speed": 63.89}),
        (Vehicle, "no_exist", True, {"max_speed": 55.56}),
        (Cyclist, "motorcycle", True, {"max_accel": 5.0}),
        (Cyclist, "motorcycle", False, {"max_accel": 5.8}),
        (Cyclist, "no_exist", True, {"max_accel": 5.8}),
        (Pedestrian, "adult_female", True, {"height": 1.65}),
        (Pedestrian, "adult_female", False, {"height": 1.75}),
    ],
)
def test_load_template(class_, type_name: str, overwrite: bool, attributes: dict):
    class_instance = class_(0)
    class_instance.load_from_template(type_name, overwrite)
    for key, value in attributes.items():
        assert getattr(class_instance, key) == value


@pytest.mark.smoke
def test_cyclist_measurements_and_limits_precede_template_defaults():
    cyclist = Cyclist(
        0, "motorcycle", length=2.2, width=0.6, max_speed=12.0, max_steer=0.3, verify=True
    )
    cyclist.add_state(State(0, 5, 6, 0))
    assert (cyclist.length, cyclist.width, cyclist.height) == (2.2, 0.6, 1.7)
    assert cyclist.get_pose().bounds == pytest.approx((3.9, 5.7, 6.1, 6.3))
    assert cyclist.speed_range == (0, 12.0)
    assert cyclist.steer_range == (-0.3, 0.3)
    assert (cyclist.physics_model.lf, cyclist.physics_model.lr) == (1.1, 1.1)

    cyclist.load_from_template("cyclist", overwrite=True)
    assert cyclist.geometry.bounds == pytest.approx((-0.9, -0.325, 0.9, 0.325))
    assert cyclist.get_pose().bounds == pytest.approx((4.1, 5.675, 5.9, 6.325))
    assert cyclist.speed_range == (0, 22.78)
    assert (cyclist.physics_model.lf, cyclist.physics_model.lr) == (0.9, 0.9)


@pytest.mark.smoke
def test_pedestrian_measured_radius_and_explicit_template_reload():
    pedestrian = Pedestrian(0, width=0.62, height=1.89, max_speed=4.0, max_accel=1.2)
    pedestrian.add_state(State(0, 5, 6, 0))
    assert (pedestrian.length, pedestrian.width, pedestrian.height) == (0.24, 0.62, 1.89)
    assert pedestrian.get_pose() == ((5, 6), 0.31)
    assert pedestrian.speed_range == (-4.0, 4.0)
    assert pedestrian.accel_range == (-1.2, 1.2)
    assert pedestrian.physics_model.speed_range == [0, 4.0]

    pedestrian.load_from_template("adult_female", overwrite=True)
    assert pedestrian.geometry == 0.185
    assert pedestrian.get_pose() == ((5, 6), 0.185)
    assert pedestrian.speed_range == (-6.0, 6.0)
    assert pedestrian.physics_model.speed_range == [0, 6.0]


def test_vehicle_limits_follow_the_active_template():
    vehicle = Vehicle(0, length=4, max_accel=2, max_decel=8, verify=True)
    assert vehicle.physics_model.accel_range == vehicle.accel_range == (-8, 2)
    vehicle.load_from_template("medium_car")
    assert vehicle.physics_model.accel_range == (-vehicle.max_decel, vehicle.max_accel)
    assert vehicle.physics_model.lf == vehicle.length / 2 - vehicle.front_overhang
    with pytest.raises(ValueError, match="custom physics model"):
        vehicle.load_from_template("sports_coupe")
    assert vehicle.driven_mode == "FWD"


@pytest.mark.parametrize(
    "cls, template", [(Vehicle, "sports_coupe"), (Cyclist, "moped"), (Pedestrian, "adult_female")]
)
def test_template_reload_keeps_a_supplied_physics_model(cls, template):
    supplied = cls(0, length=4, verify=True).physics_model
    actor = cls(1, verify=True, physics_model=supplied)
    actor.load_from_template(template)
    assert actor.physics_model is supplied


@pytest.mark.parametrize("kind", [Vehicle, Cyclist, Pedestrian])
def test_trace_extends_the_track_by_half_the_width(kind):
    participant = kind(0, length=4, width=3)
    participant.add_state(State(0, 0, 0, 0))
    participant.add_state(State(100, 10, 0, 0))
    assert participant.get_trace().bounds == pytest.approx((-1.5, -1.5, 11.5, 1.5))


def test_participant_base_color():
    assert Other(0).color == Other(1, color=None).color == (0, 0, 0, 255)
    red = (1.0, 0.0, 0.0, 1.0)
    assert Other(2, color=red).color == red


def test_state_setters_refresh_derived_values():
    state = State(frame=0, x=5, y=6, heading=0.5, vx=2, vy=3, ax=1, ay=2)
    assert state.speed == pytest.approx(13**0.5)
    assert state.accel == pytest.approx(5**0.5)

    state.x, state.y = 10, 20
    state.set_heading(1)
    assert state.location == (10, 20)
    assert state.heading == 1

    state.set_velocity(4, 0)
    state.set_accel(3, 4)
    assert state.velocity == (4, 0) and state.speed == 4
    assert state.acceleration == (3, 4) and state.accel == 5

    state.set_speed(10)
    state.vx, state.vy = 1, 1
    assert state.speed == 10
    state.set_speed(None)
    assert state.speed == pytest.approx(2**0.5)


def test_is_active_is_exact_not_a_range():
    """A participant is active only where it actually has a state.

    Trajectories carry gaps (parsers drop invalid frames), so a timestamp that
    merely falls between the first and the last one must not count as active.
    """
    trajectory = Trajectory(id_=0)
    trajectory.add_state(State(0, 0, 0, 0))
    trajectory.add_state(State(100, 1, 0, 0))
    trajectory.add_state(State(300, 3, 0, 0))  # frame 200 is missing
    participant = Vehicle(0, "vehicle", trajectory=trajectory, length=4.5, width=1.8)

    assert participant.is_active(None) is True
    assert participant.is_active(0) is True
    assert participant.is_active(100) is True
    assert participant.is_active(300) is True
    assert participant.is_active(200) is False
    assert participant.is_active(400) is False


def test_is_active_on_empty_participant_is_false():
    """An empty or trajectory-less participant is never active."""
    empty = Vehicle(0, "vehicle", trajectory=Trajectory(id_=0))
    assert empty.is_active(None) is False
    assert empty.is_active(0) is False

    disconnected = Vehicle(1, "vehicle", trajectory=None)
    assert disconnected.is_active(0) is False


def test_trajectory_edge_cases():
    """Test edge cases in Trajectory class."""
    import numpy as np

    trajectory = Trajectory(id_=0)

    # Test empty trajectory properties
    assert trajectory.frames == []
    assert trajectory.history_states == {}
    assert trajectory.initial_state is None
    assert trajectory.last_state is None
    assert trajectory.first_frame is None
    assert trajectory.last_frame is None
    # average_speed returns np.nan for empty trajectory
    assert np.isnan(trajectory.average_speed)

    # Test get_state on empty trajectory
    with pytest.raises(KeyError):
        trajectory.get_state(0)

    # Test get_trace on empty trajectory
    assert trajectory.get_trace() == []

    with pytest.raises(ValueError, match="not a valid State object"):
        trajectory.add_state(None)


def test_participant_get_state():
    participant = Other(0)
    assert participant.id_ == 0
    assert participant.get_state() is None
    first, last = State(0, 5, 6), State(100, 6, 8)
    participant.add_state(first)
    participant.add_state(last)
    assert participant.get_state() is participant.get_state(100) is last
    assert participant.get_state(0) is first
    with pytest.raises(KeyError):
        participant.get_state(50)


def test_participant_get_states():
    participant = Other(0)
    states = [State(frame, x=frame / 100) for frame in range(0, 500, 100)]
    for state in states:
        participant.add_state(state)

    assert participant.get_states() == states
    assert participant.get_states(frame_range=(0, 300)) == states[:4]
    assert participant.get_states(frame_range=(150, 300)) == states[2:4]
    assert participant.trajectory.get_trace((150, 300)) == [s.location for s in states[2:4]]
    assert participant.get_states(frames=[400, 0, 200]) == states[::2]
    assert participant.get_states(frame_range=(100, 300), frames=[0, 400]) == states[1:4]
    with pytest.raises(ValueError, match="two elements"):
        participant.get_states(frame_range=(100,))


@pytest.mark.parametrize("kwargs", [{}, {"length": 4, "driven_mode": "AWD"}])
def test_vehicle_requires_a_model_when_automatic_verification_is_unavailable(kwargs):
    with pytest.raises(ValueError, match="requires a physics model"):
        Vehicle(0, verify=True, **kwargs)


@pytest.mark.parametrize(
    "dimensions, footprint, swept",
    [
        ({"length": 4, "width": 2}, (3, 5, 7, 7), (4, 5, 7, 7)),
        ({"length": 3}, (3.5, 4.5, 6.5, 7.5), (3.5, 4.5, 7.5, 7.5)),
        ({"width": 1.5}, (4.25, 5.25, 5.75, 6.75), (4.25, 5.25, 6.75, 6.75)),
    ],
)
def test_other_uses_one_known_dimension_for_a_square(dimensions, footprint, swept):
    actor = Other(0, **dimensions)
    actor.add_state(State(0, x=5, y=6, heading=0))
    actor.add_state(State(100, x=6, y=6, heading=0))
    pose, trace = actor.get_pose(0), actor.get_trace()
    assert isinstance(pose, LinearRing) and pose.bounds == pytest.approx(footprint)
    assert isinstance(trace, LinearRing) and trace.bounds == pytest.approx(swept)


def test_other_without_dimensions_keeps_the_centerline():
    actor = Other(0)
    actor.add_state(State(0, x=5, y=6))
    actor.add_state(State(100, x=6, y=8))
    assert actor.geometry is None
    assert actor.get_pose(0) == Point(5, 6)
    assert actor.get_trace() == LineString([(5, 6), (6, 8)])


@pytest.mark.integration
def test_walking_trajectory_is_classified_as_a_pedestrian():
    track = Trajectory(0)
    for i in range(5):
        track.add_state(State(i * 100, x=i / 10, y=0, heading=0, vx=1, vy=0))
    assert GuessType().guess_by_trajectory(track) == "pedestrian"


def test_obstacle_uses_the_earlier_observation_on_a_tie():
    obstacle = Obstacle(0, length=4, width=2)
    assert obstacle.get_state() is None
    first, last = State(0, x=0), State(100, x=10)
    obstacle.add_state(first)
    obstacle.add_state(last)
    assert obstacle.get_state(0) is obstacle.get_state(50) is first
    assert obstacle.get_state(51) is obstacle.get_state() is last


@pytest.mark.smoke
@pytest.mark.parametrize("kind", [Vehicle, Cyclist, Pedestrian])
def test_verified_updates_are_atomic(kind):
    track = Trajectory(0, fps=10)
    first, last = State(0, speed=1), State(100, x=0.1, speed=1)
    track.add_state(first)
    track.add_state(last)
    actor = kind(0, length=2, width=1, max_speed=10, verify=True, trajectory=track)
    pose = actor.get_pose()
    replacement = Trajectory(0, fps=10)
    replacement.add_state(first)
    replacement.add_state(last)
    # Both states report 1 m/s, but moving 10 m in 100 ms would require an
    # average speed of 100 m/s, well above the configured 10 m/s limit.
    jump = State(200, x=10.1, speed=1)
    replacement.add_state(jump)
    with pytest.raises(RuntimeError, match="Invalid state"):
        actor.add_state(jump)
    with pytest.raises(RuntimeError, match="Invalid trajectory"):
        actor.bind_trajectory(replacement)
    assert actor.trajectory is track
    assert actor.get_states() == [first, last]
    assert actor.get_pose() == pose
    assert replacement.frames == [0, 100, 200]

    actor.reset(first)
    actor.add_state(last)
    assert actor.current_state is last
    incomplete = Trajectory(0, fps=10)
    incomplete.add_state(State(0))
    incomplete.add_state(State(100, x=0.1))
    with pytest.raises(RuntimeError, match="Invalid trajectory"):
        actor.bind_trajectory(incomplete)
