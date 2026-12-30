# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Test state construction and participant trajectory binding."""

import pytest

from tactics2d.participant.element import Cyclist, Pedestrian, Vehicle
from tactics2d.participant.trajectory import State, Trajectory

pytestmark = pytest.mark.participant


def test_vehicle_pose_tracks_edits_to_the_current_state():
    vehicle = Vehicle(0, length=4, width=2)
    state = State(0, x=1)
    vehicle.add_state(state)
    assert vehicle.get_pose(0).centroid.x == pytest.approx(1)
    state.x = 2
    assert vehicle.get_pose(0).centroid.x == pytest.approx(2)
    vehicle.get_pose()
    vehicle.trajectory.add_state(State(100, x=3))
    assert vehicle.get_pose().centroid.x == pytest.approx(3)


def test_braking_sign_survives_reading_the_vector():
    state = State(0, heading=0, accel=-2)
    assert state.acceleration == pytest.approx((-2, 0))
    assert state.accel == -2
    state.set_accel(-3, 4)
    assert state.accel == 5
    state.ay = None
    assert state.accel is None


def test_state_initialization_and_mutation():
    state = State("5", "1", 2, 0, "3", 4, "7", 5, "12", 8, "0.1", "0.2")
    assert state.frame == 5 and type(state.frame) is int
    assert state.location == (1.0, 2.0) and type(state.y) is float
    assert state.heading == 0.0
    assert (state.yaw_rate, state.slip_angle) == (0.1, 0.2)
    assert (state.speed, state.velocity) == (7.0, (3.0, 4.0))
    assert (state.accel, state.acceleration) == (13.0, (5.0, 12.0))
    state.label = "measured"
    state.set_velocity(8, 15)
    state.set_accel(3, 4)
    assert state.velocity == (8.0, 15.0)
    assert (state.accel, state.acceleration) == (5.0, (3.0, 4.0))
    assert state.label == "measured"
    with pytest.raises(ValueError, match="Failed to convert bad to the expected type of _speed"):
        State(0, speed="bad")


def test_state_subclass_descriptors_and_reordered_annotations():
    class ObservedState(State):
        __annotations__ = dict(reversed(State.__annotations__.items()))

        @property
        def x(self):
            return self.observed_x

        @x.setter
        def x(self, value):
            self.observed_x = value
            self.observed_frame = self.frame

    state = ObservedState(12, x="4", y=3, speed=5)
    assert state.observed_frame == 12
    assert state.location == (4.0, 3.0)
    assert state.speed == 5 and state.vx is None


def test_state_initialization_bypasses_mixin_mutation_hooks():
    class MutationHook:
        def __setattr__(self, name, value):
            raise AssertionError(f"Unexpected mutation of {name}")

    class ObservedState(State, MutationHook):
        __annotations__ = State.__annotations__

    state = ObservedState(12, x=3)
    assert state.location == (3.0, 0.0)


@pytest.mark.parametrize("kind", [Pedestrian, Cyclist, Vehicle])
def test_bind_trajectory_verification(kind):
    class Model:
        def verify_states(self, track):
            return len(track) > 0

    track = Trajectory(2)
    participant = kind(1, verify=True, physics_model=Model())
    original = participant.trajectory
    with pytest.raises(TypeError, match="The trajectory must be an instance of Trajectory"):
        participant.bind_trajectory(None)
    with pytest.raises(RuntimeError, match="Invalid trajectory"):
        participant.bind_trajectory(track)
    assert participant.trajectory is original
    with pytest.raises(RuntimeError, match="Invalid trajectory"):
        kind(1, trajectory=track, verify=True, physics_model=Model())
    track.add_state(State(0))
    participant.bind_trajectory(track)
    assert participant.trajectory is track
    assert kind(1, trajectory=track, verify=True, physics_model=Model()).trajectory is track


def test_vehicle_binding_invalidates_cached_pose():
    vehicle = Vehicle(1, length=4, width=2)
    vehicle.add_state(State(0))
    pose = vehicle.get_pose(0)
    assert vehicle.get_pose(0) is pose
    replacement = Trajectory(1)
    replacement.add_state(State(0, x=10))
    vehicle.bind_trajectory(replacement)
    assert vehicle.get_pose(0).centroid.x == pytest.approx(pose.centroid.x + 10)
