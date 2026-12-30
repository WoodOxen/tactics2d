# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for trajectory sampling and timing."""

from math import pi, radians

import numpy as np
import pytest

from tactics2d.behavior.trajectory_processing import resample_trajectory
from tactics2d.participant.element import Obstacle, Pedestrian
from tactics2d.participant.trajectory import State, Trajectory, frame_grid
from tactics2d.participant.trajectory.sampling import sample_poses_us
from tactics2d.physics import PointMass
from tactics2d.scenario import Region, Scenario, ScenarioBuilder

pytestmark = pytest.mark.participant


def _track(times, fps=10):
    track = Trajectory("p", fps=fps)
    for t in times:
        track.add_state(State(t, x=t / 1000, vx=1, vy=0))
    return track


def test_windowed_observations_and_shortest_heading():
    track = _track([0, 100, 200])
    first, second = track.get_state(0), track.get_state(100)
    first.heading, second.heading = radians(179), radians(-179)
    first.confidence = 0.8
    first.details = {"measurements": [1]}
    second.vx = -1
    assert first.speed == second.speed == 1
    sampled = track.resample(time_range=(0, 200), fps=20)
    assert sampled.id_ == track.id_ and sampled.fps == 20
    assert sampled.frames == [0, 50, 100]
    assert sampled.get_state(50).heading == pytest.approx(pi)
    assert sampled.get_state(50).speed == 0
    assert not hasattr(sampled.get_state(50), "confidence")
    assert sampled.get_state(0).confidence == 0.8
    sampled.get_state(0).details["measurements"].append(2)
    assert first.details == {"measurements": [1]}
    assert track.resample((50, 200), fps=20).frames == [100]
    assert track.resample((0, 200), fps=20, max_gap_ms=0).frames == [0, 100]
    assert not track.resample((300, 500), fps=10)


def test_microsecond_grid_preserves_heading_and_derives_velocity_within_track():
    times = [100_001, 600_003]
    poses = np.array([[0, 3, radians(179)], [4, 3, radians(-179)]])
    grid = [99_999, 100_001, 350_002, 600_003, 601_000]
    states, labels = sample_poses_us(times, poses, grid, max_gap_us=500_002)
    assert list(states) == [100, 350, 600]
    assert labels == [350]
    assert states[350].location == pytest.approx((2, 3))
    assert abs(states[350].heading) == pytest.approx(pi)
    assert states[350].velocity == pytest.approx((4 / 0.500002, 0))
    assert poses[1, 2] == radians(-179)


@pytest.mark.parametrize("indices,gap_us", [([3, 5], 700_000), ([3, 4], 900_000)])
def test_microsecond_sampling_never_crosses_missing_or_distant_observations(indices, gap_us):
    states, labels = sample_poses_us(
        [0, gap_us],
        [[0, 0, 0], [1, 0, 0]],
        [0, 400_000, gap_us],
        max_gap_us=750_000,
        sample_indices=indices,
    )
    assert list(states) == [0, gap_us // 1000]
    assert states[0].velocity is None
    assert not labels


@pytest.mark.parametrize("times,grid", [([1, 1], [1]), ([1, 2], [1, 2]), ([1.5, 2], [1])])
def test_microsecond_sampling_rejects_ambiguous_clocks(times, grid):
    with pytest.raises(ValueError):
        sample_poses_us(times, [[0, 0, 0], [1, 0, 0]], grid, max_gap_us=10)


def test_unknown_source_frequency_requires_explicit_gap():
    track = _track([0, 100], fps=None)
    assert track.resample((0, 200), fps=20).frames == [0, 100]
    assert track.resample((0, 200), fps=20, max_gap_ms=100).frames == [0, 50, 100]
    for gap in (True, 1.5, -1):
        with pytest.raises(ValueError, match="max_gap_ms"):
            track.resample((0, 200), fps=20, max_gap_ms=gap)


@pytest.mark.parametrize(
    "times, rate, stable",
    [
        ([0, 100, 200], 10, True),
        ([0, 200], 10, False),
        ([0, 200, 400], 10, False),
        ([0, 33, 66], 30, False),
        ([0, 100, 300], 10, False),
    ],
)
def test_stable_frequency_requires_nominal_period(times, rate, stable):
    track = _track(times, fps=rate)
    assert track.stable_freq is stable
    sampled = track.resample((0, 1000), fps=rate, max_gap_ms=0)
    assert sampled.frames == times
    assert sampled.stable_freq is stable


def test_fractional_rate_uses_the_absolute_grid():
    origin = 1_766_000_123_456
    grid = frame_grid(origin, origin + 1000, 30)
    assert grid == [origin + i * 1000 // 30 for i in range(30)]
    assert frame_grid(-1000, 1000, 2.5) == [-1000, -600, -200, 200, 600]
    assert frame_grid(0, 1001, 30000 / 1001) == [i * 1001 // 30 for i in range(30)]
    assert frame_grid(0, 3000, 1 / 3) == [0]
    with pytest.raises(ValueError):
        frame_grid(0, 1001, 29.97)
    with pytest.raises(ValueError):
        frame_grid(0, 90, 10)


@pytest.mark.parametrize(
    "rate, span, count", [(30000 / 1001, 1001, 30), (np.float32(29.97), 100000, 2997)]
)
def test_resampled_rate_reconstructs_the_original_grid(rate, span, count):
    sampled = _track([0, 100]).resample((0, span), fps=rate)
    assert sampled.fps == 1000 * count / span
    assert frame_grid(0, span, sampled.fps) == [i * span // count for i in range(count)]


def test_replacing_current_state_keeps_order_and_rejects_earlier_writes():
    track = _track([0, 100])
    replacement = State(100, x=42)
    track.add_state(replacement)
    assert track.frames == [0, 100]
    assert track.last_state is replacement
    with pytest.raises(KeyError):
        track.add_state(State(0, x=42))
    assert track.initial_state.x == 0


@pytest.mark.physics
@pytest.mark.parametrize("suffix", [".tactics", ".pt"])
def test_sparse_physics_uses_adjacent_actual_timestamps(tmp_path, suffix):
    if suffix == ".pt":
        pytest.importorskip("torch")
    p = Pedestrian("p", trajectory=_track([0, 200]))
    model = PointMass(accel_range=3.0)
    assert model.verify_states(p.trajectory)
    scene = ScenarioBuilder({"p": p}).build(start_time_ms=0, duration_s=0.3, fps=10)
    path = tmp_path / ("track" + suffix)
    scene.save(path)
    restored = Scenario.load(path).participants["p"].trajectory
    assert restored.frames == [0, 200] and not restored.stable_freq
    assert model.verify_states(restored)
    assert model.verify_states(_track([0, 100, 200], fps=None))
    # Two positions can each be reachable from the first without being
    # reachable from one another given the first transition's final velocity.
    track = _track([0, 100, 300])
    track.get_state(100).vx = -1
    assert not model.verify_states(track)


def test_behavior_resampling_preserves_playback_speed_policy():
    track = _track([0, 300])
    track.initial_state.heading = radians(179)
    track.last_state.heading = radians(-179)
    track.initial_state.set_speed(9)
    assert track.resample((0, 400), fps=10).frames == [0, 300]
    replay = resample_trajectory(track, step_ms=100, origin_ms=50)
    assert replay.frames == [50, 150, 250]
    assert [s.speed for s in replay.history_states.values()] == pytest.approx([1, 1, 0])
    assert abs(replay.get_state(150).heading) == pytest.approx(pi)
    assert track.initial_state.speed == 9
    assert resample_trajectory(track, 500) is track


def test_obstacle_nearest_observation_and_static_range():
    p = Obstacle("p", trajectory=_track([0, 100, 300]))
    assert [p.get_state(t).frame for t in (-1, 50, 90, 300, 410)] == [0, 0, 100, 300, 300]
    with pytest.raises(KeyError):
        p.get_states(frames=[50])
    wall = Obstacle("p", trajectory=_track([0]), static_time_range=(0, 100))
    assert [s.frame for s in wall.get_states(frames=[100, 40, 0])] == [0, 40, 100]
    assert wall.trajectory.frames == [0]
    with pytest.raises(KeyError):
        wall.get_states(frames=[101])
    with pytest.raises(ValueError):
        Obstacle("p", static_time_range=(300, 200))
    with pytest.raises(ValueError):
        Obstacle("p", static_time_range=(1.5, 200))


@pytest.mark.parametrize("suffix", [".tactics", ".pt"])
def test_static_lifetime_survives_local_sampling_and_reload(tmp_path, suffix):
    if suffix == ".pt":
        pytest.importorskip("torch")
    static = Obstacle("wall", static_time_range=(0, 390), length=2, width=1)
    static.add_state(State(0, x=1, y=2))
    assert static.is_active(210)
    assert static.get_state(210).frame == 210
    assert static.get_pose(210).equals(static.get_pose(0))
    assert not static.is_active(391)
    assert ScenarioBuilder({"wall": static}).last == 390
    ordinary = Obstacle("ordinary")
    assert not ordinary.is_active(None) and ordinary.get_state(None) is None
    ordinary.add_state(State(0))
    assert not ordinary.is_active(210) and ordinary.get_state(210).frame == 0
    actors = {"wall": static, "ordinary": ordinary, "p": Pedestrian("p", trajectory=_track([0]))}
    first, second = ScenarioBuilder(actors, time_range=(0, 340)).windows(
        duration_s=0.2, fps=10, region=Region.bbox(-1, 3, -1, 3)
    )
    assert first.participants["wall"].static_time_range == (0, 199)
    assert first.participants["ordinary"].trajectory.frames == [0]
    assert set(second.participants) == {"wall"}
    assert second.interpolated_frames == {}
    path = tmp_path / ("wall" + suffix)
    second.save(path)
    wall = Scenario.load(path).participants["wall"]
    assert wall.trajectory.frames == [200, 300]
    assert wall.static_time_range == (200, 340)
    assert wall.get_state(340).location == (1, 2)
    with pytest.raises(KeyError):
        wall.get_state(199)
    with pytest.raises(KeyError):
        wall.get_pose(341)
    resampled = ScenarioBuilder({"wall": wall}).build(start_time_ms=250, duration_s=0.1, fps=20)
    assert resampled.participants["wall"].trajectory.frames == [250, 300]
    assert resampled.participants["wall"].static_time_range == (250, 340)
    assert static.trajectory.frames == [0]
    assert static.static_time_range == (0, 390)
