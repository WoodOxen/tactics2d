# Copyright (C) 2023, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for parking and racing environments."""

import os

import numpy as np
import pytest
from gymnasium.error import InvalidAction
from shapely.geometry import Polygon

from tactics2d.display import NullBackend
from tactics2d.envs import ParkingEnv, RacingEnv
from tactics2d.map.element import Area
from tactics2d.participant.trajectory import State
from tactics2d.physics import VehicleControl
from tactics2d.traffic import ScenarioStatus, TrafficStatus


@pytest.fixture
def seeded_map():
    """The map generators use NumPy's global random state."""
    state = np.random.get_state()
    np.random.seed(7)
    yield
    np.random.set_state(state)


@pytest.mark.env
def test_parking_discrete_actions(seeded_map):
    """Exercise all five commands in parallel parking, steering while moving."""
    with ParkingEnv(render_mode="none", continuous=False, type_proportion=0) as env:
        _, info = env.reset(seed=7)
        for invalid in (-1, 5, 1.5):
            with pytest.raises(InvalidAction):
                env.step(invalid)

        model = env.scenario_manager.agent.physics_model
        commands = [(3, 0, 1), (1, -0.5, 0), (0, 0, 0), (2, 0.5, 0), (np.array(4), 0, -1)]
        for action, steering, accel in commands:
            expected = model.step(info["state"], VehicleControl(steering, accel)).next_state
            _, _, terminated, truncated, info = env.step(action)
            state = info["state"]
            assert not terminated and not truncated
            assert state.location == pytest.approx(expected.location)
            assert state.heading == pytest.approx(expected.heading)
            assert state.speed == pytest.approx(expected.speed)


@pytest.mark.smoke
@pytest.mark.env
@pytest.mark.parametrize("env_type", [ParkingEnv, RacingEnv])
@pytest.mark.parametrize(
    "limit,penalty",
    [
        (ScenarioStatus.TIME_EXCEEDED, -1),
        (ScenarioStatus.NO_ACTION, -1),
        (ScenarioStatus.OUT_BOUND, -5),
    ],
)
def test_scenario_limits_truncate_without_a_traffic_violation(env_type, limit, penalty, seeded_map):
    with env_type(
        render_mode="none", max_step=1 if limit is ScenarioStatus.TIME_EXCEEDED else 5
    ) as env:
        env.reset(seed=7)
        manager = env.scenario_manager
        idle = np.zeros(2, dtype=np.float32)
        _, _, terminated, truncated, info = env.step(idle)
        assert not terminated and not truncated
        assert info["scenario_status"] is ScenarioStatus.NORMAL
        assert info["traffic_status"] is TrafficStatus.NORMAL

        # A second stationary step exceeds a zero-step tolerance. Time takes priority.
        if limit is ScenarioStatus.OUT_BOUND:
            manager.status_checklist["out_bound"].reset((0, 1, 0, 1))
        else:
            manager.status_checklist["no_action"].max_step = 0
        _, reward, terminated, truncated, info = env.step(idle)
        assert not terminated and truncated
        assert info["scenario_status"] is manager.scenario_status is limit
        assert info["traffic_status"] is manager.traffic_status is TrafficStatus.NORMAL
        assert reward == penalty

        _, info = env.reset(seed=7)
        assert info["scenario_status"] is manager.scenario_status is ScenarioStatus.NORMAL
        assert info["traffic_status"] is manager.traffic_status is TrafficStatus.NORMAL
        assert manager.status_checklist["no_action"].last_pose is None


@pytest.mark.env
@pytest.mark.parametrize("env_type", [ParkingEnv, RacingEnv])
def test_success_terminates_without_truncating(env_type, seeded_map):
    with env_type(render_mode="none") as env:
        env.reset(seed=7)
        manager = env.scenario_manager
        if env_type is ParkingEnv:
            target = Area("target", geometry=Polygon(manager.agent.get_pose()))
            manager.status_checklist["completed"].reset(target)
            expected = 5
        else:
            manager.tile_visited = dict.fromkeys(manager.tile_visited, True)
            expected = 100 * (1 - 0.1 / manager.num_tile)

        _, reward, terminated, truncated, info = env.step(np.zeros(2, dtype=np.float32))
        assert terminated and not truncated
        assert info["scenario_status"] is manager.scenario_status is ScenarioStatus.COMPLETED
        assert info["traffic_status"] is manager.traffic_status is TrafficStatus.NORMAL
        assert reward == pytest.approx(expected)


@pytest.mark.env
def test_parking_collision_precedes_arrival(seeded_map):
    with ParkingEnv(render_mode="none") as env:
        env.reset(seed=7)
        manager = env.scenario_manager
        footprint = Area("overlap", geometry=Polygon(manager.agent.get_pose()))
        manager.status_checklist["collision"].reset([footprint])
        manager.status_checklist["completed"].reset(footprint)
        _, reward, terminated, truncated, info = env.step(np.zeros(2, dtype=np.float32))
        assert not terminated and truncated
        assert info["scenario_status"] is manager.scenario_status is ScenarioStatus.FAILED
        assert info["traffic_status"] is manager.traffic_status is TrafficStatus.COLLISION_STATIC
        assert reward == -5


@pytest.mark.env
def test_racing_centerline_has_no_zero_length_segments(seeded_map):
    with RacingEnv(render_mode="none") as env:
        env.reset(seed=7)
        path = env.scenario_manager.map_.roadlines["centerline"].geometry
        assert path.is_closed
        assert np.all(np.linalg.norm(np.diff(path.coords, axis=0), axis=1) > 0)


@pytest.mark.env
def test_racing_reverse_across_start_does_not_complete_a_lap(seeded_map):
    with RacingEnv(render_mode="none") as env:
        initial, _ = env.reset(seed=7)
        manager = env.scenario_manager
        stationary, *_ = env.step(np.zeros(2, dtype=np.float32))
        # A stationary camera sees the same track on reset and after one step.
        assert np.ptp(initial) > 0
        np.testing.assert_array_equal(initial, stationary)
        predecessor = next(iter(manager.map_.lanes["0000"].predecessors))
        for _ in range(24):
            _, reward, terminated, truncated, _ = env.step(np.array([0, -4], dtype=np.float32))
            assert not terminated and not truncated
            assert reward == pytest.approx(0.1 * (manager.num_visited_tile - manager.cnt_step))
        visited = {key for key, seen in manager.tile_visited.items() if seen}
        assert predecessor in visited
        assert len(visited) <= 3


@pytest.mark.env
def test_racing_counts_skipped_tiles_without_a_full_lap(seeded_map):
    with RacingEnv(render_mode="none") as env:
        env.reset(seed=7)
        manager = env.scenario_manager
        # The next observation is at the seam between tiles 2 and 3.
        tile = manager.map_.lanes["0003"]
        x, y = np.mean([tile.left_side.coords[0], tile.right_side.coords[0]], axis=0)
        manager.agent.reset(State(0, x=x, y=y, heading=0, speed=0))
        _, _, terminated, truncated, _ = env.step(np.zeros(2, dtype=np.float32))
        assert not terminated and not truncated
        assert {k for k, seen in manager.tile_visited.items() if seen} == {
            "0000",
            "0001",
            "0002",
            "0003",
        }


@pytest.mark.env
def test_racing_lane_departure(seeded_map):
    """Steer off the track without being credited for a complete lap."""
    with RacingEnv(render_mode="none", continuous=False) as env:
        env.reset(seed=7)
        _, _, terminated, truncated, _ = env.step(142)
        assert not terminated and not truncated
        for _ in range(30):
            _, reward, terminated, truncated, info = env.step(142)
            if terminated or truncated:
                break

        assert truncated and not terminated
        assert (
            info["scenario_status"] is env.scenario_manager.scenario_status is ScenarioStatus.FAILED
        )
        assert (
            info["traffic_status"] is env.scenario_manager.traffic_status is TrafficStatus.OFF_LANE
        )
        assert reward == -5


@pytest.mark.env
@pytest.mark.integration
@pytest.mark.parametrize("env_type", [ParkingEnv, RacingEnv])
@pytest.mark.parametrize(
    "render_mode",
    [
        "rgb_array",
        pytest.param(
            "human",
            marks=pytest.mark.skipif(
                not os.getenv("DISPLAY"), reason="DISPLAY not available, cannot open window."
            ),
        ),
    ],
)
def test_environment_rendering(env_type, render_mode, seeded_map):
    with env_type(render_mode=render_mode) as env:
        # Both environments expose the camera image directly on reset and step.
        # Unwrapping a sensor list here would hide an observation-space mismatch.
        observation, info = env.reset(seed=7)
        assert env.observation_space.contains(observation)
        env.action_space.seed(7)
        previous_frame = info["state"].frame
        for _ in range(3):
            observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
            assert env.observation_space.contains(observation)
            assert np.isfinite(reward)
            assert info["state"].frame > previous_frame
            previous_frame = info["state"].frame
            image = env.render()
            if render_mode == "rgb_array":
                np.testing.assert_array_equal(image, observation)
            else:
                assert image is None
            if terminated or truncated:
                break


@pytest.mark.env
@pytest.mark.parametrize("env_type,perception_range", [(ParkingEnv, 20.0), (RacingEnv, 30.0)])
def test_environment_ego_snapshot(env_type, perception_range, seeded_map, monkeypatch):
    with env_type(render_mode="none") as env:
        snapshots = []
        monkeypatch.setattr(NullBackend, "reset", lambda self, snapshot: snapshots.append(snapshot))
        _, info = env.reset(seed=7)
        snapshot = snapshots[0]
        state = info["state"]
        ego = snapshot.participants[snapshot.ego_participant_id]
        # Renderers rotate and translate this local outline exactly once.
        c, s = np.cos(ego.rotation), np.sin(ego.rotation)
        world = np.asarray(ego.geometry) @ [[c, s], [-s, c]] + ego.position
        np.testing.assert_allclose(world, env.scenario_manager.agent.get_pose().coords)
        assert ego.velocity == (state.vx, state.vy)
        assert ego.position == snapshot.cameras[0].position == (state.x, state.y)
        assert ego.rotation == snapshot.cameras[0].yaw == state.heading
        assert snapshot.cameras[0].perception_range == perception_range
        manager = env.scenario_manager
        assert manager.get_active_participants(state.frame) == [ego.id_]
        _, _, _, _, info = env.step(np.zeros(2, dtype=np.float32))
        snapshot = env._build_snapshot()
        assert snapshot.frame == 1
        assert snapshot.timestamp_ms == info["state"].frame == state.frame + 100
        assert manager.get_active_participants(snapshot.timestamp_ms) == [ego.id_]
        assert manager.get_active_participants(snapshot.timestamp_ms + 1) == []
