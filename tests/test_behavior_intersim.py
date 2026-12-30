# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for the InterSim-style relation-driven behavior model."""

from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import LineString

torch = pytest.importorskip("torch", reason="InterSim tests require torch.")

from tactics2d.behavior import InterSimBehaviorModel, InterSimConfig
from tactics2d.behavior.intersim import m2i_features
from tactics2d.behavior.intersim.relation_decider import sample_road_features
from tactics2d.behavior.intersim.relation_model import RelationVectorNet
from tactics2d.behavior.intersim.scene import current_state
from tactics2d.map.element import Lane, Map
from tactics2d.participant.element import Pedestrian, Vehicle
from tactics2d.participant.trajectory import State, Trajectory

RELATION_CHECKPOINT = (
    Path(__file__).resolve().parent.parent
    / "tactics2d/data/checkpoints/intersim/relation_predictor_waymo.pt"
)


def _lane(lane_id, start, end, width=1.9):
    """Build a straight lane from ``start`` to ``end`` along an axis."""
    (x0, y0), (x1, y1) = start, end
    if x0 == x1:
        left = LineString([(x0 - width, y0), (x0 - width, y1)])
        right = LineString([(x0 + width, y0), (x0 + width, y1)])
    else:
        left = LineString([(x0, y0 - width), (x1, y1 - width)])
        right = LineString([(x0, y0 + width), (x1, y1 + width)])
    samples = np.linspace(0.0, 1.0, 41)
    centerline = np.asarray(start) + np.outer(samples, np.asarray(end) - np.asarray(start))
    return Lane(
        id_=lane_id, left_side=left, right_side=right, custom_tags={"centerline": centerline}
    )


def _moving_participant(agent_id, x0, y0, heading, speed, steps):
    trajectory = Trajectory(id_=agent_id, fps=10, stable_freq=True)
    for index in range(steps):
        distance = speed * index * 0.1
        trajectory.add_state(
            State(
                frame=index * 100,
                x=x0 + distance * np.cos(heading),
                y=y0 + distance * np.sin(heading),
                heading=heading,
                vx=speed * np.cos(heading),
                vy=speed * np.sin(heading),
            )
        )
    return Vehicle(agent_id, "vehicle", trajectory=trajectory, length=4.8, width=1.9)


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.private_data
def test_intersim_rollout_runs(womd_behavior_scene):
    """The checkpoint-backed integrated closed loop runs on WOMD data."""
    if not RELATION_CHECKPOINT.exists():
        pytest.skip(f"Released InterSim checkpoint is not present at {RELATION_CHECKPOINT}.")
    config = InterSimConfig(relation_mode="nn", relation_model_path=str(RELATION_CHECKPOINT))
    participants, map_, controlled_ids = womd_behavior_scene
    ego_id = controlled_ids[0]

    result = InterSimBehaviorModel(config).rollout(
        participants, map_, ego_id=ego_id, controlled_ids=controlled_ids
    )

    assert result.ego_id == ego_id
    assert set(result.poses) == set(controlled_ids)
    assert result.completed_steps > 0
    assert ego_id in result.committed_ids
    assert result.controlled_ids == result.relevant_ids
    assert set(result.trajectories) == set(result.relevant_ids)


@pytest.mark.integration
@pytest.mark.parametrize(
    "order, expected",
    [((1, 2), (1, 0, 0)), ((2, 1), (0, 1, 0)), ((1, 2, 3), (1, 0, 0)), ((3, 2, 1), (0, 0, 1))],
)
def test_warmup_collision_classifies_only_the_first_contact(order, expected):
    """InterSim's collision labels depend on participant order and exclude later contacts."""
    yaw = {1: -2.8, 2: 0.0, 3: 0.0}
    # A contact at x = -1 m is a real observation in the local map frame.
    participants = {i: _moving_participant(i, -1.0, 1.0, yaw[i], 0.0, 2) for i in order}

    result = InterSimBehaviorModel().rollout(participants, None, ego_id=2)

    metrics = result.metrics
    assert (metrics.front_collisions, metrics.side_collisions, metrics.rear_collisions) == expected
    assert result.termination_reason == "ego_collision"
    assert metrics.collided
    assert result.completed_steps == result.cycles == 0
    assert result.committed_from_ms is result.committed_until_ms is None
    assert result.requested_ids is None
    assert not result.committed_ids


@pytest.mark.integration
def test_rollout_orders_direct_contacts_before_indirect_contacts():
    """Vehicles 3 and 2 reach ego together before 1. Only 1 encounters 4."""
    config = InterSimConfig(planning_warmup_steps=1, horizon_steps=5, scenario_steps=7)
    participants = {
        0: _moving_participant(0, 0, 0, 0, 0, 7),
        1: _moving_participant(1, 12, 0, np.pi, 20, 7),
        3: _moving_participant(3, 0, 10, -np.pi / 2, 25, 7),
        2: _moving_participant(2, 0, -10, np.pi / 2, 25, 7),
        4: _moving_participant(4, 9, 0, 0, 0, 7),
        # Vehicle 5 has no recorded poses in the prediction window.
        5: _moving_participant(5, 60, 0, 0, 0, 2),
    }

    result = InterSimBehaviorModel(config).rollout(participants, None, ego_id=0)

    assert result.relevant_ids == [3, 2, 1, 4]


@pytest.mark.integration
def test_relevance_survives_an_external_ego_plan():
    """Keep vehicle 1 relevant so its later encounter with vehicle 2 is discovered."""
    config = InterSimConfig(
        planning_warmup_steps=1, planning_interval=6, horizon_steps=4, scenario_steps=12
    )
    participants = {
        0: _moving_participant(0, 0, 0, 0, 20, 12),
        1: _moving_participant(1, 10, 0, 0, 0, 12),
        2: _moving_participant(2, 28, 0, np.pi, 20, 12),
    }
    # The recorded ego reaches x=10 m at 500 ms. Its replacement stays at x=0.
    stopped = _moving_participant(0, 0, 0, 0, 0, 12)
    result = InterSimBehaviorModel(config).rollout(
        participants, None, ego_id=0, plan_ego=False, deferred_ego_trajectory=stopped.trajectory
    )

    assert result.termination_reason == "completed"
    assert result.relevant_ids == [1, 2]
    assert result.committed_ids == [1, 2]


@pytest.mark.integration
@pytest.mark.parametrize("requested, relevant", [(None, []), ([1, 2], [2])])
def test_intersim_distinguishes_relevant_and_committed_agents(requested, relevant):
    """The ego receives predictions even when no neighboring vehicle is relevant."""
    config = InterSimConfig(scenario_steps=16, horizon_steps=10)
    participants = {
        1: _moving_participant(1, 0.0, 0.0, 0.0, 3.0, 14),
        2: _moving_participant(2, 500.0, 0.0, 0.0, 3.0, 20),
    }
    controlled_ids = None if requested is None else iter(requested)
    result = InterSimBehaviorModel(config).rollout(
        participants, None, ego_id=1, start_frame=200, controlled_ids=controlled_ids
    )
    assert result.requested_ids == requested
    assert result.controlled_ids == result.relevant_ids == relevant
    assert result.committed_ids == [1]
    assert result.completed_steps == 4
    assert (result.committed_from_ms, result.committed_until_ms) == (1400, 1700)
    # The recording ends at 1300 ms. Only the planner can supply the next position.
    assert participants[1].trajectory.last_frame == 1300
    assert result.poses[1][result.frames.index(1400), 0] == pytest.approx(4.2)
    assert result.metrics.total_agents_controlled == 1 + len(relevant)
    assert result.termination_reason == "completed"


def test_relation_forward_many_matches_single_scores():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        model = RelationVectorNet().eval()
    mappings = []
    for seed, road_rows in [(3, 12), (5, 31)]:
        rng = np.random.default_rng(seed)
        mappings.append(
            m2i_features.build_relation_model_input(
                agent_trajectories=rng.normal(size=(2, 11, 7)).astype(np.float32),
                tracks_type=np.ones(2, dtype=np.int32),
                road_points=rng.normal(size=(road_rows, 3)).astype(np.float32),
                road_types=np.ones(road_rows, dtype=np.int32),
                road_ids=np.arange(road_rows, dtype=np.int32) // 4,
                normalizer=(1.0, -2.0, 0.3),
                all_agent_ids=["reactor", "influencer"],
                scenario_id=str(seed),
            )
        )

    expected = np.concatenate(
        [
            model(
                mapping["matrix"],
                mapping["polyline_spans"],
                mapping["map_start_polyline_idx"],
                torch.device("cpu"),
            )
            for mapping in mappings
        ]
    )
    actual = model.forward_many(mappings, torch.device("cpu"))

    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(np.argmax(actual, axis=1), np.argmax(expected, axis=1))


def test_road_features_at_window_boundaries():
    """Sample the closed window spanning ±150 m laterally and -60 to 170 m longitudinally."""
    map_ = Map(name="road_grid")
    lanes = [(-151, "road"), (-150, "road"), (150, "bicycle_lane"), (151, "highway")]
    for index, (x, subtype) in enumerate(lanes):
        centerline = [(x, y) for y in (-70, -65, -60, 0, 50, 100, 170, 175, 180)]
        lane = Lane(f"lane-{index}", subtype=subtype, custom_tags={"centerline": centerline})
        map_.add_lane(lane)

    points, types, ids = sample_road_features(map_, cx=0, cy=0)
    expected = [(x, y, 0) for x in (-150, 150) for y in (-60, 50, 170)]
    np.testing.assert_array_equal(points, expected)
    np.testing.assert_array_equal(types, [2, 2, 2, 3, 3, 3])
    np.testing.assert_array_equal(ids, [1, 1, 1, 2, 2, 2])

    points, types, ids = sample_road_features(map_, cx=301, cy=232)
    np.testing.assert_array_equal(points, [[151, 180, 0]])
    np.testing.assert_array_equal(types, [1])
    np.testing.assert_array_equal(ids, [3])


def test_current_state_uses_latest_frame_not_after_request():
    participant = _moving_participant("car", 0.0, 0.0, 0.0, 2.0, 5)

    assert current_state(participant, -1) is None
    assert current_state(participant, 0).frame == 0
    assert current_state(participant, 250).frame == 200
    assert current_state(participant, 999).frame == 400


@pytest.fixture
def lane_access_model():
    return InterSimBehaviorModel(InterSimConfig(respect_lane_access=True, horizon_steps=10))


@pytest.mark.parametrize(
    "vehicle_type, expected_y", [("vehicle", 3.0), ("bus", 0.0), ("emergency", 0.0)]
)
def test_intersim_matches_the_nearest_permitted_lane(lane_access_model, vehicle_type, expected_y):
    map_ = Map()
    bus_lane = _lane("bus", (0, 0), (100, 0))
    bus_lane.subtype = "bus_lane"
    map_.add_lane(bus_lane)
    map_.add_lane(_lane("road", (0, 3), (100, 3)))
    vehicle = _moving_participant("ego", 1, 1.4, 0, 5, 1)
    vehicle.type_ = vehicle_type

    trajectory = lane_access_model.predict({"ego": vehicle}, map_, 0)["ego"]

    assert trajectory.last_state.y == pytest.approx(expected_y)
    assert trajectory.last_state.x > 1


def test_intersim_holds_vehicles_on_prohibited_lanes(lane_access_model):
    map_ = Map()
    path = _lane("walkway", (0, 0), (100, 0))
    path.subtype = "walkway"
    map_.add_lane(path)
    map_.add_lane(_lane("parallel", (0, 4), (100, 4)))
    vehicle = _moving_participant("ego", 1, 0, 0, 5, 1)

    trajectory = lane_access_model.predict({"ego": vehicle}, map_, 0)["ego"]

    assert len(trajectory) == lane_access_model.config.horizon_steps
    for state in trajectory.history_states.values():
        assert (state.x, state.y, state.speed) == pytest.approx((1, 0, 0))


@pytest.mark.parametrize("map_", [None, Map()], ids=["missing-map", "empty-map"])
def test_intersim_drives_straight_without_lanes(lane_access_model, map_):
    vehicle = _moving_participant("ego", 1, 0, 0, 5, 1)

    trajectory = lane_access_model.predict({"ego": vehicle}, map_, 0)["ego"]

    assert trajectory.last_state.x > 1
    assert trajectory.last_state.y == pytest.approx(0)


def test_intersim_treats_pedestrians_as_context(lane_access_model):
    vehicle = _moving_participant("ego", 1, 0, 0, 5, 1)
    pedestrian = Pedestrian("walker", "pedestrian", trajectory=vehicle.trajectory)

    result = lane_access_model.plan({"ego": vehicle, "walker": pedestrian}, None, 0)

    assert "walker" in result.scene_agent_ids
    assert set(result.trajectories) == {"ego"}


@pytest.mark.parametrize(
    "hints, expected_direction", [([(30, 0, 0), (70, 0, 0)], 1), ([(30, -10, -np.arctan(0.5))], -1)]
)
def test_intersim_only_follows_connected_and_permitted_hints(hints, expected_direction):
    map_ = Map()
    entry = _lane("entry", (0, 0), (10, 0))
    shortcut = _lane("a", (10, 0), (50, 0))
    shortcut.subtype = "bicycle_lane"
    entry.successors.update(["a", "b", "c"])
    map_.add_lane(entry)
    map_.add_lane(shortcut)
    map_.add_lane(_lane("b", (10, 0), (80, 35)))
    map_.add_lane(_lane("c", (10, 0), (80, -35)))
    map_.add_lane(_lane("disconnected", (50, 0), (100, 0)))
    vehicle = _moving_participant("ego", 1, 0, 0, 8, 1)
    vehicle.route_poses = hints
    config = InterSimConfig(respect_lane_access=True, horizon_steps=30)

    restricted = InterSimBehaviorModel(config).predict({"ego": vehicle}, map_, 0)["ego"]

    assert restricted.last_state.y * expected_direction > 5


@pytest.mark.parametrize("start, speed", [(1, 6), (13, 20)])
def test_intersim_brakes_before_a_prohibited_successor(start, speed):
    map_ = Map()
    road = _lane("road", (0, 0), (20, 0))
    road.successors.add("restricted")
    restricted = _lane("restricted", (20, 0), (100, 0))
    restricted.inferred_participants = ["bus"]
    map_.add_lane(road)
    map_.add_lane(restricted)
    vehicle = _moving_participant("ego", start, 0, 0, speed, 1)
    config = InterSimConfig(respect_lane_access=True, horizon_steps=60)

    trajectory = InterSimBehaviorModel(config).predict({"ego": vehicle}, map_, 0)["ego"]
    default = InterSimBehaviorModel().predict({"ego": vehicle}, map_, 0)["ego"]

    limit = 20 - vehicle.length / 2 - config.stop_margin
    assert default.last_state.x > 20
    assert trajectory.last_state.x == pytest.approx(limit)
    assert trajectory.last_state.speed == pytest.approx(0.0)
    assert all(state.x <= limit + 1e-8 for state in trajectory.history_states.values())


@pytest.mark.parametrize("blocked", [False, True], ids=["gap", "restricted-successor"])
def test_intersim_gap_links_respect_lane_access(blocked):
    map_ = Map()
    entry = _lane("entry", (0, 0), (15, 0))
    map_.add_lane(entry)
    map_.add_lane(_lane("gap", (15.5, 0), (100, 0)))
    if blocked:
        restricted = _lane("restricted", (15, 0), (100, 0))
        restricted.subtype = "emergency_lane"
        map_.add_lane(restricted)
        entry.successors.add("restricted")
    before = entry.successors.copy()
    vehicle = _moving_participant("ego", 1, 0, 0, 6, 45)
    config = InterSimConfig(
        respect_lane_access=True,
        augment_lane_graph=True,
        planning_warmup_steps=1,
        planning_interval=5,
        horizon_steps=45,
        scenario_steps=45,
    )

    result = InterSimBehaviorModel(config).rollout({"ego": vehicle}, map_, ego_id="ego")

    assert result.cycles > 1
    assert entry.successors == before
    if blocked:
        assert (
            result.poses["ego"][:, 0].max() <= 15 - vehicle.length / 2 - config.stop_margin + 1e-8
        )
    else:
        assert result.poses["ego"][-1, 0] > 15
