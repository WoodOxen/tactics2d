# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for BITS checkpoint loading, scoring and replay."""

from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import LineString

torch = pytest.importorskip("torch", reason="BITS tests require torch.")
pytest.importorskip("torchvision", reason="BITS tests require torchvision.")

from tactics2d.behavior import BitsBehaviorModel, BitsConfig
from tactics2d.behavior.bits import checkpoint
from tactics2d.behavior.bits.adapters import agent_prediction_from_tensor
from tactics2d.behavior.bits.batch_builder import BitsBatchBuilder
from tactics2d.behavior.bits.model import (
    BitsAgentAwareTrajectoryModule,
    BitsBiLevelTorchModel,
    BitsSpatialPlannerModule,
)
from tactics2d.behavior.bits.policy import TorchBitsPolicy
from tactics2d.behavior.bits.prediction import BitsPlan
from tactics2d.behavior.bits.rasterizer import BitsRasterizer
from tactics2d.behavior.bits.scorer import BitsPlanScorer
from tactics2d.map.element import Map, RoadLine
from tactics2d.participant.element import Vehicle
from tactics2d.participant.trajectory import State, Trajectory

# Released BITS checkpoints; downloaded separately from the Hugging Face repo.
ASSET_ROOT = Path(__file__).resolve().parent.parent / "tactics2d/data/checkpoints/bits"
PLANNER_CHECKPOINT = ASSET_ROOT / "bits_planner_nusc_resnet50.ckpt"
PREDICTOR_CHECKPOINT = ASSET_ROOT / "bits_predictor_nusc_resnet18.ckpt"


def _state(frame, x, y, heading=0.0, speed=5.0):
    return State(
        frame=frame,
        x=x,
        y=y,
        heading=heading,
        vx=speed * np.cos(heading),
        vy=speed * np.sin(heading),
    )


def _straight_vehicle(agent_id, frames, x, y, speed):
    """Build a vehicle cruising along +x at ``speed`` over the given frame grid."""
    trajectory = Trajectory(id_=agent_id, fps=10, stable_freq=False)
    for index, frame in enumerate(frames):
        trajectory.add_state(_state(frame, x + speed * 0.1 * index, y, speed=speed))
    return Vehicle(agent_id, "vehicle", trajectory=trajectory, length=4.5, width=1.8)


@pytest.mark.parametrize("width", [1, 3])
def test_bits_raster_clips_road_lines_at_canvas_edges(width):
    """The road line turns at a repeated vertex halfway between two columns."""
    config = BitsConfig(raster_size=8, pixel_size=1.0)
    map_ = Map(name="road_line")
    line = LineString([(-4, -4), (1.5, -4), (1.5, -4), (1.5, -1), (7, -1)])
    map_.add_roadline(RoadLine("edge", line, width=width))

    raster = BitsRasterizer(config).rasterize(map_, agent_from_world=np.eye(3))

    # The ego is at column 2, row 4. The bend at x = 1.5 m rounds to column 4.
    expected = np.zeros((8, 8), dtype=np.float32)
    if width == 1:
        expected[0, :5] = 1
        expected[:4, 4] = 1
        expected[3, 4:] = 1
    else:
        expected[:2, :6] = 1
        expected[2:5, 3:] = 1
    np.testing.assert_array_equal(raster.image[1], expected)


def test_bits_network_imports_remain_compatible():
    """Existing callers can still construct the networks through the legacy model module."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        assert isinstance(BitsSpatialPlannerModule(image_channels=3), torch.nn.Module)
        assert isinstance(
            BitsAgentAwareTrajectoryModule(future_steps=4, image_channels=3), torch.nn.Module
        )
        assert isinstance(BitsBiLevelTorchModel(image_channels=3, future_steps=4), torch.nn.Module)


@pytest.mark.integration
def test_bits_collisions_count_each_available_step_once():
    """Test overlapping neighbors, unavailable steps and a shorter prediction horizon."""
    config = BitsConfig(future_steps=4, max_agents=2, collision_weight=1.0)
    participants = {i: _straight_vehicle(i, range(0, 1500, 100), 0, i, 5) for i in range(3)}
    batch = BitsBatchBuilder(config).build(participants, 1000, 0)
    plan = BitsPlan(
        positions=np.zeros((1, 4, 2)),
        yaws=np.zeros((1, 4, 1)),
        availabilities=np.array([[True, True, False, True]]),
        scores=np.ones(1),
    )
    neighbors = agent_prediction_from_tensor(
        {
            "agent_positions": np.zeros((1, 1, 2, 3, 2)),
            "agent_yaws": np.zeros((1, 1, 2, 3, 1)),
            "scene_availabilities": np.array([[[[1, 1, 1], [1, 0, 1], [1, 0, 1]]]]),
        }
    )
    assert neighbors.availabilities.shape == (1, 2, 3)
    scores = BitsPlanScorer(config).score_batch(batch, plan, neighbors)
    # Both neighbors overlap on the first of three available plan steps.
    assert scores.collision[0] == pytest.approx(-1 / 3)


def test_bits_checkpoint_metadata_precedence():
    """Test model metadata, training schedule and explicit input precedence."""
    metadata = {
        "hidden_dim": 64,
        "schedule": {"hidden_dim": 32, "context_size": 50, "future_steps": 8},
    }
    options = checkpoint.architecture(metadata, context_size=10, future_steps=12)
    assert options["hidden_dim"] == 64
    assert options["context_size"] == 50
    assert options["future_steps"] == 12


def test_bits_paired_weights_keep_the_planner_encoder():
    """Test Lightning and legacy aliases without letting the predictor overwrite the planner."""
    planner = {"state_dict": {"state_dict.nets.policy.encoder_heads.weight": 1}}
    predictor = {"model_state_dict": {"model.map_encoder.encoder_heads.weight": 2}}
    weights = checkpoint.planner_weights(planner, separate_encoder=True)
    checkpoint.merge_predictor(weights, predictor)
    assert weights == {
        "planner.standalone_encoder.weight": 1,
        "shared_encoder.encoder_heads.weight": 2,
    }
    with pytest.raises(ValueError, match="Overlapping checkpoint keys"):
        checkpoint.merge_predictor(weights, {"planner.standalone_encoder.weight": 3})


@pytest.mark.integration
def test_bits_velocity_uses_time_between_available_predictions():
    """Skipping one sample should not double the predicted speed."""
    config = BitsConfig(future_steps=4, dt=0.12)

    def intermittent(batch):
        return {
            "positions": torch.tensor([[[1.2, 0], [2.4, 0], [3.6, 0], [4.8, 0]]]),
            "yaws": torch.zeros((1, 4, 1)),
            "availabilities": torch.tensor([[False, True, False, True]]),
        }

    model = BitsBehaviorModel(config, policy=TorchBitsPolicy(intermittent), include_raster=False)
    vehicle = _straight_vehicle(0, [1000], 3, 5, speed=10)
    track = model.predict({0: vehicle}, None, frame=1000, agent_ids=[0])[0]
    assert track.frames == [1240, 1480]
    for frame in track.frames:
        assert track.get_state(frame).velocity == pytest.approx((10.0, 0.0))
    assert track.fps == pytest.approx(1000 / 120)
    assert not track.stable_freq


@pytest.mark.integration
def test_bits_tracks_reordered_agents_across_batches():
    """Each requested vehicle follows its own motion in world coordinates."""
    config = BitsConfig(future_steps=4)

    def constant_speed(batch):
        times = torch.arange(1, config.future_steps + 1) * config.dt
        distance = batch["curr_speed"].reshape(-1, 1) * times
        zeros = torch.zeros_like(distance)
        return {"positions": torch.stack((distance, zeros), dim=-1), "yaws": zeros.unsqueeze(-1)}

    policy = TorchBitsPolicy(constant_speed, device="cpu")
    model = BitsBehaviorModel(config=config, policy=policy, include_raster=False)
    participants = {
        i: _straight_vehicle(i, range(0, 1100, 100), 0.0, 4.0 * i, speed=i + 1.0) for i in range(7)
    }
    requested = [6, 0, 4, 3, 1, 5]

    trajectories = model.predict(participants, None, frame=1000, agent_ids=requested)

    assert set(trajectories) == set(requested)
    for agent_id, trajectory in trajectories.items():
        assert trajectory.id_ == agent_id
        assert trajectory.frames == [1100, 1200, 1300, 1400]
        for frame in trajectory.frames:
            state = trajectory.get_state(frame)
            assert state.x == pytest.approx((agent_id + 1.0) * frame / 1000)
            assert state.y == pytest.approx(4.0 * agent_id)


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.private_data
def test_bits_rollout_runs(womd_behavior_scene):
    """The released BITS integration completes a CPU rollout on WOMD data."""
    if not PLANNER_CHECKPOINT.exists() or not PREDICTOR_CHECKPOINT.exists():
        pytest.skip(f"Released BITS checkpoints are not present under {ASSET_ROOT}.")
    model = BitsBehaviorModel.from_trained_planner(
        planner_checkpoint=PLANNER_CHECKPOINT,
        predictor_checkpoint=PREDICTOR_CHECKPOINT,
        map_location="cpu",
        device="cpu",
    )
    participants, map_, controlled_ids = womd_behavior_scene
    ego_id = controlled_ids[0]

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        result = model.rollout(
            participants,
            map_,
            ego_id=ego_id,
            start_frame=1000,
            horizon_ms=2000,
            controlled_ids=controlled_ids[:2],
        )

    assert result.completed_steps == 20
    assert result.committed_ids == result.requested_ids == controlled_ids[:2]
    assert result.start_frame == 1000
    assert (result.committed_from_ms, result.committed_until_ms) == (1100, 3000)
    assert result.termination_reason == "completed"
    assert set(result.trajectories) == set(controlled_ids[:2])
    for trajectory in result.trajectories.values():
        assert trajectory.last_frame == 3000
        assert np.isfinite(trajectory.last_state.location).all()
