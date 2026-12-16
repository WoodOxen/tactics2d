# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for the BITS behavior model (public API only)."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch", reason="BITS torch tests require the tactics2d[behavior] extra.")
pytest.importorskip("torchvision", reason="BITS torch tests require the tactics2d[behavior] extra.")

from tactics2d.behavior import BitsBehaviorModel, BitsConfig
from tactics2d.behavior.bits import checkpoint, model, networks
from tactics2d.behavior.bits.adapters import agent_prediction_from_tensor
from tactics2d.behavior.bits.batch_builder import BitsBatchBuilder
from tactics2d.behavior.bits.policy import BitsPolicy
from tactics2d.behavior.bits.prediction import BitsPrediction
from tactics2d.behavior.bits.rasterizer import BitsRasterizer
from tactics2d.behavior.bits.scorer import BitsPlanScorer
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


class _BatchPolicy(BitsPolicy):
    def __init__(self, config):
        self.config = config
        self.batch_sizes = []

    def _prediction(self):
        positions = np.zeros((1, self.config.future_steps, 2), dtype=float)
        positions[0, :, 0] = np.arange(1, self.config.future_steps + 1)
        return BitsPrediction(
            positions=positions,
            yaws=np.zeros((1, self.config.future_steps, 1), dtype=float),
            availabilities=np.ones((1, self.config.future_steps), dtype=bool),
            scores=np.ones(1, dtype=float),
        )

    def predict_batch(self, batch):
        raise AssertionError("multi-agent prediction should use predict_batches")

    def predict_batches(self, batches):
        self.batch_sizes.append(len(batches))
        return [self._prediction() for _ in batches]


@pytest.mark.participant
@pytest.mark.parametrize("width", [1, 3])
def test_bits_raster_sampling_preserves_segment_endpoints(width):
    """Test rounded endpoints, repeated vertices and clipping at both canvas edges."""
    points = np.array([[-2, 0], [3.5, 0], [3.5, 0], [3.5, 3], [9, 3]], dtype=float)
    image = np.zeros((5, 8), dtype=np.float32)
    BitsRasterizer()._draw_line(image, points, np.eye(3), width)
    expected = np.zeros_like(image)
    if width == 1:
        expected[0, :5] = 1
        expected[:4, 4] = 1
        expected[3, 4:] = 1
    else:
        expected[:2, :6] = 1
        expected[2:, 3:] = 1
    np.testing.assert_array_equal(image, expected)


@pytest.mark.integration
def test_bits_network_imports_remain_compatible():
    """Test that legacy module paths resolve to the extracted network classes."""
    assert model.BitsBiLevelTorchModel is networks.BitsBiLevelTorchModel
    assert model.BitsSpatialPlannerModule is networks.BitsSpatialPlannerModule
    assert model.BitsAgentAwareTrajectoryModule is networks.BitsAgentAwareTrajectoryModule


@pytest.mark.integration
def test_bits_collisions_count_each_available_step_once():
    """Test overlapping neighbors, unavailable steps and a shorter prediction horizon."""
    config = BitsConfig(future_steps=4, max_agents=2)
    participants = {i: _straight_vehicle(i, range(0, 1500, 100), 0, i, 5) for i in range(3)}
    batch = BitsBatchBuilder(config).build(participants, 1000, 0)
    plan = _BatchPolicy(config)._prediction()
    plan.availabilities[0, 2] = False
    neighbors = agent_prediction_from_tensor(
        {
            "agent_positions": np.zeros((1, 1, 2, 3, 2)),
            "agent_yaws": np.zeros((1, 1, 2, 3, 1)),
            "scene_availabilities": np.array([[[[1, 1, 1], [1, 0, 1], [1, 0, 1]]]]),
        }
    )
    assert neighbors.availabilities.shape == (1, 2, 3)
    violations = BitsPlanScorer(config)._collision_violations(batch, plan, neighbors)
    assert violations[0] == pytest.approx(1 / 3)


@pytest.mark.integration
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


@pytest.mark.integration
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
def test_bits_predict_micro_batches_controlled_agents(monkeypatch):
    """Test that each micro-batch runs before building the next set of agent inputs."""
    config = BitsConfig(future_steps=4)
    policy = _BatchPolicy(config)
    model = BitsBehaviorModel(config=config, policy=policy, include_raster=False)
    participants = {
        index: _straight_vehicle(index, range(0, 2100, 100), 0.0, 4.0 * index, speed=5.0)
        for index in range(6)
    }

    build = model.builder.build
    batches_completed = []

    def observed_build(**kwargs):
        batches_completed.append(len(policy.batch_sizes))
        return build(**kwargs)

    monkeypatch.setattr(model.builder, "build", observed_build)
    trajectories = model.predict(participants, None, frame=1000, agent_ids=participants)

    assert batches_completed == [0, 0, 0, 0, 1, 1]
    assert policy.batch_sizes == [4, 2]
    assert set(trajectories) == set(participants)


@pytest.mark.integration
@pytest.mark.slow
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

    result = model.rollout(
        participants,
        map_,
        ego_id=ego_id,
        start_frame=1000,
        horizon_ms=2000,
        controlled_ids=controlled_ids[:2],
    )

    assert result.cycles == 1
    assert result.completed_steps == 20
    assert result.committed_ids == result.requested_ids == controlled_ids[:2]
    assert result.start_frame == 1000
    assert (result.committed_from_ms, result.committed_until_ms) == (1100, 3000)
    assert result.termination_reason == "completed"
    assert isinstance(result.trajectory, Trajectory)
    assert result.controlled_ids == controlled_ids[:2]
    assert set(result.trajectories) == set(controlled_ids[:2])
