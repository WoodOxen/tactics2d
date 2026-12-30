# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""BITS behavior model implementation."""

import logging
from typing import Dict, Iterable, Optional

import numpy as np

from tactics2d.behavior.base import BehaviorModelBase
from tactics2d.behavior.results import TrajectoryRolloutResult
from tactics2d.geometry import spatial
from tactics2d.map.element import Map
from tactics2d.participant.trajectory import State, Trajectory

from . import checkpoint, networks, rollout
from .batch import BitsBatch
from .batch_builder import BitsBatchBuilder
from .config import BitsConfig
from .policy import BitsPolicy, TorchBitsPolicy
from .prediction import BitsPrediction
from .scorer import BitsPlanScorer

# Preserve existing imports and serialized references to the original network classes.
BitsAgentAwareTrajectoryModule = networks.BitsAgentAwareTrajectoryModule
BitsBiLevelTorchModel = networks.BitsBiLevelTorchModel
BitsSpatialPlannerModule = networks.BitsSpatialPlannerModule

LOGGER = logging.getLogger(__name__)
_INFERENCE_BATCH_SIZE = 4


class BitsBehaviorModel(BehaviorModelBase):
    """Public BITS-style behavior model entry point.

    Build one with `from_checkpoint()` or `from_trained_planner()`.
    """

    def __init__(
        self,
        config: Optional[BitsConfig] = None,
        policy: Optional[BitsPolicy] = None,
        builder: Optional[BitsBatchBuilder] = None,
        include_raster: bool = True,
        device=None,
        dtype=None,
    ):
        if policy is None:
            raise ValueError(
                "A BitsPolicy is required. Use from_checkpoint() or "
                "from_trained_planner() to construct a model from weights."
            )
        self.config = config or BitsConfig()
        self.policy = policy
        self.builder = builder or BitsBatchBuilder(self.config)
        self.include_raster = include_raster

    @classmethod
    def from_checkpoint(
        cls, path, *, map_location=None, device=None, dtype=None
    ) -> "BitsBehaviorModel":
        """Load a complete BITS checkpoint into a ready-to-use behavior model.

        The checkpoint must contain both planner and predictor weights along
        with metadata describing the model architecture.
        """
        payload = checkpoint.load(path, map_location)
        metadata = payload["metadata"]
        config = BitsConfig(**metadata["config"])
        model = BitsBiLevelTorchModel(config=config, **checkpoint.architecture(metadata))
        model.load_state_dict(payload["model_state_dict"])
        return cls._for_inference(
            model, config, device, dtype, num_samples=None, mask_drivable=False
        )

    @classmethod
    def _for_inference(cls, model, config, device, dtype, *, num_samples, mask_drivable):
        """Configure the same inference policy for complete and paired checkpoints."""
        model.eval()
        if device is not None:
            model.to(device)
        if dtype is not None:
            model.to(dtype=dtype)
        policy = TorchBitsPolicy(
            model,
            device=device,
            dtype=dtype,
            plan_scorer=BitsPlanScorer(config),
            module_kwargs={
                "use_ground_truth_goal": False,
                "num_samples": num_samples,
                "mask_drivable": mask_drivable,
            },
        )
        return cls(config=config, policy=policy, device=device, dtype=dtype)

    @classmethod
    def from_trained_planner(
        cls,
        planner_checkpoint,
        predictor_checkpoint=None,
        *,
        image_channels: int = 14,
        future_steps: int = 20,
        hidden_dim: int = 128,
        model_arch: str = "resnet18",
        context_size: int = 30,
        roi_feature_size: int = 7,
        roi_layer_key: str = "layer2",
        history_conditioning: bool = False,
        use_transformer: bool = False,
        config: Optional[BitsConfig] = None,
        map_location=None,
        device=None,
        dtype=None,
        separate_planner_encoder: bool = True,
        planner_model_arch: Optional[str] = None,
        tbsim_compat: Optional[bool] = None,
        **extra_arch_kwargs,
    ) -> "BitsBehaviorModel":
        """Load a trained planner checkpoint merged with an official predictor.

        Checkpoint metadata overrides explicit architecture arguments.

        Args:
            planner_checkpoint (str | PathLike | Mapping): File path or loaded checkpoint
                for the trained spatial planner.
            predictor_checkpoint (str | PathLike | Mapping, optional): File path or loaded
                checkpoint for the official TBSIM predictor. Defaults to None.
            separate_planner_encoder (bool, optional): Keep the planner's own
                trained encoder instead of letting the predictor's encoder
                overwrite it. Defaults to True.
            planner_model_arch (str, optional): Backbone of the planner's own
                encoder when it differs from the predictor's. Inferred from the
                checkpoint when omitted. Defaults to None.
            tbsim_compat (bool, optional): Use compatibility ROI anchoring,
                positional encoding and feature masking. Defaults
                to None, which takes the flag from the checkpoint's metadata and
                falls back to False. Passing True or False overrides the
                checkpoint.

        Returns:
            A ready-to-use behavior model.

        Raises:
            ValueError: If a parameter overrides the architecture the checkpoint
                was actually trained with.
        """
        if extra_arch_kwargs:
            raise ValueError(f"Unknown architecture arguments: {sorted(extra_arch_kwargs)}")
        payload = checkpoint.load(planner_checkpoint, map_location)
        defaults = dict(
            image_channels=image_channels,
            future_steps=future_steps,
            hidden_dim=hidden_dim,
            model_arch=model_arch,
            context_size=context_size,
            roi_feature_size=roi_feature_size,
            roi_layer_key=roi_layer_key,
            history_conditioning=history_conditioning,
            use_transformer=use_transformer,
        )
        metadata = payload.get("metadata") or {}
        try:
            architecture = checkpoint.architecture(metadata, **defaults)
            if metadata.get("config"):
                config = BitsConfig(
                    **{**metadata["config"], "future_steps": architecture["future_steps"]}
                )
        except (TypeError, ValueError, AttributeError):
            LOGGER.warning(
                "Invalid BITS planner metadata; using requested settings.", exc_info=True
            )
            metadata = {}
            architecture = checkpoint.architecture({}, **defaults)
        if tbsim_compat is None:
            tbsim_compat = metadata.get("tbsim_compat", False)
        config = config or BitsConfig(future_steps=architecture["future_steps"])
        weights = checkpoint.planner_weights(payload, separate_planner_encoder)
        inferred_arch = checkpoint.infer_encoder_arch(weights)
        if planner_model_arch is not None and inferred_arch not in (None, planner_model_arch):
            raise ValueError(
                f"planner_model_arch={planner_model_arch!r} contradicts the checkpoint, whose "
                f"planner encoder looks like {inferred_arch!r}."
            )
        if predictor_checkpoint is not None:
            checkpoint.merge_predictor(weights, checkpoint.load(predictor_checkpoint, map_location))
        model = BitsBiLevelTorchModel(
            **architecture,
            config=config,
            separate_planner_encoder=separate_planner_encoder,
            planner_model_arch=planner_model_arch or inferred_arch,
            tbsim_compat=bool(tbsim_compat),
        )
        model.load_state_dict(checkpoint.validated_weights(model, weights))
        return cls._for_inference(model, config, device, dtype, num_samples=8, mask_drivable=True)

    def predict(
        self,
        participants: Dict[object, object],
        map_: Optional[Map],
        frame: int,
        agent_ids: Optional[Iterable[object]] = None,
    ) -> Dict[object, Trajectory]:
        """Predict future trajectories for selected agents."""

        ids = [
            key
            for key in (participants if agent_ids is None else agent_ids)
            if key in participants and participants[key].trajectory.has_state(frame)
        ]

        def predict_chunk(chunk):
            # Release this chunk's rasters before constructing the next one.
            batches = [
                self.builder.build(
                    participants=participants,
                    frame=frame,
                    ego_id=key,
                    map_=map_,
                    include_raster=self.include_raster,
                )
                for key in chunk
            ]
            predictions = self.policy.predict_batches(batches)
            return {
                key: self._prediction_to_trajectory(key, frame, batch, prediction)
                for key, batch, prediction in zip(chunk, batches, predictions)
            }

        trajectories = {}
        for start in range(0, len(ids), _INFERENCE_BATCH_SIZE):
            trajectories.update(predict_chunk(ids[start : start + _INFERENCE_BATCH_SIZE]))
        return trajectories

    def rollout(
        self,
        participants: Dict[object, object],
        map_: Optional[Map],
        ego_id: object,
        start_frame: Optional[int] = None,
        controlled_ids: Optional[Iterable[object]] = None,
        *,
        horizon_ms: Optional[int] = None,
        replan_interval: int = 20,
    ) -> TrajectoryRolloutResult:
        """Replay one vehicle's future in a receding-horizon loop.

        ``controlled_ids`` names every vehicle to re-simulate; the ego must be a
        member. Defaulting to None replays the ego alone. A missing controlled
        prediction raises ValueError instead of padding the remaining horizon.
        """

        return rollout.BitsRolloutRunner(
            self, self.config, horizon_ms=horizon_ms, replan_interval=replan_interval
        ).run(participants, map_, ego_id, start_frame=start_frame, controlled_ids=controlled_ids)

    def _prediction_to_trajectory(
        self, ego_id: object, frame: int, batch: BitsBatch, prediction: BitsPrediction
    ) -> Trajectory:
        best_index = int(np.argmax(prediction.scores))
        step_ms = self.config.step_ms
        trajectory = Trajectory(id_=ego_id, fps=1000.0 / step_ms, stable_freq=True)
        previous = np.asarray(batch.centroid, dtype=float)
        previous_frame = frame
        for step in range(self.config.future_steps):
            if not bool(prediction.availabilities[best_index, step]):
                continue
            local_position = prediction.positions[best_index, step]
            local_yaw = float(prediction.yaws[best_index, step, 0])
            world_position = spatial.transform_point(local_position, batch.world_from_agent)
            world_yaw = spatial.normalize_angle(batch.yaw + local_yaw)
            # Missing predictions leave a longer interval between measured positions.
            state_frame = frame + step_ms * (step + 1)
            velocity = (world_position - previous) / ((state_frame - previous_frame) / 1000)
            previous = world_position
            previous_frame = state_frame
            trajectory.add_state(
                State(
                    frame=state_frame,
                    x=float(world_position[0]),
                    y=float(world_position[1]),
                    heading=world_yaw,
                    vx=float(velocity[0]),
                    vy=float(velocity[1]),
                )
            )
        return trajectory
