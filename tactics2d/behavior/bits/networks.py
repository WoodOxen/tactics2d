# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""BITS bi-level planner and trajectory network implementation."""

from typing import Dict, Optional

import torch
import torch.nn as nn
from torchvision.models.feature_extraction import create_feature_extractor

from .config import BitsConfig
from .encoder import RNNEncoder
from .heads import FutureStatePredictorHead, GoalConditionalPolicyHead
from .roi import ROIHead
from .tensor_utils import add_batch_dim, homogeneous_transform
from .transformer import Transformer as BitsSimpleTransformer
from .unet import BitsRasterBackbone
from .unet import GoalDecoder as SpatialGoalUNetDecoder
from .unet import SharedRasterEncoder


def _resolve_drivable_map(tensors):
    """Infer drivable-area mask from raster image when no explicit map exists."""
    drivable_map = tensors.get("drivable_map")
    if drivable_map is not None:
        return drivable_map
    image = tensors.get("image")
    if image is None:
        return None
    image = add_batch_dim(image, 4)
    if image.shape[1] == 0:
        return None
    static_start = max(0, image.shape[1] - 3)
    return image[:, static_start] > 0


def _unpack_ego_init_states(tensors):
    """Build the ego unicycle initial state tensor [x=0, y=0, speed, yaw].

    The ego is always at the origin in its own frame, so x/y are zero.
    """
    curr_speed = tensors["curr_speed"]
    if curr_speed.ndim == 1:
        # One speed per batch element, not a batched time series.
        curr_speed = curr_speed[:, None]
    curr_speed = add_batch_dim(curr_speed, 2)
    history_yaws = add_batch_dim(tensors["history_yaws"], 3).to(curr_speed)
    origin = curr_speed.new_zeros((*curr_speed.shape[:-1], 2))
    return torch.cat([origin, curr_speed, history_yaws[..., -1, :]], dim=-1)


def _unpack_agent_init_states(tensors):
    """Build neighbor-agent unicycle initial state tensors."""
    history_positions = add_batch_dim(tensors["all_other_agents_history_positions"], 4)
    history_yaws = add_batch_dim(tensors["all_other_agents_history_yaws"], 4)
    curr_speed = add_batch_dim(tensors["all_other_agents_curr_speed"], 2)
    history_availability = add_batch_dim(tensors["all_other_agents_history_availability"], 3)

    current_available = history_availability[..., -1].to(curr_speed).unsqueeze(-1)
    return torch.cat(
        [
            history_positions[..., -1, :].to(curr_speed) * current_available,
            curr_speed[..., None],
            history_yaws[..., -1, :].to(curr_speed) * current_available,
        ],
        dim=-1,
    )


def _unpack_scene_states(tensors):
    """Unpack ego and agent current unicycle states from the tensor dict.

    Returns:
        A tuple ``(positions, states, availability)`` where:
        - ``positions`` has shape ``(batch, 1+N, 2)``
        - ``states`` has shape ``(batch, 1+N, 4)``
        - ``availability`` has shape ``(batch, 1+N)``
    """
    ego_state = _unpack_ego_init_states(tensors)
    agent_states = _unpack_agent_init_states(tensors)
    agent_availability = add_batch_dim(tensors["all_other_agents_history_availability"], 3)
    agent_types = add_batch_dim(tensors["all_other_agents_types"], 2)
    current_agent_availability = agent_availability[..., -1] & (agent_types > 0)
    ego_availability = torch.ones(ego_state.shape[0], 1, dtype=torch.bool, device=ego_state.device)
    current_availability = torch.cat(
        [ego_availability, current_agent_availability.to(ego_state.device)], dim=1
    )
    states = torch.cat([ego_state[:, None], agent_states], dim=1)
    # ROI anchors use the original positions, before the type mask is applied.
    positions = states[..., :2]
    states = states * current_availability.to(states).unsqueeze(-1)
    return positions, states, current_availability


def _unpack_roi_anchors(tensors):
    """Return the ROI anchor positions.

    Only meant for ``tbsim_compat`` runs.
    """
    ego_positions = add_batch_dim(tensors["history_positions"], 3)
    other_positions = add_batch_dim(tensors["all_other_agents_history_positions"], 4)
    return torch.cat([ego_positions[:, None, 0], other_positions[:, :, 0]], dim=1)


def _unpack_history_trajectories(tensors, reference):
    """Unpack ego and agent history positions/yaws from the tensor dict."""
    ego_positions = add_batch_dim(tensors["history_positions"], 3).to(reference)
    ego_yaws = add_batch_dim(tensors["history_yaws"], 3).to(reference)
    other_positions = add_batch_dim(tensors["all_other_agents_history_positions"], 4)
    other_yaws = add_batch_dim(tensors["all_other_agents_history_yaws"], 4)
    positions = torch.cat([ego_positions[:, None], other_positions.to(reference)], dim=1)
    yaws = torch.cat([ego_yaws[:, None], other_yaws.to(reference)], dim=1)
    return positions, yaws


def _ensure_goal_batch(goal: torch.Tensor) -> torch.Tensor:
    """Reshape a goal-position tensor to (batch, mode, dim)."""
    if goal.ndim == 1:
        return goal.reshape(1, 1, goal.shape[0])
    if goal.ndim == 2:
        return goal.unsqueeze(1)
    return goal


# ---------------------------------------------------------------------------
# Torch modules — spatial planner
# ---------------------------------------------------------------------------


class BitsSpatialPlannerModule(nn.Module):
    """High-level BITS spatial planner: shared features -> 4-channel goal map."""

    def __init__(
        self,
        image_channels: Optional[int] = None,
        model_arch: str = "resnet18",
        encoder_channels: Optional[Dict[str, int]] = None,
    ):
        super().__init__()
        self.standalone_encoder = None
        if encoder_channels is None:
            if image_channels is None:
                raise ValueError("image_channels is required without encoder_channels.")
            encoder = BitsRasterBackbone(image_channels, model_arch=model_arch)

            self.standalone_encoder = create_feature_extractor(
                encoder,
                {
                    "map_model.layer1": "layer1",
                    "map_model.layer2": "layer2",
                    "map_model.layer3": "layer3",
                    "map_model.layer4": "layer4",
                },
            )
            encoder_channels = encoder.feature_channels
        self.spatial_goal_decoder = SpatialGoalUNetDecoder(encoder_channels, output_channels=4)

    def forward(
        self,
        tensors: Dict[str, torch.Tensor],
        num_samples: Optional[int] = None,
        mask_drivable: bool = False,
        encoder_features: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        image = add_batch_dim(tensors["image"], 4)
        if encoder_features is None:
            if self.standalone_encoder is None:
                raise ValueError("encoder_features are required for the shared-encoder planner.")
            encoder_features = self.standalone_encoder(image)
        spatial_prediction = self.spatial_goal_decoder(encoder_features, target_hw=image.shape[-2:])
        drivable_map = _resolve_drivable_map(tensors) if mask_drivable else None
        decoded = _decode_bits_spatial_prediction(
            spatial_prediction=spatial_prediction,
            agent_from_raster=add_batch_dim(tensors["agent_from_raster"], 3),
            drivable_map=drivable_map,
            num_samples=num_samples,
            mask_drivable=mask_drivable,
        )
        return {
            "spatial_prediction": spatial_prediction,
            "location_logits": spatial_prediction[:, 0],
            "location_prob_map": decoded["location_prob_map"],
            "positions": decoded["positions"],
            "yaws": decoded["yaws"],
            "scores": decoded["scores"],
            "log_likelihood": torch.log(decoded["scores"].clamp_min(1e-12)),
            "availabilities": torch.ones_like(decoded["scores"], dtype=torch.bool),
        }


# ---------------------------------------------------------------------------
# Torch modules — bi-level traffic model
# ---------------------------------------------------------------------------


class BitsAgentAwareTrajectoryModule(nn.Module):
    """Low-level BITS traffic model: ROI map features + goal-conditioned dynamics decoder."""

    def __init__(
        self,
        future_steps: int,
        image_channels: int,
        global_feature_dim: int = 128,
        agent_feature_dim: int = 128,
        goal_feature_dim: int = 32,
        decoder_layer_dims: tuple = (128, 128, 128),
        context_size: int = 30,
        roi_feature_size: int = 7,
        roi_layer_key: str = "layer2",
        model_arch: str = "resnet18",
        history_conditioning: bool = False,
        use_transformer: bool = False,
        config: Optional[BitsConfig] = None,
        shared_encoder: Optional[SharedRasterEncoder] = None,
        tbsim_compat: bool = False,
    ):
        super().__init__()
        self.future_steps = int(future_steps)
        self.config = config or BitsConfig()
        self.goal_feature_dim = int(goal_feature_dim)
        self.history_conditioning = bool(history_conditioning)
        self.tbsim_compat = bool(tbsim_compat)
        if shared_encoder is None:
            self.shared_encoder = SharedRasterEncoder(
                image_channels=image_channels, model_arch=model_arch, feature_dim=global_feature_dim
            )
        else:
            object.__setattr__(self, "shared_encoder", shared_encoder)
        self.roi_head = ROIHead(
            global_feature_dim=global_feature_dim,
            agent_feature_dim=agent_feature_dim,
            context_size=context_size,
            roi_feature_size=roi_feature_size,
            roi_layer_key=roi_layer_key,
            feature_channels=self.shared_encoder.feature_channels,
            feature_scales=self.shared_encoder.feature_scales,
        )
        history_feature_dim = 16 if self.history_conditioning else 0
        if self.history_conditioning:
            self.history_encoder = RNNEncoder(
                trajectory_dim=3,
                rnn_hidden_size=100,
                mlp_layer_dims=(128, 128),
                feature_dim=history_feature_dim,
            )
        else:
            self.history_encoder = None
        agent_feature_dim_total = agent_feature_dim + global_feature_dim + history_feature_dim
        self.transformer = (
            BitsSimpleTransformer(src_dim=agent_feature_dim_total, tbsim_compat=self.tbsim_compat)
            if use_transformer
            else None
        )
        self.policy_head = GoalConditionalPolicyHead(
            agent_feature_dim_total=agent_feature_dim_total,
            goal_feature_dim=self.goal_feature_dim,
            future_steps=self.future_steps,
            decoder_layer_dims=decoder_layer_dims,
            config=self.config,
        )
        self.future_state_head = FutureStatePredictorHead(
            agent_feature_dim_total=agent_feature_dim_total,
            future_steps=self.future_steps,
            decoder_layer_dims=decoder_layer_dims,
            config=self.config,
        )

    def forward(
        self,
        tensors: Dict[str, torch.Tensor],
        goal_positions: torch.Tensor,
        goal_yaws: torch.Tensor,
        feature_context: Optional[tuple] = None,
    ) -> Dict[str, torch.Tensor]:
        if feature_context is None:
            all_features, current_states, current_availability, _encoder_features = (
                self.extract_features(tensors, return_encoder_features=True)
            )
        else:
            all_features, current_states, current_availability, _encoder_features = feature_context
        batch_size = all_features.shape[0]
        goal_positions = _ensure_goal_batch(goal_positions)
        goal_yaws = _ensure_goal_batch(goal_yaws)
        mode_count = goal_positions.shape[1]

        ego_features = all_features[:, 0]
        ego_states = current_states[:, 0]
        ego_decoded = self.policy_head(ego_features, ego_states, goal_positions, goal_yaws)
        ego_controls = ego_decoded["controls"]
        ego_positions = ego_decoded["positions"]
        ego_yaws = ego_decoded["yaws"]

        other_features = all_features[:, 1:]
        other_states = current_states[:, 1:]
        agent_decoded = self.future_state_head(
            other_features, other_states, future_steps=self.future_steps
        )
        agent_controls = agent_decoded["controls"]
        agent_positions = agent_decoded["positions"]
        agent_yaws = agent_decoded["yaws"]
        if not self.tbsim_compat:
            agent_mask = current_availability[:, 1:].to(agent_controls)
            agent_controls = agent_controls * agent_mask[:, :, None, None]
            agent_positions = agent_positions * agent_mask[:, :, None, None]
            agent_yaws = agent_yaws * agent_mask[:, :, None, None]

        expanded_agent_positions = agent_positions[:, None].expand(-1, mode_count, -1, -1, -1)
        expanded_agent_yaws = agent_yaws[:, None].expand(-1, mode_count, -1, -1, -1)
        expanded_agent_controls = agent_controls[:, None].expand(-1, mode_count, -1, -1, -1)
        scene_positions = torch.cat([ego_positions[:, :, None], expanded_agent_positions], dim=2)
        scene_yaws = torch.cat([ego_yaws[:, :, None], expanded_agent_yaws], dim=2)
        scene_controls = torch.cat([ego_controls[:, :, None], expanded_agent_controls], dim=2)
        ego_scene_availability = torch.ones(
            batch_size,
            mode_count,
            1,
            self.future_steps,
            dtype=torch.bool,
            device=ego_positions.device,
        )
        agent_scene_availability = current_availability[:, None, 1:, None].expand(
            -1, mode_count, -1, self.future_steps
        )
        scene_availabilities = torch.cat([ego_scene_availability, agent_scene_availability], dim=2)

        return {
            "positions": ego_positions,
            "yaws": ego_yaws,
            "availabilities": torch.ones(
                batch_size,
                mode_count,
                self.future_steps,
                dtype=torch.bool,
                device=ego_positions.device,
            ),
            "scores": torch.ones(batch_size, mode_count, device=ego_positions.device),
            "controls": ego_controls,
            "agent_positions": expanded_agent_positions,
            "agent_yaws": expanded_agent_yaws,
            "agent_controls": expanded_agent_controls,
            "scene_positions": scene_positions,
            "scene_yaws": scene_yaws,
            "scene_availabilities": scene_availabilities,
            "scene_controls": scene_controls,
            "trajectories": torch.cat([scene_positions, scene_yaws], dim=-1),
            "agent_availabilities": agent_scene_availability,
        }

    def extract_features(
        self,
        tensors: Dict[str, torch.Tensor],
        return_encoder_features: bool = False,
        encoder_features: Optional[Dict[str, torch.Tensor]] = None,
    ) -> tuple:
        agent_positions, current_states, current_availability = _unpack_scene_states(tensors)
        image = add_batch_dim(tensors["image"], 4)
        if encoder_features is None:
            encoder_features = self.shared_encoder(image)
        roi_positions = _unpack_roi_anchors(tensors) if self.tbsim_compat else agent_positions
        agent_features, global_features = self.roi_head(tensors, roi_positions, encoder_features)
        global_features = global_features[:, None].expand(-1, agent_features.shape[1], -1)
        all_features = torch.cat([agent_features, global_features], dim=-1)
        if self.history_encoder is not None:
            history_positions, history_yaws = _unpack_history_trajectories(tensors, all_features)
            history_trajectory = torch.cat([history_positions, history_yaws], dim=-1)
            history_features = self.history_encoder(
                history_trajectory.reshape(-1, history_trajectory.shape[-2], 3)
            ).reshape(*history_trajectory.shape[:2], -1)
            all_features = torch.cat([all_features, history_features], dim=-1)
        if self.transformer is not None:
            all_features = self.transformer(
                all_features,
                current_availability.to(all_features),
                agent_positions.to(all_features),
            )
        if not self.tbsim_compat:
            all_features = all_features * current_availability.to(all_features).unsqueeze(-1)
        if return_encoder_features:
            return (
                all_features,
                current_states.to(all_features),
                current_availability,
                encoder_features,
            )
        return all_features, current_states.to(all_features), current_availability


# ---------------------------------------------------------------------------
# Torch modules — full bi-level model
# ---------------------------------------------------------------------------


class BitsBiLevelTorchModel(nn.Module):
    """BITS core model with the planner/predictor boundary."""

    def __init__(
        self,
        image_channels: int,
        future_steps: int,
        hidden_dim: int = 128,
        model_arch: str = "resnet18",
        context_size: int = 30,
        roi_feature_size: int = 7,
        roi_layer_key: str = "layer2",
        history_conditioning: bool = False,
        use_transformer: bool = False,
        config: Optional[BitsConfig] = None,
        separate_planner_encoder: bool = False,
        planner_model_arch: Optional[str] = None,
        tbsim_compat: bool = False,
    ):
        super().__init__()
        self.image_channels = int(image_channels)
        self.future_steps = int(future_steps)
        self.hidden_dim = int(hidden_dim)
        self.model_arch = model_arch
        # Defaults to model_arch.
        self.planner_model_arch = planner_model_arch or model_arch
        self.tbsim_compat = bool(tbsim_compat)
        if not separate_planner_encoder and self.planner_model_arch != self.model_arch:
            raise ValueError(
                "planner_model_arch differs from model_arch, which needs "
                "separate_planner_encoder=True: a single shared encoder cannot have "
                f"two architectures ({self.planner_model_arch!r} vs {self.model_arch!r})."
            )
        self.context_size = int(context_size)
        self.roi_feature_size = int(roi_feature_size)
        self.roi_layer_key = roi_layer_key
        self.history_conditioning = bool(history_conditioning)
        self.use_transformer = bool(use_transformer)
        self.config = config or BitsConfig(future_steps=future_steps)
        self.shared_encoder = SharedRasterEncoder(
            image_channels=image_channels, model_arch=model_arch, feature_dim=hidden_dim
        )
        # A planner trained with its own (unfrozen) encoder keeps it here instead
        # of following whatever encoder the predictor checkpoint supplies.
        self.separate_planner_encoder = bool(separate_planner_encoder)
        if self.separate_planner_encoder:
            self.planner = BitsSpatialPlannerModule(
                image_channels=image_channels, model_arch=self.planner_model_arch
            )
        else:
            self.planner = BitsSpatialPlannerModule(
                encoder_channels=self.shared_encoder.feature_channels
            )
        self.predictor = BitsAgentAwareTrajectoryModule(
            future_steps=future_steps,
            image_channels=image_channels,
            global_feature_dim=hidden_dim,
            agent_feature_dim=hidden_dim,
            goal_feature_dim=max(8, hidden_dim // 4),
            decoder_layer_dims=(hidden_dim, hidden_dim, hidden_dim),
            context_size=context_size,
            roi_feature_size=roi_feature_size,
            roi_layer_key=roi_layer_key,
            model_arch=model_arch,
            history_conditioning=history_conditioning,
            use_transformer=use_transformer,
            config=self.config,
            shared_encoder=self.shared_encoder,
            tbsim_compat=self.tbsim_compat,
        )

    def forward(
        self,
        tensors: Dict[str, torch.Tensor],
        goal_tensors: Dict[str, torch.Tensor] = None,
        use_ground_truth_goal: bool = False,
        num_samples: Optional[int] = None,
        mask_drivable: bool = False,
    ) -> Dict[str, object]:
        image = add_batch_dim(tensors["image"], 4)
        encoder_features = self.shared_encoder(image)
        feature_context = self.predictor.extract_features(
            tensors, return_encoder_features=True, encoder_features=encoder_features
        )
        # A planner that owns its encoder must not reuse the predictor's features.
        plan = self.planner(
            tensors,
            num_samples=num_samples,
            mask_drivable=mask_drivable,
            encoder_features=(
                None if self.planner.standalone_encoder is not None else encoder_features
            ),
        )
        if use_ground_truth_goal:
            if goal_tensors is None:
                raise ValueError("goal_tensors are required when use_ground_truth_goal=True.")
            goal_positions = add_batch_dim(goal_tensors["goal_position"], 2).unsqueeze(1)
            goal_yaws = add_batch_dim(goal_tensors["goal_yaw"], 2).unsqueeze(1)
        else:
            goal_positions = plan["positions"]
            goal_yaws = plan["yaws"]

        predictions = self.predictor(
            tensors, goal_positions, goal_yaws, feature_context=feature_context
        )
        return {"plan": plan, "predictions": predictions}


# ---------------------------------------------------------------------------
# Spatial prediction decoding
# ---------------------------------------------------------------------------


def _decode_bits_spatial_prediction(
    spatial_prediction: torch.Tensor,
    agent_from_raster: torch.Tensor,
    drivable_map=None,
    num_samples: Optional[int] = None,
    mask_drivable: bool = False,
) -> Dict[str, torch.Tensor]:
    """Decode BITS spatial planner logits into ego-frame goal candidates."""

    batch_size, _channels, height, width = spatial_prediction.shape
    if _channels != 4:
        raise ValueError("BITS spatial prediction must have 4 channels.")

    logits = spatial_prediction[:, 0]
    prob_map = torch.softmax(logits.flatten(1), dim=-1).reshape(batch_size, height, width)
    if mask_drivable and drivable_map is not None:
        drivable = add_batch_dim(drivable_map, 3).to(device=prob_map.device, dtype=torch.bool)
        empty_mask = drivable.flatten(1).sum(dim=-1) == 0
        if torch.any(empty_mask):
            drivable = drivable.clone()
            drivable[empty_mask] = True
        drivable = drivable.to(dtype=prob_map.dtype)
        prob_map = prob_map * drivable

    prob_sum = prob_map.flatten(1).sum(dim=-1)
    zero_index = prob_sum == 0
    if torch.any(zero_index):
        prob_map = prob_map.clone()
        prob_map[zero_index] = torch.ones_like(prob_map[zero_index])
        prob_sum = prob_map.flatten(1).sum(dim=-1)
    prob_map = prob_map / prob_sum[:, None, None].clamp_min(1e-8)

    flat_prob_map = prob_map.flatten(1)
    if num_samples is not None:
        flat_indices = torch.multinomial(
            flat_prob_map, num_samples=int(num_samples), replacement=True
        )
        scores = torch.gather(flat_prob_map, dim=1, index=flat_indices)
    else:
        scores, flat_indices = torch.max(flat_prob_map, dim=1, keepdim=True)

    cols = flat_indices % width
    rows = torch.div(flat_indices, width, rounding_mode="floor")

    residual_map = torch.sigmoid(spatial_prediction[:, 1:3])
    yaw_map = spatial_prediction[:, 3:4]
    gather_index = flat_indices[:, None].expand(-1, 2, -1)
    residuals = torch.gather(residual_map.flatten(2), dim=2, index=gather_index).transpose(1, 2)
    yaws = torch.gather(yaw_map.flatten(2), dim=2, index=flat_indices[:, None]).transpose(1, 2)

    pixel_positions = torch.stack([cols, rows], dim=-1).to(residuals.dtype) + residuals
    positions = homogeneous_transform(pixel_positions, agent_from_raster)
    return {
        "positions": positions,
        "yaws": yaws,
        "scores": scores,
        "location_prob_map": prob_map,
        "pixel_positions": pixel_positions,
    }
