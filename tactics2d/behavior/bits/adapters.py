# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Batch-to-tensor conversion and tensor-to-prediction adapters for BITS."""

from dataclasses import dataclass, field
from typing import Dict, Iterable, Optional

import numpy as np
import torch

from .batch import BitsBatch
from .prediction import BitsAgentPrediction, BitsPlan, BitsPrediction


@dataclass(frozen=True)
class TensorBatch:
    """A torch-backed view of one or more BITS samples."""

    tensors: Dict[str, torch.Tensor]
    metadata: Dict[str, object] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, object]:
        return {"tensors": self.tensors, "metadata": self.metadata}

    def to(self, device) -> "TensorBatch":
        """Move all tensor values to another torch device."""

        return TensorBatch(
            tensors={name: value.to(device) for name, value in self.tensors.items()},
            metadata=self.metadata,
        )


_FLOAT_BATCH_KEYS = (
    "history_positions",
    "history_yaws",
    "target_positions",
    "target_yaws",
    "curr_speed",
    "centroid",
    "yaw",
    "extent",
    "agent_from_world",
    "world_from_agent",
    "all_other_agents_history_positions",
    "all_other_agents_history_yaws",
    "all_other_agents_future_positions",
    "all_other_agents_future_yaws",
    "all_other_agents_curr_speed",
    "all_other_agents_extents",
    "all_other_agents_history_extents",
)

_BOOL_BATCH_KEYS = (
    "history_availabilities",
    "target_availabilities",
    "all_other_agents_history_availability",
    "all_other_agents_future_availability",
)

_INT_BATCH_KEYS = ("type", "all_other_agents_types")

_OPTIONAL_FLOAT_BATCH_KEYS = (
    "image",
    "raster_from_agent",
    "agent_from_raster",
    "static_image",
    "dynamic_image",
)

_OPTIONAL_BOOL_BATCH_KEYS = ("drivable_map",)


def batch_to_tensor(
    batch: BitsBatch, device=None, dtype=None, include_optional: bool = True
) -> TensorBatch:
    """Convert one BITS batch to tensors for BITS PyTorch models.

    Marks the boundary between ``BitsBatch`` scene data and BITS torch modules.

    Args:
        batch: A single BITS sample.
        device: Target torch device.
        dtype: Target torch dtype. Defaults to ``torch.float32``.
        include_optional: Whether to include optional raster fields.

    Returns:
        A ``TensorBatch`` where all fields are ``torch.Tensor``.
    """

    dtype = dtype or torch.float32
    fields = [
        (_FLOAT_BATCH_KEYS, dtype, False),
        (_BOOL_BATCH_KEYS, torch.bool, False),
        (_INT_BATCH_KEYS, torch.long, False),
    ]
    if include_optional:
        fields.extend(
            [
                (_OPTIONAL_FLOAT_BATCH_KEYS, dtype, True),
                (_OPTIONAL_BOOL_BATCH_KEYS, torch.bool, True),
            ]
        )
    tensors = {}
    for keys, field_dtype, optional in fields:
        for key in keys:
            value = getattr(batch, key)
            if value is not None or not optional:
                tensors[key] = torch.as_tensor(value, dtype=field_dtype, device=device)

    return TensorBatch(
        tensors=tensors,
        metadata={
            "ego_id": batch.ego_id,
            "frame": batch.frame,
            "agent_ids": list(batch.agent_ids),
            "lane_id": batch.lane_id,
        },
    )


def collate_batches(
    batches: Iterable[BitsBatch], device=None, dtype=None, include_optional: bool = True
) -> TensorBatch:
    """Stack same-shaped BITS batches into a torch mini-batch.

    Args:
        batches: An iterable of BITS samples.
        device, dtype, include_optional: Forwarded to :func:`batch_to_tensor`.

    Returns:
        A ``TensorBatch`` with an added leading batch dimension.

    Raises:
        ValueError: If samples have different tensor field keys.
    """

    samples = [
        batch_to_tensor(batch, device=device, dtype=dtype, include_optional=include_optional)
        for batch in batches
    ]
    if not samples:
        return TensorBatch(
            tensors={}, metadata={"ego_id": [], "frame": [], "agent_ids": [], "lane_id": []}
        )

    keys = samples[0].tensors.keys()
    if any(sample.tensors.keys() != keys for sample in samples[1:]):
        raise ValueError("Cannot collate BITS samples with different tensor fields.")

    return TensorBatch(
        tensors={
            key: torch.stack([sample.tensors[key] for sample in samples], dim=0)
            for key in sorted(keys)
        },
        metadata={key: [sample.metadata[key] for sample in samples] for key in samples[0].metadata},
    )


# ---------------------------------------------------------------------------
# Output adapters: torch predictions → numpy data classes
# ---------------------------------------------------------------------------


def _numpy(value, dtype=float):
    """Detach a tensor or normalize a NumPy input without an extra copy."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def prediction_from_tensor(positions, yaws, availabilities=None, scores=None) -> BitsPrediction:
    """Convert torch model outputs back to the numpy prediction schema.

    Args:
        positions: Tensor or array with shape ``(*, T, 2)``.
        yaws: Tensor or array with shape ``(*, T, 1)``.
        availabilities: Optional bool tensor/array. Defaults to all-True.
        scores: Optional float tensor/array. Defaults to all-1.0.

    Returns:
        A ``BitsPrediction`` with detached numpy arrays.
    """

    positions = _numpy(positions)
    return BitsPrediction(
        positions=positions,
        yaws=_numpy(yaws),
        availabilities=(
            np.ones(positions.shape[:2], dtype=bool)
            if availabilities is None
            else _numpy(availabilities, bool)
        ),
        scores=np.ones(positions.shape[0]) if scores is None else _numpy(scores),
    )


def prediction_from_module_output(output) -> BitsPrediction:
    """Normalise a BITS torch module output to a ``BitsPrediction``.

    Accepts a ``BitsPrediction``, a dict with ``positions``/``yaws``/optional
    ``availabilities``/``scores``, or a 2--4 tuple/list ``(positions, yaws, ...)``.

    Returns:
        A ``BitsPrediction`` in the numpy schema.
    """

    if isinstance(output, BitsPrediction):
        return output

    if isinstance(output, dict):
        return prediction_from_tensor(
            output["positions"], output["yaws"], output.get("availabilities"), output.get("scores")
        )
    if isinstance(output, (tuple, list)):
        if not 2 <= len(output) <= 4:
            raise ValueError("Torch BITS module output must contain 2 to 4 values.")
        return prediction_from_tensor(*output)
    raise TypeError("Torch BITS module output must be a dict, tuple, or BitsPrediction.")


def squeeze_batch_prediction(prediction: BitsPrediction) -> BitsPrediction:
    """Remove the leading batch dimension when batch size is 1.

    Args:
        prediction: A ``BitsPrediction`` with optional batch dim.

    Returns:
        Squeezed prediction.

    Raises:
        ValueError: If batch size > 1.
    """

    if prediction.positions.ndim != 4:
        return prediction
    if prediction.positions.shape[0] != 1:
        raise ValueError("TorchBitsPolicy only supports one BITS batch at a time.")
    return BitsPrediction(
        positions=prediction.positions[0],
        yaws=prediction.yaws[0],
        availabilities=prediction.availabilities[0],
        scores=prediction.scores.reshape(-1),
    )


def plan_from_tensor(plan_output, fallback_prediction: BitsPrediction) -> BitsPlan:
    """Convert a torch plan output to a ``BitsPlan``.

    Args:
        plan_output: A ``BitsPlan`` or a dict with ``log_likelihood`` or
            ``scores`` key.
        fallback_prediction: Fallback when ``plan_output`` has no score field.

    Returns:
        A ``BitsPlan`` with numpy arrays.
    """

    if isinstance(plan_output, BitsPlan):
        return plan_output
    if not isinstance(plan_output, dict):
        raise TypeError("Torch BITS plan output must be a dict or BitsPlan.")

    scores = plan_output.get("log_likelihood", plan_output.get("scores"))

    plan_scores = _numpy(fallback_prediction.scores if scores is None else scores).reshape(-1)
    return BitsPlan(
        positions=fallback_prediction.positions,
        yaws=fallback_prediction.yaws,
        availabilities=fallback_prediction.availabilities,
        scores=plan_scores,
    )


def agent_prediction_from_tensor(prediction_output) -> Optional[BitsAgentPrediction]:
    """Extract neighbor-agent predictions from a prediction dict.

    Args:
        prediction_output: A dict optionally containing ``agent_positions``,
            ``agent_yaws``, ``agent_availabilities``.

    Returns:
        A ``BitsAgentPrediction`` or ``None`` if the dict has no agent fields.
    """

    if (
        not isinstance(prediction_output, dict)
        or not {"agent_positions", "agent_yaws"} <= prediction_output.keys()
    ):
        return None
    positions = _numpy(prediction_output["agent_positions"])
    yaws = _numpy(prediction_output["agent_yaws"])
    availability = prediction_output.get("agent_availabilities")
    if availability is not None:
        availability = _numpy(availability, bool)
    elif prediction_output.get("scene_availabilities") is not None:
        availability = _numpy(prediction_output["scene_availabilities"], bool)[..., 1:, :]
    else:
        availability = np.ones(positions.shape[:-1], dtype=bool)
    return BitsAgentPrediction(
        positions=positions[0] if positions.ndim == 5 and positions.shape[0] == 1 else positions,
        yaws=yaws[0] if yaws.ndim == 5 and yaws.shape[0] == 1 else yaws,
        availabilities=(
            availability[0]
            if availability.ndim == 4 and availability.shape[0] == 1
            else availability
        ),
    )
