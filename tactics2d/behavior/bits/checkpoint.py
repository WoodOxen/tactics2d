# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""BITS checkpoint loading and weight conversion implementation."""

from typing import Dict, Mapping, Optional

import torch

_LEGACY_PREFIXES = (
    ("predictor.map_encoder.encoder_heads.", "shared_encoder.encoder_heads."),
    ("predictor.map_encoder.roi_head.", "predictor.roi_head."),
    ("predictor.map_encoder.agent_net.", "predictor.roi_head.agent_net."),
    ("predictor.goal_encoder.", "predictor.policy_head.goal_encoder."),
    ("predictor.ego_decoder.", "predictor.policy_head.ego_decoder."),
    ("predictor.agents_decoder.", "predictor.future_state_head.agents_decoder."),
    ("planner.raster_unet.decoder.", "planner.spatial_goal_decoder.decoder."),
    ("planner.raster_unet.encoder_heads.", "shared_encoder.encoder_heads."),
    ("planner.raster_unet.", "planner.spatial_goal_decoder."),
)

# Maps official TBSIM ``policy.*`` / ``nets.policy.*`` onto Tactics2D
# ``planner.*`` / ``shared_encoder.*``.
_PLANNER_PREFIX_MAP = {
    "nets.policy.decoder.": "planner.spatial_goal_decoder.decoder.",
    "policy.decoder.": "planner.spatial_goal_decoder.decoder.",
    "nets.policy.encoder_heads.": "shared_encoder.encoder_heads.",
    "policy.encoder_heads.": "shared_encoder.encoder_heads.",
    "nets.policy.": "planner.spatial_goal_decoder.",
    "policy.": "planner.spatial_goal_decoder.",
}


def architecture(metadata: Mapping, **defaults) -> dict:
    """Read model dimensions, preferring top-level metadata over schedule entries.

    Args:
        metadata (Mapping): Model metadata from the checkpoint.
        **defaults: Explicit architecture settings for fields absent from the checkpoint.

    Returns:
        Keyword arguments for the bi-level network constructor.
    """
    # Raster channels and horizon are stored outside the training schedule.
    direct = {**defaults, **metadata}
    options = {**defaults, **(metadata.get("schedule") or {}), **metadata}
    return dict(
        image_channels=int(direct.get("image_channels", 14)),
        future_steps=int(direct.get("future_steps", 20)),
        hidden_dim=int(options.get("hidden_dim", 128)),
        model_arch=str(options.get("model_arch", "resnet18")),
        context_size=int(options.get("context_size", 30)),
        roi_feature_size=int(options.get("roi_feature_size", 7)),
        roi_layer_key=str(options.get("roi_layer_key", "layer2")),
        history_conditioning=bool(options.get("history_conditioning", False)),
        use_transformer=bool(options.get("use_transformer", False)),
    )


def load(source, map_location=None) -> Mapping:
    """Load a checkpoint once, accepting in-memory mappings as well as files.

    Args:
        source (Mapping | str | Path): A checkpoint or its path.
        map_location (object, optional): Device mapping for torch.load. Defaults to None.

    Returns:
        The loaded checkpoint, including any architecture metadata.

    Raises:
        TypeError: If the checkpoint does not contain a mapping.
    """
    payload = (
        source if isinstance(source, Mapping) else torch.load(source, map_location=map_location)
    )
    if not isinstance(payload, Mapping):
        raise TypeError("checkpoint must be a path or a mapping containing tensor weights.")
    return payload


def _weights(payload, prefixes):
    """Translate Lightning, official TBSIM and legacy module names in one pass."""
    for name in ("state_dict", "model_state_dict"):
        if isinstance(payload.get(name), Mapping):
            payload = payload[name]
            break
    for key, value in payload.items():
        key = str(key).removeprefix("state_dict.")
        for replacements in (prefixes.items(), _LEGACY_PREFIXES):
            for old, new in replacements:
                if key.startswith(old):
                    key = new + key[len(old) :]
                    break
        yield key, value


def planner_weights(payload: Mapping, separate_encoder: bool) -> dict:
    """Extract planner weights, retaining its own encoder when requested.

    Args:
        payload (Mapping): Loaded planner checkpoint.
        separate_encoder (bool): Keep planner weights independent of the predictor's encoder.

    Returns:
        Planner and encoder tensors keyed by their target module names.

    Raises:
        ValueError: If the checkpoint lacks the requested planner or encoder weights.
    """
    weights = {
        k: v
        for k, v in _weights(payload, _PLANNER_PREFIX_MAP)
        if k.startswith(("planner.", "shared_encoder."))
    }
    if not weights:
        raise ValueError(
            "Checkpoint does not contain planner.* or shared_encoder.* weights "
            "(Tactics2D format), nor nets.policy.* / policy.* (official TBSIM format)."
        )
    if separate_encoder:
        prefix = "shared_encoder.encoder_heads."
        owned = {
            "planner.standalone_encoder." + k[len(prefix) :]: v
            for k, v in weights.items()
            if k.startswith(prefix)
        }
        if not owned:
            raise ValueError(
                "separate_planner_encoder=True needs the checkpoint's "
                f"{prefix!r} tensors, but the checkpoint has none."
            )
        weights.update(owned)
    return weights


def merge_predictor(weights: dict, payload: Mapping) -> None:
    """Merge predictor weights in place, allowing only shared encoder overlaps.

    Args:
        weights (dict): Destination planner tensor mapping.
        payload (Mapping): Loaded predictor checkpoint.

    Raises:
        ValueError: If a non-encoder key would overwrite the planner.
    """
    predictor = dict(_weights(payload, {"model.": "predictor."}))
    overlap = sorted(
        k
        for k in weights.keys() & predictor.keys()
        if not k.startswith("shared_encoder.encoder_heads.")
    )
    if overlap:
        raise ValueError(f"Overlapping checkpoint keys (non-encoder): {overlap[:3]}")
    weights.update(predictor)


def infer_encoder_arch(state_dict: Mapping[str, object]) -> Optional[str]:
    """Read the encoder architecture off a planner state dict, if present.

    Args:
        state_dict (Mapping): Planner tensors keyed by Tactics2D module names.

    Returns:
        "resnet18", "resnet50", or None when the checkpoint holds no encoder.
    """
    for key, value in state_dict.items():
        if not str(key).endswith("encoder_heads.map_model.layer1.0.conv1.weight"):
            continue
        shape = tuple(getattr(value, "shape", ()))
        if len(shape) != 4:
            continue
        if shape[2:] == (1, 1):
            return "resnet50"
        if shape[2:] == (3, 3):
            return "resnet18"
    return None


def validated_weights(
    model: torch.nn.Module, merged_state_dict: Mapping[str, object]
) -> Dict[str, object]:
    """Return the tensors of a merged state dict that fit the model.

    Args:
        model (BitsBiLevelTorchModel): Model the checkpoint is destined for.
        merged_state_dict (Mapping): Merged planner + predictor tensors.

    Returns:
        The subset of ``merged_state_dict`` whose keys exist in the model.

    Raises:
        ValueError: If any model tensor is missing from the checkpoint or has a
            different shape there.
    """
    model_state = model.state_dict()
    loadable = {key: merged_state_dict[key] for key in merged_state_dict if key in model_state}
    missing = sorted(set(model_state) - set(loadable))
    mismatched = sorted(
        key
        for key, value in loadable.items()
        if tuple(value.shape) != tuple(model_state[key].shape)
    )
    if not missing and not mismatched:
        return loadable

    ignored = sorted(set(merged_state_dict) - set(model_state))

    def _by_prefix(keys):
        counts: Dict[str, int] = {}
        for key in keys:
            prefix = ".".join(str(key).split(".")[:2])
            counts[prefix] = counts.get(prefix, 0) + 1
        return ", ".join(f"{prefix}.*: {count}" for prefix, count in sorted(counts.items()))

    lines = [
        "Checkpoint does not fit the model: "
        f"{len(missing)} missing, {len(mismatched)} shape mismatches, {len(ignored)} ignored."
    ]
    if missing:
        lines.append(f"  missing by prefix: {_by_prefix(missing)}")
        lines.append(f"  first missing: {missing[:3]}")
    for key in mismatched[:3]:
        lines.append(
            f"  shape mismatch on {key}: checkpoint {tuple(merged_state_dict[key].shape)} "
            f"vs model {tuple(model_state[key].shape)}"
        )
    if any("encoder_heads" in key for key in missing + mismatched):
        lines.append(
            f"  the checkpoint's encoder looks like {infer_encoder_arch(merged_state_dict)}, "
            f"but the model was built with a {model.model_arch} shared encoder and a "
            f"{model.planner_model_arch} planner encoder; pass planner_model_arch=... and/or "
            "model_arch=... to match."
        )
    raise ValueError("\n".join(lines))
