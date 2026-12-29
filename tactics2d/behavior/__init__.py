# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Behavior-model public API with optional models loaded on first access."""

from tactics2d.utils.lazy_imports import lazy_exports

from .base import BehaviorModelBase
from .results import BehaviorRolloutResult

# Keep help() from loading optional model implementations through dir().
__getattr__, _ = lazy_exports(
    globals(),
    {
        "BitsBehaviorModel": ".bits.model",
        "BitsConfig": ".bits.config",
        "InterSimBehaviorModel": ".intersim.model",
        "InterSimConfig": ".intersim.config",
        "LimSimBehaviorModel": ".limsim.model",
        "LimSimConfig": ".limsim.config",
        "SmartBehaviorModel": ".smart.model",
        "SmartConfig": ".smart.config",
    },
)

__all__ = [
    "BehaviorModelBase",
    "BehaviorRolloutResult",
    "BitsBehaviorModel",
    "BitsConfig",
    "InterSimBehaviorModel",
    "InterSimConfig",
    "LimSimBehaviorModel",
    "LimSimConfig",
    "SmartBehaviorModel",
    "SmartConfig",
]
