# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Behavior-model public API with optional models loaded on first access."""

from typing import TYPE_CHECKING

from tactics2d.utils.lazy_imports import lazy_exports

from .base import BehaviorModelBase
from .bits.config import BitsConfig
from .intersim.config import InterSimConfig
from .limsim.config import LimSimConfig
from .results import BehaviorRolloutResult
from .smart.config import SmartConfig

if TYPE_CHECKING:
    from .bits.model import BitsBehaviorModel
    from .intersim.model import InterSimBehaviorModel
    from .limsim.model import LimSimBehaviorModel
    from .smart.model import SmartBehaviorModel

# Model implementations depend on Torch or the planning stack. Reading a config
# or calling help() on the package should work without importing either.
_LAZY = {
    "BitsBehaviorModel": ".bits.model",
    "InterSimBehaviorModel": ".intersim.model",
    "LimSimBehaviorModel": ".limsim.model",
    "SmartBehaviorModel": ".smart.model",
}

__getattr__, _ = lazy_exports(globals(), _LAZY)
__all__ = [
    "BehaviorModelBase",
    "BehaviorRolloutResult",
    "BitsConfig",
    "InterSimConfig",
    "LimSimConfig",
    "SmartConfig",
    *_LAZY,
]
