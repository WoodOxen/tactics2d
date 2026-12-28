# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Renderer module."""


from typing import TYPE_CHECKING

from tactics2d.utils.lazy_imports import lazy_exports

from .config import COLOR_PALETTE, DEFAULT_COLOR, DEFAULT_ORDER

if TYPE_CHECKING:
    from .matplotlib.renderer import MatplotlibRenderer
    from .pygame.manager import RenderManager
    from .pygame.renderer import PygameRenderer

__getattr__, __dir__ = lazy_exports(
    globals(),
    {
        "MatplotlibRenderer": ".matplotlib.renderer",
        "RenderManager": ".pygame.manager",
        "PygameRenderer": ".pygame.renderer",
    },
    submodules=("matplotlib", "pygame", "web"),
)

__all__ = [
    "MatplotlibRenderer",
    "RenderManager",
    "PygameRenderer",
    "COLOR_PALETTE",
    "DEFAULT_COLOR",
    "DEFAULT_ORDER",
]
