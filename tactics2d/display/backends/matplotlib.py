# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Matplotlib display backend — wraps MatplotlibRenderer as a DisplayBackend."""

from __future__ import annotations

import numpy as np

from tactics2d.display.renderers import MatplotlibRenderer

from ..backend import DisplayBackend
from ..snapshot import SceneSnapshot


class MatplotlibBackend(DisplayBackend):
    """Matplotlib display backend.

    Call `reset()` to create the renderer, then pass a `SceneSnapshot` to
    `render()` to get an RGB array. Its dimensions follow the Matplotlib canvas.
    Use `save_frame()` to write the current image at the configured DPI.
    """

    backend_name = "matplotlib"
    supports_rgb_array = True
    supports_interactive = True
    is_headless = True

    def __init__(
        self,
        resolution: tuple[float, float] = (800, 600),
        xlim: tuple[float, float] | None = None,
        ylim: tuple[float, float] | None = None,
        dpi: int = 200,
        auto_scale: bool = True,
    ):
        self._resolution = resolution
        self._xlim = xlim
        self._ylim = ylim
        self._dpi = dpi
        self._auto_scale = auto_scale

        self._renderer: MatplotlibRenderer | None = None

    # ------------------------------------------------------------------
    # DisplayBackend interface
    # ------------------------------------------------------------------

    def reset(self, snapshot: SceneSnapshot | None = None) -> None:
        """Reset the matplotlib renderer.

        Args:
            snapshot: Optional snapshot to render as initial frame.
        """
        self.close()
        self._renderer = MatplotlibRenderer(
            resolution=self._resolution,
            xlim=self._xlim,
            ylim=self._ylim,
            dpi=self._dpi,
            auto_scale=self._auto_scale,
        )
        if snapshot is not None:
            self.render(snapshot)

    def render(self, snapshot: SceneSnapshot) -> np.ndarray | None:
        """Render the snapshot and return an RGB array.

        Args:
            snapshot: The scene snapshot to render.

        Returns:
            (H, W, 3) RGB array.
        """
        if self._renderer is None:
            return None

        geometry_data = snapshot._geometry_data()
        self._renderer.update(geometry_data)
        return self._renderer.save_single_frame(return_array=True)

    def close(self) -> None:
        """Destroy the matplotlib figure and release resources."""
        if self._renderer is not None:
            self._renderer.destroy()
            self._renderer = None

    def save_frame(self, path: str) -> None:
        """Save the current frame to an image file.

        Args:
            path: File path for the output image.
        """
        if self._renderer is not None:
            self._renderer.save_single_frame(save_to=path)
