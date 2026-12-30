# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Pygame display backend — wraps RenderManager as a DisplayBackend."""

from __future__ import annotations

import numpy as np
from shapely.geometry import Point

from tactics2d.display.renderers import RenderManager
from tactics2d.display.sensor import BEVCamera, SingleLineLidar

from ..backend import DisplayBackend
from ..snapshot import SceneSnapshot


class PygameBackend(DisplayBackend):
    """Pygame display backend.

    Wraps `RenderManager` with
    `BEVCamera` (and optionally
    `SingleLineLidar`) to produce
    either an on-screen window (``render_mode="human"``) or an off-screen
    RGB array (``render_mode="rgb_array"``).

    Example::

        backend = PygameBackend(off_screen=True, window_size=(200, 200))
        backend.reset()
        rgb = backend.render(snapshot)   # (200, 200, 3) ndarray
        backend.close()
    """

    backend_name = "pygame"
    supports_rgb_array = True
    supports_interactive = True
    is_headless = False

    def __init__(
        self,
        off_screen: bool = False,
        fps: int = 60,
        window_size: tuple[int, int] = (500, 500),
        sensor_window_size: tuple[int, int] = (200, 200),
        lidar_enabled: bool = False,
        lidar_range: float = 20.0,
        lidar_lines: int = 360,
    ):
        self._off_screen = off_screen
        self._fps = fps
        self._window_size = window_size
        self._sensor_window_size = sensor_window_size
        self._lidar_enabled = lidar_enabled
        self._lidar_range = lidar_range
        self._lidar_lines = lidar_lines

        self._manager: RenderManager | None = None
        self._camera: BEVCamera | None = None
        self._lidar: SingleLineLidar | None = None

    # ------------------------------------------------------------------
    # DisplayBackend interface
    # ------------------------------------------------------------------

    def reset(self, snapshot: SceneSnapshot | None = None) -> None:
        """Reset the render manager and re-create sensors.

        Args:
            snapshot: Optional snapshot with camera metadata to configure sensors.
        """
        self.close()

        self._manager = RenderManager(
            fps=self._fps, windows_size=self._window_size, off_screen=self._off_screen
        )

        perception_range = (20, 20, 20, 20)  # default
        if snapshot and snapshot.cameras:
            cam = snapshot.cameras[0]
            perception_range = (
                (cam.perception_range,) * 4
                if isinstance(cam.perception_range, (int, float))
                else cam.perception_range
            )

        self._camera = BEVCamera(id_=0, map_=None, perception_range=perception_range)
        self._manager.add_sensor(
            self._camera,
            window_size=self._sensor_window_size,
            off_screen=self._off_screen,
            main_sensor=True,
        )

        if self._lidar_enabled:
            self._lidar = SingleLineLidar(
                id_=1,
                map_=None,
                perception_range=self._lidar_range,
                freq_detect=self._lidar_lines * 10,
            )
            self._manager.add_sensor(
                self._lidar, window_size=self._sensor_window_size, off_screen=self._off_screen
            )

    def render(self, snapshot: SceneSnapshot) -> np.ndarray | None:
        """Render the snapshot.

        For ``off_screen=False``, the result is displayed in a pygame window.
        For ``off_screen=True``, the result is returned as an RGB array.

        Args:
            snapshot: The scene snapshot to render.

        Returns:
            (H, W, 3) RGB array if off_screen, otherwise ``None``.
        """
        if self._manager is None:
            return None

        # A snapshot already contains the sensor output. Looking up a bound
        # agent here would discard an unbound camera or require a simulator map.
        data = snapshot._geometry_data()
        camera = snapshot.cameras[0] if snapshot.cameras else None
        position = Point(camera.position) if camera else None
        heading = camera.yaw if camera else None
        renderer = self._manager._renderers[self._camera.id_]
        renderer.render(data, position, heading)
        if self._lidar is not None:
            clouds = data["participant_data"]["point_clouds"]
            self._manager._renderers[self._lidar.id_].render(
                {"participant_data": {"point_clouds": clouds}}, position, heading, (0, 0, 0)
            )
        self._manager.render()
        return renderer.get_observation() if self._off_screen else None

    def close(self) -> None:
        """Release pygame resources."""
        if self._manager is not None:
            self._manager.close()
            self._manager = None
        self._camera = None
        self._lidar = None
