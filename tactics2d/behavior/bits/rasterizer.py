# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Map rasterization utilities for BITS-style behavior imitation."""

from typing import Iterable, Optional, Sequence

import numpy as np
from matplotlib.path import Path
from shapely.geometry import LinearRing, LineString, Polygon

from tactics2d.map.element import Map

from .batch import BitsRaster
from .config import BitsConfig


class BitsRasterizer:
    """Rasterize Tactics2D maps in an agent-centric frame.

    The image has three static semantic channels: drivable lane and area polygons,
    lane centerlines and road lines, then pedestrian areas (crosswalks, walkways).
    """

    DRIVABLE_AREA_SUBTYPES = {"drivable_area", "parking", "road_segment"}
    PEDESTRIAN_AREA_SUBTYPES = {"crosswalk", "walkway"}

    def __init__(self, config: Optional[BitsConfig] = None):
        self.config = config or BitsConfig()

    def rasterize(self, map_: Map, agent_from_world: np.ndarray) -> BitsRaster:
        """Rasterize ``map_`` around the agent frame defined by ``agent_from_world``."""

        raster_from_agent = self.raster_from_agent()
        agent_from_raster = np.linalg.inv(raster_from_agent)
        raster_from_world = raster_from_agent @ agent_from_world
        world_from_raster = np.linalg.inv(raster_from_world)

        size = self.config.raster_size
        corners = self._transform_coords(
            np.asarray([[0.0, 0.0], [size, 0.0], [size, size], [0.0, size]]), world_from_raster
        )
        world_bounds = (
            float(corners[:, 0].min()),
            float(corners[:, 1].min()),
            float(corners[:, 0].max()),
            float(corners[:, 1].max()),
        )
        image = np.zeros((3, size, size), dtype=np.float32)
        drivable_map = np.zeros((size, size), dtype=bool)

        for lane in map_.lanes.values():
            geometry = getattr(lane, "geometry", None)
            if self._intersects_bounds(geometry, world_bounds, margin=self.config.pixel_size):
                self._fill_geometry(drivable_map, geometry, raster_from_world)

            centerline = lane.centerline()
            if centerline is not None and self._intersects_bounds(
                centerline, world_bounds, margin=self.config.pixel_size
            ):
                self._draw_line(image[1], centerline.coords, raster_from_world)

        for area in map_.areas.values():
            subtype = getattr(area, "subtype", None)
            geometry = getattr(area, "geometry", None)
            if not self._intersects_bounds(geometry, world_bounds, margin=self.config.pixel_size):
                continue
            if subtype in self.DRIVABLE_AREA_SUBTYPES:
                self._fill_geometry(drivable_map, geometry, raster_from_world)
            elif subtype in self.PEDESTRIAN_AREA_SUBTYPES:
                self._fill_geometry(image[2], geometry, raster_from_world)
        image[0] = drivable_map

        for roadline in map_.roadlines.values():
            if not self._intersects_bounds(roadline.geometry, world_bounds, margin=5.0):
                continue
            width = self._line_width_pixels(getattr(roadline, "width", None))
            self._draw_line(image[1], roadline.geometry.coords, raster_from_world, width)

        return BitsRaster(
            image=image,
            drivable_map=drivable_map,
            raster_from_agent=raster_from_agent,
            agent_from_raster=agent_from_raster,
            static_image=image,
        )

    @staticmethod
    def _intersects_bounds(geometry, bounds, margin: float = 0.0) -> bool:
        """Return whether a geometry can affect the current raster canvas."""

        if geometry is None:
            return False
        min_x, min_y, max_x, max_y = geometry.bounds
        view_min_x, view_min_y, view_max_x, view_max_y = bounds
        return not (
            max_x + margin < view_min_x
            or min_x - margin > view_max_x
            or max_y + margin < view_min_y
            or min_y - margin > view_max_y
        )

    def rasterize_agents(
        self,
        ego_history_positions: np.ndarray,
        ego_history_yaws: np.ndarray,
        ego_history_availabilities: np.ndarray,
        ego_extent: np.ndarray,
        other_history_positions: np.ndarray,
        other_history_yaws: np.ndarray,
        other_history_availabilities: np.ndarray,
        other_extents: np.ndarray,
        raster_from_agent: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Rasterize ego and neighboring agents' history as single pixels.

        Marks one rounded pixel per available agent and timestep. ``ego_extent``,
        ``other_extents`` and the history yaws are accepted but unused.
        """

        transform = raster_from_agent if raster_from_agent is not None else self.raster_from_agent()
        time_steps = ego_history_positions.shape[0]
        size = self.config.raster_size
        dynamic_image = np.zeros((time_steps, size, size), dtype=np.float32)

        # Neighbors first so the ego marker wins when both land on one pixel.
        self._scatter_agents(
            dynamic_image, other_history_positions, other_history_availabilities, transform, -1.0
        )
        self._scatter_agents(
            dynamic_image,
            np.asarray(ego_history_positions)[None],
            np.asarray(ego_history_availabilities)[None],
            transform,
            1.0,
        )
        return dynamic_image

    def _scatter_agents(
        self,
        image: np.ndarray,
        positions: np.ndarray,
        availabilities: np.ndarray,
        transform: np.ndarray,
        value: float,
    ) -> None:
        """Mark one rounded pixel per available agent and timestep."""

        positions = np.asarray(positions, dtype=float)
        availabilities = np.asarray(availabilities, dtype=bool)
        if positions.ndim != 3 or positions.shape[0] == 0:
            return

        size = image.shape[-1]
        agents, steps = np.nonzero(availabilities)
        pixels = np.rint(self._transform_coords(positions[agents, steps], transform)).astype(int)
        cols, rows = np.clip(pixels, 0, size - 1).T
        image[steps, rows, cols] = value

    def attach_agent_history(
        self,
        raster: BitsRaster,
        ego_history_positions: np.ndarray,
        ego_history_yaws: np.ndarray,
        ego_history_availabilities: np.ndarray,
        ego_extent: np.ndarray,
        other_history_positions: np.ndarray,
        other_history_yaws: np.ndarray,
        other_history_availabilities: np.ndarray,
        other_extents: np.ndarray,
    ) -> BitsRaster:
        """Prepend dynamic history channels to a static map raster."""

        dynamic_image = self.rasterize_agents(
            ego_history_positions=ego_history_positions,
            ego_history_yaws=ego_history_yaws,
            ego_history_availabilities=ego_history_availabilities,
            ego_extent=ego_extent,
            other_history_positions=other_history_positions,
            other_history_yaws=other_history_yaws,
            other_history_availabilities=other_history_availabilities,
            other_extents=other_extents,
            raster_from_agent=raster.raster_from_agent,
        )
        static_image = raster.static_image if raster.static_image is not None else raster.image
        image = np.concatenate([dynamic_image, static_image], axis=0)
        return BitsRaster(
            image=image,
            drivable_map=raster.drivable_map,
            raster_from_agent=raster.raster_from_agent,
            agent_from_raster=raster.agent_from_raster,
            static_image=static_image,
            dynamic_image=dynamic_image,
        )

    def raster_from_agent(self) -> np.ndarray:
        """Return the transform from BITS agent coordinates to raster pixels.

        Both axes keep a positive scale, so agent-frame x forward and y left map
        to column-right, row-down pixels, with the ego at one quarter of the image
        width and halfway down the image.
        """

        size = float(self.config.raster_size)
        pixels_per_meter = 1.0 / float(self.config.pixel_size)
        return np.asarray(
            [
                [pixels_per_meter, 0.0, 0.25 * size],
                [0.0, pixels_per_meter, 0.5 * size],
                [0.0, 0.0, 1.0],
            ],
            dtype=float,
        )

    def _fill_geometry(self, mask: np.ndarray, geometry, transform: np.ndarray) -> None:
        if geometry is None:
            return
        if isinstance(geometry, Polygon):
            exterior = self._transform_coords(geometry.exterior.coords, transform)
            holes = [
                self._transform_coords(interior.coords, transform)
                for interior in geometry.interiors
            ]
            self._fill_polygon(mask, exterior, holes)
        elif isinstance(geometry, LinearRing):
            self._fill_polygon(mask, self._transform_coords(geometry.coords, transform))
        elif isinstance(geometry, LineString):
            self._draw_line(mask, geometry.coords, transform)
        elif hasattr(geometry, "exterior"):
            self._fill_polygon(mask, self._transform_coords(geometry.exterior.coords, transform))
        elif hasattr(geometry, "coords"):
            self._draw_line(mask, geometry.coords, transform)

    def _fill_polygon(
        self, mask: np.ndarray, exterior: np.ndarray, holes: Optional[Iterable[np.ndarray]] = None
    ) -> None:
        if exterior.shape[0] < 3:
            return

        polygon_mask = np.zeros_like(mask, dtype=bool)
        self._fill_ring(polygon_mask, exterior, True)
        for hole in holes or ():
            self._fill_ring(polygon_mask, hole, False)
        mask[...] = np.maximum(mask, polygon_mask).astype(mask.dtype, copy=False)

    def _fill_ring(self, mask: np.ndarray, coords: np.ndarray, value: bool) -> None:
        if coords.shape[0] < 3:
            return

        height, width = mask.shape[-2:]
        min_col = max(0, int(np.floor(np.min(coords[:, 0]))))
        max_col = min(width, int(np.ceil(np.max(coords[:, 0]))) + 1)
        min_row = max(0, int(np.floor(np.min(coords[:, 1]))))
        max_row = min(height, int(np.ceil(np.max(coords[:, 1]))) + 1)
        if min_col >= max_col or min_row >= max_row:
            return

        cols = np.arange(min_col, max_col, dtype=float) + 0.5
        rows = np.arange(min_row, max_row, dtype=float) + 0.5
        grid_cols, grid_rows = np.meshgrid(cols, rows)
        points = np.column_stack([grid_cols.ravel(), grid_rows.ravel()])
        inside = (
            Path(coords).contains_points(points).reshape((max_row - min_row, max_col - min_col))
        )
        window = mask[min_row:max_row, min_col:max_col]
        window[inside] = value

    def _draw_line(
        self,
        mask: np.ndarray,
        coords: Sequence[Sequence[float]],
        transform: np.ndarray,
        width_pixels: int = 1,
    ) -> None:
        points = self._transform_coords(coords, transform)
        if points.shape[0] < 2:
            return

        radius = max(0, int(width_pixels) // 2)
        # Batch equal-length sample grids without changing the original rounding or endpoints.
        dx, dy = np.diff(points, axis=0).T
        counts = np.maximum(2, np.ceil(np.hypot(dx, dy) * 2).astype(int) + 1)
        for count in np.unique(counts):
            starts = np.flatnonzero(counts == count)
            samples = np.linspace(points[starts], points[starts + 1], count)
            cols, rows = np.rint(samples.reshape(-1, 2)).astype(int).T
            self._paint_pixels(mask, cols, rows, radius)

    @staticmethod
    def _paint_pixels(mask: np.ndarray, cols: np.ndarray, rows: np.ndarray, radius: int) -> None:
        height, width = mask.shape[-2:]
        if radius == 0:
            inside = (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height)
            mask[rows[inside], cols[inside]] = 1
            return
        for col, row in zip(cols, rows):
            col_min = max(0, col - radius)
            col_max = min(width, col + radius + 1)
            row_min = max(0, row - radius)
            row_max = min(height, row + radius + 1)
            if col_min < col_max and row_min < row_max:
                mask[row_min:row_max, col_min:col_max] = 1

    @staticmethod
    def _transform_coords(coords: Sequence[Sequence[float]], transform: np.ndarray) -> np.ndarray:
        points = np.asarray(coords, dtype=float)
        if points.ndim != 2 or points.shape[0] == 0:
            return np.zeros((0, 2), dtype=float)
        points = points[:, :2]
        homogeneous = np.column_stack([points, np.ones(points.shape[0], dtype=float)])
        transformed = (transform @ homogeneous.T).T
        return transformed[:, :2]

    def _line_width_pixels(self, width_meters: Optional[float]) -> int:
        if width_meters is None:
            return 1
        return max(1, int(round(float(width_meters) / self.config.pixel_size)))
