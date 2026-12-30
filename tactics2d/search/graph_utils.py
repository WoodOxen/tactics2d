# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Graph conversion utilities for search algorithms."""

import numpy as np
from scipy.sparse import csr_matrix


def _validate_sampling_bounds(start, target, boundary):
    """Check both endpoints against the closed sampling rectangle in metres."""
    xmin, xmax, ymin, ymax = np.asarray(boundary)
    if not (xmin < xmax and ymin < ymax):
        raise ValueError(
            f"Invalid boundary: {boundary}. Must satisfy x_min < x_max and y_min < y_max"
        )
    for name, point in (("start", start), ("target", target)):
        for value, axis, low, high in zip(np.asarray(point), "xy", (xmin, ymin), (xmax, ymax)):
            if not low - 1e-9 <= value <= high + 1e-9:
                raise ValueError(
                    f"{name} {axis}-coordinate {value} is outside boundary {axis}-range [{low}, {high}]"
                )
    return xmin, xmax, ymin, ymax


def grid_to_csr(
    weight_grid: np.ndarray,
    obstacle_value: float = None,
    connectivity: int = 4,
    diagonal_cost_multiplier: float = 1.4142135623730951,
) -> csr_matrix:
    """
    Convert a 2D weight grid to CSR sparse graph for Dijkstra/A* algorithms.

    The weight grid represents traversal costs for each cell. Edge weights between
    adjacent cells are computed as the average of the two cell weights, multiplied
    by the distance factor (1.0 for orthogonal moves, diagonal_cost_multiplier for
    diagonal moves).

    Args:
        weight_grid: 2D numpy array of shape (height, width) containing traversal
            costs. Use obstacle_value to mark impassable cells.
        obstacle_value: Value representing obstacles (default None). Cells with this
            value are treated as impassable (infinite cost).
        connectivity: 4 or 8, defines neighbor connections. 4 considers only
            orthogonal moves (up, down, left, right). 8 includes diagonal moves.
        diagonal_cost_multiplier: Multiplier for diagonal edge weights, typically
            sqrt(2) ≈ 1.414 for Euclidean distance.

    Returns:
        csr_matrix: Sparse adjacency matrix of shape (N, N) where N = height * width.
            Edge weights represent traversal costs between adjacent cells.

    Raises:
        ValueError: If connectivity is not 4 or 8, or grid is not 2D.
        TypeError: If weight_grid is not a numpy array.

    Example:
        >>> import numpy as np
        >>> grid = np.array([[1.0, 2.0, 3.0],
        ...                  [4.0, None, 5.0],
        ...                  [6.0, 7.0, 8.0]])
        >>> graph = grid_to_csr(grid, obstacle_value=None, connectivity=4)
    """
    if not isinstance(weight_grid, np.ndarray):
        raise TypeError(f"weight_grid must be numpy array, got {type(weight_grid)}")

    if weight_grid.ndim != 2:
        raise ValueError(f"weight_grid must be 2D array, got shape {weight_grid.shape}")

    if connectivity not in (4, 8):
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity}")

    grid = weight_grid
    if obstacle_value is not None:
        grid = np.where(grid == obstacle_value, np.inf, grid)
    grid = grid.astype(float, copy=False)
    index = np.arange(grid.size).reshape(grid.shape)
    # Visit each undirected edge once and emit both directions.
    pairs = [(index[:, :-1], index[:, 1:], 1.0), (index[:-1], index[1:], 1.0)]
    if connectivity == 8:
        pairs.extend(
            [
                (index[:-1, :-1], index[1:, 1:], diagonal_cost_multiplier),
                (index[:-1, 1:], index[1:, :-1], diagonal_cost_multiplier),
            ]
        )

    cost = grid.ravel()
    rows, cols, weights = [], [], []
    for src, dst, factor in pairs:
        valid = np.isfinite(cost[src]) & np.isfinite(cost[dst])
        src, dst = src[valid], dst[valid]
        edges = (cost[src] + cost[dst]) / 2 * factor
        rows.extend((src, dst))
        cols.extend((dst, src))
        weights.extend((edges, edges))

    return csr_matrix(
        (np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
        shape=(grid.size, grid.size),
    )


class SearchGrid:
    """Map XY points in metres to a row-major graph with a clipped upper boundary."""

    _CELL_TOLERANCE = 1e-9

    def __init__(self, boundary, resolution, graph):
        xmin, xmax, ymin, ymax = boundary
        if resolution <= 0:
            raise ValueError(f"grid_resolution must be positive, got {resolution}")
        if xmin >= xmax or ymin >= ymax:
            raise ValueError(
                f"Invalid boundary: {boundary}. Must satisfy x_min < x_max and y_min < y_max"
            )
        # A whole cell count can round just below its integer, e.g. 0.3 / 0.1.
        self.width = int((xmax - xmin) / resolution + self._CELL_TOLERANCE)
        self.height = int((ymax - ymin) / resolution + self._CELL_TOLERANCE)
        size = self.width * self.height
        if not size or graph.shape != (size, size):
            raise ValueError(
                f"Grid shape {(self.height, self.width)} does not match graph {graph.shape}"
            )
        self.boundary = boundary
        self.resolution = resolution

    def position(self, point, name):
        """Return fractional grid coordinates for the A* heuristic."""
        xmin, xmax, ymin, ymax = self.boundary
        eps = self.resolution * self._CELL_TOLERANCE
        if not (xmin - eps <= point[0] < xmax + eps and ymin - eps <= point[1] < ymax + eps):
            raise ValueError(f"{name} coordinate {point} is outside boundary {self.boundary}")
        return [(point[0] - xmin) / self.resolution, (point[1] - ymin) / self.resolution]

    def index(self, position):
        """Round to the nearest grid node, clipping the last half cell."""
        x, y = position
        return min(max(round(y), 0), self.height - 1) * self.width + min(
            max(round(x), 0), self.width - 1
        )

    def coordinates(self, index):
        """Return the column and row for a graph index."""
        return index % self.width, index // self.width

    def world_path(self, indices):
        """Convert indices to XY, retaining fractional metres."""
        xy = np.column_stack(self.coordinates(np.asarray(indices, dtype=np.intp)))
        return xy * float(self.resolution) + (self.boundary[0], self.boundary[2])
