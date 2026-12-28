# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Search weighted CSR graphs and rasterized grids."""

from __future__ import annotations

import heapq

import numpy as np
from scipy.sparse.csgraph import dijkstra

from .graph_utils import SearchGrid
from .search_result import SearchEvent, SearchResult


def neighbors(graph, node, *, keep_zero_edges=False):
    """Yield edges in CSR order. Only PRM traverses explicitly stored zeros."""
    first, last = graph.indptr[node : node + 2]
    if not graph.has_canonical_format:
        # CSR scalar lookup sums repeated column entries. Preserve row visit order.
        for other in graph[node].nonzero()[1]:
            yield other, graph[node, other]
        return
    for other, weight in zip(graph.indices[first:last], graph.data[first:last]):
        if weight or keep_zero_edges:
            yield other, weight


def _path(parents, start, target):
    path = [target]
    while path[-1] != start:
        path.append(parents[path[-1]])
    return np.asarray(path[::-1], dtype=np.intp)


def _unique_shortest_path(graph, start, target):
    distances, parents = dijkstra(graph, directed=True, indices=start, return_predecessors=True)
    if np.isinf(distances[target]):
        return SearchResult("no_path", np.empty(0, dtype=np.intp), np.inf)
    path = _path(parents, start, target)
    # SciPy may settle equal-cost nodes in a different order. Only use its route
    # if every node on it has a single shortest incoming edge.
    costs = np.repeat(distances, np.diff(graph.indptr)) + graph.data
    tight = graph.indices[costs == distances[graph.indices]]
    if np.all(np.bincount(tight, minlength=len(distances))[path[1:]] == 1):
        return SearchResult("success", path, float(distances[target]))
    return None


def shortest_path(
    graph,
    start_idx,
    target_idx,
    *,
    max_iter,
    heuristic_fn=None,
    callback=None,
    on_expand=None,
    keep_zero_edges=False,
    grid=None,
    start=None,
):
    """Return a path and heap-pop count, or None for the unobserved SciPy count."""
    graph = graph.tocsr()
    size = graph.shape[0]
    if graph.shape[1] != size:
        raise ValueError(f"graph must be square, got shape={graph.shape}")
    for name, idx in (("start_idx", start_idx), ("target_idx", target_idx)):
        if not 0 <= idx < size:
            raise ValueError(f"{name} {idx} out of bounds [0, {size})")

    # Each edge can push at most once, plus the initial entry. Repeated-cost
    # grids generally need the heap tie break, so avoid solving them twice.
    if (
        grid is None
        and start_idx != target_idx
        and heuristic_fn is None
        and callback is None
        and on_expand is None
        and max_iter >= graph.nnz + 1
        # SciPy 1.13 expects C integer indices in csgraph.dijkstra.
        and graph.indices.dtype == graph.indptr.dtype == np.intc
        and graph.has_canonical_format
        and np.all(graph.data > 0)
        and np.all(np.isfinite(graph.data))
    ):
        result = _unique_shortest_path(graph, start_idx, target_idx)
        if result is not None:
            return result, None

    g = np.full(size, np.inf)
    g[start_idx] = 0.0
    f = g if heuristic_fn is None else g.copy()
    if heuristic_fn is not None and start_idx != target_idx:
        f[start_idx] = heuristic_fn(start_idx, target_idx)
    closed = np.zeros(size, dtype=bool)
    parents = {}
    queue = [(f[start_idx], start_idx)] if start_idx != target_idx else []
    iteration = 0

    def emit(node, result=None):
        state = dict(
            current_idx=node,
            target_idx=target_idx,
            open_set_size=len(queue),
            open_set_indices=sorted({idx for _, idx in queue}),
            closed_indices=np.flatnonzero(closed).tolist(),
            closed=closed.copy(),
            came_from=parents.copy(),
            g_score_current=g[node] if node is not None else None,
            g_score=g.copy(),
        )
        if heuristic_fn is not None:
            state.update(f_score=f.copy(), f_score_current=f[node] if node is not None else None)
        if grid is not None:
            state.update(
                width=grid.width,
                height=grid.height,
                current_coords=grid.coordinates(node) if node is not None else None,
            )
        callback(
            SearchEvent("complete" if result is not None else "searching", iteration, state, result)
        )

    reached = start_idx == target_idx
    while queue and iteration < max_iter:
        _, current = heapq.heappop(queue)
        iteration += 1
        if closed[current]:
            continue
        closed[current] = True
        if on_expand is not None:
            on_expand(iteration, current, g[current])
        if callback is not None:
            emit(current)
        if current == target_idx:
            reached = True
            break
        for other, weight in neighbors(graph, current, keep_zero_edges=keep_zero_edges):
            if closed[other]:
                continue
            cost = g[current] + weight
            if cost < g[other]:
                parents[other] = current
                g[other] = cost
                if heuristic_fn is not None:
                    f[other] = cost + heuristic_fn(other, target_idx)
                heapq.heappush(queue, (f[other], other))

    status = "success" if reached else "iteration_limit" if queue else "no_path"
    path = _path(parents, start_idx, target_idx) if reached else np.empty(0, dtype=np.intp)
    if grid is not None:
        path = (
            np.asarray([start[:2]], dtype=float)
            if start_idx == target_idx
            else grid.world_path(path)
        )
    result = SearchResult(status, path, float(g[target_idx]) if reached else np.inf)
    if callback is not None:
        emit(target_idx if reached else None, result)
    return result, iteration


def grid_path(
    start, target, boundary, graph, grid_resolution, max_iter, callback, heuristic_fn=None
):
    """Search a grid with the original fractional endpoints supplied to the heuristic."""
    grid = SearchGrid(boundary, grid_resolution, graph)
    source = grid.position(start, "start")
    goal = grid.position(target, "target")
    start_idx = grid.index(source)

    def estimate(idx, _):
        return heuristic_fn(source if idx == start_idx else list(grid.coordinates(idx)), goal)

    return shortest_path(
        graph,
        start_idx,
        grid.index(goal),
        max_iter=max_iter,
        heuristic_fn=estimate if heuristic_fn is not None else None,
        callback=callback,
        grid=grid,
        start=start,
    )[0]
