# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Grow and trace sampling trees for RRT planners."""

from __future__ import annotations

from math import ulp

import numpy as np

from .graph_utils import _validate_sampling_bounds
from .search_result import SearchCallback, SearchEvent, SearchResult, SearchTree


class _Tree:
    def __init__(self, root, with_cost):
        self.nodes = []
        self.children = [] if with_cost else None
        self.xy = np.empty((2, 64))
        self.append((float(root[0]), float(root[1])), None, 0.0 if with_cost else None)

    def append(self, point, parent, cost=None):
        # Keep a dense coordinate index across iterations. Rewiring never moves nodes.
        index = len(self.nodes)
        if index == self.xy.shape[1]:
            xy = np.empty((2, 2 * index))
            xy[:, :index] = self.xy
            self.xy = xy
        self.xy[:, index] = point
        node = (*point, parent)
        self.nodes.append(node if cost is None else (*node, cost))
        if self.children is not None:
            self.children.append(set())
            if parent is not None:
                self.children[parent].add(index)

    def reparent(self, index, parent, cost):
        """Keep every descendant's cost equal to the length of its path from the root."""
        x, y, previous, _ = self.nodes[index]
        self.children[previous].remove(index)
        self.children[parent].add(index)
        self.nodes[index] = (x, y, parent, cost)
        pending = [index]
        while pending:
            parent = pending.pop()
            px, py, _, base = self.nodes[parent]
            for child in self.children[parent]:
                x, y = self.nodes[child][:2]
                self.nodes[child] = (x, y, parent, base + np.hypot(x - px, y - py))
                pending.append(child)

    def distances_squared(self, x, y):
        xs, ys = self.xy[:, : len(self.nodes)]
        return (xs - x) ** 2 + (ys - y) ** 2

    def nearest(self, point):
        return int(self.distances_squared(*point).argmin())

    def within_radius(self, x, y, radius):
        limit = radius**2
        distances = self.distances_squared(x, y)
        inside = distances <= limit
        # Array squares and scalar powers can round differently. Allow for both
        # squares and their sum, then apply the exact scalar test at the boundary.
        for i in np.flatnonzero(np.abs(distances - limit) <= 4 * ulp(limit)):
            nx, ny = self.nodes[i][:2]
            inside[i] = (nx - x) ** 2 + (ny - y) ** 2 <= limit
        return np.flatnonzero(inside).tolist()

    def path(self, index):
        points = []
        while index is not None:
            node = self.nodes[index]
            points.append(node[:2])
            index = node[2]
        return points[::-1]


def _steer(origin, sample, step):
    dx, dy = sample[0] - origin[0], sample[1] - origin[1]
    distance = np.hypot(dx, dy)
    if distance < step:
        return sample
    return origin[0] + step * dx / distance, origin[1] + step * dy / distance


def _choose_parent(nodes, point, nearest, neighbors, collide_fn, obstacles):
    x, y = point
    parent = nearest
    best = nodes[parent][3] + np.hypot(x - nodes[parent][0], y - nodes[parent][1])
    for index in neighbors:
        nx, ny, _, cost = nodes[index]
        if not collide_fn([nx, ny], [x, y], obstacles):
            candidate = cost + np.hypot(x - nx, y - ny)
            if candidate < best:
                parent, best = index, candidate
    return parent, best


def _rewire(tree, neighbors, collide_fn, obstacles):
    nodes = tree.nodes
    x, y, _, cost = nodes[-1]
    for index in neighbors:
        nx, ny, _, old_cost = nodes[index]
        if not collide_fn((nx, ny), (x, y), obstacles):
            candidate = cost + np.hypot(x - nx, y - ny)
            if candidate < old_cost:
                tree.reparent(index, len(nodes) - 1, candidate)


def _snapshot(trees, active=None, sample=None, connection=None):
    state = dict(new_node=None, parent_node=None, random_point=sample)
    if active is not None:
        nodes = trees[active].nodes
        state.update(new_node=nodes[-1][:2], parent_node=nodes[nodes[-1][2]][:2])
    if len(trees) == 2:
        a, b = trees[0].nodes, trees[1].nodes
        state.update(
            tree_a=a.copy(),
            tree_a_size=len(a),
            tree_b=b.copy(),
            tree_b_size=len(b),
            extending_tree=None if active is None else "ab"[active],
            to_nearest_node=connection,
        )
    else:
        nodes = trees[0].nodes
        state.update(tree=nodes.copy(), tree_size=len(nodes))
        if len(nodes[0]) == 4:
            state["node_costs"] = [node[3] for node in nodes]
    return state


def plan_trees(
    start,
    target,
    boundary,
    obstacles,
    collide_fn,
    extension_step,
    max_iter,
    callback: SearchCallback | None,
    *,
    radius=None,
    bidirectional=False,
) -> SearchResult:
    """Expand one tree, a costed tree, or alternating trees."""
    xmin, xmax, ymin, ymax = _validate_sampling_bounds(start, target, boundary)
    goal = np.asarray(target)[:2]
    first = _Tree(np.asarray(start), radius is not None)
    trees = [first, _Tree(goal, False)] if bidirectional else [first]
    connection = None
    iteration = 0

    for iteration in range(1, max_iter + 1):
        active = (iteration - 1) % len(trees)
        tree = trees[active]
        sample = np.random.uniform(xmin, xmax), np.random.uniform(ymin, ymax)
        parent = tree.nearest(sample)
        origin = tree.nodes[parent][:2]
        point = _steer(origin, sample, extension_step)
        x, y = point
        if not (xmin <= x <= xmax and ymin <= y <= ymax):
            continue
        if collide_fn(origin, [x, y], obstacles):
            continue

        cost = None
        if radius is not None:
            neighbors = tree.within_radius(x, y, radius)
            parent, cost = _choose_parent(
                tree.nodes, point, parent, neighbors, collide_fn, obstacles
            )
        tree.append(point, parent, cost)
        if callback is not None:
            callback(SearchEvent("expanding", iteration, _snapshot(trees, active, sample)))
        if radius is not None:
            _rewire(tree, neighbors, collide_fn, obstacles)

        if bidirectional:
            other = trees[1 - active]
            index = other.nearest(point)
            connection = other.nodes[index][:2]
            if not collide_fn([x, y], connection, obstacles):
                left, right = tree.path(-1), other.path(index)
                if active:
                    left, right = right, left
                path = np.asarray(left + right[::-1], dtype=float)
                break
        elif np.linalg.norm(np.asarray(point) - goal) < extension_step:
            if not collide_fn(point, goal, obstacles):
                if cost is not None:
                    cost += np.hypot(x - goal[0], y - goal[1])
                tree.append((float(goal[0]), float(goal[1])), len(tree.nodes) - 1, cost)
                path = np.asarray(tree.path(-1), dtype=float)
                break
    else:
        path = np.empty((0, 2))
        active = sample = connection = None

    structure = SearchTree(first.nodes)
    if bidirectional:
        structure = (structure, SearchTree(trees[1].nodes))
    if len(path):
        length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
        result = SearchResult("success", path, length, structure=structure)
    else:
        partial = None if bidirectional else np.asarray(first.path(-1), dtype=float)
        result = SearchResult("iteration_limit", path, np.inf, partial, structure)
    if callback is not None:
        callback(
            SearchEvent("complete", iteration, _snapshot(trees, active, sample, connection), result)
        )
    return result
