# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for search algorithms."""

import random

import numpy as np
import pytest
from scipy.sparse.csgraph import dijkstra
from shapely.geometry import LineString, box

from tactics2d.map.generator.generate_grid_map import GridMapGenerator
from tactics2d.search import (
    MCTS,
    PRM,
    RRT,
    AStar,
    Dijkstra,
    DStar,
    HybridAStar,
    RRTConnect,
    RRTStar,
    grid_to_csr,
)

pytestmark = pytest.mark.search


def euclidean_heuristic(a, b):
    """Euclidean distance heuristic for A* and D*."""
    return np.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def collides(start, end, obstacles):
    """Treat each obstacle as a closed unit square around its cell center."""
    segment = LineString([start[:2], end[:2]])
    return any(segment.intersects(box(x - 0.5, y - 0.5, x + 0.5, y + 0.5)) for x, y in obstacles)


@pytest.mark.smoke
@pytest.mark.parametrize("connectivity", [4, 8])
@pytest.mark.parametrize("planner", [Dijkstra, AStar, DStar])
def test_weighted_grid_path_and_cost(planner, connectivity, monkeypatch):
    # A non-square grid catches row/column and world-coordinate swaps.
    monkeypatch.setattr(np, "random", np.random.RandomState())
    grid, source, target = GridMapGenerator((7, 9), 1, 5, 0.1, random_seed=0).generate()
    start, goal = source[::-1], target[::-1]
    bounds = (0, grid.shape[1], 0, grid.shape[0])
    graph = grid_to_csr(grid, obstacle_value=np.inf, connectivity=connectivity)
    origin = np.ravel_multi_index(source, grid.shape)
    destination = np.ravel_multi_index(target, grid.shape)
    optimal = dijkstra(graph, indices=origin)[destination]

    options = {} if planner is Dijkstra else {"heuristic_fn": euclidean_heuristic}
    result = planner.plan(start, goal, bounds, graph, grid_resolution=1.0, **options)
    assert result.success
    np.testing.assert_array_equal(result.path[[0, -1]], [start, goal])
    indices = np.ravel_multi_index(result.path[:, ::-1].astype(int).T, grid.shape)
    weights = graph[indices[:-1], indices[1:]]
    assert np.all(weights > 0)
    assert result.total_cost == pytest.approx(optimal)
    assert weights.sum() == pytest.approx(optimal)


@pytest.mark.parametrize("planner", [RRT, RRTStar, RRTConnect, PRM])
def test_sampling_search(planner, monkeypatch):
    """Plan a detour around a blocked cell and verify every edge."""
    monkeypatch.setattr(np.random, "uniform", np.random.RandomState(42).uniform)
    start, goal = [0, 5], [8, 5]
    obstacles = [(4, 5)]
    options = dict(n_samples=100, k_nearest=5) if planner is PRM else {}
    result = planner.plan(start, goal, [0, 9, 0, 9], obstacles, collides, max_iter=500, **options)
    assert result.success
    path = result.path
    np.testing.assert_array_equal(path[[0, -1]], [start, goal])
    assert np.all((0 <= path) & (path <= 9))
    assert not any(collides(a, b, obstacles) for a, b in zip(path, path[1:]))
    np.testing.assert_allclose(
        result.total_cost, np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    )


@pytest.mark.parametrize(
    "goal_y, obstacle", [(4, (4, 5)), (6, (4, 5)), (5, (1, 5))], ids=["right", "left", "blocked"]
)
def test_hybrid_a_star(goal_y, obstacle):
    """Check signed turns around a grid obstacle and a blocked first step."""
    start, goal = [0, 5, 0], [8, goal_y, 0]
    boundary = [0, 8, 4, 6]
    obstacles = [obstacle]
    steering, wheelbase = 0.5, 2.5
    events = []
    result = HybridAStar.plan(
        start,
        goal,
        boundary,
        obstacles,
        collides,
        step_size=1.0,
        steering_angles=[-steering, 0, steering],
        wheelbase=wheelbase,
        callback=events.append,
    )
    assert [event.result for event in events if event.phase == "complete"] == [result]
    path = result.path
    if obstacle == (1, 5):
        assert not result.success and path.shape == (0, 3)
        return

    assert result.success and result.total_cost == len(path) - 1
    np.testing.assert_allclose(path[0], start)
    np.testing.assert_allclose(path[-1][:2], goal[:2], atol=0.5)
    x, y, heading = np.asarray(path).T
    assert np.all((boundary[0] <= x) & (x <= boundary[1]))
    assert np.all((boundary[2] <= y) & (y <= boundary[3]))
    assert not any(collides(a[:2], b[:2], obstacles) for a, b in zip(path, path[1:]))

    # Returned headings are signed. Each one-metre step turns by tan(steer) / wheelbase.
    assert np.any((goal_y - start[1]) * heading > 0)
    assert np.all(np.abs(np.diff(heading)) <= np.tan(steering) / wheelbase + 1e-12)


def test_mcts_selects_the_better_branch_within_budget(monkeypatch):
    rng = random.Random(42)
    monkeypatch.setattr(random, "random", rng.random)
    monkeypatch.setattr(random, "choice", rng.choice)
    moves = {"root": ["left", "right"], "left": ["loss"], "right": ["win"]}
    rewards = {"win": 1.0, "loss": -1.0}
    planner = MCTS(
        terminal_fn=rewards.__contains__,
        expand_fn=moves.__getitem__,
        reward_fn=rewards.__getitem__,
        simulate_fn=lambda state: state if state in rewards else moves[state][0],
    )

    path, root = planner.plan(start="root", max_try=32)
    assert path == ["root", "right"]
    assert root.visits == 32
    assert {child.state for child in root.children} == {"left", "right"}
    assert sum(child.visits for child in root.children) == root.visits
