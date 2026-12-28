# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for search algorithms."""

import random

import numpy as np
import pytest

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


@pytest.fixture
def grid_map_fixture():
    """Generate a deterministic weighted grid and restore caller RNG state."""
    state = np.random.get_state()
    try:
        grid, start, goal = GridMapGenerator((7, 9), 1, 5, 0.1, random_seed=42).generate()
    finally:
        np.random.set_state(state)
    return grid, start[::-1], goal[::-1], [0, grid.shape[1], 0, grid.shape[0]], 1.0


def euclidean_heuristic(a, b):
    """Euclidean distance heuristic for A* and D*."""
    return np.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def create_grid_collision_checker(obstacles):
    """Create a collision checking function for grid obstacles.

    Args:
        obstacles: List of (x, y) obstacle cell centers

    Returns:
        function: collide_fn(p1, p2, obstacles) that returns True if line segment
                  from p1 to p2 intersects any obstacle unit square.
    """

    def collide_fn(p1, p2, obstacles):
        # p1, p2: (x, y) coordinates
        # obstacles: list of (x, y) obstacle cell centers
        # Each obstacle is a unit square centered at (ox, oy) with side length 1
        # Use axis-aligned bounding box intersection test
        # Parameterize segment: p1 + t*(p2-p1), t in [0,1]
        x1, y1 = p1
        x2, y2 = p2
        dx = x2 - x1
        dy = y2 - y1

        for ox, oy in obstacles:
            # Obstacle square bounds
            ox_min = ox - 0.5
            ox_max = ox + 0.5
            oy_min = oy - 0.5
            oy_max = oy + 0.5

            # Check if segment intersects AABB using slab method
            # Compute t for x and y slabs
            if abs(dx) < 1e-9:
                # Segment vertical, check if x within obstacle x range
                if not (ox_min <= x1 <= ox_max):
                    continue
                tx_min = -np.inf
                tx_max = np.inf
            else:
                tx1 = (ox_min - x1) / dx
                tx2 = (ox_max - x1) / dx
                tx_min = min(tx1, tx2)
                tx_max = max(tx1, tx2)

            if abs(dy) < 1e-9:
                # Segment horizontal, check if y within obstacle y range
                if not (oy_min <= y1 <= oy_max):
                    continue
                ty_min = -np.inf
                ty_max = np.inf
            else:
                ty1 = (oy_min - y1) / dy
                ty2 = (oy_max - y1) / dy
                ty_min = min(ty1, ty2)
                ty_max = max(ty1, ty2)

            # Intersection of intervals
            t_min = max(tx_min, ty_min, 0.0)
            t_max = min(tx_max, ty_max, 1.0)

            if t_min <= t_max:
                return True  # collision
        return False  # no collision

    return collide_fn


@pytest.mark.search
@pytest.mark.parametrize("connectivity", [4, 8])
@pytest.mark.parametrize("planner", [Dijkstra, AStar, DStar])
def test_grid_search(grid_map_fixture, connectivity, planner):
    """Check grid paths in world coordinates with either neighborhood."""
    grid_map, start, goal, boundary, resolution = grid_map_fixture
    graph = grid_to_csr(grid_map, obstacle_value=np.inf, connectivity=connectivity)
    options = {} if planner is Dijkstra else {"heuristic_fn": euclidean_heuristic}
    result = planner.plan(start, goal, boundary, graph, grid_resolution=resolution, **options)
    if not result.success:
        assert result.path.shape == (0, 2)
        assert np.isinf(result.total_cost)
        return
    path = result.path
    np.testing.assert_allclose(path[[0, -1]], [start, goal])
    assert np.all(path >= (boundary[0], boundary[2]))
    assert np.all(path < (boundary[1], boundary[3]))


@pytest.mark.search
@pytest.mark.parametrize("connectivity", [4, 8])
@pytest.mark.parametrize("seed", [12, 42, 126, 501])
def test_search_algorithms_consistency(seed, connectivity):
    """Compare graph costs even when multiple optimal paths exist."""
    rng = np.random.default_rng(seed)
    grid = rng.integers(1, 6, size=(5, 9)).astype(float)
    grid[rng.random(grid.shape) < 0.15] = np.inf
    grid[0, 0] = grid[-1, -1] = 1.0
    start, goal, bounds, resolution = (0, 0), (8, 4), (0, 9, 0, 5), 1.0
    graph = grid_to_csr(grid, obstacle_value=np.inf, connectivity=connectivity)
    args = start, goal, bounds, graph
    reference = Dijkstra.plan(*args, resolution)
    for planner in (AStar, DStar):
        result = planner.plan(*args, euclidean_heuristic, resolution)
        assert result.success == reference.success
        np.testing.assert_allclose(result.total_cost, reference.total_cost, atol=1e-9)
        if result.success:
            np.testing.assert_allclose(result.path[[0, -1]], [start, goal])
            indices = np.ravel_multi_index(result.path[:, ::-1].astype(int).T, grid.shape)
            weights = graph[indices[:-1], indices[1:]]
            np.testing.assert_allclose(weights.sum(), result.total_cost)


@pytest.mark.search
@pytest.mark.parametrize("planner", [RRT, RRTStar, RRTConnect, PRM])
def test_sampling_search(planner, monkeypatch):
    """Plan a detour around a blocked cell and verify every edge."""
    monkeypatch.setattr(np.random, "uniform", np.random.RandomState(42).uniform)
    start, goal = [0, 5], [8, 5]
    obstacles = [(4, 5)]
    collide = create_grid_collision_checker(obstacles)
    options = dict(n_samples=100, k_nearest=5) if planner is PRM else {}
    result = planner.plan(start, goal, [0, 9, 0, 9], obstacles, collide, max_iter=500, **options)
    assert result.success
    path = result.path
    np.testing.assert_array_equal(path[[0, -1]], [start, goal])
    assert np.all((0 <= path) & (path <= 9))
    assert not any(collide(a, b, obstacles) for a, b in zip(path, path[1:]))
    np.testing.assert_allclose(
        result.total_cost, np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    )


@pytest.mark.search
@pytest.mark.parametrize(
    "goal_y, obstacle", [(4, (4, 5)), (6, (4, 5)), (5, (1, 5))], ids=["right", "left", "blocked"]
)
def test_hybrid_a_star(goal_y, obstacle):
    """Check signed turns around a grid obstacle and a blocked first step."""
    start, goal = [0, 5, 0], [8, goal_y, 0]
    boundary = [0, 8, 4, 6]
    obstacles = [obstacle]
    collides = create_grid_collision_checker(obstacles)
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


@pytest.mark.search
def test_mcts_search(grid_map_fixture):
    """Test MCTS algorithm on a grid map."""
    grid_map, start, goal, boundary, grid_resolution = grid_map_fixture
    height, width = grid_map.shape

    # Convert continuous start/goal to discrete grid indices
    # start and goal are [x, y] where x=col, y=row
    start_col, start_row = int(round(start[0])), int(round(start[1]))
    goal_col, goal_row = int(round(goal[0])), int(round(goal[1]))
    # Ensure within bounds
    start_col = max(0, min(start_col, width - 1))
    start_row = max(0, min(start_row, height - 1))
    goal_col = max(0, min(goal_col, width - 1))
    goal_row = max(0, min(goal_row, height - 1))

    # Define state as (row, col) tuple
    start_state = (start_row, start_col)
    goal_state = (goal_row, goal_col)

    # Helper function to check if state is within bounds
    def in_bounds(state):
        row, col = state
        return 0 <= row < height and 0 <= col < width

    # Terminal function: reached goal state
    def terminal_fn(state):
        return state == goal_state

    # Expand function: four cardinal directions
    def expand_fn(state):
        row, col = state
        candidates = []
        # Up, down, left, right
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            new_state = (row + dr, col + dc)
            if in_bounds(new_state):
                # Optional: check obstacle (grid_map[row, col] == np.inf)
                # For simplicity, ignore obstacles in this test
                candidates.append(new_state)
        return candidates

    # Reward function: negative Manhattan distance to goal
    def reward_fn(state):
        row, col = state
        gr, gc = goal_state
        distance = abs(row - gr) + abs(col - gc)
        # Negative reward proportional to distance
        return -float(distance)

    # Simulation function: random walk until terminal or max steps
    def simulate_fn(state):
        max_steps = 20
        current = state
        steps = 0
        while not terminal_fn(current) and steps < max_steps:
            candidates = expand_fn(current)
            if candidates:
                current = random.choice(candidates)
            else:
                break
            steps += 1
        return current

    # Initialize MCTS with the functions
    mcts = MCTS(
        terminal_fn=terminal_fn,
        expand_fn=expand_fn,
        reward_fn=reward_fn,
        simulate_fn=simulate_fn,
        exploration_weight=1.0,
    )

    # Plan from start state with limited iterations
    max_try = 100  # Small number for fast testing
    path, root = mcts.plan(start=start_state, max_try=max_try)

    # Basic validation
    assert isinstance(path, list)
    # Root should be a node with visits > 0
    assert root.visits > 0
    # total_reward could be negative (since reward is negative distance)

    # If path is found, check basic properties
    if path:
        assert len(path) > 0
        # First state should be start
        assert path[0] == start_state
        # All states should be within bounds
        for state in path:
            assert in_bounds(state)
        # Last state should be goal or at least closer to goal?
        # MCTS may not reach goal within limited iterations, so no strict check
    # Additional check: root should have children after planning
    assert len(root.children) > 0
    # At least one child should have been visited
    visited_children = [child for child in root.children if child.visits > 0]
    assert len(visited_children) > 0
