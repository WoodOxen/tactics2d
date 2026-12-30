# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for the generic topology-graph search interfaces."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from tactics2d.search import AStar, Dijkstra, DStar, SearchEvent, SearchResult, grid_to_csr

_graph_planners = pytest.mark.parametrize(
    "planner, options",
    [
        pytest.param(Dijkstra, {}, id="dijkstra"),
        pytest.param(AStar, {"heuristic_fn": lambda *_: 0.0}, id="a-star"),
    ],
)


def _build_graph() -> csr_matrix:
    matrix = np.zeros((4, 4), dtype=float)
    matrix[0, 1] = 1.0
    matrix[1, 3] = 1.0
    matrix[0, 2] = 2.0
    matrix[2, 3] = 1.0
    return csr_matrix(matrix)


@_graph_planners
@pytest.mark.parametrize("index_type", [np.int32, np.int64])
def test_directed_shortest_path(planner, options, index_type):
    graph = _build_graph()
    graph.indices = graph.indices.astype(index_type)
    graph.indptr = graph.indptr.astype(index_type)

    result = planner.plan_graph(0, 3, graph, **options)
    np.testing.assert_array_equal(result.path, [0, 1, 3])
    assert result.total_cost == 2.0

    reverse = planner.plan_graph(3, 0, graph.T, **options)
    np.testing.assert_array_equal(reverse.path, [3, 1, 0])
    assert planner.plan_graph(0, 3, graph.T, **options).status == "no_path"


def test_dijkstra_breaks_equal_cost_ties_by_node_id():
    # Both 0-1-3-5 and 0-4-5 cost four. The heap settles node 3 before 4.
    graph = csr_matrix(
        [
            [0, 1, 2, 0, 2, 0],
            [0, 0, 2, 1, 0, 0],
            [0, 0, 0, 2, 1, 0],
            [0, 0, 0, 0, 1, 2],
            [0, 0, 0, 0, 0, 2],
            [0, 0, 0, 0, 0, 0],
        ],
        dtype=float,
    )
    expected = [0, 1, 3, 5]
    events = []
    observed = Dijkstra.plan_graph(0, 5, graph, callback=events.append)
    for result in (observed, Dijkstra.plan_graph(0, 5, graph)):
        assert isinstance(result, SearchResult)
        assert result.success and result.total_cost == 4
        np.testing.assert_array_equal(result.path, expected)
    assert all(isinstance(event, SearchEvent) for event in events)
    assert [event.snapshot["current_idx"] for event in events[:-1]] == list(range(6))
    assert events[0].snapshot["closed_indices"] == [0]
    assert [event.result for event in events if event.phase == "complete"] == [observed]


@_graph_planners
@pytest.mark.parametrize(
    "start, target, budget, status",
    [(0, 3, 3, "iteration_limit"), (3, 0, 100000, "no_path"), (3, 3, 0, "success")],
)
def test_graph_search_completion(planner, options, start, target, budget, status):
    graph = _build_graph()
    events = []
    result = planner.plan_graph(
        start, target, graph, max_iter=budget, callback=events.append, **options
    )
    assert result.status == status
    assert events[-1].result is result and events[-1].iteration <= budget
    assert sum(event.phase == "complete" for event in events) == 1
    if start == target:
        np.testing.assert_array_equal(result.path, [start])
        assert result.total_cost == 0
    else:
        assert result.path.shape == (0,) and np.isinf(result.total_cost)
        assert planner.plan_graph(start, target, graph, max_iter=budget, **options).status == status


def test_graph_preserves_zero_and_duplicate_edge_semantics():
    graph = csr_matrix(([1.0, 0.0, 1.0, 1.0], ([0, 0, 1, 2], [1, 2, 3, 3])), shape=(4, 4))
    np.testing.assert_array_equal(Dijkstra.plan_graph(0, 3, graph).path, [0, 1, 3])
    # Reading an entry in noncanonical CSR sums repeated columns.
    graph = csr_matrix(([2.0, 1.0, 2.0, 1.0], [1, 1, 2, 2], [0, 3, 4, 4]), shape=(3, 3))
    assert Dijkstra.plan_graph(0, 1, graph).total_cost == 3
    assert graph.nnz == 4


@pytest.mark.parametrize("planner", [Dijkstra, AStar, DStar])
def test_decimal_resolution_preserves_last_grid_cell(planner):
    options = {} if planner is Dijkstra else {"heuristic_fn": lambda *_: 0.0}
    graph = grid_to_csr(np.ones((3, 3)))
    result = planner.plan(
        (0, 0), (0.2, 0.2), (0, 0.3, 0, 0.3), graph, grid_resolution=0.1, **options
    )
    assert result.success
    np.testing.assert_allclose(result.path[[0, -1]], [[0, 0], [0.2, 0.2]])
    assert result.total_cost == 4.0


@pytest.mark.parametrize("planner", [Dijkstra, AStar, DStar])
def test_fractional_grid_and_disconnected_cells(planner):
    options = {} if planner is Dijkstra else {"heuristic_fn": lambda *_: 0.0}
    graph = grid_to_csr(np.array([[1.0, 3.0, 1.0, np.nan, 2.0]]))
    events = []

    def plan(target):
        return planner.plan(
            (0.25, -0.75),
            (target, -0.75),
            (0.25, 2.75, -0.75, -0.25),
            graph,
            grid_resolution=0.5,
            callback=events.append,
            **options,
        )

    result = plan(1.25)
    np.testing.assert_array_equal(result.path, [[0.25, -0.75], [0.75, -0.75], [1.25, -0.75]])
    assert result.total_cost == 4.0
    assert events[-1].result is result
    assert ("rhs" if planner is DStar else "g_score") in events[0].snapshot
    assert plan(2.25).status == "no_path"
    with pytest.raises(ValueError, match="outside boundary"):
        plan(3.0)


@pytest.mark.parametrize("shape", [(1, 1), (1, 5), (5, 1), (4, 7)])
@pytest.mark.parametrize("connectivity", [4, 8])
def test_grid_to_csr_matches_pairwise_costs(shape, connectivity):
    rng = np.random.default_rng(42)
    grid = rng.choice([None, 0.0, 1.0, 2.0, -1.0, np.nan, np.inf], size=shape)
    weights = grid.astype(float)
    expected = np.zeros((grid.size, grid.size))
    for a, first in np.ndenumerate(weights):
        for b, second in np.ndenumerate(weights):
            if not np.isfinite(first + second) or -1.0 in (first, second):
                continue
            dy, dx = abs(a[0] - b[0]), abs(a[1] - b[1])
            if dy + dx == 1 or (connectivity == 8 and dx == dy == 1):
                expected[np.ravel_multi_index(a, shape), np.ravel_multi_index(b, shape)] = (
                    (first + second) / 2 * (1.7 if dx and dy else 1)
                )
    graph = grid_to_csr(
        grid, obstacle_value=-1, connectivity=connectivity, diagonal_cost_multiplier=1.7
    )
    np.testing.assert_array_equal(graph.toarray(), expected)
    assert graph.has_canonical_format


@pytest.mark.parametrize(
    "grid, sentinel, indptr, indices, data",
    [
        (np.array([[-1, 0, 0, 1]]), -1, [0, 0, 1, 3, 4], [2, 1, 3, 2], [0, 0, 0.5, 0.5]),
        (np.array([[1.0, 3.0, "wall"]], dtype=object), "wall", [0, 1, 2, 2], [1, 0], [2, 2]),
    ],
    ids=["integer-with-zero-edges", "object-before-conversion"],
)
def test_grid_masks_obstacle_sentinels(grid, sentinel, indptr, indices, data):
    original = grid.copy()
    graph = grid_to_csr(grid, obstacle_value=sentinel)
    # Check storage directly so a stored zero is distinguishable from a missing edge.
    assert graph.shape == (grid.size, grid.size)
    np.testing.assert_array_equal(graph.indptr, indptr)
    np.testing.assert_array_equal(graph.indices, indices)
    np.testing.assert_array_equal(graph.data, data)
    np.testing.assert_array_equal(grid, original)


def test_dstar_does_not_report_an_unsettled_detour_as_optimal():
    graph = grid_to_csr(np.array([[6, 6, 1], [2, 4, 4], [6, 3, 1]]))
    args = ([0, 0], [2, 2], [0, 3, 0, 3], graph, lambda *_: 0.0, 1)
    # At pop 8 the route via the top row costs 14.5. The queued cell
    # below the start still offers a route costing 8.5 + 4 = 12.5.
    assert DStar.plan(*args, max_iter=8).status == "iteration_limit"
    result = DStar.plan(*args)
    assert result.success and result.total_cost == pytest.approx(12.5)


def test_dstar_preserves_equal_key_expansion_order_and_budget():
    graph = grid_to_csr(np.ones((3, 3)))
    args = ([0, 0], [2, 2], [0, 3, 0, 3], graph, lambda *_: 0.0, 1)
    events = []
    limited = DStar.plan(*args, max_iter=7, callback=events.append)
    assert limited.status == "iteration_limit"
    assert [event.snapshot["current_idx"] for event in events[:-1]] == [8, 5, 7, 2, 4, 4, 6]
    assert events[-1].iteration == 7 and events[-1].result is limited
    result = DStar.plan(*args, max_iter=8)
    np.testing.assert_array_equal(result.path, [[0, 0], [1, 0], [2, 0], [2, 1], [2, 2]])
    assert result.total_cost == 4.0
