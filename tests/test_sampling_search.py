# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Test sampling budgets, structures and search events."""

import numpy as np
import pytest

from tactics2d.search import PRM, RRT, Roadmap, RRTConnect, RRTStar, SearchEvent, SearchTree

pytestmark = pytest.mark.search


@pytest.fixture(autouse=True)
def sampling_seed(monkeypatch):
    generator = np.random.RandomState(42)
    monkeypatch.setattr(np.random, "uniform", generator.uniform)
    return generator


@pytest.mark.parametrize("planner", [RRT, RRTStar, RRTConnect, PRM])
def test_sampling_blocked(planner):
    events = []
    calls = []

    def collision(a, b, obstacles):
        calls.append((tuple(a), tuple(b)))
        return True

    options = dict(n_samples=4) if planner is PRM else {}
    result = planner.plan(
        [0, 0], [1, 1], [0, 2, 0, 2], None, collision, max_iter=3, callback=events.append, **options
    )
    assert result.status == ("no_path" if planner is PRM else "iteration_limit")
    assert result.path.shape == (0, 2)
    assert np.isinf(result.total_cost)
    assert [event.phase for event in events].count("complete") == 1
    assert events[-1].result is result
    if planner is PRM:
        assert result.structure.edges == []
        assert len(calls) == 15
    else:
        assert len(calls) == events[-1].iteration == 3
        assert len(events) == 1


@pytest.mark.parametrize("planner", [RRT, RRTStar])
def test_sampling_partial_path(planner):
    result = planner.plan([0, 0], [20, 20], [0, 20, 0, 20], None, lambda *_: False, 1.0, 1)
    assert result.status == "iteration_limit"
    assert result.path.shape == (0, 2)
    assert result.partial_path.shape == (2, 2)
    np.testing.assert_allclose(result.partial_path[-1], result.structure.nodes[-1][:2])
    np.testing.assert_allclose(np.linalg.norm(result.partial_path[-1]), 1.0)


@pytest.mark.parametrize("planner", [RRT, RRTStar, RRTConnect])
def test_sampling_tree_events(planner):
    events = []
    args = ([0, 0], [1, 1], [0, 2, 0, 2], None, lambda *_: False, 4.0, 8)
    options = (3.0,) if planner is RRTStar else ()
    result = planner.plan(*args, *options, events.append)
    assert result.success
    assert all(isinstance(event, SearchEvent) for event in events)
    assert [event.phase for event in events] == ["expanding", "complete"]
    first, last = events
    assert first.iteration == last.iteration == 1
    assert first.result is None and last.result is result
    np.testing.assert_allclose(
        first.snapshot["random_point"], np.random.RandomState(42).uniform(0, 2, 2)
    )
    if planner is RRTConnect:
        a, b = result.structure
        assert isinstance(a, SearchTree) and isinstance(b, SearchTree)
        assert a.nodes == first.snapshot["tree_a"]
        assert b.nodes == first.snapshot["tree_b"]
        assert first.snapshot["extending_tree"] == "a"
        assert last.snapshot["to_nearest_node"] == (1, 1)
    else:
        assert isinstance(result.structure, SearchTree)
        assert len(first.snapshot["tree"]) == 2
        assert last.snapshot["tree"] == result.structure.nodes
        assert len(result.structure.nodes) == 3
        if planner is RRTStar:
            assert last.snapshot["node_costs"] == [node[3] for node in result.structure.nodes]


@pytest.mark.parametrize(("seed", "radius"), [(312, 1.0), (110, 1.1)])
def test_rrt_star_radius_boundary_preserves_collision_order(seed, radius, sampling_seed):
    sampling_seed.seed(seed)
    checks = {}

    def collision(a, b, obstacles):
        checks.setdefault(tuple(b), []).append(tuple(a))
        return False

    result = RRTStar.plan(
        [0, 0],
        [11, 6],
        [0, 12, 0, 12],
        None,
        collision,
        extension_step=radius,
        max_iter=45,
        radius=radius,
    )
    assert result.status == "iteration_limit"
    nodes = result.structure.nodes
    for i, (x, y, _, _) in enumerate(nodes[1:], 1):
        neighbors = [
            (nx, ny) for nx, ny, _, _ in nodes[:i] if (nx - x) ** 2 + (ny - y) ** 2 <= radius**2
        ]
        # After the nearest-edge check, parent selection and rewiring visit the same nodes.
        assert checks[x, y][1:] == neighbors * 2


def test_sampling_connect_alternates_and_checks_bridge():
    calls, events = [], []

    def collision(a, b, obstacles):
        calls.append((tuple(a), tuple(b)))
        return len(calls) == 2

    result = RRTConnect.plan([0, 0], [8, 8], [0, 8, 0, 8], None, collision, 1, 2, events.append)
    assert result.success
    assert [event.snapshot["extending_tree"] for event in events] == ["a", "b", "b"]
    np.testing.assert_allclose(result.path, [[0, 0], calls[0][1], calls[2][1], [8, 8]])
    assert calls[-1] == (calls[2][1], calls[0][1])


@pytest.mark.parametrize("radius", [None, 2.5])
def test_prm_callback_parity(radius, sampling_seed):
    events = []
    args = ([0, 0], [9, 9], [0, 10, 0, 10], None, lambda *_: False, 300, 10, radius, 2000)
    state = sampling_seed.get_state()
    direct = PRM.plan(*args)
    sampling_seed.set_state(state)
    traced = PRM.plan(*args, events.append)
    assert direct.success and traced.success
    assert isinstance(traced.structure, Roadmap)
    assert traced.structure == direct.structure
    assert traced.structure.nodes[:2] == [[0, 0], [9, 9]]
    np.testing.assert_array_equal(traced.path, direct.path)
    assert {event.phase for event in events} == {"sampling", "connecting", "searching", "complete"}
    assert events[0].snapshot["n_nodes"] == 3
    assert events[-1].result is traced
    assert all(event.result is None for event in events[:-1])


def test_prm_zero_weight_and_budget():
    args = ([0, 0], [0, 0], [0, 1, 0, 1], None, lambda *_: False, 2, 3)
    result = PRM.plan(*args, max_iter=1)
    assert result.status == "iteration_limit"
    assert np.isinf(result.total_cost)
    assert result.path.shape == (0, 2)
    reached = PRM.plan(*args, max_iter=2)
    assert reached.success
    assert reached.total_cost == 0.0
    np.testing.assert_array_equal(reached.path, [[0, 0], [0, 0]])
