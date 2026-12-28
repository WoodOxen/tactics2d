<div class="page-path">Python API <span>/</span> tactics2d.search</div>

# Path search

Find paths on a graph or grid, or sample collision-free paths in continuous space.

[Graph search](../tutorial/graph_search_demo.ipynb) · [Sampling-based planning](../tutorial/sampling_search_demo.ipynb)

## Migrating spatial searches

Dijkstra, A*, D*, Hybrid A*, RRT, RRT*, RRT-Connect and PRM return a
`SearchResult`. Use `result.success` to decide whether to follow `result.path`.
The other statuses, `no_path` and `iteration_limit`, have an empty path and
infinite `total_cost`. A partial RRT or RRT* path is available separately as
`partial_path`. It may contain only the start.

```python
import numpy as np
from tactics2d.search import Dijkstra, grid_to_csr

graph = grid_to_csr(np.ones((2, 3)))
events = []
result = Dijkstra.plan_graph(0, 5, graph, callback=events.append)
if result.success:
    print(result.path.tolist(), result.total_cost)
assert events[-1].result is result
```

| Call | `path` as a NumPy array | `structure` |
| --- | --- | --- |
| Dijkstra or A* `plan_graph` | Node indices, shape `(n,)` | `None` |
| Dijkstra, A* or D* `plan` | World XY, shape `(n, 2)` | `None` |
| Hybrid A* | XY and heading in radians, shape `(n, 3)` | `None` |
| RRT or RRT* | XY, shape `(n, 2)` | One `SearchTree` |
| RRT-Connect | XY, shape `(n, 2)` | Start and goal trees, in that order |
| PRM | XY, shape `(n, 2)` | `Roadmap` with `nodes` and weighted `edges` |

Graph and grid costs sum edge weights. Continuous planners report travelled
metres. Grid paths preserve fractional world coordinates. Use `grid_resolution`
for cell size, `step_size` for a Hybrid A* motion step, `extension_step` for
a tree extension, `radius` for RRT* rewiring and `connection_radius` for PRM.
For PRM, `n_samples` controls sampling and `max_iter` limits graph search.

Replace positional progress arguments or dictionary callbacks with
`callback(event)`. Read the `SearchEvent` fields `phase`, `iteration` (within
that phase) and `snapshot` (planner-specific state). A single final
`complete` event carries the returned object in `result`, including on failure.
Collision and heuristic functions keep their original signatures.
`Router.plan` still returns a `Route`. MCTS keeps its decision interface.

Use `result.total_cost` for the length of the returned RRT* path. A tree node's
stored cost is the planner's estimate when it was last connected. Rewiring
an ancestor can leave its descendants' stored costs out of date.

::: tactics2d.search
    options: {toc_label: Search API}
