<div class="page-path">Python API <span>/</span> tactics2d.routing</div>

# Route planning

Use [`Router`](#tactics2d.routing.Router){#route-by-road-user} to find a lane sequence between two positions on a [map](map.md). Specify a road user to check [lane access](map.md#tactics2d.map.query.SemanticMapQuery.can_pass){#lane-access}.

[Plan a route on a WOMD map](../tutorial/routing.ipynb) · [Lane access in InterSim and LimSim](behavior.md#vehicle-lane-access)

## Recover a route from a recording {#recorded-routes}

```python
from tactics2d.routing import extract_all_lane_sequences

routes = extract_all_lane_sequences(participants, map_, reference_frame)
```

The function selects the visit
to a lane that contains the takeover timestamp in milliseconds. On A → B → A → C,
taking over during the second visit to A returns A → C. The dwell threshold counts
observations across the entire visit, including those before takeover. An unmatched
takeover position or a visit below the threshold retains the full filtered sequence.

The route extraction functions remain available through `tactics2d.dataset_parser`
and `tactics2d.dataset_parser.route_extractor`.

## Plan several routes on one map {#batch-routing}

For repeated queries, pass an iterable of `(start, goal)` pairs in metres to
`Router.plan_many`. Each result corresponds to one input pair in order. A failed
match or an unreachable goal leaves an empty `Route` in that position. An empty
iterable returns `[]` without building a graph.

```python
from tactics2d.routing import Router

router = Router(participant="car")
requests = [((0.5, 1.0), (1.0, 49.0)), ((1.0, 49.0), (0.5, 1.0))]
routes = router.plan_many(map_, requests)
for route in routes:
    if not route.is_empty:
        print(route.lane_ids, route.total_cost)
```

Each nonempty batch builds one routing graph. A* also reuses its heuristic once
a pair of endpoints matches. Keep the map, access rules, router settings and
any data read by custom cost or heuristic callbacks fixed throughout the batch.
Start a new call after changing them. Neither `plan` nor `plan_many` retains a
routing graph across calls.

::: tactics2d.routing
    options: {toc_label: Routing API}
