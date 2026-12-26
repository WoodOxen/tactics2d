<div class="page-path">Python API <span>/</span> tactics2d.routing</div>

# Route planning

Use `Router.plan()` to find a sequence of lanes between two points on a map.
Choose a road user to check lane access, turns and lane changes along the way.

## Route by road user {#route-by-road-user}

Run this example from the Tactics2D repository root. It compares a car and a
pedestrian crossing the same junction. Both positions are local `(x, y)`
coordinates in metres.

```python
from tactics2d.map.parser import NetXMLParser
from tactics2d.routing import Router

map_ = NetXMLParser().parse("tests/cases/NetXMLSamples/lefthand.net.xml")
start, goal = (98.4, 45), (150, 101.6)
route = Router(participant="car").plan(map_, start, goal)
walk = Router(participant="pedestrian").plan(map_, start, goal)

print("car", len(route.lane_ids))
print("pedestrian", len(walk.lane_ids))
```

<div class="output-caption">Output</div>

```text
car 4
pedestrian 0
```

The car crosses the junction on four lanes. This network has no lanes open to
pedestrians. See the [SUMO](map.md#sumo) and [OpenDRIVE](map.md#opendrive)
examples to trace a route back to its source map.

Set `participant` to `car`, `bus`, `emergency`, `bicycle` or `pedestrian` to
filter both endpoint matches and the route. The default `participant=None`
keeps all lanes available and still checks lane markings.

## Read the route {#route-result}

Check `route.is_empty` before using the path. With a road user specified, the
router returns an empty route if either endpoint has no eligible lane within
20 metres or if the matched lanes have no permitted connection.

- `route.lane_ids` lists the lanes in travel order. Each entry in `route.segments`
  records how the route entered that lane and the cost of doing so.
- `route.path` joins the lane centerlines. It can extend beyond the input points.
- `route.total_cost` sums the transition costs. The default `cost_mode="distance"`
  charges the length of each lane entered after the first. Use `cost_mode="time"`
  to compare travel times or `include_neighbors=False` to exclude lane changes.

## Check lane access {#lane-access}

Continue with the car route above. The distance `s` starts at the beginning
of the current lane and increases in the direction of travel, in metres.

```python
from tactics2d.map.query import SemanticMapQuery

query = SemanticMapQuery(map_)
lane_id = route.start_lane_id
successors = query.get_passable_successors(lane_id, "car")
left = query.get_passable_neighbors(lane_id, "left", "car", s=15.0)

print("access", query.can_pass(lane_id, "car", s=15.0))
print("successors", len(successors))
print("left", len(left))
```

<div class="output-caption">Output</div>

```text
access True
successors 2
left 1
```

The car can enter either of two successors. At 15 metres it can also change
to one lane on the left. To check a specific neighbor, pass `participant` and
`target_lane_id` to `query.get_lane_change_permission()`.

- **At a position**, `can_pass(..., s=15.0)` checks access there. A lane change
  also checks the target lane and the marking at the crossing.
- **For a whole lane**, omit `s`. Routing requires access throughout the lane
  and checks every known marking segment on the side being crossed.

`can_pass()` checks Lanelet2 `participant:*` tags first, followed by OSM access
tags, OpenDRIVE access segments, `Lane.inferred_participants` and the lane
subtype. If only the subtype remains to decide access, a missing subtype
allows passage and an unrecognized one requires explicit permission.

## Follow connected lanes {#reference-path}

`query.get_reference_path(lane_id, route.lane_ids, participant="car")`
joins successive centerlines up to the first forbidden or disconnected
transition. A lane change needs a separate maneuver. If the starting lane
itself is forbidden, the method returns `None`.

To use the planned route for prediction, pass the lane sequence by vehicle
ID to [LimSim via `route_map`](behavior.md#vehicle-lane-access).

::: tactics2d.routing
    options:
        heading_level: 2
        toc_label: Routing API
        members_order: [__all__, source]
        separate_signature: true
