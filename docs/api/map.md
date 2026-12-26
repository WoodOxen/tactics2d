<div class="page-path">Python API <span>/</span> tactics2d.map</div>

# Maps and lanes

Use `tactics2d.map` to read a road network and inspect lane geometry.
Use `Router` to plan a route. Run the examples from the Tactics2D repository root.

## SUMO routing <span id="routing-on-sumo-networks"></span> {#sumo}

Load a left-hand traffic network and route a car through a junction. Both endpoints use local coordinates in metres.

```python
from tactics2d.map.parser import NetXMLParser
from tactics2d.routing import Router

map_ = NetXMLParser().parse("tests/cases/NetXMLSamples/lefthand.net.xml")
route = Router(participant="car").plan(map_, (98.4, 45), (150, 101.6))
print([map_.lanes[i].custom_tags["sumo_id"] for i in route.lane_ids])
```

<div class="output-caption">Output</div>

```text
['SC_1', ':C_3_0', ':C_20_0', 'CE_1']
```

The two IDs starting with `:` are internal junction lanes.
`NetXMLParser` follows each `connection` through its internal `via` lanes.
Missing or skipped internal lanes, including those for U-turns marked
`dir="T"`, leave the movement disconnected.

When a network has a connection table, geometry-based gap closing preserves
the declared movements and dead ends. On regular edges, adjacent lane indices
determine neighbors, with left and right relative to travel in both traffic systems.
Internal lanes follow the specified junction movement without inferred lane changes.

The parser maps SUMO `passenger` to `car` and recognizes `bus`, `emergency`,
`bicycle`, and `pedestrian`. Explicit `allow` and `disallow` lists determine
lane access, with the lane subtype as fallback. Restrictions on a connection
apply to that movement only. `changeLeft` and `changeRight` apply when leaving
the source lane. Omit `participant` to inspect the full topology.

## OpenDRIVE routing <span id="routing-on-opendrive-networks"></span> {#opendrive}

Plan a route through a four-way stop. Check whether a car can travel on the starting lane 5 metres from its entrance. Coordinates are in metres.

```python
from tactics2d.map.parser import XODRParser
from tactics2d.map.query import SemanticMapQuery
from tactics2d.routing import Router

map_ = XODRParser().parse("tests/cases/XodrSamples/FourWayStop.xodr")
route = Router(participant="car").plan(map_, (-35.56, -4.97), (41.78, -5.02))
print([map_.lanes[i].custom_tags["xodr_road_id"] for i in route.lane_ids])
query = SemanticMapQuery(map_)
print(query.can_pass(route.start_lane_id, "car", s=5.0))
```

<div class="output-caption">Output</div>

```text
['0', '24', '1']
True
```

The route follows roads `0`, `24` and `1`. The parser orients lane centerlines
and left and right boundaries using the road's traffic rule and the lane's
`direction`. Two-way lanes have two directed representations. The router
considers both directions when matching endpoints. Lane links, road contacts
and junction `laneLink` records determine successors. Geometric gap closing
does not add movements to imported OpenDRIVE lanes.

The parser reads both the older `access` restriction attribute and the
OpenDRIVE 1.8 child `restriction` elements. `passengerCar` maps to `car`.
The other supported classes are `bus`, `emergency`, `bicycle` and `pedestrian`.
Each new `sOffset` replaces the previous rules. For a marking, `increase`
and `decrease` refer to signed lane IDs. `none` prohibits crossing in either
direction, even on a broken line. Local queries measure distance from the
start of the directed lane. [Routing](routing.md) requires access throughout
the lane and checks all segments of the crossed marking.

## Lane centerlines

Use `lane.centerline()` for routing, projection and drawing. It returns a Shapely
`LineString` in travel order, or `None` when neither a supplied line nor two
usable boundaries are available. Read `lane.explicit_centerline` to distinguish a
supplied line from one computed on demand.

```python
from shapely.geometry import LineString
from tactics2d.map.element import Lane

lane = Lane(
    "A",
    left_side=LineString([(0, 2), (10, 2)]),
    right_side=LineString([(0, 0), (10, 0)]),
    centerline=LineString([(0, 1), (4, 1.2), (10, 1)]),
)
print(lane.centerline().coords[1])
lane.set_centerline(None)
inferred = lane.centerline(sample_spacing_m=0.5)
print(len(inferred.coords))
```

<div class="output-caption">Output</div>

```text
(4.0, 1.2)
21
```

Supply a nonempty XY line in metres, in the same frame as the boundaries.
Explicit lines retain their samples for every spacing. For inferred lines,
the default maximum boundary interval is 10 m with at least ten samples.
Passing `None` for the spacing uses exactly ten. Replacing a boundary or calling
`set_centerline()` invalidates the relevant samples. When transforming a lane,
apply the same transform to its explicit line.

Legacy `custom_tags["centerline"]` coordinates are accepted at construction.
Use `set_centerline(line)` for later edits. Parsers store explicit geometry
directly on the lane. SUMO export retains its own sampling rules for lanes
without an explicit line.

## Imported geometry

- `OSMParser` projects nodes in batches. Without a configured projection and GPS
  origin, it measures local coordinates from the first non-deleted node.
  Declared bounds use the same projection and origin as the nodes.
  Lanelet2 boundaries follow the lane's travel direction, which can differ from
  the order of the original way.
- `XODRParser` keeps reference-line samples and curvature together in road order.
  Boundary cleanup preserves section endpoints, including short connectors.
- `NetXMLParser` preserves supplied junction shapes and uses lane boundary
  endpoints to estimate missing ones.
- `GISParser` reads line features in file and part order. It assumes NGSIM
  coordinates in feet, converts XY to metres, and discards Z.

::: tactics2d.map
    options:
        heading_level: 2
        toc_label: Map API

### Batch updates

Use `with map_.batch_load():` around a sequence of `add_*` calls to build node
points and update map bounds in batches. Element IDs and lookups are available
immediately. Spatial queries and boundary reads include the latest additions.
Leaving the outermost block applies any remaining updates, including additions
made before an exception.

::: tactics2d.map.element
    options:
        heading_level: 2
        toc_label: Map elements
        members: [Node, RoadLine, Lane, Area, Regulatory, Map]

::: tactics2d.map.parser
    options:
        heading_level: 2
        toc_label: Parsers

::: tactics2d.map.converter
    options:
        heading_level: 2
        toc_label: Format conversion

::: tactics2d.map.generator
    options:
        heading_level: 2
        toc_label: Road generation
