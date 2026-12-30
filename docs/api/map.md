<div class="page-path">Python API <span>/</span> tactics2d.map</div>

# Maps and lanes

Call `parse()` on the [OSM](#tactics2d.map.parser.OSMParser){#imported-geometry}, [SUMO](#tactics2d.map.parser.NetXMLParser){#routing-on-sumo-networks} or [OpenDRIVE](#tactics2d.map.parser.XODRParser){#routing-on-opendrive-networks} parser to load a map.
To build a network, import road generators from [tactics2d.map.generator](#tactics2d.map.generator).
Use [lane centerlines](#tactics2d.map.element.Lane.centerline){#lane-centerlines} and connections for [routing](routing.md).

`Map.match_lane()` breaks exact score ties in lane insertion order, after
applying the candidate filter and route preference. A Lanelet2 lane's explicit
speed takes precedence over the first valid linked speed rule in document order.
The parser accepts references in either direction and stores the limit in m/s.

Stop signs can use an `(x, y)` pair in metres or a Shapely `Point` for their position.
`SemanticMapQuery.get_stop_targets()` returns a `Point` for route projection and leaves the original position unchanged.

`Lane.get_width()` averages [paired boundary distances](geometry.md) in metres and
returns the caller's default if either side is missing or has zero length.
`XodrWriter.reference_line_points(lane)` samples the left boundary because the writer
places one lane to the right of each road reference line. The width polynomial uses
20 paired samples, with a constant 3.5 m width when the right boundary is missing.
[`XodrWriter.build()`](#tactics2d.map.writer.XodrWriter.build) requires a left boundary. Each supplied side must be finite
and at least 1 µm long. An unusable side raises `ValueError` with the lane ID.
A centerline alone does not determine the reference line for this export.

Use [`DraftMap.copy()`](#tactics2d.map.DraftMap.copy) to edit a road layout independently. The copy keeps element IDs, named interfaces and their aliases, and builds its spatial index on the first spatial query.

[Road interfaces](#tactics2d.map.generator.road_segment.interface) · [Lane pairing at intersections](#tactics2d.map.generator.road_segment.intersection.movement.pair_movement_lanes) · [Visualize a map and its traffic](../tutorial/dataset_visualization.ipynb)

When a lane opens or closes, `RoadTransition.build_on_reference()` can take exact
boundary points and a heading in radians at the narrow end. If the taper overlaps
there and the usual fits fail, it keeps the through lane aligned and restores
the taper width one sample from the tip. The same cross-section checks still apply.

## Lanelet2 repairs

For self-intersecting lanes, inspect the changes from [repair_lanelet_map](#tactics2d.map.repair_lanelet_map)
before exporting the returned map. Extra areas retain their `source_lane_id`.

## Extract a local map

<!-- --8<-- [start:extract] -->
```python
from shapely.geometry import box
from tactics2d.map.extraction import validate_map

local, external = map_.extract(region=box(0, -5, 80, 5), mode="select", topology_depth=1)
warnings = validate_map(local)
```
<!-- --8<-- [end:extract] -->

Coordinates stay in map metres. The two results are an independent map and a record of
excluded lane links. [`select`](#tactics2d.map.element.Map.extract) keeps whole features, including centerline-only lanes.
The selected map carries connector access inherited from removed endpoints. OSM turn
restrictions require all their members. SUMO movements require the full internal path
from entry through the specified via lane to the exit.

Use `mode="clip"` with zero extra hops for a contiguous cut. Cutting through a lane
requires both side boundaries. Use `select` for a centerline-only lane. A stop applies only when its
projection lies on the retained section. Partial cuts across segmented rules, changing
stop assignments or ambiguous geometry raise `ValueError`. A lateral link needs a shared
segment. On consecutive lanes of the same SUMO edge a lateral offset up to 1 cm is
allowed where the sides overlap lengthwise. Point contact is insufficient.

If a retained Lanelet2 rule requires a road line outside the clip, use `select` to
keep the whole rule. A clipped marking alone does not pull in incomplete rules for other roads.

For repeated queries on an unchanged map, pass `index=MapIndex(map_)` to
[`MapFilter.extract`](#tactics2d.map.extraction.MapFilter.extract) and reuse that index. Both classes live in `tactics2d.map.extraction`.
Rebuild the index after editing the map. The map's own spatial queries reflect calls to
`Lane.set_centerline()` on lanes without an outline.
An optional `time_range=(start, stop)` limits signal history to a half-open interval in ms.
Inspect `Junction.custom_tags["unresolved_lane_links"]` for unresolved OpenDRIVE lane pairs.

::: tactics2d.map.extraction
    options: {toc_label: Map extraction API}

::: tactics2d.map
    options: {toc_label: Map API}

::: tactics2d.map.element
    options: {toc_label: Map elements}

::: tactics2d.map.query
    options: {toc_label: Map queries}

::: tactics2d.map.parser
    options: {toc_label: Parsers}

::: tactics2d.map.writer.XodrWriter
    options: {show_root_full_path: false, members: [build, reference_line_points]}

::: tactics2d.map.converter
    options: {toc_label: Format conversion}

::: tactics2d.map.generator
    options: {toc_label: Road generation}

## Road sections and intersections

Measure distances in metres along the outward road reference and headings in counterclockwise radians.
`road_station(line, width, distance, cache)` takes the **half-width** and returns the approach strip,
the right-to-left cross section and the retained strip. Share a mutable cache within one layout search.

Ramps and roundabout connectors use `build_lane_with_markings` to allocate IDs in
left marking, right marking, lane order. Each generator chooses the markings and
connection geometry. Ring arcs continue to allocate their outer boundary first.

<!-- --8<-- [start:members] -->
::: tactics2d.map.generator.road_surface
    options: {heading_level: 3, show_root_full_path: false, members: [sample_interface_frame, road_cross_section, road_station, plan_region_surface, bridge_region_turns]}

::: tactics2d.map.generator.road_segment.interface
    options: {heading_level: 3, show_root_full_path: false, members: [fit_road_approach, iter_approach_segments, build_region_interfaces]}

::: tactics2d.map.generator.road_segment.lane_geometry
    options: {heading_level: 3, show_root_full_path: false, members: [pin_lane_centerline, pinned_lane_boundaries, lane_polygons]}

::: tactics2d.map.generator.road_segment.elements
    options: {heading_level: 3, show_root_full_path: false, members: [build_lane_with_markings, build_lane_with_virtual_boundaries, build_parallel_lanes]}

::: tactics2d.map.generator.road_segment.boundary
    options: {heading_level: 3, show_root_full_path: false, members: [build_road_boundaries, build_road_boundaries_with_controls]}
<!-- --8<-- [end:members] -->

### Choosing an intersection layout

`Intersection.classified_movements(arms)` maps each directed arm pair to its `turn` and lane
`pairs`. Slots run left to right in the direction of travel. Use `Intersection.plan(arms)`
for just the pairs and `Intersection.build(center, arms, movements=...)` for a `DraftMap`.

`Intersection.build_on_references` can choose a different position on each arm.
For arms with equal incoming and outgoing counts and no turn pockets,
`try_build_intersection_on_references` tries all arms together at 0%, 25%, 50%, 75% and 100%
of their individual station ranges. It returns `(draft, attempts)`, with `draft=None` on exhaustion.
Reuse `previous_attempts` only when the station budget changes. An exact match skips a failed layout.

::: tactics2d.map.generator.road_segment.intersection.layout
    options: {heading_level: 3, show_root_full_path: false, members: [try_build_intersection_on_references]}

::: tactics2d.map.generator.road_segment.intersection.movement
    options: {heading_level: 3, show_root_full_path: false, members: [pair_movement_lanes]}

`iter_connector_templates` tries a circular fillet followed by a Bezier curve. Each
`ConnectorSurface` has valid lane geometry. Check `curvature_excess` and pavement coverage
before accepting a candidate. The iterator can yield no candidates.

For continuous recovery, `search_connector_geometry` accepts either `surface_error`
for one centerline of shape `(N, 2)` or `batch_surface_error` for `(B, N, 2)` coordinates
in metres. Return one scalar or a vector of shape `(B,)` in candidate order.
The optimizer scores only new candidates for the current turn. It checks the selected
curve again at the original and fine sample spacings before accepting it.

::: tactics2d.map.generator.road_segment.intersection.connector
    options: {heading_level: 3, show_root_full_path: false, members: [ConnectorSurface, iter_connector_templates, search_connector_geometry]}

### Joining lane paths on shared pavement

Pass the original pavement polygon to the movement solvers. They apply the 2 cm allowance
through `movement_pavement` and allow up to 0.01 m² of lane area outside that boundary.

1. Pass `plan_region_movements` a plan per `(from_arm, to_arm)` with `pairs`, `min_radius_m`
   and optional `guide_groups`. It tries direct connections first. Each result key
   `(from_arm, to_arm, incoming_slot, outgoing_slot)` identifies a checked piece
   `(lane, (left_marking, right_marking))`. Use `build_region_movement_geometries` for arrays
   from individual movement records, or `build_intersection_in_region` for a complete draft.
2. Each guide group contains travel-oriented sections and slot sequences. For **k** intermediate
   sections, supply exactly **k + 2** indices per sequence, including both endpoints.
   `guided_movement_geometries` returns center, left and right arrays by endpoint slot pair.
   A wrong sequence length or an invalid join raises `ValueError`.
3. Give `assemble_lane_paths` paths of the form `(prefix, states, pieces)` with one piece per
   consecutive state pair. Every predecessor and successor at a shared state must have matching
   centerline endpoints within **1 mm on each axis**. A count or gap error raises `ValueError`
   before IDs or links change. The draft takes ownership of the supplied lanes and markings,
   applies prefixes in place and exposes only the outer interfaces. Give each piece to one path only.

::: tactics2d.map.generator.road_segment.intersection.surface
    options: {heading_level: 3, show_root_full_path: false, members: [movement_pavement, plan_region_movements, guided_movement_geometries, build_movement_lane, assemble_lane_paths, build_region_movement_geometries, build_intersection_in_region, IntersectionMovementError]}
