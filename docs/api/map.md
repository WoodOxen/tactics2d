<div class="page-path">Python API <span>/</span> tactics2d.map</div>

# Maps and lanes

Call `parse()` on the [OSM](#tactics2d.map.parser.OSMParser){#imported-geometry}, [SUMO](#tactics2d.map.parser.NetXMLParser){#routing-on-sumo-networks} or [OpenDRIVE](#tactics2d.map.parser.XODRParser){#routing-on-opendrive-networks} parser to load a map.
To build a network, import road generators from [tactics2d.map.generator](#tactics2d.map.generator).
Use [lane centerlines](#tactics2d.map.element.Lane.centerline){#lane-centerlines} and connections for [routing](routing.md).

- Lanelet2 speeds use m/s. An explicit lane limit takes precedence over the first valid linked rule in document order.
- Stop positions accept XY pairs in metres or Shapely points. [get_stop_targets](#tactics2d.map.query.SemanticMapQuery.get_stop_targets) returns points for route projection.
- [OpenDRIVE export](#tactics2d.map.writer.XodrWriter.build) requires a left boundary even for a lane with a centerline.
- To edit a layout independently while keeping its named interfaces, use [DraftMap.copy](#tactics2d.map.DraftMap.copy).

[Road interfaces](#tactics2d.map.generator.road_segment.interface) · [Lane pairing at intersections](#tactics2d.map.generator.road_segment.intersection.movement.pair_movement_lanes) · [Visualize a map and its traffic](../tutorial/dataset_visualization.ipynb)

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

Use [select](#tactics2d.map.Map.extract) for centerline-only lanes or Lanelet2 rules that depend on markings outside the region.
OSM turn restrictions need all their members. SUMO movements need the full internal path through the via lane.
Inspect `external` for removed links and `Junction.custom_tags["unresolved_lane_links"]` for unresolved OpenDRIVE pairs.

Use `clip` with `topology_depth=0` for contiguous cuts. A cut lane needs both boundaries.
Stops apply only where their projection is retained. Lateral neighbors must share a segment.
Adjacent lanes on the same SUMO edge allow a lateral offset of up to 1 cm where they overlap lengthwise.

Reuse a `MapIndex` across [MapFilter.extract](#tactics2d.map.extraction.MapFilter.extract) calls until the source map changes.
Signal history uses a half-open interval of absolute milliseconds.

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
Pass the road **half-width** to `road_station`. Cross sections run right to left.
Use `RoadTransition.build_on_reference` to pin boundary points and heading at the narrow end of a taper.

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

Use `Intersection.plan` for lane pairs, `classified_movements` for turn classes as well, and `build` for a draft.
Number slots left to right in the direction of travel.

For independent stations on each arm, use `Intersection.build_on_references`.
The synchronized search below requires equal incoming and outgoing lane counts on each arm and no turn pockets.

::: tactics2d.map.generator.road_segment.intersection.layout
    options: {heading_level: 3, show_root_full_path: false, members: [try_build_intersection_on_references]}

::: tactics2d.map.generator.road_segment.intersection.movement
    options: {heading_level: 3, show_root_full_path: false, members: [pair_movement_lanes]}

Check `curvature_excess` and pavement coverage before accepting a connector template.
For continuous search, provide either `surface_error` for one centerline or `batch_surface_error`
returning one score per candidate in input order.

::: tactics2d.map.generator.road_segment.intersection.connector
    options: {heading_level: 3, show_root_full_path: false, members: [ConnectorSurface, iter_connector_templates, search_connector_geometry]}

### Joining lane paths on shared pavement

Pass the original pavement polygon to the movement solvers. They apply the 2 cm allowance
through `movement_pavement` and allow up to 0.01 m² of lane area outside that boundary.

1. Choose `plan_region_movements` for lane pieces, `build_region_movement_geometries` for arrays or `build_intersection_in_region` for a draft.
2. With **k** intermediate guide sections, include both endpoint slots for **k + 2** indices per sequence.
3. At a shared state, match centerline endpoints within **1 mm per axis**. `assemble_lane_paths` takes ownership of lanes and markings and prefixes their IDs in place. Use each piece once.

::: tactics2d.map.generator.road_segment.intersection.surface
    options: {heading_level: 3, show_root_full_path: false, members: [movement_pavement, plan_region_movements, guided_movement_geometries, build_movement_lane, assemble_lane_paths, build_region_movement_geometries, build_intersection_in_region, IntersectionMovementError]}
