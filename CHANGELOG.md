````markdown
# Change Log

## [Unreleased]

### Added

- Read single-track step results by name with `SingleTrackStep` and `DriftStep`.
  Existing three- and five-value unpacking and physical control names still work.
- Extract routes from recordings via `tactics2d.routing`. Both dataset parser
  import paths remain supported.
- Sample paired lines with `geometry.polyline.interpolate_centerline` and
  `sample_line_distances`. OpenDRIVE exports use `XodrWriter.reference_line_points`
  for the left boundary and fit lane widths from paired distances.
- Build lanes with two independently styled markings using
  `map.generator.road_segment.elements.build_lane_with_markings`.
- Share steering limits and reachability checks through `SingleTrackModelBase`.
  Existing motion model constructors and methods keep their signatures.
- Measure signed turns, batch curvature magnitudes and local line headings in `geometry.polyline`.
- Build parallel lanes and lane polygons from ordered boundaries in `map.generator.road_segment`.

- Plan a batch of start and goal pairs with `Router.plan_many(map_, requests)`. The batch
  shares one graph on an unchanged map and returns one `Route` per request in input order.

- Build and load quality-screened CitySim windows with `CitySimCatalog`. Reproduce
  versioned map repairs and check passenger connections with optional SUMO tools.
  Set `--sumo-bin` to select an installation and `--timeout` to bound each process.
- Read renumbered 10 Hz CitySim recordings, downsample raw 30 Hz tracks on their
  original clock and preview calibrated GPS tracks on a sibling OpenDRIVE map.
- Compute left normals for equally sampled polylines with `polyline.left_normals_batch()`.
- Build standalone traffic scenarios with typed participant IDs, disjoint time windows,
  local maps and annotations. Export to `.tactics` or `.pt` and audit manifests across batches.
- Extract local maps with `Map.extract()` and sample a single trajectory with `Trajectory.resample()`.
- Use a saved scenario for behavior prediction, closed-loop rollout, recorded traffic replay
  or ego vehicle tracking in `ScenarioEnv`.

- Infer missing Lanelet2 connections and neighbors from geometry with `Map.build_lane_topology()`.
- Parse directed SUMO and OpenDRIVE lane links, turns, markings and access rules.
  Use `Router(participant=...)` to restrict endpoint matching and routing to eligible lanes.
- Supply a travel-oriented XY `LineString` with `Lane(centerline=...)` or `lane.set_centerline()`.
  Existing centerline tags are still read at construction and when loading older maps.
- Set an optional sample count in `ParamPoly3.get_curve()` to match OpenDRIVE road stations.
- Report the rollout time window, completed simulation steps and termination reason across behavior models.
- Let InterSim and LimSim respect vehicle lane access during matching, path selection, and prediction with `respect_lane_access=True`.
- Add `DraftMap.copy()` to edit elements and named interfaces in isolation.

- Expose `pin_lane_centerline` for adjusting lane ends while preserving shared boundaries.

- Expose construction of a lane and its two virtual boundary roadlines with consecutive IDs.

- Expose direct and reversed polyline endpoint pairing distances for orientation and validation.

- Expose signed interior-vertex curvatures with segment lengths for road offsets and clearance constraints.

- Expose `road_cross_section` for measuring road interfaces against a shared pavement.

- Expose `fit_road_approach` to fit a named interface directly to its road-side endpoint.

- Add `iter_approach_segments` to sample several clipped tails at one projected interface.

- Expose `remove_repeated_vertices` for the metre-scale point filtering used on road and connector curves.

- Expose `build_region_interfaces` for region junctions with directional arm sections.

- Expose selected pre-smoothing controls for whole-road boundary repairs and travel-oriented lane geometry for direct or guided intersection movements.

- Add `Intersection.classified_movements` and synchronized reference station trials with reuse of failed layouts.
- Expose `road_station` for cached approach cuts and `iter_connector_templates` for circular fillet and Bezier candidates.
- Plan checked lane pieces with `plan_region_movements`, fit routes through intermediate sections with
  `guided_movement_geometries` and transfer the pieces to a shared draft with `assemble_lane_paths`.

- Map connection inspection can check directed centerline gaps before measuring boundaries.

- Add `SurfaceIndex` for local buffered polygon coverage and `project_route_progress` for bounded arc-length projection without jumping across route loops.

- Allow a positive `half_window_m` in `sample_interface_frame`, preserving the default 0.125 m tangent window.

- Add bounded road-transition phase search and lane attachment to named interfaces.
- Add `DraftMap` for composing generated roads through named lane interfaces before committing them to a `Map`.
- Add map-level lane geometry and connection inspection reports.
- Add vectorized single and batch Bezier evaluation with matching native and NumPy implementations.
- Add physical lane-slot, boundary, approach-fitting, and lane-trimming operations for `DraftMap` interfaces.
- Add shared polyline normals and pointwise offsets for road-boundary generation.

### Changed

- Build states directly from typed trajectory observations. Reuse a single
  recording index for repeated DLP windows while keeping returned states independent.
- Run the full module CI suite in two groups and collect coverage only on the
  Ubuntu jobs that upload it.
- Load display backends and route extraction on demand. Headless runs can use
  `NullBackend` without importing Web, graphical or dataset integrations.
- Report unusable OpenDRIVE lane boundaries with a lane-specific `ValueError`.
  The single right-side lane requires a left boundary and still defaults to
  3.5 m when the right boundary is absent.
- Reduce work in trajectory state construction, position-only polyline resampling and
  intersection connector checks. Preserve candidate order and the 0.01 m² pavement tolerance.

- Migrate the eight spatial planners to `SearchResult` and a single `SearchEvent` callback.
  Read `result.path`, `result.total_cost` and `result.structure` in place of planner-specific
  return tuples. Preserve planner-specific physical inputs and the Router and MCTS interfaces.
- Return unpackable `TrajectoryParseResult(participants, time_range)` objects from all nine
  trajectory parsers. Use `time_range` in place of DriveInsightD's `stamp_range`. Empty selections
  have bounds `(inf, -inf)`. Batch trajectory assembly in AV2, CitySim, INTERACTION and LevelX.
- Share graph traversal and tree expansion, vectorize grid and routing graph construction,
  index lane endpoints with a KD-tree and batch geometry within each intersection trial.
- Use DLP source tokens for participant and trajectory IDs and retain static obstacle lifetimes.
  NGSIM time filters and returned intervals now use milliseconds, matching state timestamps.

- Batch spatial updates with `Map.batch_load()` and reuse geometry during OSM, OpenDRIVE,
  SUMO, GIS and Argoverse 2 imports.
- Read WOMD scenarios on demand and reuse long boundary indexes within each map.
  Read and project NuPlan polygon data only for missing lane boundaries.
- Share pose indexing, prediction writes and trajectory export between SMART and InterSim.
- Reuse SMART map geometry and encoder features within a rollout when the encoder inputs are unchanged.
- Filter InterSim relevance candidates in batches and check ego collisions in linear time.
- Reuse LimSim obstacle safety prefixes and decision transitions while preserving search order.
- Batch BITS raster line sampling and prepare inputs one inference micro-batch at a time.
- Unified the BITS, InterSim, LimSim, and SMART rollout APIs, streamlined their model-specific data preparation, and updated the behavior tutorials to share common helpers.
- Improved behavior-model fidelity and rollout efficiency while keeping CPU smoke coverage for checkpoint-backed integrations.
- Use physical left-to-right intersection slots for both ends of a turn.
  Explicit lane-use indices keep their physical meaning under left-hand traffic.
- Release through slots on approaches with at least three lanes when the
  corresponding turn is absent.
- Preserve interior bends when pinning retained-road repair endpoints, instead of overwriting simplified bend vertices; keep existing curvature and displacement limits.
- Check retained-road repair curvature over the complete local candidate, independent of the discarded prefix length.
- Reuse approach strips and end sections across related shared-surface layouts. Reuse a failed single-connector search when its inputs match and pavement changes are disjoint from all its previous surface queries.
- Retain all polygonal area when corner surfaces contain zero-area boolean remnants, and clamp retained-road endpoint roundoff within 1e-8 m while rejecting true overflow.
- Reject connector pavement overflow early only when an exact disjoint-area witness exceeds the existing tolerance; retain full overlay for ambiguous cases and optimization scores.
- Reuse connector geometry within junction layout searches, prioritize failed movements without changing lane IDs, and warm-start continuous connector searches with full surface revalidation.
- Use SciPy for B-spline and cubic spline interpolation; remove their unused native implementations.
- Standardize curve evaluators on a keyword-only total sample count with included endpoints.
- Standardize vehicle-path planners on `get_all_paths()` and path `sample()` methods; remove the former singular and curve-line method names.
- Pass contiguous NumPy arrays through the native Bezier binding and batch connector simplicity checks with Shapely.

- Make road, transition, fork/merge, ramp, intersection, and roundabout generators return `DraftMap` from explicit point-and-heading inputs.
- Consolidate `LaneAdapter` and `JunctionApproach` into the `RoadTransition` generator for endpoint and reference-guided transitions; remove the unused `build_between()` forwarding API.
- Configure transition direction only on `RoadTransition`; remove unused per-build direction and centerline-marking overrides.
- Replace the duplicate one-way and two-way generators with one `Road` API; a zero backward-lane count selects one-way construction.
- Organize intersection, roundabout, ramp, and branch generation by construction stage; share arm placement and station search across junction generators, and keep sampled-polyline operations in `geometry` and curve evaluation in `interpolator`.
- Replace the former road-port result model with named `DraftMap` interfaces throughout the generators.
- Align generator operation names around `build`, `plan`, `search`, `sample`, `classify`, and `validate`; update callers without retaining the former aliases.
- Infer roundabout lane count from its arms and let `DraftMap.include()` own ID namespacing; remove overwritten lane-count, radius, and ID-offset arguments from generator APIs.
- Separate lane construction from local candidate selection and final map validation; generate taper, hourglass, and centerline alternatives before returning a `DraftMap`.

### Fixed

- Restore LimSim imports and replay from a Python 3.9 source checkout. Keep
  rollout metadata keyword-only and preserve model-specific positional arguments.
- Accept both coordinate pairs and Shapely points for stop signs when projecting
  stop targets onto a LimSim route.
- Allow road transitions to open or close a lane at a fixed narrow endpoint
  without overlapping the taper boundaries or moving the through lane.
- Accept the first state of a verified vehicle and reject infeasible transitions
  without altering the trajectory.
- Respect signed curvature rates and nonzero initial curvature in `Spiral.get_curve`
  and OpenDRIVE spiral segments.
- Draw LiDAR returns at their map positions in Matplotlib, including in exported PNG files.
- Restore linked Lanelet2 speed limits and their mandatory flags on readback.
- Resolve exact map matching ties in lane insertion order and trim a recorded
  route to the visit containing the takeover frame when a lane repeats.
- Report inactivity and map departure as scenario events in parking and racing.
  Reset the stationary pose history and release sensor bindings between episodes.
- Keep supplied cyclist and pedestrian dimensions and motion limits when
  filling missing attributes from templates.
- Show recorded playback progress in the browser alongside dataset previews. Respect pauses
  during sensor generation, finish empty dataset loops and report invalid playback rates.

- Stream CitySim time bounds so default previews can find the first valid
  frame without collecting the entire recording's timestamps and GPS positions.
- Filter CitySim vehicle IDs and time windows during CSV scanning to reduce
  memory use for small selections from large recordings.
- Read fractional CitySim GPS coordinates after long runs of missing positions
  when parsing tracks and building quality catalogs.
- Sort CitySim observations by vehicle and timestamp, reject duplicate samples,
  convert mph to m/s precisely and start previews at the first available frame.
- Report unsuccessful RRT and RRT* searches with an empty main path and retain their explored
  branch in `partial_path`. Preserve fractional XY coordinates when converting grid paths.
- Use the planned arc lengths for road transition headings to avoid invalid projections on
  repeated reference vertices.
- Keep static obstacles visible throughout their declared lifetime in DLP previews and scenario
  replay. Preserve requested agent IDs across batch predictions.
- Refresh spatial queries after editing a centerline-only lane. Avoid attaching incomplete
  Lanelet2 rules to unrelated roads during clipping.
- Preserve exact NGSIM time and ID filters. Reject fractional vehicle IDs instead of truncating them.
- Preserve lane access, stop positions, OSM restrictions, centerlines and local topology during
  extraction. Report unresolved OpenDRIVE connections and missing source boundary references.
- Keep sparse trajectory timing, fixed role iterators and fractional sampling periods consistent
  across windows. Read large manifests and render polygon holes in previews.
- Treat missing nuPlan speed limits as unknown and reject unsupported floating-point values
  consistently in both sample formats.
- Keep INTERACTION pedestrian IDs reproducible for repeated reads and handle empty LevelX
  selections. Render string and integer participant IDs together in the bird's-eye camera.
- Preserve participant type labels passed to constructors and keep the generic
  `other` camera marker when no specific label is available.
- Preserve scenario map bounds on reload and remove SUMO turns when a local map
  loses any required internal lane or directed connection.
- Restore cyclist footprints and pedestrian radii from saved scenario dimensions.
- Include unregistered lanes containing the region of interest and remove lateral links
  when clipping eliminates the shared lane boundary.
- Keep derived speed separate from explicit speed measurements when reading or resampling states.
- Preserve local junction movements, signal references and empty array dimensions in standalone
  scenarios. Restrict dynamic signals to the original recording interval.

- Fix discrete control in `ParkingEnv` so actions 0 through 4 match its `Discrete(5)` space.
- Detect when a vehicle leaves the combined lane surface. In `RacingEnv`, report
  `OFF_LANE` and avoid counting a full lap while the car still touches its current tile.
- Restore Argoverse 2 lane links and directional markings on shared boundaries (#209).
- Project OSM bounds in the same frame as nodes and keep NuPlan preview geometry in local coordinates.
- Preserve distinct map element IDs in spatial queries for shared geometry and reloaded maps.
  Include lanes without an outline in pose matching and clear junctions on map reset.
- Isolate WOMD record offsets across different shards with identical names, sizes and timestamps.
- Skip participants missing a state at the requested frame in BEV camera and LiDAR updates (#216).
  Both sensors use `is_active(None)` to check for a current state when no timestamp is supplied.
- Hold the web preview camera at the followed participant's last recorded pose during gaps.
  Automatic vehicle selection counts only observations in the preview window.
- Stop SMART when an explicitly controlled agent lacks a complete prediction for the next interval.
- Preserve predicted headings and caller trajectories during BITS and LimSim replay. Report missing controlled predictions instead of extrapolating them.
- Include recorded background vehicles in LimSim planning without interpolating across long gaps. Ignore conflicts between background vehicles when scoring candidate plans.
- Render the executed InterSim ego path in the behavior tutorial, including when no other vehicle is relevant.
- Preserve the declared participant type during initialization so buses and emergency vehicles keep their access class.
- Report buried corner interfaces as recoverable exposure failures with geometry replay inputs.

- Preserve travel direction and lane slots across intermediate intersection guides; use guided recovery after a direct connector fails.

- Require one slot per guide section plus both endpoints. Check each predecessor and successor
  for centerline gaps over 1 mm on either axis before applying ID prefixes or connecting lanes.

- Apply the final lane-containment tolerance during interface clipping so centerlines are reconstructed before an invalid approach can reach map validation.

- Apply intersection arm lane-use declarations when planning movement lane pairs.
- Preserve physical interface cross-sections for lane slots without connector movements and reselect centerlines after interface clipping changes lane boundaries.
- Allow BEV camera rendering of documented string map-element IDs without integer coercion.
- Construct forward hairpin intersection movements with bundle-width-aware reference radii while retaining pavement, curvature, and lane-surface validation.
- Scale close-endpoint hairpin search envelopes by turn radius instead of rejecting them with a chord-only compactness bound.
- Split hairpin direction changes from outgoing splits and incoming merges so offset bundle lanes retain the required radius.
- Refit junction approaches whose full-width inside boundary would fold around a sub-width reference radius.

- Allow intersection geometry to consume an explicit movement plan, preserving authorized turns and lane pairs when socket headings change without weakening connector validation.

- Add a tangent-fillet candidate for otherwise infeasible polynomial junction connectors, retaining curvature, pavement containment, and lane-validity checks.
- Validate transition lane boundaries before returning them; refit the reference when an inside offset folds while preserving endpoint cross-sections.
- Preserve explicit curved-road port positions during acute-angle intersection planning; an unchanged socket radius must not move a fixed interface onto a different radial ray.

## [0.1.9] - 2026-09-24

### Added

- Added BITS, SMART, InterSim, and LimSim behavior models with shared rollout interfaces, training and inference utilities, tests, and tutorials.
- Added a structured road-segment generation framework covering intersections, ramps, fork/merge sections, roundabouts, and asymmetric junction approaches, with configurable lane-marking rules.
- Added native SUMO `.net.xml` parsing, standalone OSM/OpenDRIVE/SUMO writers, and bidirectional conversion between SUMO, OpenDRIVE, and Lanelet2 map formats.
- Added lane-level routing with topology construction and configurable costs, plus Dijkstra, A*, D*, Hybrid A*, MCTS, PRM, and RRT-family search algorithms.
- Added the DriveInsightD parser and expanded NuPlan and WOMD support with route extraction, official-shard compatibility, richer map semantics, and dataset tutorials.
- Added `ControllerBase`, `PIDController`, and `IDMController` with aligned controller interfaces.
- Added a unified display system with Matplotlib, Pygame, and browser backends, including live previews and broad dataset visualization support.

### Changed

- Split `tactics2d.math` into the public `tactics2d.geometry` and `tactics2d.interpolator` packages, with updated curve APIs and expanded C++ acceleration.
- Refactored display and sensor APIs around reusable renderers and dictionary-based frontend data, replacing the legacy scenario-display path.
- Refactored map conversion around the shared `Map` representation and public writers, folded connection data into `Junction`, and moved routing costs behind `CostBuilder` without changing preset names.
- Improved simulation performance and single-track vehicle-model fidelity, while updating LimSim's MCTS decision process to use chained receding-horizon searches.
- Replaced TensorFlow with `tfrecord` for WOMD parsing and added protobuf 3.x/4.x compatibility.

### Fixed

- Fixed map parsing and round-trip conversion issues involving curved-road geometry, junctions, lane widths, speed units, U-turns, and missing map bounds.
- Fixed CitySim rendering, WOMD edge cases, NuPlan map parsing, and routing parameter forwarding.
- Fixed protobuf dependency vulnerabilities and hardened XML parsing with `defusedxml`.

## [0.1.8] - 2025-05-22

### Added

- Add NGSIM data parser.
- Add CitySim data parser.
- Add Carla sensor base class.
- Add pure pursuit controller class.
- Add tutorial for pure pursuit controller in racing environment.
- Add Chinese README documentation.
- Add data analysis for LevelX datasets (highD, inD, rounD, exiD, uniD) and CitySim.

### Changed

- Improve performance of LevelX datasets processing using polars (10x faster).
- Move `test` directory to `tests` in root directory.
- Improve map rendering speed.
- Improve performance of Bezier and B-spline interpolators with C++ implementation.
- Change interface of `tactics2d.map.parser.OSMParser` and `tactics2d.map.parser.XODRParser`.

### Fixed

- Fix `type_node is None` bug.
- Fix bugs in `test_b_spline.py`.
- Fix pygame window unresponsiveness when events are not handled.

## [0.1.7] - 2024-05-22

### Added

- Add tutorial for training an agent in parking lot environment.

### Changed

- Change tag trigger from `pull_request` to `workflow_dispatch` in `tactics2d/.github/workflows/tag_on_PR.yml`.
- Adjust configurations in parking environment.
- Improve point generation process in Dubins and Reeds-Shepp interpolators.

### Fixed

- Fix lane parsing error in `tactics2d/map/parser/parse_xodr.py`.
- Remove "height" tag when parsing OSM map with Lanelet2 tag style in `tactics2d/map/parser/parse_osm.py`.
- Fix checking condition of NoAction scenario event detection.

### Removed

- Remove `action_mask.py`, `rs_planner.py`, and `train_parking_agent.py` files from tutorial folder.

## [0.1.6] - 2024-04-01

The first release of the project.
````
