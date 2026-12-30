# Change Log

<!-- --8<-- [start:recent] -->

## [Unreleased]

### Added

- Build standalone traffic clips with `ScenarioBuilder`, `Map.extract()` and `Trajectory.resample()`. Export non-overlapping windows to `.tactics` or `.pt` and audit batch manifests. A `Scenario` can also contain just a map.
- Use saved scenarios for prediction, closed-loop rollout, replay or ego tracking in `ScenarioEnv`. Stream or record synchronized browser views with `FrontendRenderer.iter_scenario_frames()`.
- LevelX trajectories retain source labels and measured dimensions. `LevelXParser.parse_recording()` reads recording metadata and map calibration. highD positions, headings, velocities and accelerations use the map axes. Measured states retain `source_vy` and `source_ay`.
- Read CitySim on the original 30 Hz clock or a renumbered 10 Hz clock. Preview calibrated GPS tracks on OpenDRIVE maps and load quality-screened windows with `CitySimCatalog`. Optional tools reproduce versioned map repairs and check passenger connections with SUMO.
- Load SWIFTraj vehicle tracks and build local reference maps. Measured positions are now the default. Use `SWIFTrajParser(smooth=True)` for causal filtering.
- Read nuScenes with `NuScenesParser` and `NuScenesMapParser`. Offline scenario export preserves microsecond observations, instance IDs and gaps.
- Import directed lane links, turns and access rules from SUMO and OpenDRIVE. Supply travel-oriented centerlines with `Lane(centerline=...)` or `lane.set_centerline()` and infer missing Lanelet2 links with `Map.build_lane_topology()`. Repair recoverable boundaries on an export copy with `repair_lanelet_map()`.
- Restrict routes by lane access with `Router(participant=...)` or enable `respect_lane_access=True` in InterSim and LimSim. `Router.plan_many()` reuses one graph and returns routes in request order.
- Compose roads and junctions through named `DraftMap` interfaces. Fit approaches, guide turns through intermediate sections, style lane boundaries independently and inspect lane geometry and connectivity before committing a map.
- Compute centerlines from paired boundaries, curvature, normals and offsets with `geometry.polyline`. Evaluate Bézier curves in batches. Check pavement coverage with `SurfaceIndex` and track progress on looping routes with `project_route_progress()`.

### Changed

- The scenario tutorial now covers parsing through replay with runnable examples. Parser, scenario and replay usage notes are available in the Python API and through `help()`.
- Controllers return `VehicleControl(steering, acceleration)`. Pass it to `model.step(state, control)` and read `.next_state` and `.control`. Pass drift wheel speeds by keyword. Use `leading_state` for car following. PID rejects conflicting or invalid targets before updating either channel.
- `RacingEnv.reset()` and `step()` return a single image as the observation. Read the ego state from `info["state"]`.
- Trajectory parsers return an unpackable `TrajectoryParseResult(participants, time_range)`. Bounds are inclusive milliseconds or `(inf, -inf)` for empty selections. Use milliseconds for NGSIM filters and replace DriveInsightD's `stamp_range` with `time_range`.
- DLP uses source tokens for participant and trajectory IDs and preserves static obstacle lifetimes. Repeated reads of a recording return independent states.
- Eight spatial planners now return `SearchResult` with `path`, `total_cost` and `structure` and use one `SearchEvent` callback. The Router and MCTS interfaces are unchanged.
- Road generators take a point and heading and return a `DraftMap` with named interfaces. Use `Road` with zero backward lanes for one-way roads. Roundabouts infer lane counts from their arms, and `DraftMap.include()` manages ID prefixes.
- `RoadTransition` replaces `LaneAdapter` and `JunctionApproach`. Set direction on the generator and call `build()` in place of `build_between()`.
- Curve evaluators take a keyword-only sample count including both endpoints. Vehicle-path planners now expose `get_all_paths()` and paths expose `sample()`.
- BITS, InterSim, LimSim and SMART share a rollout API that reports the time window, completed steps and termination reason. New metadata arguments are keyword-only.
- Import submodules explicitly. Use `tactics2d.map.element` for `Map`, `tactics2d.map.extraction` for `MapFilter` and `tactics2d.map.generator` for road generators and `get_standard` / `set_standard`.
- Import route extraction from `tactics2d.routing` and `FrontendRenderer` from `tactics2d.display.renderers.web`. Call `preview_dataset()` for any supported dataset.
- Map imports use batched spatial updates, WOMD loads scenarios on demand and behavior models reuse unchanged inputs within a rollout.

### Fixed

- CitySim and SWIFTraj preserve frame timestamps when same-rate windows start between whole seconds. Scenario files retain the recording clock for fractional periods.
- SWIFTraj preserves vehicle types and integer IDs, reads mixed numeric CSV columns and retries map calibration with all observations. Velocity is unknown at each track or segment start.
- Bus and other vehicle labels no longer select road layers when drawing participants.
- Cruise control preserves braking across steps and projects measured acceleration onto the heading. IDM increases the desired gap when closing on a slower vehicle. Both point-mass integrators apply vector limits, and single-track speed checks work with partial limits.
- Dubins and Reeds-Shepp samples reach the final pose with matching headings and bounded spacing. Corrected the bearing of Dubins left-right-left turns and preserved short OpenDRIVE arcs.
- Dubins returns zero length for identical poses and preserves short forward moves. OpenDRIVE export keeps the full reference line length and joins fitted segments at shared endpoints.
- Map joins and circle centers retain local precision at large coordinates. Lane topology respects levels and crossing rules. A* estimates use the same units as route costs, and route segments report the selected edge cost.
- Search preserves fractional grid extents, wrapped headings, one-sided PRM neighbors and RRT* descendant costs. Hybrid A* follows circular turns. D* reports an exhausted budget when a cheaper route is still possible. Sampling trees reject out-of-bounds endpoints.
- Snapshot conversion uses the requested frame and applies each vehicle transform once. JSON round trips preserve distinct integer and text IDs.
- Parsers preserve recording and vehicle IDs, millisecond timestamps and measured units. WOMD interpolates by elapsed time. LevelX checks the declared recording rate.
- Vehicle outlines follow the requested frame and in-place pose corrections. Snapshots preserve local outlines, sensor ranges and mixed IDs. LiDAR detects circular pedestrian footprints and skips vehicles without measured geometry.
- Racing counts tiles crossed between observations. Rollouts distinguish absent poses from valid negative coordinates, use elapsed time for velocity and align prediction frames with replay.
- Pure pursuit looks ahead from the vehicle's projection on the full path, continues across the finish line and returns zero steering at a coincident endpoint.
- Single-track checks account for steering geometry, reverse motion, grip and tire slip. The dynamic model stabilizes low-speed turns and corrects yaw damping in reverse. The physics diagnostic example plots applied controls and rejected transitions.
- Lanelet2 repair refreshes the map index without filtering duplicate-ID warnings by their text.
- `first_self_intersection_fraction()` now checks the final segment and reports the crossing position along the path, including when a segment crosses multiple earlier segments.
- Scenario export and reload preserve sparse timing, fractional sampling periods, typed IDs, participant dimensions, map bounds and signal intervals. Resampling keeps derived speeds distinct from measurements.
- Local map extraction preserves valid turn restrictions, access rules, stop positions and signal references, and drops links or SUMO turns whose required lanes or boundaries were clipped away.
- Restored Argoverse 2 lane links and directional markings (#209) and Lanelet2 speed limits and mandatory flags. OpenDRIVE now reports invalid boundaries with a lane-specific `ValueError` and respects signed spiral curvature.
- Sort CitySim observations, reject duplicate timestamps per vehicle and convert mph to m/s precisely. Filter tracks during CSV scanning and stream time bounds so previews start at the first valid sample even after long runs of missing GPS positions.
- Fixed NGSIM time and ID filtering, unstable INTERACTION pedestrian IDs, empty LevelX selections and collisions between identically named WOMD shards.
- Intersection turns honor physical lane assignments in left- and right-hand traffic. Fixed overlapping tapers, folded boundaries and gaps in guided turns and hairpins.
- Map matching resolves ties in lane insertion order. Route extraction selects the correct visit to a repeated lane at takeover.
- Grid paths preserve fractional coordinates. Failed RRT and RRT* searches return an empty path and expose the explored branch in `partial_path`.
- BEV and LiDAR skip missing states (#216). BEV accepts mixed string and integer IDs and vehicles without measured dimensions. Matplotlib places LiDAR returns in map coordinates, and the web camera holds its last pose during gaps.
- `verify=True` requires a physics model. Both `add_state()` and `bind_trajectory()` reject infeasible transitions with `RuntimeError` and preserve the original trajectory. Vehicle models use `max_decel` for braking before and after template changes. Point-mass checks accept speed and heading.
- `ParkingEnv` accepts discrete actions 0 through 4. `RacingEnv` reports `OFF_LANE` and avoids false lap counts. Both environments clear pose history and sensor bindings on reset.
- SMART, BITS and LimSim handle missing controlled predictions without extrapolation. LimSim respects gaps in background traffic and accepts stop signs as coordinate pairs or Shapely points. Restored LimSim imports and replay in Python 3.9 source checkouts.

### Removed

- Use `InteractionParser.parse_trajectory()` for vehicles, pedestrians or both. Removed the separate track readers.
- Removed `LevelXParser.parse_map()` and internal GIS, SUMO and OpenDRIVE parsing helpers from the public API. Read LevelX maps with `OSMParser(lanelet2=True).parse(...)`.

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

## [0.1.9rc3] - 2026-01-29

### Added

- Added PID and IDM controllers, classic graph and sampling planners, and a grid search tutorial.

### Fixed

- Updated protobuf to address a dependency vulnerability.

## [0.1.9rc1] - 2026-01-09

### Changed

- Split `tactics2d.math` into `geometry` and `interpolator`. Use `Circle.get_circle()` and pass curve parameters directly to `get_curve()`.
- Switched sensor output to dictionaries and moved scenario display to a Matplotlib renderer.
- Replaced TensorFlow with `tfrecord` for WOMD and adopted `defusedxml` for XML parsing.

<!-- --8<-- [end:recent] -->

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

### Added

- Imported LevelX, Argoverse, DLP, INTERACTION, NuPlan and WOMD recordings and parsed OSM, Lanelet2 and OpenDRIVE maps.
- Introduced road elements, trajectory interpolation, vehicle, cyclist and pedestrian models, bicycle and drift dynamics, and point-mass motion.
- Added collision and arrival detection, bird's-eye cameras and single-line LiDAR.
