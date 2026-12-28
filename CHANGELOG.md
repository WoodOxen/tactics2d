````markdown
# Change Log

## [Unreleased]

### Added

- Build and load quality-screened CitySim windows with `CitySimCatalog`. Reproduce
  versioned map repairs and check passenger connections with optional SUMO tools.
  Set `--sumo-bin` to select an installation and `--timeout` to bound each process.
- Read renumbered 10 Hz CitySim recordings, downsample raw 30 Hz tracks on their
  original clock and preview calibrated GPS tracks on a sibling OpenDRIVE map.
- Extract maps with `Map.extract()` and sample a single trajectory with `Trajectory.resample()`.
- Build standalone traffic scenarios with typed participant IDs, disjoint time windows,
  local maps and annotations. Export to `.tactics` or `.pt` and audit manifests across batches.

- Infer missing Lanelet2 connections and neighbors from geometry with `Map.build_lane_topology()`.
- Parse directed SUMO and OpenDRIVE lane links, turns, markings and access rules.
  Use `Router(participant=...)` to restrict endpoint matching and routing to eligible lanes.
- Supply a travel-oriented XY `LineString` with `Lane(centerline=...)` or `lane.set_centerline()`.
  Existing centerline tags are still read at construction and when loading older maps.
- Set an optional sample count in `ParamPoly3.get_curve()` to match OpenDRIVE road stations.
- Report the rollout time window, completed simulation steps and termination reason across behavior models.

### Changed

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

### Fixed

- Sort CitySim observations by vehicle and timestamp, reject duplicate samples,
  convert mph to m/s precisely and start previews at the first available frame.
- Preserve connector access, stop positions and lane topology when extracting a local map.
  Report unresolved OpenDRIVE connections and missing boundary IDs in WOMD and nuPlan.
- Keep sparse timestamps, fractional sampling periods and participant selections consistent
  across windows. Check motion using the actual time between observations.
- Preserve participant type labels passed to constructors and keep the generic
  `other` camera marker when no specific label is available.
- Treat missing nuPlan speed limits as unknown and reject non-finite fields in both sample formats.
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
- Rejected degenerate B-spline knot domains before interpolation.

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
