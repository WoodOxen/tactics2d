# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Build and export non-overlapping standalone traffic samples."""

import csv
import json
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import copy, deepcopy
from fractions import Fraction
from math import isclose
from pathlib import Path
from threading import Lock

from tactics2d.map.extraction import MapFilter, MapIndex
from tactics2d.map.extraction.selection import check_region
from tactics2d.participant.element import Obstacle
from tactics2d.participant.trajectory import frame_grid
from tactics2d.participant.trajectory.sampling import _window_grid, integer

from .sampling import milliseconds, resample
from .scenario import Scenario, checked_ids
from .selection import ParticipantFilter, check_id


class ScenarioBuilder:
    """Build independent scenarios from one parsed recording.

    Pass the parser's `participants` and `time_range`, with `map_=None` if no map
    is available. The builder reads the inputs without modifying them. Keep them
    unchanged during export. Assign each recording a unique, stable `recording_id`
    and use the same time origin across batches.

    Both source endpoints are inclusive in absolute milliseconds. Omit
    `time_range` to infer bounds from tracks and static obstacle lifetimes.
    When rebuilding from `scene.participants`, pass `(scene.frames[0], scene.frames[-1])`
    to preserve grid bounds even with missing observations. Passing `scene.time_range`
    would include the exclusive stop as an extra source timestamp.

    The generic export stores millisecond frames. For nuScenes, use
    `NuScenesRecording.to_scenario()` to preserve the original microsecond
    timestamps and annotation tokens in `metadata["source"]`.
    """

    def __init__(
        self, participants, map_=None, time_range=None, *, recording_id="scene", metadata=None
    ):
        self.participants = participants
        self.map_ = map_
        self._map_index = None
        self._validate_on_build = True
        if not isinstance(recording_id, str) or not recording_id.strip():
            raise ValueError("recording_id must be a non-empty string")
        self.recording_id = recording_id
        self.metadata = metadata or {}
        ranges = []
        clocks = set()
        for key, participant in participants.items():
            check_id(key)
            frames = participant.trajectory.frames
            check_id(participant.id_)
            if participant.id_ != key or any(a >= b for a, b in zip(frames, frames[1:])):
                raise ValueError(f"Invalid ID or frame order for participant {key!r}")
            if frames:
                if any(participant.trajectory.get_state(t).frame != t for t in frames):
                    raise ValueError(f"Inconsistent state timestamps for {key!r}")
                if isinstance(participant, Obstacle) and participant.static_time_range is not None:
                    ranges.append(participant.static_time_range)
                else:
                    ranges.append((frames[0], frames[-1]))
                    track = participant.trajectory
                    clocks.add((track.fps, track.grid_origin_ms))
        # A first observation after a gap is not a new clock origin. Use
        # only an explicitly shared recording clock, never infer it from poses.
        self._clock = clocks.pop() if len(clocks) == 1 else None
        if not ranges:
            raise ValueError("No source observations")
        if time_range is None:
            time_range = min(a for a, _ in ranges), max(b for _, b in ranges)
        self.start, self.last = (integer(x, "time_range") for x in time_range)
        if self.last < self.start:
            raise ValueError("Inverted source time range")

    def _for_batch(self, options, *, validate=True):
        # **options is private to the batch. Consume fixed iterators before spawning workers.
        if "target_ids" in options:
            options["target_ids"] = checked_ids(options["target_ids"], self.participants)
        if options.get("groups") is not None:
            options["groups"] = {
                name: checked_ids(ids, self.participants) for name, ids in options["groups"].items()
            }
        batch = copy(self)
        batch._validate_on_build = validate
        selector = options.get("map_filter")
        if (
            self.map_ is not None
            and options.get("region") is not None
            and (selector is None or type(selector) is MapFilter)
        ):
            batch._map_index = MapIndex(self.map_)
        return batch

    def build(
        self,
        *,
        start_time_ms,
        duration_s,
        fps,
        ego_id=None,
        target_ids=(),
        groups=None,
        region=None,
        participant_filter=None,
        map_filter=None,
        max_gap_ms=None,
        target_selector=None,
    ):
        """Return one independent scenario starting at `start_time_ms` in absolute milliseconds.

        Choose `0 < fps <= 1000` Hz and a positive `duration_s` spanning whole
        milliseconds and a whole number of sampling periods. On a shared recording
        clock, same-rate windows starting on a source tick preserve its phase.
        Other grids round offsets down from the requested start. Separate calls can overlap.

        Interpolation uses only observations inside the window and recording bounds.
        The default `max_gap_ms` is one source period rounded up to milliseconds,
        or zero for an unknown rate. Set it to zero to disable interpolation.
        Interpolated states omit per-frame dimensions and confidence. If speed was
        unmeasured, `State.speed` uses the interpolated velocity components when available.

        The ego, targets, group members and `participant_filter.include_ids` must
        be present and cannot be excluded. To choose targets per window, supply
        `target_selector(participants)` in place of fixed `target_ids`. The selector
        receives copies of all sampled participants before filtering.

        Use a Shapely polygon, multipolygon or a callable on the unfiltered participants
        for `region`. The default map filter keeps whole features. Use
        `MapFilter(mode="clip")` for simple contiguous cuts. Signal states stay
        within both the window and the recording.

        Invalid timing, missing required IDs, empty selections and unsupported map
        cuts raise `ValueError`.
        """
        start = integer(start_time_ms, "start_time_ms")
        stop = start + milliseconds(duration_s)
        frames, origin = _window_grid(start, stop, fps, self._clock)
        # Preserve the validated rate when a fractional or NumPy input becomes a float.
        fps = 1000 * len(frames) / (stop - start)
        if start < self.start or frames[-1] > self.last:
            raise ValueError(f"Window [{start}, {stop}) exceeds the available source grid")
        if max_gap_ms is not None and integer(max_gap_ms, "max_gap_ms") < 0:
            raise ValueError("max_gap_ms cannot be negative")
        source_stop = min(stop, self.last + 1)
        targets = checked_ids(target_ids, self.participants)
        groups = {name: checked_ids(ids, self.participants) for name, ids in (groups or {}).items()}
        required = set(targets)
        if ego_id is not None:
            check_id(ego_id)
            required.add(ego_id)
        for ids in groups.values():
            required.update(ids)

        # Callbacks and custom selectors must see every participant in an isolated window.
        policy = participant_filter or ParticipantFilter()
        candidates = self.participants.items()
        defer_copy = False
        if (
            type(policy) is ParticipantFilter
            and not callable(region)
            and target_selector is None
            and policy.custom_filter is None
        ):
            if policy.exclude_ids or policy.types is not None:
                protected = required.union(policy.include_ids)
                excluded = set(policy.exclude_ids)
                candidates = (
                    (pid, participant)
                    for pid, participant in self.participants.items()
                    if pid in protected
                    or (pid not in excluded and policy._matches_type(participant))
                )
            defer_copy = (
                region is not None
                or policy.max_count is not None
                or policy.min_duration_s > 0
                or policy.selection_mode == "at_frame"
            )
        participants = {}
        provenance = {}
        for pid, participant in candidates:
            local, interpolated = resample(
                participant, frames, source_stop, fps, max_gap_ms, defer_copy=defer_copy
            )
            if local is not None:
                local.trajectory.grid_origin_ms = origin
                participants[pid] = local
                if interpolated:
                    provenance[pid] = interpolated
        if target_selector is not None:
            if targets:
                raise ValueError("Choose target_ids or target_selector")
            targets = checked_ids(target_selector(participants), participants)
            required.update(targets)
        if missing := required.difference(participants):
            raise ValueError(f"Required participants missing in window: {missing}")
        if callable(region):
            region = region(participants)
        if region is not None:
            check_region(region)
        selected = policy.select(participants, region, required, fps)
        if not selected:
            raise ValueError(f"No participants in window [{start}, {stop})")
        if defer_copy:
            selected = deepcopy(selected)
        map_, external = None, {}
        if self.map_ is not None:
            selector = map_filter or MapFilter()
            interval = (start, source_stop)
            if self._map_index is not None:
                map_, external = selector.extract(
                    self.map_, region, interval, index=self._map_index
                )
            else:
                map_, external = selector.extract(self.map_, region, interval)
        return self._assemble(
            self.recording_id,
            time_range=(start, stop),
            fps=fps,
            grid_origin_ms=origin if origin != start else None,
            participants=selected,
            map_=map_,
            ego_id=ego_id,
            target_ids=targets,
            groups=groups,
            metadata=deepcopy(self.metadata),
            external_links=external,
            interpolated_frames={k: v for k, v in provenance.items() if k in selected},
            validate=self._validate_on_build,
        )

    @staticmethod
    def _assemble(recording_id, *, time_range, metadata, validate=True, **fields):
        """Finalize independent tracks already sampled on the requested grid.

        Native microsecond sources must interpolate before conversion to milliseconds.
        """
        start, stop = time_range
        scene = Scenario(
            id_=f"{recording_id}:{start}:{stop}",
            time_range=time_range,
            metadata={**metadata, "recording_id": recording_id},
            **fields,
        )
        if validate:
            scene.validate()
        return scene

    def _starts(self, duration_s, fps, stride_s, start_time_ms):
        width = milliseconds(duration_s)
        step = width if stride_s is None else milliseconds(stride_s)
        if step < width:
            raise ValueError("Overlapping windows are forbidden: stride_s must be >= duration_s")
        start = self.start if start_time_ms is None else integer(start_time_ms, "start_time_ms")
        if start < self.start:
            raise ValueError("Start precedes recording")
        offset = frame_grid(0, width, fps)[-1]
        starts = range(start, self.last - offset + 1, step)
        # Preserving phase can move the last tick forward by one millisecond.
        # Only the final candidate can run past the available observations.
        if starts and starts[-1] + offset == self.last:
            last = starts[-1]
            grid, _ = _window_grid(last, last + width, fps, self._clock)
            if grid[-1] > self.last:
                return starts[:-1]
        return starts

    def windows(self, *, duration_s, fps, stride_s=None, start_time_ms=None, **options):
        """Yield complete, non-overlapping scenarios in time order.

        Start at `start_time_ms` or the first source timestamp. The stride in seconds
        defaults to `duration_s`. A shorter stride raises `ValueError`. Stop before
        a window's last grid point would exceed the last source timestamp.

        Both `windows` and `export` accept the selection options of `build`. They
        consume fixed target and group iterators once per batch and reuse the source
        map index for regional queries with the built-in map filter.
        """
        starts = self._starts(duration_s, fps, stride_s, start_time_ms)
        batch = self._for_batch(options)
        for start in starts:
            yield batch.build(start_time_ms=start, duration_s=duration_s, fps=fps, **options)

    def export(
        self,
        output_dir,
        *,
        duration_s,
        fps,
        stride_s=None,
        start_time_ms=None,
        format="tactics",
        workers=1,
        **options,
    ):
        """Write `tactics` or `pt` samples and return the path to `manifest.csv`.

        Timing and selection follow `windows`. Choose a new or empty `output_dir`
        and a positive worker count. With multiple workers, callbacks must be
        thread-safe. Manifest rows always follow source time.

        A nonempty directory raises `FileExistsError`. If no complete window fits,
        export raises `ValueError`. A failed build or write aborts the batch and can
        leave partial files. Only a successful batch publishes the final manifest.
        """
        starts = self._starts(duration_s, fps, stride_s, start_time_ms)
        if not starts:
            raise ValueError("No complete windows")
        if format not in {"tactics", "pt"} or integer(workers, "workers") <= 0:
            raise ValueError("Expected format tactics or pt and a positive worker count")
        root = Path(output_dir)
        root.mkdir(parents=True, exist_ok=True)
        if any(root.iterdir()):
            raise FileExistsError(f"Use an empty export directory: {root}")

        # Scenario.save validates each window and returns diagnostics for the manifest.
        batch = self._for_batch(options, validate=False)

        def write(start):
            scene = batch.build(start_time_ms=start, duration_s=duration_s, fps=fps, **options)
            name = f"scene_{start}.{format}"
            diagnostics = scene.save(root / name)
            return (
                name,
                scene.id_,
                self.recording_id,
                *scene.time_range,
                scene.fps,
                scene.num_frames,
                scene.num_participants,
                json.dumps(scene.ego_id, default=int),
                json.dumps(scene.target_ids, default=int),
                json.dumps(diagnostics, ensure_ascii=False),
            )

        pending = deque()
        manifest = root / "manifest.csv"
        tmp = root / "manifest.csv.partial"
        with (
            tmp.open("x", newline="", encoding="utf-8") as stream,
            ThreadPoolExecutor(workers) as pool,
        ):
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "file",
                    "id",
                    "recording_id",
                    "start_ms",
                    "stop_ms_exclusive",
                    "fps",
                    "frames",
                    "participants",
                    "ego",
                    "targets",
                    "warnings",
                ]
            )
            for start in starts:
                pending.append(pool.submit(write, start))
                if len(pending) >= workers:
                    writer.writerow(pending.popleft().result())
            for future in pending:
                writer.writerow(future.result())
        tmp.rename(manifest)
        return manifest

    def export_config(self, output_dir, config, **options):
        """Export using a TacticsNet conversion config or a research profile.

        Read target_FPS in Hz, scenario_time_length and optional stride_ms and
        target_frame_length in ms. Profiles supply sample_rate_hz and the total
        of history_steps and future_steps. Ignore dataset paths and task settings.
        Raise ValueError for invalid timing or overlapping windows.
        """
        if "data_processing" not in config:
            fps = config["sample_rate_hz"]
            steps = [integer(config[k], k) for k in ("history_steps", "future_steps")]
            if min(steps) < 0 or fps <= 0:
                raise ValueError("Expected non-negative step counts and a positive sample rate")
            width = sum(steps) * 1000 / Fraction(str(fps))
            if width.denominator != 1:
                raise ValueError("Profile duration must be an integer number of milliseconds")
            return self.export(output_dir, duration_s=int(width) / 1000, fps=fps, **options)
        settings = config["data_processing"]
        fps = settings["target_FPS"]
        if "target_frame_length" in settings and not isclose(
            settings["target_frame_length"] * fps, 1000, rel_tol=1e-12
        ):
            raise ValueError("target_frame_length disagrees with target_FPS")
        width = integer(settings["scenario_time_length"], "scenario_time_length")
        stride = integer(settings.get("stride_ms", width), "stride_ms")
        return self.export(
            output_dir, duration_s=width / 1000, fps=fps, stride_s=stride / 1000, **options
        )


_CSV_LIMIT_LOCK = Lock()


@contextmanager
def _manifest_reader(path):
    """Allow a diagnostics field as large as its file, restoring the process CSV limit."""
    path = Path(path)
    with path.open(encoding="utf-8", newline="") as stream, _CSV_LIMIT_LOCK:
        previous = csv.field_size_limit()
        try:
            csv.field_size_limit(max(previous, path.stat().st_size))
            yield csv.DictReader(stream)
        finally:
            csv.field_size_limit(previous)


def validate_manifests(*paths):
    """Check one or more export manifests for overlapping windows per recording.

    Use `validate_manifests(path_a, path_b)` to check intervals across batches.
    Each physical recording needs a consistent `recording_id` and timestamp origin.
    Adjacent intervals may share a boundary. Sample files remain unopened.

    Return the number of windows. Passing no paths, an empty manifest, malformed
    intervals or overlapping windows raises `ValueError`.
    """
    if not paths:
        raise ValueError("Provide at least one manifest")
    intervals = defaultdict(list)
    for path in paths:
        with _manifest_reader(path) as reader:
            required = {"recording_id", "start_ms", "stop_ms_exclusive"}
            if not required.issubset(reader.fieldnames or ()):
                raise ValueError(f"Missing interval columns in {path}")
            count = 0
            for row in reader:
                location = f"{path}:{reader.line_num}"
                recording = row["recording_id"]
                try:
                    start = int(row["start_ms"])
                    stop = int(row["stop_ms_exclusive"])
                except (ValueError, TypeError) as exc:
                    raise ValueError(f"Invalid timestamps at {location}") from exc
                if not recording or not recording.strip() or stop <= start:
                    raise ValueError(f"Invalid recording or window at {location}")
                intervals[recording].append((start, stop, location))
                count += 1
            if not count:
                raise ValueError(f"Empty manifest: {path}")
    for recording, windows in intervals.items():
        windows.sort()
        for previous, current in zip(windows, windows[1:]):
            if previous[1] > current[0]:
                raise ValueError(
                    f"Overlapping windows for {recording!r}: {previous[2]} and {current[2]}"
                )
    return sum(map(len, intervals.values()))
