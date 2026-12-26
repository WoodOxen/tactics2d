# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Build and export non-overlapping standalone traffic samples."""

import csv
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

from .map_extraction import MapFilter
from .sampling import _integer, grid, milliseconds, resample
from .scenario import Scenario, check_id, checked_ids
from .selection import ParticipantFilter, check_region


class ScenarioBuilder:
    """Read existing participants and map without modifying them.

    time_range is the parser's inclusive (first_ms, last_ms). Output windows are
    half-open. Keep one builder per source recording. Do not mutate inputs during export.
    """

    def __init__(
        self, participants, map_=None, time_range=None, *, recording_id="scene", metadata=None
    ):
        self.participants = participants
        self.map_ = map_
        self.recording_id = recording_id
        self.metadata = metadata or {}
        ranges = []
        for key, p in participants.items():
            check_id(key)
            frames = p.trajectory.frames
            if p.id_ != key or any(a >= b for a, b in zip(frames, frames[1:])):
                raise ValueError(f"Invalid ID or frame order for participant {key!r}")
            if frames:
                ranges.append((frames[0], frames[-1]))
        if not ranges:
            raise ValueError("No source observations")
        if time_range is None:
            time_range = min(a for a, _ in ranges), max(b for _, b in ranges)
        self.start, self.last = (_integer(x, "time_range") for x in time_range)
        if self.last < self.start:
            raise ValueError("Inverted source time range")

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
        """Build one independent window, starting at an absolute millisecond timestamp.

        duration_s times fps must be integral. Interpolate only between observations
        inside this window, up to max_gap_ms (default one source period, 0 disables).
        region is a Shapely polygon or a callable on window-local participants.
        target_selector receives the unfiltered window-local participant dictionary.
        Missing mandatory IDs or an empty sample raise ValueError.
        """
        start = _integer(start_time_ms, "start_time_ms")
        stop = start + milliseconds(duration_s)
        frames = grid(start, stop, fps)
        if start < self.start or frames[-1] > self.last:
            raise ValueError(f"Window [{start}, {stop}) exceeds the available source grid")
        if max_gap_ms is not None and _integer(max_gap_ms, "max_gap_ms") < 0:
            raise ValueError("max_gap_ms cannot be negative")
        actors = {}
        provenance = {}
        for pid, p in self.participants.items():
            local, interpolated = resample(p, frames, stop, fps, max_gap_ms)
            if local is not None:
                actors[pid] = local
                if interpolated:
                    provenance[pid] = interpolated
        if target_selector is not None:
            if target_ids:
                raise ValueError("Choose target_ids or target_selector")
            target_ids = target_selector(actors)
        targets = checked_ids(target_ids, actors)
        groups = {name: checked_ids(ids, actors) for name, ids in (groups or {}).items()}
        required = set(targets)
        if ego_id is not None:
            check_id(ego_id)
            required.add(ego_id)
        for ids in groups.values():
            required.update(ids)
        if callable(region):
            region = region(actors)
        if region is not None:
            check_region(region)
        selected = (participant_filter or ParticipantFilter()).select(actors, region, required, fps)
        if not selected:
            raise ValueError(f"No participants in window [{start}, {stop})")
        map_, external = None, {}
        if self.map_ is not None:
            map_, external = (map_filter or MapFilter()).extract(self.map_, region, (start, stop))
        scene = Scenario(
            id_=f"{self.recording_id}:{start}:{stop}",
            participants=selected,
            map_=map_,
            time_range=(start, stop),
            fps=float(fps),
            ego_id=ego_id,
            target_ids=targets,
            groups=groups,
            metadata={**deepcopy(self.metadata), "recording_id": self.recording_id},
            external_links=external,
            interpolated_frames={k: v for k, v in provenance.items() if k in selected},
        )
        scene.validate()
        return scene

    def _starts(self, duration_s, fps, stride_s, start_time_ms):
        width = milliseconds(duration_s)
        step = width if stride_s is None else milliseconds(stride_s)
        if step < width:
            raise ValueError("Overlapping windows are forbidden: stride_s must be >= duration_s")
        start = self.start if start_time_ms is None else _integer(start_time_ms, "start_time_ms")
        if start < self.start:
            raise ValueError("Start precedes recording")
        offset = grid(0, width, fps)[-1]
        return range(start, self.last - offset + 1, step)

    def windows(self, *, duration_s, fps, stride_s=None, start_time_ms=None, **options):
        """Yield full non-overlapping windows. Stride defaults to duration, both in seconds."""
        for start in self._starts(duration_s, fps, stride_s, start_time_ms):
            yield self.build(start_time_ms=start, duration_s=duration_s, fps=fps, **options)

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
        """Export independent samples to a new or empty folder and return the CSV manifest path.

        Files are ordered by source time even with multiple workers. At most workers
        builds run at once. Exceptions abort the batch and leave no final manifest.
        """
        starts = self._starts(duration_s, fps, stride_s, start_time_ms)
        if not starts:
            raise ValueError("No complete windows")
        if format not in {"tactics", "pt"} or _integer(workers, "workers") <= 0:
            raise ValueError("Expected format tactics or pt and a positive worker count")
        root = Path(output_dir)
        root.mkdir(parents=True, exist_ok=True)
        if any(root.iterdir()):
            raise FileExistsError(f"Use an empty export directory: {root}")

        def write(start):
            scene = self.build(start_time_ms=start, duration_s=duration_s, fps=fps, **options)
            name = f"scene_{start}.{format}"
            scene.save(root / name)
            return (
                name,
                scene.id_,
                *scene.time_range,
                scene.fps,
                scene.num_frames,
                scene.num_participants,
                json.dumps(scene.ego_id, default=int),
                json.dumps(scene.target_ids, default=int),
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
                    "start_ms",
                    "stop_ms_exclusive",
                    "fps",
                    "frames",
                    "participants",
                    "ego",
                    "targets",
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
        """Export using a research data_processing mapping. Ignore legacy output paths.

        Read target_FPS in Hz, scenario_time_length and optional stride_ms and
        target_frame_length in ms. Reject a conflicting period or overlapping stride.
        """
        settings = config["data_processing"]
        fps = settings["target_FPS"]
        if "target_frame_length" in settings and settings["target_frame_length"] * fps != 1000:
            raise ValueError("target_frame_length disagrees with target_FPS")
        width = _integer(settings["scenario_time_length"], "scenario_time_length")
        stride = _integer(settings.get("stride_ms", width), "stride_ms")
        return self.export(
            output_dir, duration_s=width / 1000, fps=fps, stride_s=stride / 1000, **options
        )
