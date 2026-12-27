# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Build and export non-overlapping standalone traffic samples."""

import csv
import json
from collections import defaultdict
from contextlib import nullcontext
from copy import copy, deepcopy
from dataclasses import asdict
from fractions import Fraction
from functools import partial
from pathlib import Path

from .batch import ordered_map
from .io import _compression_level, _save_validated
from .map_extraction import MapFilter
from .map_index import MapIndex
from .quality import summarize
from .sampling import _integer, grid, milliseconds, resample
from .scenario import Scenario, checked_ids
from .screening import QualityRules
from .selection import ParticipantFilter, check_id, check_region


def _manifest_row(scene, name, size, diagnostics):
    return {
        "file": name,
        "id": scene.id_,
        "recording_id": scene.metadata["recording_id"],
        "start_ms": scene.time_range[0],
        "stop_ms_exclusive": scene.time_range[1],
        "fps": scene.fps,
        "frames": scene.num_frames,
        "participants": scene.num_participants,
        "ego": json.dumps(scene.ego_id, default=int),
        "targets": json.dumps(scene.target_ids, default=int),
        "warnings": json.dumps(diagnostics, ensure_ascii=False),
        **asdict(summarize(scene)),
        "sample_bytes": size,
    }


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
        self._map_index = None
        if not isinstance(recording_id, str) or not recording_id.strip():
            raise ValueError("recording_id must be a non-empty string")
        self.recording_id = recording_id
        self.metadata = metadata or {}
        ranges = []
        for key, p in participants.items():
            check_id(key)
            frames = p.trajectory.frames
            check_id(p.id_)
            if p.id_ != key or any(a >= b for a, b in zip(frames, frames[1:])):
                raise ValueError(f"Invalid ID or frame order for participant {key!r}")
            if frames:
                if any(p.trajectory.get_state(t).frame != t for t in frames):
                    raise ValueError(f"Inconsistent state timestamps for {key!r}")
                ranges.append((frames[0], frames[-1]))
        if not ranges:
            raise ValueError("No source observations")
        if time_range is None:
            time_range = min(a for a, _ in ranges), max(b for _, b in ranges)
        self.start, self.last = (_integer(x, "time_range") for x in time_range)
        if self.last < self.start:
            raise ValueError("Inverted source time range")

    def _for_batch(self, options):
        if self.map_ is None or options.get("region") is None:
            return self
        batch = copy(self)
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
        """Build one independent window, starting at an absolute millisecond timestamp.

        duration_s times fps must be integral. Interpolate only between observations
        inside this window, up to max_gap_ms (default one source period, 0 disables).
        region is a Shapely polygon or a callable on window-local participants.
        target_selector receives the unfiltered window-local participant dictionary.
        Missing mandatory IDs or an empty sample raise ValueError.
        """
        scene = self._assemble(
            start_time_ms=start_time_ms,
            duration_s=duration_s,
            fps=fps,
            ego_id=ego_id,
            target_ids=target_ids,
            groups=groups,
            region=region,
            participant_filter=participant_filter,
            map_filter=map_filter,
            max_gap_ms=max_gap_ms,
            target_selector=target_selector,
        )
        scene.validate()
        return scene

    def _assemble(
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
        # Both build and _window validate immediately after assembly.
        start = _integer(start_time_ms, "start_time_ms")
        stop = start + milliseconds(duration_s)
        frames = grid(start, stop, fps)
        if start < self.start or frames[-1] > self.last:
            raise ValueError(f"Window [{start}, {stop}) exceeds the available source grid")
        if max_gap_ms is not None and _integer(max_gap_ms, "max_gap_ms") < 0:
            raise ValueError("max_gap_ms cannot be negative")
        source_stop = min(stop, self.last + 1)
        actors = {}
        provenance = {}
        for pid, p in self.participants.items():
            local, interpolated = resample(p, frames, source_stop, fps, max_gap_ms)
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
        if missing := required.difference(actors):
            raise ValueError(f"Required participants missing in window: {missing}")
        if callable(region):
            region = region(actors)
        if region is not None:
            check_region(region)
        selected = (participant_filter or ParticipantFilter()).select(actors, region, required, fps)
        if not selected:
            raise ValueError(f"No participants in window [{start}, {stop})")
        map_, external = None, {}
        if self.map_ is not None:
            selector = map_filter or MapFilter()
            interval = (start, source_stop)
            if self._map_index is not None and type(selector) is MapFilter:
                map_, external = selector._extract(self.map_, region, interval, self._map_index)
            else:
                map_, external = selector.extract(self.map_, region, interval)
        return Scenario(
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

    def _jobs(self, starts, width):
        # Sweep source lifetimes once. Restore input order for selectors and tie breaks.
        lifetimes = sorted(
            (actor.trajectory.first_frame, order, actor.trajectory.last_frame, pid)
            for order, (pid, actor) in enumerate(self.participants.items())
            if actor.trajectory.frames
        )
        active = {}
        i = 0
        for start in starts:
            while i < len(lifetimes) and lifetimes[i][0] < start + width:
                _, order, last, pid = lifetimes[i]
                active[order] = (last, pid)
                i += 1
            active = {k: pair for k, pair in active.items() if pair[0] >= start}
            yield start, [active[k][1] for k in sorted(active)]

    def _window(self, job, options):
        start, ids = job
        window = copy(self)
        window.participants = {pid: self.participants[pid] for pid in ids}
        scene = window._assemble(start_time_ms=start, **options)
        return scene, scene.validate()

    def windows(self, *, duration_s, fps, stride_s=None, start_time_ms=None, **options):
        """Yield full non-overlapping windows. Stride defaults to duration, both in seconds."""
        starts = self._starts(duration_s, fps, stride_s, start_time_ms)
        batch = self._for_batch(options)
        settings = dict(duration_s=duration_s, fps=fps, **options)
        for job in self._jobs(starts, milliseconds(duration_s)):
            scene, _ = batch._window(job, settings)
            yield scene

    def _write_window(self, job, *, root, file_format, quality_rules, compression_level, options):
        start = job[0]
        scene, diagnostics = self._window(job, options)
        audit = None
        if quality_rules is not None:
            result = quality_rules._evaluate(scene)
            audit = json.dumps(
                dict(
                    id=scene.id_,
                    time_range_ms=scene.time_range,
                    accepted=result.accepted,
                    rules=asdict(quality_rules),
                    **asdict(result),
                ),
                ensure_ascii=False,
                default=int,
                allow_nan=False,
            )
            if not result.accepted:
                return None, audit
        name = f"scene_{start}.{file_format}"
        _save_validated(scene, root / name, compression_level)
        return _manifest_row(scene, name, (root / name).stat().st_size, diagnostics), audit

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
        limit=None,
        quality_rules: QualityRules | None = None,
        backend="thread",
        compression_level=None,
        **options,
    ):
        """Export independent samples to a new or empty folder and return the CSV manifest path.

        Files are ordered by source time even with multiple workers. At most workers
        builds run at once. A positive integer limit selects the first N windows.
        Quality columns distinguish observed, interpolated-only and empty grid times.
        Optional quality_rules screen each candidate before saving. screening.jsonl
        logs every decision. If all candidates fail, raise ValueError and retain
        the audit without publishing a manifest. limit counts candidates.
        Optional compression_level sets gzip level 0–9 for tactics only (default 9).
        backend selects thread (default) or process. One worker runs inline.
        Process mode needs an importable main module and picklable inputs on spawn.
        Exceptions abort the batch and leave no final manifest.
        """
        starts = self._starts(duration_s, fps, stride_s, start_time_ms)
        if limit is not None:
            if _integer(limit, "limit") <= 0:
                raise ValueError("limit must be positive")
            starts = starts[:limit]
        if not starts:
            raise ValueError("No complete windows")
        if format not in {"tactics", "pt"} or _integer(workers, "workers") <= 0:
            raise ValueError("Expected format tactics or pt and a positive worker count")
        if quality_rules is not None and not isinstance(quality_rules, QualityRules):
            raise ValueError("Expected QualityRules or None")
        _compression_level(format, compression_level)
        root = Path(output_dir)
        root.mkdir(parents=True, exist_ok=True)
        if any(root.iterdir()):
            raise FileExistsError(f"Use an empty export directory: {root}")

        jobs = self._jobs(starts, milliseconds(duration_s))
        write = partial(
            self._for_batch(options)._write_window,
            root=root,
            file_format=format,
            compression_level=compression_level,
            quality_rules=quality_rules,
            options=dict(duration_s=duration_s, fps=fps, **options),
        )
        manifest = root / "manifest.csv"
        tmp = root / "manifest.csv.partial"
        log = root / "screening.jsonl.partial"
        with (
            (
                log.open("x", encoding="utf-8") if quality_rules is not None else nullcontext()
            ) as audit,
            tmp.open("x", newline="", encoding="utf-8") as stream,
            ordered_map(write, jobs, workers, backend) as rows,
        ):
            writer = None
            for row, decision in rows:
                if decision is not None:
                    audit.write(decision + "\n")
                if row is None:
                    continue
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
        if quality_rules is not None:
            log.rename(root / "screening.jsonl")
        if writer is None:
            tmp.unlink()
            raise ValueError("All windows rejected. See screening.jsonl")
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
            steps = [_integer(config[k], k) for k in ("history_steps", "future_steps")]
            if min(steps) < 0 or fps <= 0:
                raise ValueError("Expected non-negative step counts and a positive sample rate")
            width = sum(steps) * 1000 / Fraction(str(fps))
            if width.denominator != 1:
                raise ValueError("Profile duration must be an integer number of milliseconds")
            return self.export(output_dir, duration_s=int(width) / 1000, fps=fps, **options)
        settings = config["data_processing"]
        fps = settings["target_FPS"]
        if "target_frame_length" in settings and settings["target_frame_length"] * fps != 1000:
            raise ValueError("target_frame_length disagrees with target_FPS")
        width = _integer(settings["scenario_time_length"], "scenario_time_length")
        stride = _integer(settings.get("stride_ms", width), "stride_ms")
        return self.export(
            output_dir, duration_s=width / 1000, fps=fps, stride_s=stride / 1000, **options
        )


def validate_manifests(*paths):
    """Check one or more export manifests for overlapping windows per recording.

    Return the number of windows. Raise ValueError on malformed rows, empty
    manifests or overlap. Each physical recording needs a consistent recording_id
    and timestamp origin across exports. This checks intervals, not sample content.
    """
    if not paths:
        raise ValueError("Provide at least one manifest")
    intervals = defaultdict(list)
    for path in paths:
        with Path(path).open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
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
