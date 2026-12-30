# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Search local export manifests and package a verified subset for offline use."""

import csv
import io
import json
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from tactics2d.participant.trajectory.sampling import integer as _integer

from .batch import ordered_map
from .builder import _manifest_reader, _manifest_row, validate_manifests
from .quality import _active_history
from .scenario import Scenario
from .selection import check_id


@dataclass(frozen=True)
class ScenarioEntry:
    """A sample reference from the catalog. Times are absolute milliseconds."""

    path: Path
    id_: str
    recording_id: str
    start_ms: int
    stop_ms_exclusive: int
    frames: int
    participants: int
    ego_id: int | str | None
    observed_coverage: float | None
    lanes: int | None
    target_ids: tuple[int | str, ...] | None = None
    fps: float | None = None

    def load(self):
        """Load a sample, rejecting mismatched roles, timing, counts or filter metrics."""
        scene, _ = self._load_checked()
        return scene

    def _load_checked(self):
        if self.path.is_symlink():
            raise ValueError(f"Unsafe scenario filename: {self.path}")
        scene, diagnostics = Scenario._load_checked(self.path)
        if (
            scene.id_ != self.id_
            or scene.metadata.get("recording_id") != self.recording_id
            or scene.time_range != (self.start_ms, self.stop_ms_exclusive)
            or scene.num_frames != self.frames
            or scene.num_participants != self.participants
            or scene.ego_id != self.ego_id
            or (self.target_ids is not None and tuple(scene.target_ids) != self.target_ids)
            or (self.fps is not None and scene.fps != self.fps)
        ):
            raise ValueError(f"Manifest mismatch for {self.path}")
        if self.observed_coverage is not None:
            # Only recompute searchable counts here. Full geometry metrics are
            # calculated separately when publishing a new manifest.
            observed = set()
            grid = scene.frames
            for pid, actor in scene.participants.items():
                times = _active_history(actor, grid).keys()
                observed.update(times - scene.interpolated_frames.get(pid, ()))
            lanes = len(scene.map_.lanes) if scene.map_ is not None else None
            if len(observed) / self.frames != self.observed_coverage or lanes != self.lanes:
                raise ValueError(f"Stale quality metrics for {self.path}")
        return scene, diagnostics


def _targets(row):
    if "targets" not in row:
        return None
    ids = json.loads(row["targets"])
    if not isinstance(ids, list):
        raise ValueError("Expected a list of target IDs")
    for pid in ids:
        check_id(pid)
    return tuple(ids)


def _entry(root, row):
    name = row["file"]
    path = root / name
    if (
        name != Path(name).name
        or "\\" in name
        or path.suffix not in {".tactics", ".pt"}
        or path.is_symlink()
    ):
        raise ValueError(f"Unsafe scenario filename: {name!r}")
    frames = int(row["frames"])
    if frames <= 0:
        raise ValueError(f"Invalid frame count for {path}")
    observed = row.get("observed_frames")
    coverage = int(observed) / frames if observed else None
    if coverage is not None and not 0 <= coverage <= 1:
        raise ValueError(f"Invalid observed frame count for {path}")
    ego = json.loads(row["ego"])
    if ego is not None:
        check_id(ego)
    return ScenarioEntry(
        path,
        row["id"],
        row["recording_id"],
        int(row["start_ms"]),
        int(row["stop_ms_exclusive"]),
        frames,
        int(row["participants"]),
        ego,
        coverage,
        int(row["lanes"]) if row.get("lanes") else None,
        _targets(row),
        float(row["fps"]) if "fps" in row else None,
    )


class ScenarioCatalog:
    """Index one or more CSV manifests without decoding scenario files.

    Checks for overlapping windows per recording before combining manifests. Uses
    only single-component filenames inside the manifest directory. Keep the source
    directories unchanged while using the catalog. Searches use CSV rows alone.
    Loads and ZIP exports check timing, roles and filter metrics against the
    sample. Regenerate the manifest after editing a sample, since a stale row
    may exclude it from search before these checks can run.
    """

    def __init__(self, *manifests):
        validate_manifests(*manifests)
        self._entries = []
        for manifest in map(Path, manifests):
            root = manifest.resolve().parent
            with _manifest_reader(manifest) as reader:
                for row in reader:
                    self._entries.append(_entry(root, row))

    def __len__(self):
        return len(self._entries)

    def search(
        self,
        *,
        recording_id=None,
        ego_id=None,
        min_participants=1,
        min_observed_coverage=None,
        require_lanes=False,
    ):
        """Yield matching entries in manifest order. A None filter accepts all.

        Coverage is a fraction in [0, 1]. Requesting lane or observation filters
        on older manifests without quality metrics raises ValueError.
        """
        if ego_id is not None:
            check_id(ego_id)
        if min_observed_coverage is not None and not 0 <= min_observed_coverage <= 1:
            raise ValueError("min_observed_coverage must be in [0, 1]")
        for entry in self._entries:
            if recording_id is not None and entry.recording_id != recording_id:
                continue
            if ego_id is not None and entry.ego_id != ego_id:
                continue
            if entry.participants < min_participants:
                continue
            if (
                min_observed_coverage is not None or require_lanes
            ) and entry.observed_coverage is None:
                raise ValueError(f"Manifest lacks quality metrics for {entry.path}")
            if require_lanes and not entry.lanes:
                continue
            if (
                min_observed_coverage is not None
                and entry.observed_coverage < min_observed_coverage
            ):
                continue
            yield entry

    def iter_batches(self, batch_size, *, workers=1, **filters):
        """Yield lists of validated scenarios in search order, including a short tail.

        Uses search filters and at most workers concurrent thread loads. A single
        worker reads inline. Invalid sizes or stale manifest entries raise ValueError.
        """
        size = _integer(batch_size, "batch_size")
        if size < 1:
            raise ValueError("batch_size must be positive")
        with ordered_map(ScenarioEntry.load, self.search(**filters), workers) as scenes:
            while batch := list(islice(scenes, size)):
                yield batch

    def pack(self, destination, **filters):
        """Create a new ZIP with verified samples and a portable manifest.

        Accepts the same filters as search. No overwrite. On failure, remove only
        this call's partial archive. Extract the ZIP before opening its manifest.
        """
        destination = Path(destination)
        if destination.suffix != ".zip":
            raise ValueError("Choose a .zip destination")
        rows = io.StringIO(newline="")
        with destination.open("xb") as stream:
            try:
                with ZipFile(stream, "w", compression=ZIP_STORED) as archive:
                    writer = None
                    for index, entry in enumerate(self.search(**filters)):
                        scene, diagnostics = entry._load_checked()
                        name = f"scene_{index:08d}{entry.path.suffix}"
                        archive.write(entry.path, name)
                        row = _manifest_row(scene, name, entry.path.stat().st_size, diagnostics)
                        if writer is None:
                            writer = csv.DictWriter(rows, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                    if writer is None:
                        raise ValueError("No matching samples")
                    archive.writestr("manifest.csv", rows.getvalue().encode("utf-8"))
            except BaseException:
                stream.close()
                destination.unlink(missing_ok=True)
                raise
        return destination
