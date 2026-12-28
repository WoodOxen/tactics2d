# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Measure complete offline exports and sequential sample loading on local storage."""

import csv
from dataclasses import dataclass
from math import ceil
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from tactics2d.participant.trajectory.sampling import integer as _integer

from .builder import validate_manifests
from .catalog import ScenarioCatalog
from .scenario import Scenario


@dataclass(frozen=True)
class ExportBenchmark:
    """One export run. Sample bytes exclude the CSV. Latencies are in milliseconds."""

    recording_id: str
    format: str
    workers: int
    duration_s: float
    fps: float
    samples: int
    sample_bytes: int
    export_seconds: float
    read_seconds: float
    load_p50_ms: float
    load_p95_ms: float
    empty_frames: int
    interpolated_only_frames: int
    backend: str = "thread"
    batch_size: int | None = None
    read_workers: int = 1
    batch_read_seconds: float | None = None
    compression_level: int | None = None

    @property
    def batch_samples_per_second(self):
        """Optional second-pass throughput, in samples per second."""
        return self.samples / self.batch_read_seconds if self.batch_read_seconds else None

    @property
    def bytes_per_sample(self):
        """Mean serialized bytes per sample, excluding manifest and audit."""
        return self.sample_bytes / self.samples

    @property
    def samples_per_second(self):
        """Wall-clock throughput including construction, validation, saving and indexing."""
        return self.samples / self.export_seconds


def benchmark_export(
    builder,
    *,
    duration_s,
    fps,
    format="tactics",
    workers=1,
    directory=None,
    backend="thread",
    batch_size=None,
    read_workers=1,
    **options,
):
    """Export to a fresh temporary folder, audit, load sequentially and clean up even on failure.

    Pass an initialized ScenarioBuilder. Source parsing is excluded. The optional directory
    selects the storage volume, and limit bounds the number of windows via builder.export.
    Each load includes validation and may benefit from OS caches. Read time is the sum of
    individual load calls. P95 uses nearest rank. No device synchronization or cache flushing
    is performed. Setting batch_size adds a second, warm read pass with read_workers
    threads. Its wall time excludes catalog construction. backend selects the export pool.
    Raises ValueError for inconsistent sample identities or timing.
    """
    if batch_size is not None and _integer(batch_size, "batch_size") < 1:
        raise ValueError("batch_size must be positive")
    if _integer(read_workers, "read_workers") < 1:
        raise ValueError("read_workers must be positive")
    if batch_size is None and read_workers != 1:
        raise ValueError("Set batch_size when specifying read_workers")
    with TemporaryDirectory(dir=directory, prefix="tactics2d-") as tmp:
        start = perf_counter()
        manifest = builder.export(
            tmp,
            duration_s=duration_s,
            fps=fps,
            format=format,
            workers=workers,
            backend=backend,
            **options,
        )
        elapsed = perf_counter() - start
        count = validate_manifests(manifest)
        latencies = []
        total = empty = derived = 0
        with manifest.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                path = manifest.parent / row["file"]
                total += path.stat().st_size
                start = perf_counter()
                scene = Scenario.load(path)
                latencies.append(perf_counter() - start)
                if (
                    scene.id_ != row["id"]
                    or scene.time_range != (int(row["start_ms"]), int(row["stop_ms_exclusive"]))
                    or scene.num_frames != int(row["frames"])
                    or scene.num_participants != int(row["participants"])
                ):
                    raise ValueError(f"Manifest mismatch for {path.name}")
                empty += int(row["empty_frames"])
                derived += int(row["interpolated_only_frames"])
                del scene
        batch_seconds = None
        if batch_size is not None:
            catalog = ScenarioCatalog(manifest)
            start = perf_counter()
            loaded = sum(
                len(batch) for batch in catalog.iter_batches(batch_size, workers=read_workers)
            )
            batch_seconds = perf_counter() - start
            if loaded != count:
                raise ValueError("Batch read count mismatch")
        latencies.sort()
        return ExportBenchmark(
            recording_id=builder.recording_id,
            compression_level=options.get("compression_level"),
            backend=backend,
            batch_size=batch_size,
            read_workers=read_workers,
            batch_read_seconds=batch_seconds,
            format=format,
            workers=workers,
            duration_s=float(duration_s),
            fps=float(fps),
            samples=count,
            sample_bytes=total,
            export_seconds=elapsed,
            read_seconds=sum(latencies),
            load_p50_ms=median(latencies) * 1000,
            load_p95_ms=latencies[ceil(count * 0.95) - 1] * 1000,
            empty_frames=empty,
            interpolated_only_frames=derived,
        )
