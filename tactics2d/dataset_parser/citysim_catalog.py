# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Load quality-screened CitySim scenes without importing any code from the resource pack."""

import csv
import hashlib
import json
from pathlib import Path

from .parse_citysim import CitySimParser


def _file_sha256(path):
    """Stream a recording or catalog asset without buffering the whole file."""
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**21), b""):
            sha.update(block)
    return sha.hexdigest()


def _check(path, expected):
    if _file_sha256(path) != expected:
        raise ValueError(f"CitySim checksum mismatch for {path}")
    return path


class CitySimCatalog:
    """Read a trusted, unpacked CitySim 4.0 or 5.0 resource directory.

    The package must include its manifest, catalog and quality reports. Bind the
    original recordings beside their configuration or pass source to load_window.
    Window times are absolute milliseconds on the original 10 Hz sampling grid.
    Geographic sites use projected XY metres. Local coordinates use metres with
    X right and Y down. This class never executes packaged Python scripts.
    """

    def __init__(self, package: str | Path):
        """Check the indices in package against its SHA-256 manifest.

        Raises:
            OSError: A required resource cannot be read.
            ValueError: The version, indices or checksums are invalid.
        """
        self._root = Path(package)
        manifest = json.loads((self._root / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("version") not in ("4.0", "5.0"):
            raise ValueError("Expected a CitySim 4.0 or 5.0 manifest")
        self._hashes = manifest["sha256"]
        with self._asset("report/recordings.csv").open(encoding="utf-8-sig", newline="") as f:
            self._records = {}
            for row in csv.DictReader(f):
                if row["file"] in self._records:
                    raise ValueError(f"Duplicate CitySim recording {row['file']}")
                self._records[row["file"]] = row
        with self._asset("report/windows.csv").open(encoding="utf-8-sig", newline="") as f:
            grades = {}
            for row in csv.DictReader(f):
                key = (row["file"], int(row["start_ms"]))
                if key in grades:
                    raise ValueError(f"Duplicate CitySim grade {key}")
                grades[key] = row["grade"]
        self._index = {}
        with self._asset("catalog/windows.jsonl").open(encoding="utf-8") as f:
            for line in f:
                w = json.loads(line)
                key = (w["file"], w["start_ms"])
                rating = grades.pop(key, None)
                if (
                    rating not in ("A", "B", "C")
                    or not isinstance(w["projected"], bool)
                    or not isinstance(w["start_ms"], int)
                    or w["start_ms"] < 0
                    or w["start_ms"] % 100
                    or w["end_ms"] != w["start_ms"] + 3900
                ):
                    raise ValueError(f"Invalid CitySim window {key}")
                self._index[key] = (rating, tuple(w["target_track_ids"]), w["projected"])
        if grades:
            raise ValueError("CitySim windows and grades do not match")

    def _asset(self, name):
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or name not in self._hashes:
            raise ValueError(f"Unregistered CitySim asset {name}")
        return _check(self._root / path, self._hashes[name])

    def _location(self, recording, mode):
        r = self._records.get(recording)
        if not r or r["mode"] not in ("joint", "track_only") or Path(recording).name != recording:
            raise ValueError(f"Unknown or quarantined CitySim recording {recording}")
        if mode not in ("local", "joint") or (mode == "joint" and r["mode"] != "joint"):
            raise ValueError(f"Unavailable CitySim mode {mode} for {recording}")
        site = r["site"]
        if not site or Path(site).name != site or site in (".", ".."):
            raise ValueError(f"Invalid CitySim site {site}")
        prefix = "CitySim" if mode == "joint" else "tracks/CitySim"
        return f"{prefix}/{site}"

    def windows(self, recording: str, *, mode: str = "joint", quality: str = "A") -> list[int]:
        """Return sorted eligible start times in ms for an exact CSV basename.

        Use mode 'joint' for projected data or 'local' for the image plane.
        Quality 'A' excludes all flagged windows, 'AB' includes warnings and
        'all' includes windows requiring review. Invalid selections raise ValueError.
        """
        folder = self._location(recording, mode)
        if quality not in ("A", "AB", "all"):
            raise ValueError("Expected A, AB or all")
        return sorted(
            t
            for (file, t), (grade, _, proj) in self._index.items()
            if file == f"{folder}/{recording}"
            and proj == (mode == "joint")
            and (quality == "all" or grade in quality)
        )

    def load_window(
        self,
        recording: str,
        start_ms: int,
        *,
        mode: str = "joint",
        quality: str = "A",
        source: str | Path | None = None,
    ) -> tuple[dict, tuple[int, ...], Path | None]:
        """Load a selected four-second scene, including all observed neighbours.

        Args:
            recording: Original CSV basename.
            start_ms: Exact absolute start time returned by windows.
            mode: 'joint' (projected XY) or 'local' (image axes).
            quality: Selection used by windows, default 'A'.
            source: Optional path to the original CSV instead of its bound link.

        Returns:
            Participants keyed by vehicle ID, complete target IDs, and the
            verified OpenDRIVE path or None in local mode.

        Raises:
            ValueError: Window unavailable, checksum mismatch or unexpected target frames.
            OSError: The source or an asset cannot be read.
        """
        if start_ms not in self.windows(recording, mode=mode, quality=quality):
            raise ValueError(f"No eligible window for {recording} at {start_ms} ms")
        folder = self._location(recording, mode)
        config = self._asset(f"catalog/{folder}/citysim.json")
        parser = CitySimParser.from_config(config)
        if (parser.xodr_file is not None) != (mode == "joint") or parser.target_fps != 10:
            raise ValueError(f"Inconsistent configuration for {recording}")
        if parser.xodr_file is not None:
            self._asset(f"catalog/{folder}/{parser.xodr_file.name}")
        path = Path(source) if source is not None else config.parent / recording
        _check(path, self._records[recording]["sha256"])
        agents, _ = parser.parse_trajectory(
            path.name, str(path.parent), (start_ms, start_ms + 3900)
        )
        frames = list(range(start_ms, start_ms + 4000, 100))
        targets = tuple(sorted(k for k, p in agents.items() if p.trajectory.frames == frames))
        if not targets or targets != self._index[f"{folder}/{recording}", start_ms][1]:
            raise ValueError(f"Unexpected target frames for {recording} at {start_ms} ms")
        return agents, targets, parser.xodr_file

    def local_lanes(self, recording: str) -> dict:
        """Read the local directed lane graph for a V5 site without GPS.

        Each lane contains left, right and center XY samples in metres (Y down)
        in travel order. Successors are observed longitudinal joins. Raises
        ValueError for an unsupported recording, missing graph or invalid axes.
        """
        folder = self._location(recording, "local")
        path = self._asset(f"catalog/{folder}/lane_graph.json")
        graph = json.loads(path.read_text(encoding="utf-8"))
        if (
            graph["site"] != self._records[recording]["site"]
            or graph["unit"] != "m"
            or graph["axis"] != "image X right, Y down"
        ):
            raise ValueError(f"Invalid local coordinates for {recording}")
        return graph
