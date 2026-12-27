# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Build a CitySimCatalog index for one original recording without copying the CSV."""

import argparse
import csv
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl
import shapely as sh

from tactics2d.dataset_parser import CitySimParser
from tactics2d.map.parser import XODRParser

RISK = {"jump", "speed", "outside", "gap", "missing_gps", "nonfinite", "duplicate"}


def grade(reasons):
    """Grade the entire window, including partial tracks."""
    return "C" if RISK.intersection(reasons) else "B" if reasons else "A"


def flags(a):
    """Return per-point motion alerts for [x m,y m,yaw rad,speed m/s,id,time ms]."""
    n = len(a)
    car, t = a[:, 4], a[:, 5]
    dt = np.diff(t)
    same = np.diff(car) == 0
    if np.any(same & (dt <= 0)) or np.any(np.diff(car) < 0):
        raise ValueError("Unordered or duplicate car/time")
    step = np.linalg.norm(np.diff(a[:, :2], axis=0), axis=1)
    v = a[:, 3]
    gap = same & (dt != 100)
    jump = same & (dt == 100) & ((step > 7) | (step > 0.05 * (v[1:] + v[:-1]) + 2))
    d = a[10:, :2] - a[:-10, :2]
    dist = np.linalg.norm(d, axis=1)
    continuous = (car[:-10] == car[10:]) & (t[10:] - t[:-10] == 1000)
    yaw = abs((np.arctan2(d[:, 1], d[:, 0]) - a[:-10, 2] + np.pi) % (2 * np.pi) - np.pi)

    def both(m, offset):
        z = np.zeros(n, bool)
        z[offset:] |= m
        z[:-offset] |= m
        return z

    return dict(
        gap=both(gap, 1),
        jump=both(jump, 1),
        speed=(v < 0) | (v > 70),
        yaw=both(continuous & (dist >= 5) & (yaw > np.deg2rad(50)), 10),
        speed_delta=both(continuous & (abs(dist - (v[10:] + v[:-10]) / 2) > 8), 10),
    )


def table(file, header, rows):
    with file.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header.split())
        w.writerows(rows)


def digest(path):
    """Stream the SHA-256 of a recording or catalog asset."""
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**21), b""):
            sha.update(block)
    return sha.hexdigest()


def driving_surface(path):
    """Read the union of driving lanes in map metres, refusing invalid boundaries."""
    polygons = []
    for key, lane in XODRParser().parse(str(path)).lanes.items():
        if lane.subtype != "driving":
            continue
        if lane.geometry is None:
            raise ValueError(f"{path}: missing geometry for driving lane {key}")
        polygon = sh.Polygon(lane.geometry)
        if not polygon.is_valid or polygon.area <= 0:
            raise ValueError(f"{path}: invalid driving lane {key}")
        polygons.append(polygon)
    if not polygons:
        raise ValueError(f"{path}: no driving lanes")
    surface = sh.union_all(polygons)
    sh.prepare(surface)
    return surface


def raw_issues(source, parser):
    """Inspect source keys and GPS sentinels before 10 Hz downsampling."""
    fields = ["carId", "frameNum"]
    if parser.xodr_file is not None:
        fields += ["carCenterLon", "carCenterLat"]
    raw = pl.read_csv(source, columns=fields, infer_schema_length=2000).sort(["carId", "frameNum"])
    car = raw["carId"].to_numpy()
    if not np.isfinite(car).all() or (car % 1 != 0).any():
        raise ValueError(f"Invalid CitySim carId in {source}")
    frame = raw["frameNum"].to_numpy()
    dt = np.diff(frame)
    same = np.diff(car) == 0
    if np.any(same & (dt == 0)):
        raise ValueError(f"Duplicate CitySim carId/frameNum in {source}")
    for i in np.flatnonzero(same & (dt > 1)):
        for j in (i, i + 1):
            yield int(frame[j]) * 1000 // parser.fps, int(car[j]), "raw_gap"
    if parser.xodr_file is not None:
        missing = (raw["carCenterLon"] == -1) & (raw["carCenterLat"] == -1)
        for i in np.flatnonzero(missing.to_numpy()):
            yield int(frame[i]) * 1000 // parser.fps, int(car[i]), "missing_gps"


def local_surface(path, site):
    """Validate local lane annotations before testing centres in image coordinates."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if (
        data.get("site") != site
        or data.get("axis") != "image X right, Y down"
        or data.get("unit") != "m"
    ):
        raise ValueError(f"Invalid local coordinates in {path}")
    polygons = [sh.Polygon(item["xy"]) for item in data["polygons"]]
    if not polygons or any(not polygon.is_valid or polygon.area <= 0 for polygon in polygons):
        raise ValueError(f"Invalid local lane polygons in {path}")
    surface = sh.union_all(polygons)
    sh.prepare(surface)
    return surface


def screen(source, parser, regions=None):
    """Yield disjoint (start ms, complete IDs, flagged IDs by reason) tuples."""
    df = parser._read_tracks(source)
    if df.is_empty():
        raise ValueError(f"No samples on the 10 Hz grid in {source}")
    a = df.select(
        "carCenterX (m)",
        "carCenterY (m)",
        "heading (radian)",
        "speed (m/s)",
        "carId",
        "frameNum (ms)",
    ).to_numpy()
    mask = flags(a)
    if parser.xodr_file is not None:
        mask["outside"] = ~sh.intersects_xy(driving_surface(parser.xodr_file), *a[:, :2].T)
    elif regions is not None:
        mask["local_out"] = ~sh.intersects_xy(
            local_surface(regions, regions.parent.name), *a[:, :2].T
        )
    start = int(a[:, 5].min())
    alerts = defaultdict(lambda: defaultdict(set))
    for t, car, reason in raw_issues(source, parser):
        alerts[(t - start) // 4000][reason].add(car)
    bins = (a[:, 5].astype(np.int64) - start) // 4000
    for reason, hit in mask.items():
        for i in np.flatnonzero(hit):
            alerts[bins[i]][reason].add(int(a[i, 4]))
    # Keys are unique on the 100 ms grid. Forty samples fill a complete window.
    counts = (
        df.select(((pl.col("frameNum (ms)") - start) // 4000).alias("window"), "carId")
        .group_by("window", "carId")
        .len()
    )
    targets = defaultdict(list)
    for window, car, _ in counts.filter(pl.col("len") == 40).iter_rows():
        targets[window].append(int(car))
    for window in sorted(targets):
        yield start + window * 4000, sorted(targets[window]), alerts[window]


def build(source: Path, config: Path, output: Path):
    """Create a new index directory, preserving source CSV and calibration files."""
    # Preserve named site aliases and symlinked configs. Only a trailing parent
    # traversal needs a filesystem lookup to recover the directory name.
    config = config.absolute()
    if config.parent.name == "..":
        config = config.parent.resolve(strict=True) / config.name
    site = config.parent.name
    if not site:
        raise ValueError(f"CitySim configuration needs a named site directory: {config}")
    parser = CitySimParser.from_config(config)
    if parser.target_fps != 10:
        raise ValueError("Set target_fps to 10 in the recording configuration")
    projected = parser.xodr_file is not None
    prefix = "CitySim" if projected else "tracks/CitySim"
    folder = f"{prefix}/{site}"
    name = f"{folder}/{source.name}"
    windows, ratings = [], []
    checksum = digest(source)
    regions = config.parent / "lane_regions.json"
    if projected or not regions.is_file():
        regions = None
    for t, ids, reasons in screen(source, parser, regions):
        windows.append(
            dict(file=name, start_ms=t, end_ms=t + 3900, target_track_ids=ids, projected=projected)
        )
        flagged = set().union(*reasons.values())
        ratings.append(
            [
                name,
                t,
                grade(reasons),
                "|".join(sorted(reasons)),
                sorted(flagged.intersection(ids)),
                sorted(flagged.difference(ids)),
            ]
        )
    if not windows:
        raise ValueError(f"No complete four-second targets in {source}")
    if checksum != digest(source):
        raise ValueError(f"Recording changed during indexing: {source}")
    output.mkdir(parents=True, exist_ok=False)
    assets = output / "catalog" / folder
    assets.mkdir(parents=True)
    shutil.copyfile(config, assets / "citysim.json")
    if projected:
        shutil.copyfile(parser.xodr_file, assets / parser.xodr_file.name)
    elif regions is not None:
        shutil.copyfile(regions, assets / regions.name)
        graph = config.parent / "lane_graph.json"
        if graph.is_file():
            shutil.copyfile(graph, assets / graph.name)
    report = output / "report"
    report.mkdir()
    table(
        report / "recordings.csv",
        "file mode site sha256",
        [[source.name, "joint" if projected else "track_only", site, checksum]],
    )
    table(report / "windows.csv", "file start_ms grade reasons targets neighbours", ratings)
    with (output / "catalog/windows.jsonl").open("w", encoding="utf-8") as f:
        for record in windows:
            print(json.dumps(record), file=f)
    hashes = {p.relative_to(output).as_posix(): digest(p) for p in output.rglob("*") if p.is_file()}
    (output / "manifest.json").write_text(
        json.dumps({"version": "5.0", "sha256": hashes}, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "config", "output"):
        cli.add_argument(arg, type=Path)
    args = cli.parse_args()
    build(args.source, args.config, args.output)
