# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Build reference geometry for one SWIFTraj recording, without extracting archives."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl
import shapely as sh
from shapely.geometry import LineString, Polygon, mapping

from tactics2d.dataset_parser.parse_swiftraj import _read


def _coverage(xy):
    # Rasterize observed centres into 2 m cells. Merge horizontal runs before union.
    bins = np.floor(xy / 2).astype(np.int64)
    x, y = bins.T
    stride = int(x.max() - x.min()) + 2
    codes = np.unique(y * stride + (x - x.min()))
    edges = np.diff(codes) != 1
    rows, starts = np.divmod(codes[np.r_[True, edges]], stride)
    ends = codes[np.r_[edges, True]] % stride
    boxes = sh.box(2 * (starts + x.min()), 2 * rows, 2 * (ends + x.min() + 1), 2 * (rows + 1))
    return sh.get_parts(sh.union_all(boxes))


def _references(data, dt):
    """Keep one long observed path per positive lane ID for inspection only."""
    # Split on changes of vehicle, lane, missing frames and implausible jumps.
    ordered = data.sort(["vehicle_id", "frame_index"])
    cut = (
        (pl.col("vehicle_id").diff() != 0)
        | (pl.col("lane_id").diff() != 0)
        | (pl.col("frame_index").diff() != 1)
        | (pl.col("ground_x").diff() ** 2 + pl.col("ground_y").diff() ** 2 > (70 * dt) ** 2)
    )
    ordered = ordered.with_columns(cut.fill_null(True).cast(pl.Int64).cum_sum().alias("run"))
    runs = (
        ordered.filter(pl.col("lane_id") > 0)
        .group_by("lane_id", "run")
        .agg(
            pl.len().alias("count"),
            (
                (pl.col("ground_x").last() - pl.col("ground_x").first()) ** 2
                + (pl.col("ground_y").last() - pl.col("ground_y").first()) ** 2
            ).alias("span"),
        )
        .filter((pl.col("count") >= 5) & (pl.col("span") >= 25))
        .sort(["span", "run"], descending=[True, False])
        .unique("lane_id", keep="first")
    )
    for lane, run in runs.select("lane_id", "run").sort("lane_id").iter_rows():
        points = ordered.filter(pl.col("run") == run).select("ground_x", "ground_y").to_numpy()
        yield lane, LineString(points)


def _max_residual_m(pairs, matrix):
    """Check all correspondences without allocating a second recording-sized array."""
    max_error_m = 0.0
    for start in range(0, len(pairs), 50_000):
        batch = pairs[start : start + 50_000]
        residual = batch[:, :2] @ matrix[:2]
        residual += matrix[2]
        residual -= batch[:, 2:]
        max_error_m = np.maximum(max_error_m, np.hypot(*residual.T).max())
    return float(max_error_m)


def _calibrate(data):
    pairs = data.select("pixel_x", "pixel_y", "ground_x", "ground_y").to_numpy()
    if len(pairs) < 6 or not np.isfinite(pairs).all():
        raise ValueError("Missing or invalid pixel/ground correspondences")
    # A narrow track can give a full-rank fit that extrapolates poorly across the road.
    # Retry with all pairs if the sample fails either the rank or the residual check.
    for sample in (pairs[::2][:50_000], pairs):
        design = np.ones((len(sample), 3))
        design[:, :2] = sample[:, :2]
        matrix, _, rank, _ = np.linalg.lstsq(design, sample[:, 2:], rcond=None)
        if rank < 3 or np.linalg.matrix_rank(matrix[:2]) < 2:
            continue
        error_m = _max_residual_m(pairs, matrix)
        if error_m <= 0.05:
            return matrix, error_m
        if sample is pairs:
            raise ValueError(f"Pixel/ground residual exceeds 5 cm: {error_m} m")
    raise ValueError("Degenerate pixel/ground calibration")


def build(source: Path, *, allow_partial=False):
    """Return a local-metre map document. Invalid polygons require explicit exclusion."""
    config = None
    if source.suffix == ".zip":
        with ZipFile(source) as archive:
            names = [
                n
                for n in archive.namelist()
                if Path(n).name.startswith("road_config_") and n.endswith(".json")
            ]
            if len(names) > 1:
                raise ValueError(f"Ambiguous road configuration in {source}")
            if names:
                config = json.loads(archive.read(names[0]))
    meta, data = _read(source, pixels=config is not None, lanes=config is None)
    return _layers(meta, data, config, allow_partial)


def _project_shape(item, matrix, geometry):
    """Validate source coordinates and the resulting geometry as one operation."""
    pixels = np.asarray(item["points"], dtype=float)
    if pixels.ndim != 2 or pixels.shape[1] != 2 or not np.isfinite(pixels).all():
        raise ValueError("Expected finite XY pixel pairs")
    points = pixels @ matrix[:2] + matrix[2]
    if not np.isfinite(points).all():
        raise ValueError("Nonfinite ground coordinates")
    geom = geometry(points)
    if not geom.is_valid or geom.is_empty:
        raise ValueError(sh.is_valid_reason(geom))
    return geom


def _layers(meta, data, config, allow_partial):
    result = dict(
        schema="swiftraj-map/1",
        unit="m",
        recording=meta["data_file_name"],
        frame_interval=meta["frame_interval"],
        start_timestamp_ms=meta["start_timestamp_ms"],
        observations=data.height,
        features=[],
        excluded=[],
    )

    if "declared_recording" in meta:
        result["declared_recording"] = meta["declared_recording"]
    if meta.get("missing_coordinates"):
        result["excluded"].append(f"{meta['missing_coordinates']} missing ground positions")

    def add(index, label, geom):
        result["features"].append(dict(id=f"swift-{index}", label=label, geometry=mapping(geom)))

    if config is None:
        xy = data.select("ground_x", "ground_y").to_numpy()
        if not len(xy) or not np.isfinite(xy).all():
            raise ValueError("Expected finite observed ground coordinates")
        result.update(layer="observed_coverage", cell_size_m=2)
        for i, poly in enumerate(_coverage(xy)):
            add(i, "observed_coverage", poly)
        for lane, line in _references(data, float(meta["frame_interval"])):
            add(f"trace-{lane}", f"observed_trace_{lane}", line)
    else:
        matrix, error = _calibrate(data)
        result.update(layer="annotations", pixel_to_ground=matrix.tolist(), max_error_m=error)
        for i, item in enumerate(config["shapes"]):
            label = item["label"]
            category = label.split("_")[0]
            kind = item["shape_type"]
            if kind == "linestrip" and category in {"drivingline", "laneline"}:
                geometry = LineString
            elif kind == "polygon" and category in {"road", "workzone", "lane"}:
                geometry = Polygon
            else:
                continue
            try:
                geom = _project_shape(item, matrix, geometry)
            except (KeyError, TypeError, ValueError, OverflowError, sh.errors.ShapelyError) as exc:
                reason = f"{result['recording']} shape {i} ({label}): {exc}"
                if not allow_partial:
                    raise ValueError(reason) from exc
                result["excluded"].append(reason)
                continue
            add(i, label, geom)
    if not result["features"]:
        raise ValueError(f"No reference geometry in {result['recording']}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--allow-partial", action="store_true", help="Report and omit invalid shapes"
    )
    args = parser.parse_args()
    document = build(args.recording, allow_partial=args.allow_partial)
    payload = json.dumps(document, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(payload)
