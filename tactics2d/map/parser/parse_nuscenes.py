# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Read nuScenes expansion map geometry in the original metric frame."""

import json
import warnings
from collections import Counter, defaultdict
from copy import copy
from itertools import groupby
from pathlib import Path

import numpy as np
from shapely import (
    LineString,
    MultiPolygon,
    Point,
    Polygon,
    get_parts,
    is_valid_reason,
    make_valid,
    prepare,
    remove_repeated_points,
)

from tactics2d.interpolator import DubinsPath

from ..element import Area, Lane, Map, Regulatory, RoadLine
from ..element.lane import link_lanes
from ..extraction.selection import check_region


def _surfaces(data):
    # Queenstown has two drivable area records referencing a single null polygon token.
    sources = defaultdict(list)
    for row in data.get("drivable_area", []):
        for polygon in row["polygon_tokens"]:
            sources[polygon].append(row["token"])
    for polygon, ids in sources.items():
        yield "drivable_area", "drivable_area", dict(
            token=ids[0], polygon_token=polygon, source_ids=ids
        )

    for row in data.get("stop_line", []):
        kind = row["stop_line_type"]
        subtype = {"TRAFFIC_LIGHT": "stop_line", "PED_CROSSING": "crosswalk_stop_line"}.get(
            kind, kind.lower()
        )
        yield "stop_line", subtype, dict(row)

    for layer, subtype in (
        ("road_segment", "intersection"),
        ("lane", "road"),
        ("lane_connector", "lane_connector"),
        ("carpark_area", "parking"),
        ("walkway", "walkway"),
        ("ped_crossing", "crosswalk"),
    ):
        for row in data.get(layer, []):
            if layer == "road_segment" and not row["is_intersection"]:
                continue
            tags = dict(token=row["token"], polygon_token=row["polygon_token"])
            if layer == "lane":
                tags["lane_type"] = row["lane_type"]
            yield layer, subtype, tags


def _markings(data, lines):
    for row in data.get("road_divider", []):
        tags = dict(layer="road_divider", token=row["token"], line_token=row["line_token"])
        yield lines[row["line_token"]], "road_border", "divider", tags
    for row in data.get("lane_divider", []):
        # A node describes its outgoing edge. The final node may have no style.
        tokens = lines[row["line_token"]]
        styles = {s["node_token"]: s["segment_type"] for s in row["lane_divider_segments"]}
        for style, edges in groupby(range(len(tokens) - 1), key=lambda i: styles[tokens[i]]):
            if style == "NIL":
                continue
            indices = list(edges)
            tags = dict(
                layer="lane_divider",
                token=row["token"],
                line_token=row["line_token"],
                segment_type=style,
            )
            subtype = style.split("_")[1].lower()
            yield tokens[indices[0] : indices[-1] + 2], "line_thin", subtype, tags


def _centerline(token, curves):
    if not curves:
        return None
    samples = []
    for curve in curves:
        radius = curve["radius"]
        if radius <= 0 or not np.isfinite(radius):
            raise ValueError(f"Invalid arc radius for lane {token}")
        # The map stores metres. DubinsPath expects lengths normalized by the turn radius.
        path = DubinsPath(np.asarray(curve["segment_length"]) / radius, curve["shape"], radius)
        x, y, yaw = curve["start_pose"]
        path.sample(np.array([x, y]), yaw, step_size=0.5)
        samples.append(path.curve)
    samples.append(curves[-1]["end_pose"][:2])
    center = remove_repeated_points(LineString(np.vstack(samples)), tolerance=1e-8)
    if not center.is_valid:
        raise ValueError(f"Invalid centerline for lane {token}")
    return center


def _parts(shape, clip):
    if clip is None or clip.covers(shape):
        return [shape]
    return [
        part
        for part in get_parts(shape.intersection(clip))
        if isinstance(part, type(shape)) and not part.is_empty and part.length > 0
    ]


def _part_id(tags, counts):
    token = tags["token"]
    part = counts[token]
    counts[token] += 1
    return (token if not part else f"{token}:{part}"), dict(tags, part=part)


def _add_lights(road, data, nodes, lines, clip):
    for row in data.get("traffic_light", []):
        line = LineString([nodes[n] for n in lines[row["line_token"]]])
        if clip is not None:
            line = clip.intersection(line)
            if line.is_empty or not line.length:
                continue
        road.add_regulatory(
            Regulatory(
                row["token"],
                subtype="traffic_light",
                dynamic=True,
                position=line.centroid,
                custom_tags=dict(row, layer="traffic_light", geometry=line),
            )
        )


def _add_surfaces(road, data, nodes, clip, path):
    polygons = {row["token"]: row for row in data["polygon"]}
    counts = Counter()
    connectivity = data.get("connectivity", {})
    starts, ends = {}, {}
    for layer, subtype, tags in _surfaces(data):
        tags["layer"] = layer
        token = tags["token"]
        source = polygons[tags["polygon_token"]]
        shape = Polygon(
            [nodes[n] for n in source["exterior_node_tokens"]],
            [[nodes[n] for n in hole["node_tokens"]] for hole in source.get("holes", [])],
        )
        if clip is not None and not clip.intersects(shape):
            continue
        if not shape.is_valid:
            reason = f"{path.stem} polygon {source['token']}: {is_valid_reason(shape)}"
            # One Boston walkway has touching rings. Require exactly the source linework.
            valid = make_valid(shape)
            if not isinstance(valid, Polygon) or not valid.boundary.equals(shape.boundary):
                raise ValueError(reason)
            warnings.warn(f"{reason}. Recovered one polygon with identical boundary.", stacklevel=3)
            tags["repaired"] = True
            shape = valid
        parts = _parts(shape, clip)
        if not parts:
            continue
        if layer not in ("lane", "lane_connector"):
            for part in parts:
                key, attrs = _part_id(tags, counts)
                if layer == "stop_line":
                    # Preserve every source token, but only link signals in the selected region.
                    attrs["traffic_light_ids"] = [
                        t for t in tags.get("traffic_light_tokens", []) if t in road.regulations
                    ]
                    attrs["geometry"] = part
                    road.add_regulatory(
                        Regulatory(key, subtype=subtype, position=part.centroid, custom_tags=attrs)
                    )
                else:
                    road.add_area(Area(key, part, subtype=subtype, custom_tags=attrs))
            continue

        original = _centerline(token, data.get("arcline_path_3", {}).get(token))
        for part in parts:
            key, attrs = _part_id(tags, counts)
            if part.interiors:
                raise ValueError(f"{path.stem} lane {token} cannot represent polygon holes")
            attrs["connectivity"] = connectivity.get(token, {})
            center = original
            # Only retain connections whose original travel endpoints survived cropping.
            if part is shape:
                starts[token] = ends[token] = key
            elif center is not None:
                if part.covers(Point(center.coords[0])):
                    starts[token] = key
                if part.covers(Point(center.coords[-1])):
                    ends[token] = key
                lines = _parts(center, part)
                center = lines[0] if len(lines) == 1 else None
            road.add_lane(
                Lane(
                    key,
                    geometry=part.exterior,
                    subtype=subtype,
                    centerline=center,
                    custom_tags=attrs,
                )
            )

    for token, key in ends.items():
        for successor in connectivity.get(token, {}).get("outgoing", []):
            if successor in starts:
                link_lanes(road.lanes[key], road.lanes[starts[successor]])


class NuScenesMapParser:
    """Read standalone nuScenes v1.3 expansion maps in their original metric frame."""

    def parse(
        self,
        file_path: str | Path,
        folder: str | Path | None = None,
        *,
        region: Polygon | MultiPolygon | None = None,
    ) -> Map:
        """Read a vector map, optionally clipping its geometry during import.

        Args:
            file_path: JSON path or location name such as "boston-seaport".
            folder: Dataset root, metadata directory or expansion map directory
                for a relative path or location name.
            region: Optional polygon in map metres, as for Map.extract().

        Returns:
            A map with source layers, tokens and part numbers in custom_tags.
                Lane links outside the clip remain in the source connectivity only.

        Raises:
            ValueError: Unsupported map version, invalid region or ambiguous outline.
        """
        path = Path(file_path)
        if not path.suffix:
            path = path.with_suffix(".json")
        if folder is not None and not path.is_absolute():
            root = Path(folder)
            if (root / "scene.json").is_file():
                root = root.parent
            if (root / "maps/expansion").is_dir() and len(path.parts) == 1:
                root = root / "maps/expansion"
            path = root / path
        clip = None
        if region is not None:
            # Shapely prepares the geometry in place.
            clip = copy(check_region(region))
            prepare(clip)

        data = json.loads(path.read_bytes())
        if data.get("version") != "1.3":
            raise ValueError(f"Expected a nuScenes v1.3 map at {path}")
        nodes = {p["token"]: (p["x"], p["y"]) for p in data["node"]}
        lines = {row["token"]: row["node_tokens"] for row in data.get("line", [])}
        road = Map(name=path.stem)
        with road.batch_load():
            _add_lights(road, data, nodes, lines, clip)
            _add_surfaces(road, data, nodes, clip, path)
            counts = Counter()
            for tokens, kind, subtype, tags in _markings(data, lines):
                line = LineString([nodes[n] for n in tokens])
                if clip is not None and not clip.intersects(line):
                    continue
                for part in _parts(line, clip):
                    key, attrs = _part_id(tags, counts)
                    road.add_roadline(
                        RoadLine(key, part, type_=kind, subtype=subtype, custom_tags=attrs)
                    )
        return road
