# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Clip individual map geometries in travel order."""

from copy import deepcopy

from shapely.geometry import LinearRing, LineString, Point, Polygon


def boundary_ids(element):
    return {key for ids in element.line_ids.values() for key in ids}


def lane_shape(lane):
    """Use a lane's filled footprint, falling back to its explicit travel line."""
    if lane.geometry is None:
        return lane.explicit_centerline
    return Polygon(lane.geometry) if isinstance(lane.geometry, LinearRing) else lane.geometry


def clip_line(line, region, key):
    if region.covers(line):
        return line
    part = line.intersection(region)
    if not isinstance(part, LineString) or part.is_empty or part.length == 0:
        raise ValueError(f"Cannot clip {key!r} to one connected line. Enlarge ROI or use select")
    if line.project(Point(part.coords[0])) > line.project(Point(part.coords[-1])):
        part = part.reverse()
    return part


def _clip_lane(lane, region):
    shape = lane_shape(lane)
    if shape is not None and region.covers(shape):
        return
    if shape is None or not shape.is_valid:
        raise ValueError(f"Cannot clip invalid outline on lane {lane.id_!r}")
    tags = lane.custom_tags or {}
    if tags.get("access_segments") or any(tags.get("boundary_segments", {}).values()):
        raise ValueError(f"Cannot rebase segmented rules on lane {lane.id_!r}. Use select")
    if lane.left_side is None or lane.right_side is None:
        raise ValueError(f"Lane {lane.id_!r} has no paired sides for clipping")
    left = clip_line(lane.left_side, region, lane.id_)
    right = clip_line(lane.right_side, region, lane.id_)
    ring = LinearRing([*left.coords, *reversed(right.coords)])
    expected = shape.intersection(region)
    polygon = Polygon(ring)
    if (
        not polygon.is_valid
        or not isinstance(expected, Polygon)
        or polygon.symmetric_difference(expected).area > 1e-7
        or not region.buffer(1e-7).covers(polygon)
    ):
        raise ValueError(f"Ambiguous clipped outline for lane {lane.id_!r}")
    lane.geometry = ring
    lane.left_side = left
    lane.right_side = right
    center = lane.explicit_centerline
    lane.set_centerline(clip_line(center, region, lane.id_) if center is not None else None)


def local_lane(original, region, clip, cuts):
    key = original.id_
    lane = deepcopy(original)
    if clip:
        _clip_lane(lane, region)
        for offset, end in ((0, "start"), (-1, "end")):
            if any(
                getattr(original, side).coords[offset] != getattr(lane, side).coords[offset]
                for side in ("left_side", "right_side")
                if getattr(lane, side) is not None
            ):
                cuts.add((key, end))
    return lane


def local_area(original, region, clip):
    key = original.id_
    area = deepcopy(original)
    if clip and not region.covers(area.geometry):
        part = region.intersection(area.geometry)
        if not isinstance(part, Polygon) or boundary_ids(area):
            raise ValueError(f"Cannot safely clip area {key!r} with split or referenced edges")
        area.geometry = part
    return area
