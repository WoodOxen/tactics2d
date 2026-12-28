# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Plan shared road surfaces and exposed interfaces."""

from dataclasses import dataclass

import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.ops import substring, unary_union

from tactics2d.geometry.spatial import left_normal


class InterfaceExposureError(RuntimeError):
    """Identify an interface requiring joint planning across its road."""

    def __init__(self, key, cap, *, report=None, replay=None):
        self.key = key
        self.cap = cap
        self.report = report
        self.replay = replay
        super().__init__(f"shared interface {key} cannot be exposed within {cap:.3f} m")


@dataclass(frozen=True)
class RoadRegion:
    """Store a common road surface and outward arc-length stations."""

    pavement: Polygon
    stations: dict


def sample_interface_frame(line, station, *, half_window_m=0.125):
    """Sample a point in metres and heading in counterclockwise radians.

    ``half_window_m`` is the positive tangent sampling distance on each side;
    samples are clipped to the line ends. The default preserves road interfaces.
    """
    if not np.isfinite(half_window_m) or half_window_m <= 0:
        raise ValueError("half_window_m must be finite and positive")
    if not np.isfinite(station) or station < -1e-8 or station > line.length + 1e-8:
        raise ValueError(f"interface station {station} is outside road length {line.length}")
    station = float(np.clip(station, 0.0, line.length))
    point = np.asarray(line.interpolate(station).coords[0])
    before = np.asarray(line.interpolate(max(0.0, station - half_window_m)).coords[0])
    after = np.asarray(line.interpolate(min(line.length, station + half_window_m)).coords[0])
    direction = after - before
    return point, float(np.arctan2(direction[1], direction[0]))


def road_cross_section(line, station, half_width_m) -> LineString:
    """Return a right-to-left cross-section at a metre station on the road reference."""
    point, heading = sample_interface_frame(line, station)
    offset = half_width_m * left_normal(heading)
    return LineString([point - offset, point + offset])


def road_station(line, width, distance, cache):
    """Split an outward road at an arc distance into strip, section and retained tail.

    The reference line, half width and station use metres. Share the supplied
    cache within one layout search. A station outside the line raises ValueError.
    """
    key = line, width, distance
    if key not in cache:
        if len(cache) >= 1024:
            cache.pop(next(iter(cache)))
        cache[key] = (
            substring(line, 0, distance).buffer(width, cap_style=2),
            road_cross_section(line, distance, width),
            substring(line, distance, line.length).buffer(width, cap_style=2),
        )
    return cache[key]


def _exposed(section, tail, surface, band):
    return section.difference(band).length <= 0.01 and tail.intersection(surface).area <= 0.01


def plan_region_surface(
    internal_roads, approaches, *, step_m=0.5, local_surfaces=(), station_cache=None
):
    """Plan a road-width footprint with exposed, nonoverlapping outer interfaces.

    ``internal_roads`` contains (LineString, half_width_m) pairs. ``approaches``
    maps identifiers to (outward LineString, half_width_m, minimum_station_m,
    maximum_station_m). Maximum stations must already reserve neighboring
    modules' road length. References and all distances use world metres.

    The footprint is the union of road strips, never a cluster convex hull.
    Interfaces advance only when their cross section is buried or the remaining
    road intersects the footprint. No caller-owned geometry is modified.
    An optional per-request station_cache reuses immutable strips and cross sections.
    Invalid station budgets raise ValueError; infeasible exposure raises
    RuntimeError. This plans the surface, not connector or routing feasibility.
    """
    if step_m <= 0:
        raise ValueError("interface planning step must be positive")
    for key, (line, width, lower, upper) in approaches.items():
        if width <= 0 or not 0 < lower <= upper < line.length:
            raise ValueError(f"invalid shared interface budget for {key}: {lower}, {upper}")
    internal = unary_union(
        [line.buffer(width, cap_style=2) for line, width in internal_roads] + list(local_surfaces)
    )
    stations = {key: lower for key, (_, _, lower, _) in approaches.items()}

    if station_cache is None:
        station_cache = {}

    cuts = {
        k: road_station(line, width, lo, station_cache)
        for k, (line, width, lo, _) in approaches.items()
    }
    # A pass only needs to reconsider cuts affected by a later advance.
    dirty = set(approaches)
    while dirty:
        for key, (line, width, _, cap) in approaches.items():
            if key not in dirty:
                continue
            dirty.remove(key)
            others = unary_union([internal] + [v[0] for k, v in cuts.items() if k != key])
            for candidate in np.r_[np.arange(stations[key], cap, step_m), cap]:
                cut = road_station(line, width, candidate, station_cache)
                surface = unary_union([others, cut[0]])
                if _exposed(cut[1], cut[2], surface, surface.boundary.buffer(0.02)):
                    if candidate > stations[key] + 1e-6:
                        dirty.update(approaches.keys() - {key})
                    stations[key], cuts[key] = float(candidate), cut
                    break
            else:
                _, section, retained = cut
                blocking = [
                    list(candidate_key)
                    for candidate_key in approaches
                    if candidate_key != key
                    and section.intersection(cuts[candidate_key][0]).length > 0.01
                ]
                report = dict(
                    kind="interface_exposure",
                    key=list(key),
                    cap_m=float(cap),
                    lower_m=float(approaches[key][2]),
                    stations=[
                        [*candidate_key, float(value)] for candidate_key, value in stations.items()
                    ],
                    blockers=blocking,
                    section=list(section.coords),
                    internal_blockers=[
                        index
                        for index, (road, half_width) in enumerate(internal_roads)
                        if section.intersection(road.buffer(half_width, cap_style=2)).length > 0.01
                    ],
                    interfaces=[
                        dict(
                            key=list(candidate_key),
                            half_width_m=float(half_width),
                            lower_m=float(lower),
                            upper_m=float(upper),
                        )
                        for candidate_key, (_, half_width, lower, upper) in approaches.items()
                    ],
                    buried_section_m=float(
                        section.difference(surface.boundary.buffer(0.02)).length
                    ),
                    retained_road_overlap_m2=float(retained.intersection(surface).area),
                    reason="budget_exhausted",
                )
                replay = dict(
                    internal_roads=internal_roads,
                    approaches=approaches,
                    step_m=step_m,
                    pavement=surface,
                    report=report,
                )
                raise InterfaceExposureError(key, cap, report=report, replay=replay)
    pavement = unary_union([internal] + [cut[0] for cut in cuts.values()])
    if pavement.geom_type != "Polygon" or not pavement.is_valid:
        raise RuntimeError("shared road strips do not form one valid surface")
    band = pavement.boundary.buffer(0.02)
    for key, (_, section, tail) in cuts.items():
        if not _exposed(section, tail, pavement, band):
            raise RuntimeError(f"shared interface {key} remains buried after joint planning")
    return RoadRegion(pavement, stations)


def round_region_corners(region, approaches, *, radius_m, station_cache=None):
    """Fill reentrant road corners while protecting interfaces and islands.

    A radius-valued morphological closing supplies inside-turn pavement; it
    does not expand every outer boundary. ``approaches`` uses the same metre
    convention as ``plan_region_surface``. Retained roads and existing holes
    are excluded from added pavement. Original road surfaces are retained.
    Reuse the optional station_cache from plan_region_surface for the same cuts.
    """
    if radius_m <= 0:
        raise ValueError("shared corner radius must be positive")
    pavement = region.pavement
    cache = {} if station_cache is None else station_cache
    cuts = {
        k: road_station(line, width, region.stations[k], cache)
        for k, (line, width, _, _) in approaches.items()
    }
    tails = [cut[2] for cut in cuts.values()]
    protected = unary_union(tails + [Polygon(hole) for hole in pavement.interiors])
    closed = pavement.buffer(radius_m).buffer(-radius_m)
    surface = pavement.union(closed.difference(protected))
    if surface.geom_type == "GeometryCollection":
        # Boolean operations can retain zero-area line/point remnants. Keep
        # every polygon (including holes and disconnected components), then
        # apply the same single-surface and interface checks below.
        pending, polygons = list(surface.geoms), []
        while pending:
            part = pending.pop()
            if part.geom_type == "Polygon":
                polygons.append(part)
            elif part.geom_type in ("GeometryCollection", "MultiPolygon"):
                pending.extend(part.geoms)
        surface = unary_union(polygons)
    if surface.geom_type != "Polygon" or not surface.is_valid:
        raise RuntimeError("shared corner construction did not produce one valid surface")
    boundary_band = surface.boundary.buffer(0.02)
    for key, (_, section, _) in cuts.items():
        buried = section.difference(boundary_band).length
        if buried > 0.01:
            raise InterfaceExposureError(
                key,
                region.stations[key],
                report=dict(
                    kind="corner_interface_exposure",
                    key=list(key),
                    station_m=float(region.stations[key]),
                    buried_section_m=float(buried),
                    reason="corner_fill_buried_interface",
                ),
                replay=dict(region=region, approaches=approaches, radius_m=radius_m),
            )
    if any(tail.intersection(surface).area > 0.01 for tail in tails):
        raise RuntimeError("shared corner construction overlaps retained roads")
    return RoadRegion(surface, dict(region.stations))


def bridge_region_turns(region, approaches, *, station_cache=None):
    """Fill a sharp turn if all retained cuts still fit, reusing cached metre stations."""
    surface = region.pavement.convex_hull
    band = surface.boundary.buffer(0.02)
    cache = {} if station_cache is None else station_cache
    for key, (line, width, _, _) in approaches.items():
        _, section, tail = road_station(line, width, region.stations[key], cache)
        if not _exposed(section, tail, surface, band):
            return region
    return RoadRegion(surface, dict(region.stations))


def build_road_surface(
    internal_roads, approaches, *, turn_envelopes=(), corner_radius_m=None, step_m=0.5
):
    """Build one shared pavement and jointly expose all approach sections."""
    cache = {}
    region = plan_region_surface(
        internal_roads,
        approaches,
        step_m=step_m,
        local_surfaces=tuple(turn_envelopes),
        station_cache=cache,
    )
    if corner_radius_m is not None:
        region = round_region_corners(
            region, approaches, radius_m=corner_radius_m, station_cache=cache
        )
    return region.pavement, dict(region.stations)
