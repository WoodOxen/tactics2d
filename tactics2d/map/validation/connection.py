# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Inspect and measure generated map connections."""

from __future__ import annotations

import numpy as np


def _points(line) -> np.ndarray | None:
    if line is None or line.is_empty:
        return None
    points = np.asarray(line.coords, dtype=np.float64)
    return points if len(points) >= 2 else None


def _centerline(lane) -> np.ndarray | None:
    return _points(lane.centerline())


def _heading_gap_deg(first: np.ndarray, second: np.ndarray) -> float:
    a = first[-1] - first[-2]
    b = second[1] - second[0]
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-12:
        return float("nan")
    cosine = float(np.clip(np.dot(a, b) / denom, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def _summary(values: list[float], prefix: str) -> dict[str, float]:
    finite = np.asarray([value for value in values if np.isfinite(value)], dtype=np.float64)
    if not len(finite):
        return {
            f"{prefix}_mean": float("nan"),
            f"{prefix}_p95": float("nan"),
            f"{prefix}_max": float("nan"),
        }
    return {
        f"{prefix}_mean": float(np.mean(finite)),
        f"{prefix}_p95": float(np.percentile(finite, 95)),
        f"{prefix}_max": float(np.max(finite)),
    }


def _inspect_connections(map_, max_link_distance_m, check_center_gaps):
    centers = {}

    def center(key):
        if key not in centers:
            centers[key] = _centerline(map_.lanes[key])
        return centers[key]

    distances = {}
    for key, lane in map_.lanes.items():
        for target in lane.successors:
            if target in map_.lanes:
                first, second = center(key), center(target)
                if first is not None and second is not None:
                    distances[key, target] = float(np.linalg.norm(first[-1] - second[0]))
    if check_center_gaps is not None:
        check_center_gaps(distances)
    long_links = [(a, b, gap) for (a, b), gap in distances.items() if gap > max_link_distance_m]
    boundaries = {}

    def sides(key):
        if key not in boundaries:
            lane = map_.lanes[key]
            boundaries[key] = _points(lane.left_side), _points(lane.right_side)
        return boundaries[key]

    center_gaps: list[float] = []
    boundary_gaps: list[float] = []
    boundary_shape_gaps: list[float] = []
    heading_gaps: list[float] = []
    boundary_side_permutations = 0
    dangling = 0
    unusable = 0
    dangling_links: list[tuple[str, str]] = []
    dangling_neighbors: list[tuple[str, str]] = []
    missing_roadlines: list[tuple[str, str]] = []

    for lane_id, lane in map_.lanes.items():
        for successor_id in lane.successors:
            successor = map_.lanes.get(successor_id)
            if successor is None:
                dangling += 1
                dangling_links.append((lane_id, successor_id))
                continue
            first, second = centers[lane_id], centers[successor_id]
            left_a, right_a = sides(lane_id)
            left_b, right_b = sides(successor_id)
            if first is None or second is None:
                dangling_links.append((lane_id, successor_id))
            if lane_id not in successor.predecessors:
                dangling_links.append((lane_id, successor_id))
            if any(value is None for value in (first, second, left_a, right_a, left_b, right_b)):
                unusable += 1
                continue
            center_gaps.append(distances[lane_id, successor_id])
            direct = [
                float(np.linalg.norm(left_a[-1] - left_b[0])),
                float(np.linalg.norm(right_a[-1] - right_b[0])),
            ]
            crossed = [
                float(np.linalg.norm(left_a[-1] - right_b[0])),
                float(np.linalg.norm(right_a[-1] - left_b[0])),
            ]
            boundary_gaps.extend(direct)
            if max(crossed) + 1e-9 < max(direct):
                boundary_shape_gaps.extend(crossed)
                boundary_side_permutations += 1
            else:
                boundary_shape_gaps.extend(direct)
            heading_gaps.append(_heading_gap_deg(first, second))
        for predecessor in lane.predecessors:
            if predecessor not in map_.lanes or lane_id not in map_.lanes[predecessor].successors:
                dangling_links.append((predecessor, lane_id))
        for neighbor in lane.left_neighbors | lane.right_neighbors:
            if neighbor not in map_.lanes:
                dangling_neighbors.append((lane_id, neighbor))
        for ids in lane.line_ids.values():
            for roadline_id in ids:
                if roadline_id not in map_.roadlines:
                    missing_roadlines.append((lane_id, roadline_id))

    metric_result = {
        "declared_pairs": len(center_gaps) + unusable + dangling,
        "measured_pairs": len(center_gaps),
        "dangling_pairs": dangling,
        "unusable_pairs": unusable,
        "boundary_side_permutation_pairs": boundary_side_permutations,
    }
    metric_result.update(_summary(center_gaps, "center_gap_m"))
    metric_result.update(_summary(boundary_gaps, "boundary_gap_m"))
    metric_result.update(_summary(boundary_shape_gaps, "boundary_shape_gap_m"))
    metric_result.update(_summary(heading_gaps, "heading_gap_deg"))
    issue_result = {
        "dangling": sorted(set(dangling_links)),
        "long_links": long_links,
        "dangling_neighbors": dangling_neighbors,
        "missing_roadlines": missing_roadlines,
    }
    return metric_result, issue_result


def inspect_map_connections(
    map_, max_link_distance_m: float = 5.0, *, check_center_gaps=None
) -> dict:
    """Inspect lane relationships and measure physical seams.

    If provided, check_center_gaps receives the measured distances in metres
    keyed by (lane, successor). It may raise before boundary inspection.
    """
    measured, issues = _inspect_connections(map_, max_link_distance_m, check_center_gaps)
    failures = sum(len(items) for items in issues.values())
    return {
        "status": "failed" if failures else "passed",
        "metrics": measured,
        "issues": issues,
        "summary": {
            "lane_count": len(map_.lanes),
            "declared_pairs": measured["declared_pairs"],
            "issue_count": failures,
        },
    }
