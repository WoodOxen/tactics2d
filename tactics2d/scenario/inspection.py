# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Produce an offline, self-contained HTML inspection report for a single scenario."""

import json
from dataclasses import asdict
from importlib.resources import files
from pathlib import Path

from tactics2d.map.extraction.clipping import lane_shape as _shape

from .quality import _active_history, summarize


def _points(line):
    return [[round(x, 4), round(y, 4)] for x, y, *_ in line.coords]


def _payload(scene):
    warnings = scene.validate()
    frames = scene.frames
    actors = []
    for key, actor in scene.participants.items():
        states = []
        derived = set(scene.interpolated_frames.get(key, ()))
        history = _active_history(actor, frames)
        for t in frames:
            s = history.get(t)
            if s is None:
                states.append(None)
                continue
            states.append([s.x, s.y, s.heading, t in derived])
        actors.append(
            dict(
                label=repr(key),
                kind=type(actor).__name__,
                ego=key == scene.ego_id,
                target=key in scene.target_ids,
                groups=[name for name, ids in scene.groups.items() if key in ids],
                states=states,
            )
        )
    lanes, lines = [], []
    if scene.map_ is not None:
        for lane in scene.map_.lanes.values():
            shape = _shape(lane)
            if shape.geom_type == "Polygon":
                lanes.append([_points(shape.exterior), shape.is_valid])
            elif shape.geom_type == "MultiPolygon":
                for part in shape.geoms:
                    lanes.append([_points(part.exterior), part.is_valid])
            elif shape.geom_type == "LineString":
                lines.append(_points(shape))
        lines.extend(_points(line.geometry) for line in scene.map_.roadlines.values())
        for area in scene.map_.areas.values():
            polygon = area.geometry
            lines.append(_points(polygon.exterior))
            lines.extend(_points(ring) for ring in polygon.interiors)
    return dict(
        name=scene.id_,
        frames=frames,
        fps=scene.fps,
        actors=actors,
        lanes=lanes,
        lines=lines,
        warnings=warnings,
        quality=asdict(summarize(scene)),
    )


def write_inspection(scene, path):
    """Write an HTML report without external assets or a server. Return the output path."""
    path = Path(path)
    if path.suffix.lower() != ".html":
        raise ValueError("Choose an .html destination")
    template = files("tactics2d.scenario").joinpath("inspection.html").read_text(encoding="utf-8")
    data = json.dumps(_payload(scene), allow_nan=False, separators=(",", ":"))
    # The HTML parser recognizes closing script tags even inside JSON strings.
    path.write_text(
        template.replace("__SCENE_JSON__", data.replace("<", r"\u003c")), encoding="utf-8"
    )
    return path
