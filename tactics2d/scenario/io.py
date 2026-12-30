# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Versioned, data-only scenario records shared by gzip JSON and PyTorch files."""

import gzip
import json
import os
import tempfile
from math import isfinite
from numbers import Real
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LinearRing
from shapely.geometry.base import BaseGeometry

from tactics2d.map.element import (
    Area,
    Junction,
    Lane,
    Map,
    Node,
    Regulatory,
    RegulatoryMember,
    RoadLine,
)
from tactics2d.map.extraction.topology import RELATIONS
from tactics2d.participant.element import Cyclist, Obstacle, Other, Pedestrian, Vehicle
from tactics2d.participant.trajectory import State, Trajectory

_ELEMENTS = {
    "nodes": "node",
    "roadlines": "roadline",
    "lanes": "lane",
    "areas": "area",
    "junctions": "junction",
    "regulations": "regulatory",
}
_PARTICIPANT_CLASSES = {
    cls.__name__: cls for cls in (Vehicle, Other, Cyclist, Pedestrian, Obstacle)
}
_FEATURES = {
    cls.__name__: cls
    for cls in (Lane, Junction, Node, Area, RoadLine, Regulatory, RegulatoryMember)
}
_OBSERVATION_FIELDS = ("length", "width", "height", "confidence", "source_vy", "source_ay")
_STATE_FIELDS = (
    "frame",
    "x",
    "y",
    "heading",
    "vx",
    "vy",
    "_speed",
    "ax",
    "ay",
    "_accel",
    "yaw_rate",
    "slip_angle",
)


def _check_array_dtype(dtype):
    if dtype.kind not in "biufU" or (dtype.kind == "f" and dtype.itemsize > 8):
        raise ValueError(f"Unsupported array dtype: {dtype}")


def _encode(x):
    # Most state fields are already plain scalars.
    if x is None or type(x) in (int, str, float, bool):
        if isinstance(x, float) and not isfinite(x):
            raise ValueError(f"Expected a finite value, got {x}")
        return x
    if isinstance(x, np.generic):
        scalar = x.item()
        if isinstance(scalar, np.generic):
            raise ValueError(f"Unsupported scalar dtype: {x.dtype}")
        return _encode(scalar)
    if isinstance(x, np.ndarray):
        _check_array_dtype(x.dtype)
        return {"array": _encode(x.tolist()), "dtype": str(x.dtype), "shape": list(x.shape)}
    if isinstance(x, BaseGeometry):
        return {"wkb": x.wkb_hex, "ring": isinstance(x, LinearRing)}
    if isinstance(x, dict):
        # JSON object keys would collapse e.g. 1 and "1".
        pairs = []
        for key, value in x.items():
            try:
                pairs.append([_encode(key), _encode(value)])
            except (TypeError, ValueError) as error:
                raise type(error)(f"Invalid scenario field {key!r}: {error}") from error
        return {"pairs": pairs}
    if isinstance(x, list):
        return [_encode(v) for v in x]
    if isinstance(x, tuple):
        return {"tuple": [_encode(v) for v in x]}
    if isinstance(x, set):
        return {"set": [_encode(v) for v in sorted(x, key=repr)]}
    if type(x) in _FEATURES.values():
        attrs = {key: getattr(x, key) for key in x.__slots__ if not key.startswith("_")}
        if isinstance(x, Lane):
            attrs["centerline"] = x.explicit_centerline
            if x.left_side is not None and x.right_side is not None:
                attrs.pop("geometry")
        return {"feature": type(x).__name__, "attributes": _encode(attrs)}
    raise TypeError(f"Unsupported scenario value: {type(x).__name__}")


def _decode(x):
    if isinstance(x, list):
        return [_decode(v) for v in x]
    if not isinstance(x, dict):
        if type(x) is float and not isfinite(x):
            raise ValueError(f"Expected a finite scenario value, got {x}")
        return x
    if "pairs" in x:
        result = {_decode(k): _decode(v) for k, v in x["pairs"]}
        if len(result) != len(x["pairs"]):
            raise ValueError("Duplicate record key")
        return result
    if "tuple" in x:
        return tuple(_decode(v) for v in x["tuple"])
    if "set" in x:
        return {_decode(v) for v in x["set"]}
    if "array" in x:
        dtype = np.dtype(x["dtype"])
        if dtype.kind != "S":  # Byte strings were accepted by the v1 reader.
            _check_array_dtype(dtype)
        array = np.asarray(_decode(x["array"]), dtype=dtype)
        if dtype.kind == "f" and not np.isfinite(array).all():
            raise ValueError(f"Expected finite array values representable as {dtype}")
        # Older records omitted the dimensions trailing an empty axis.
        shape = x.get("shape")
        if shape is None:
            return array
        if (
            not isinstance(shape, list)
            or any(type(n) is not int or n < 0 for n in shape)
            or tuple(shape[: array.ndim]) != array.shape
            or (array.size and len(shape) != array.ndim)
        ):
            raise ValueError("Array shape disagrees with stored values")
        return array.reshape(shape)
    if "wkb" in x:
        geom = shapely.from_wkb(x["wkb"])
        return LinearRing(geom.coords) if x["ring"] else geom
    cls = _FEATURES[x["feature"]]
    attrs = _decode(x["attributes"])
    if cls in (Lane, Area):
        attrs["speed_limit_unit"] = "m/s"
    if cls is Lane:
        links = {rel: attrs.pop(rel) for rel in RELATIONS}
        lane = Lane(**attrs)
        for rel, ids in links.items():
            setattr(lane, rel, ids)
        return lane
    return cls(**attrs)


def _participant_record(participant):
    if type(participant) not in _PARTICIPANT_CLASSES.values():
        raise TypeError(f"Unknown participant class {type(participant)}")
    attributes = {
        k: v
        for k, v in vars(participant).items()
        if not k.startswith("_") and k not in {"physics_model", "trajectory", "verify"}
    }
    states = []
    for state in participant.trajectory.history_states.values():
        row = [getattr(state, k) for k in _STATE_FIELDS]
        # Observed boxes (e.g. nuPlan) can vary independently of the participant template.
        measured = {k: getattr(state, k) for k in _OBSERVATION_FIELDS if hasattr(state, k)}
        if measured:
            row.append(measured)
        states.append(row)
    return [type(participant).__name__, attributes, states, participant.trajectory.stable_freq]


def _restore(record, fps):
    name, attrs, states, stable = record
    cls = _PARTICIPANT_CLASSES[name]
    if any(k.startswith("_") or k in {"trajectory", "physics_model", "verify"} for k in attrs):
        raise ValueError("Invalid participant fields")
    participant = cls(**attrs)
    for key, value in attrs.items():
        setattr(participant, key, value)
    traj = Trajectory(participant.id_, fps, stable)
    for row in states:
        measured = {}
        if len(row) == len(_STATE_FIELDS) + 1:
            row, measured = row[:-1], row[-1]
            if not isinstance(measured, dict) or measured.keys() - set(_OBSERVATION_FIELDS):
                raise ValueError(f"Invalid observation fields for {participant.id_!r}")
        if (
            len(row) != len(_STATE_FIELDS)
            or type(row[0]) is not int
            or (traj.frames and row[0] <= traj.last_frame)
        ):
            raise ValueError(f"Invalid or unordered trajectory for {participant.id_!r}")
        state = State(*row)
        for key, value in measured.items():
            setattr(state, key, value)
        traj.add_state(state)
    participant.trajectory = traj
    return participant


def _map_record(m):
    if m is None:
        return None
    if m.customs:
        raise ValueError("Custom map elements require a user adapter")
    return [
        m.name,
        m.scenario_type,
        m.country,
        {group: list(getattr(m, group).values()) for group in _ELEMENTS},
    ]


def _map_boundary(values):
    if (
        not isinstance(values, (list, tuple))
        or len(values) != 4
        or any(not isinstance(v, Real) or isinstance(v, bool) or not isfinite(v) for v in values)
        or values[0] > values[1]
        or values[2] > values[3]
    ):
        raise ValueError("Invalid map boundary (min_x, max_x, min_y, max_y)")
    return [float(v) for v in values]


def _restore_map(record, boundary):
    if record is None:
        return None
    name, scenario_type, country, features = record
    result = Map(name, scenario_type, country)
    with result.batch_load():
        for group, items in features.items():
            for item in items:
                if item.id_ in result.ids:
                    raise ValueError(f"Duplicate map ID {item.id_!r}")
                getattr(result, "add_" + _ELEMENTS[group])(item)
    if boundary is not None:
        result.set_boundary(tuple(_map_boundary(boundary)))
    return result


def _torch():
    try:
        import torch
    except ImportError as e:
        raise ImportError("Install PyTorch to read or write .pt scenarios, or use .tactics") from e
    return torch


def _compression_level(file_format, level):
    if level is None:
        return 9
    if (
        file_format != "tactics"
        or isinstance(level, bool)
        or not isinstance(level, int)
        or not 0 <= level <= 9
    ):
        raise ValueError("compression_level requires .tactics and an integer from 0 to 9")
    return level


def save(scenario, path, *, compression_level=None):
    """Atomically save a validated scenario as a single .tactics or .pt file."""
    diagnostics = scenario.validate()
    _save_validated(scenario, Path(path), compression_level)
    return diagnostics


def _save_validated(scenario, path, compression_level):
    """Write a freshly validated sample without repeating the map and trajectory checks."""
    level = _compression_level(path.suffix[1:], compression_level)
    fields = {
        key: getattr(scenario, key)
        for key in (
            "id_",
            "time_range",
            "fps",
            "ego_id",
            "target_ids",
            "groups",
            "metadata",
            "external_links",
            "interpolated_frames",
        )
    }
    fields["participants"] = [
        _participant_record(participant) for participant in scenario.participants.values()
    ]
    fields["map_"] = _map_record(scenario.map_)
    record = {"schema": "tactics2d.scenario/1", "data": _encode(fields)}
    # Keep the v1 map tuple readable by earlier readers that ignore optional fields.
    if scenario.map_ is not None:
        record["map_boundary"] = _map_boundary(scenario.map_.boundary)
    handle = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with handle:
            if path.suffix == ".tactics":
                with gzip.GzipFile(
                    filename="", fileobj=handle, mode="wb", mtime=0, compresslevel=level
                ) as f:
                    f.write(
                        json.dumps(
                            record, ensure_ascii=False, allow_nan=False, separators=(",", ":")
                        ).encode()
                    )
            elif path.suffix == ".pt":
                _torch().save(record, handle)
            else:
                raise ValueError("Use .tactics or .pt")
        os.replace(handle.name, path)
    finally:
        Path(handle.name).unlink(missing_ok=True)


def load(path):
    """Read the versioned interchange schema. Raw pickled Python objects are unsupported."""
    path = Path(path)
    if path.suffix == ".tactics":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            record = json.load(f)
    elif path.suffix == ".pt":
        record = _torch().load(path, map_location="cpu", weights_only=True)
    else:
        raise ValueError("Use .tactics or .pt")
    if not isinstance(record, dict) or record.get("schema") != "tactics2d.scenario/1":
        raise ValueError("Unsupported scenario schema")
    fields = _decode(record["data"])
    participants = {}
    for item in fields["participants"]:
        participant = _restore(item, fields["fps"])
        if participant.id_ in participants:
            raise ValueError(f"Duplicate participant {participant.id_!r}")
        participants[participant.id_] = participant
    fields["participants"] = participants
    fields["map_"] = _restore_map(fields["map_"], record.get("map_boundary"))
    return fields
