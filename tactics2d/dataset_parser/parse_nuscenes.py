# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Read nuScenes annotation keyframes and LIDAR_TOP ego poses in map coordinates."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from math import atan2, inf
from pathlib import Path

import numpy as np
import orjson
import polars as pl
from scipy.spatial.transform import Rotation

from tactics2d.participant.element import Cyclist, Other, Pedestrian, Vehicle
from tactics2d.participant.trajectory import State, Trajectory
from tactics2d.participant.trajectory.sampling import integer, sample_poses_us
from tactics2d.scenario import Scenario, ScenarioBuilder
from tactics2d.scenario.sampling import _sampled_participant

from .participant_spec import ParticipantSpec
from .trajectory_parse_result import TrajectoryParseResult


@dataclass(frozen=True)
class NuScenesRecording:
    """One recording with its original keyframe clock.

    Each entry in `samples` contains the zero-based scene index, sample token and
    absolute `timestamp_us`. The trajectory result uses integer milliseconds.
    """

    name: str
    location: str
    samples: list[dict]
    trajectories: TrajectoryParseResult

    def _window(self, first, count, rate):
        if not 0 <= first < len(self.samples):
            raise ValueError(f"Unknown sample {first} in {self.name}")
        if count <= 0 or rate <= 0 or 1000 % rate:
            raise ValueError("Expected positive frame count and whole millisecond periods")
        start_us = self.samples[first]["timestamp_us"]
        period_us = 1_000_000 // rate
        last_us = start_us + (count - 1) * period_us
        # A non-aligned final frame needs the next source annotation as its right endpoint.
        samples = []
        for sample in self.samples[first:]:
            samples.append(dict(sample, annotations={}))
            if sample["timestamp_us"] >= last_us:
                break
        else:
            raise ValueError(f"Insufficient sample coverage in {self.name}")
        grid_us = start_us + np.arange(count, dtype=np.int64) * period_us
        return samples, grid_us

    def _observations(self, samples, category_prefixes):
        """Keep annotation boxes in the window and yield tracks with source keyframe indices."""
        by_time = {s["timestamp_us"]: s for s in samples}
        first, last = samples[0]["timestamp_us"], samples[-1]["timestamp_us"]
        for token, participant in sorted(self.trajectories.participants.items()):
            if token != "ego" and category_prefixes is not None:
                if not participant.category.startswith(category_prefixes):
                    continue
            track = [
                s
                for s in participant.trajectory.history_states.values()
                if first <= s.timestamp_us <= last
            ]
            if not track:
                continue
            ticks = [s.timestamp_us for s in track]
            poses = [[s.x, s.y, s.heading] for s in track]
            if token == "ego":
                if not by_time.keys() <= set(ticks):
                    raise ValueError(f"Missing keyframe ego pose in {self.name}")
                yield participant, ticks, poses, None
                continue
            indices = []
            for state, pose in zip(track, poses):
                sample = by_time[state.timestamp_us]
                indices.append(sample["index"])
                sample["annotations"][token] = dict(
                    token=state.annotation_token,
                    category=participant.category,
                    pose=pose,
                    size=[state.width, state.length, state.height],
                )
            yield participant, ticks, poses, indices

    def to_scenario(
        self,
        start_sample: int,
        *,
        fps: int,
        frame_count: int,
        max_ego_gap_us: int,
        max_annotation_gap_us: int,
        category_prefixes: tuple[str, ...] | None = None,
    ) -> Scenario:
        """Build an independent offline scenario starting at an exact keyframe.

        Args:
            start_sample: Zero-based keyframe index within this recording.
            fps: Grid frequency in Hz with a whole millisecond period.
            frame_count: Number of output frames, including the first one.
            max_ego_gap_us: Largest ego pose interval allowed for interpolation.
            max_annotation_gap_us: Largest interval between consecutive annotated
                keyframes of an instance. Both gap limits use microseconds.
            category_prefixes: Optional source category prefixes, e.g. ("vehicle.",).
                Ego is always included.

        Returns:
            A map-free scenario with full instance tokens, absolute millisecond
                frames and per-instance `interpolated_frames`. The `samples` and
                `ego_poses` entries of `metadata["source"]` retain microsecond
                observations through the keyframe at or after the final grid point.
                Velocity estimates use adjacent poses in each continuous segment.

        Raises:
            ValueError: Invalid sample, grid or gap limits, insufficient keyframes,
                or incomplete ego pose coverage.
        """
        first = integer(start_sample, "start_sample")
        count = integer(frame_count, "frame_count")
        rate = integer(fps, "fps")
        if (
            integer(max_ego_gap_us, "max_ego_gap_us") < 0
            or integer(max_annotation_gap_us, "max_annotation_gap_us") < 0
        ):
            raise ValueError("Gap limits must be non-negative")
        if category_prefixes is not None and (
            not isinstance(category_prefixes, tuple)
            or not all(isinstance(prefix, str) for prefix in category_prefixes)
        ):
            raise ValueError("Expected a tuple of category prefixes")

        samples, grid_us = self._window(first, count, rate)
        participants, interpolated = {}, {}
        ego_poses = []
        for participant, ticks, poses, indices in self._observations(samples, category_prefixes):
            token = participant.id_
            ego = token == "ego"
            if ego:
                ego_poses = [[t, *pose] for t, pose in zip(ticks, poses)]
            states, estimates = sample_poses_us(
                ticks,
                poses,
                grid_us,
                max_gap_us=max_ego_gap_us if ego else max_annotation_gap_us,
                sample_indices=indices,
            )
            if not states:
                continue
            participants[token] = _sampled_participant(participant, states, rate, stable_freq=False)
            if estimates:
                interpolated[token] = estimates

        if "ego" not in participants or len(participants["ego"].trajectory) != count:
            raise ValueError(f"Incomplete ego pose coverage in {self.name}")
        start = samples[0]["timestamp_us"] // 1000
        stop = start + count * (1000 // rate)
        source = dict(
            sampling="offline_interpolation",
            annotation_hz=2,
            ego_pose_source="LIDAR_TOP",
            max_ego_gap_us=max((b[0] - a[0] for a, b in zip(ego_poses, ego_poses[1:])), default=0),
            ego_poses=ego_poses,
            samples=samples,
        )
        return ScenarioBuilder._assemble(
            self.name,
            participants=participants,
            map_=None,
            time_range=(start, stop),
            fps=rate,
            ego_id="ego",
            metadata=dict(location=self.location, source=source),
            interpolated_frames=interpolated,
        )


def _table(folder, name):
    return orjson.loads((folder / f"{name}.json").read_bytes())


def _scenes(folder, files):
    index = {}
    for scene in _table(folder, "scene"):
        index[scene["name"]] = index[scene["token"]] = scene
    selected = {}
    for file in files:
        key = str(file)
        if key.isdecimal() and len(key) <= 4:
            key = f"scene-{int(key):04d}"
        if key not in index:
            raise ValueError(f"Unknown nuScenes scene {file!r} in {folder}")
        scene = index[key]
        selected[scene["name"]] = scene
    return selected


def _samples(scene, table):
    name = scene["name"]
    token = scene["first_sample_token"]
    samples = []
    for i in range(scene["nbr_samples"]):
        row = table.get(token)
        if row is None or row.get("scene_token", scene["token"]) != scene["token"]:
            raise ValueError(f"{name}: invalid sample reference {token!r}")
        stamp = row["timestamp"]
        if samples and stamp <= samples[-1]["timestamp_us"]:
            raise ValueError(f"{name}: sample timestamps must increase at {token}")
        samples.append(dict(index=i, token=token, timestamp_us=stamp))
        token = row["next"]
    if (
        not samples
        or token
        or samples[-1]["token"] != scene.get("last_sample_token", samples[-1]["token"])
    ):
        raise ValueError(f"{name}: inconsistent sample chain")
    return samples


def _ego_poses(folder, tokens):
    # Sensor files are unnecessary. Only the LIDAR_TOP references share the
    # sample clock and provide the intermediate sweeps between keyframes.
    lidars = {r["token"] for r in _table(folder, "sensor") if r["channel"] == "LIDAR_TOP"}
    ids = [r["token"] for r in _table(folder, "calibrated_sensor") if r["sensor_token"] in lidars]
    fields = dict.fromkeys(["sample_token", "calibrated_sensor_token", "ego_pose_token"], pl.String)
    refs = pl.read_json(folder / "sample_data.json", schema=fields).filter(
        pl.col("sample_token").is_in(tokens) & pl.col("calibrated_sensor_token").is_in(ids)
    )
    if refs.is_empty():
        return {}
    pose_fields = dict(
        token=pl.String,
        timestamp=pl.Int64,
        translation=pl.List(pl.Float64),
        rotation=pl.List(pl.Float64),
    )
    poses = pl.read_json(folder / "ego_pose.json", schema=pose_fields).filter(
        pl.col("token").is_in(refs["ego_pose_token"].to_list())
    )
    grouped = defaultdict(list)
    for row in (
        refs.join(poses, left_on="ego_pose_token", right_on="token", how="left")
        .sort("timestamp")
        .to_dicts()
    ):
        if row["timestamp"] is None:
            raise ValueError(f"Missing nuScenes ego pose {row['ego_pose_token']!r}")
        grouped[row["sample_token"]].append(row)
    return grouped


def _annotations(folder, tokens):
    path = folder / "sample_annotation.json"
    if not path.exists() and folder.name == "v1.0-test":
        return {}
    fields = dict.fromkeys(["token", "sample_token", "instance_token"], pl.String)
    fields.update(dict.fromkeys(["rotation", "translation", "size"], pl.List(pl.Float64)))
    rows = pl.read_json(path, schema=fields).filter(pl.col("sample_token").is_in(tokens))
    if rows.is_empty():
        return {}
    categories = {r["token"]: r["name"] for r in _table(folder, "category")}
    classes = {r["token"]: categories[r["category_token"]] for r in _table(folder, "instance")}
    grouped = defaultdict(list)
    for row in rows.to_dicts():
        row["category"] = classes[row["instance_token"]]
        grouped[row["sample_token"]].append(row)
    return grouped


def _state(row, stamp):
    # Project the forward axis, including roll and pitch. nuScenes uses wxyz.
    w, x, y, z = row["rotation"]
    forward = Rotation.from_quat([x, y, z, w]).apply([1, 0, 0])
    state = State(stamp // 1000, *row["translation"][:2], heading=atan2(forward[1], forward[0]))
    state.timestamp_us = stamp
    if "size" in row:
        state.width, state.length, state.height = row["size"]
        state.annotation_token = row["token"]
    return state


def _actor_type(category):
    if category.startswith("human.pedestrian."):
        return Pedestrian, "pedestrian"
    if category.startswith("vehicle."):
        kind = category.split(".")[1]
        if kind in {"bicycle", "motorcycle"}:
            return Cyclist, kind
        if kind == "emergency":
            kind = "van" if category.endswith("ambulance") else "car"
        return Vehicle, kind
    return Other, category


def _participant(token, track, category):
    if token == "ego":
        return Vehicle("ego", type_="car", trajectory=track)
    cls, kind = _actor_type(category)
    boxes = [(s.length, s.width, s.height) for s in track.history_states.values()]
    length, width, height = np.median(boxes, axis=0).tolist()
    participant = ParticipantSpec(cls, kind).build(track, length=length, width=width, height=height)
    participant.category = category
    participant.source_id = token
    return participant


def _trajectories(samples, poses, annotations, time_range):
    start, end = time_range if time_range is not None else (-inf, inf)
    tracks = {}
    categories = {}

    def _add(token, row, stamp):
        frame = stamp // 1000
        if not start <= frame <= end:
            return
        if token not in tracks:
            tracks[token] = Trajectory(token, fps=20 if token == "ego" else 2, stable_freq=False)
            categories[token] = row.get("category")
        track = tracks[token]
        if track.last_frame is not None and frame <= track.last_frame:
            raise ValueError(f"Non-increasing nuScenes timestamp for {token!r} at {stamp} us")
        track.add_state(_state(row, stamp))

    for sample in samples:
        key = sample["token"]
        for pose in poses.get(key, ()):
            _add("ego", pose, pose["timestamp"])
        for row in annotations.get(key, ()):
            _add(row["instance_token"], row, sample["timestamp_us"])
    if not tracks:
        return TrajectoryParseResult({})
    participants = {k: _participant(k, track, categories[k]) for k, track in tracks.items()}
    first = min(t.first_frame for t in tracks.values())
    last = max(t.last_frame for t in tracks.values())
    return TrajectoryParseResult(participants, (first, last))


class NuScenesParser:
    """Parse nuScenes JSON tables without loading sensor files.

    Args:
        version: Metadata directory under the dataset root, e.g. `v1.0-mini`.
            Passing the metadata directory itself as `folder` also works.
    """

    def __init__(self, version: str = "v1.0-trainval"):
        self.version = version

    def _folder(self, folder):
        root = Path(folder)
        return root if (root / "scene.json").is_file() else root / self.version

    def get_location(self, file: str | int, folder: str | Path) -> str:
        """Return the map name for a scene number, name or token in the dataset."""
        folder = self._folder(folder)
        (scene,) = _scenes(folder, [file]).values()
        logs = {row["token"]: row["location"] for row in _table(folder, "log")}
        return logs[scene["log_token"]]

    def get_time_range(self, file: str | int, folder: str | Path) -> tuple[int, int]:
        """Return the first and last sample timestamps in absolute milliseconds."""
        folder = self._folder(folder)
        (scene,) = _scenes(folder, [file]).values()
        samples = _samples(scene, {r["token"]: r for r in _table(folder, "sample")})
        return samples[0]["timestamp_us"] // 1000, samples[-1]["timestamp_us"] // 1000

    def parse_trajectory(
        self, file: str | int, folder: str | Path, time_range: tuple[int, int] | None = None
    ) -> TrajectoryParseResult:
        """Read measured states at their original rates without interpolation.

        Args:
            file: Scene number, name (`scene-0001`) or full scene token.
            folder: Dataset root or metadata directory.
            time_range: Inclusive absolute millisecond bounds, applied to each
                measurement independently. By default read the whole scene.

        Returns:
            Participants keyed by full instance token or `ego` for LIDAR_TOP poses,
            and the time range of the selected measurements. The parser rounds timestamps
            down to milliseconds and retains the source time in `state.timestamp_us`.
            Positions and box dimensions use meters, and headings use radians. Each
            dimension is the median across the participant's selected boxes. Velocities
            and ego dimensions remain unset.

        Raises:
            ValueError: Unknown scene, broken sample chain or conflicting timestamps.
        """
        (recording,) = self.parse_scenes([file], folder, time_range=time_range).values()
        return recording.trajectories

    def parse_scenes(
        self,
        files: Iterable[str | int],
        folder: str | Path,
        *,
        time_range: tuple[int, int] | None = None,
    ) -> dict[str, NuScenesRecording]:
        """Load several scenes in one pass per table, keyed by canonical name.

        Each selection uses the same arguments as `parse_trajectory`. The optional
        interval filters states only, preserving the original sample indices.
        For offline replay, include the keyframe at or after the last requested
        grid point so `to_scenario()` can interpolate poses and estimate velocity.
        """
        if isinstance(files, str):
            raise TypeError("Pass a collection of scenes, e.g. ['scene-0001']")
        folder = self._folder(folder)
        scenes = _scenes(folder, files)
        if not scenes:
            return {}
        logs = {row["token"]: row["location"] for row in _table(folder, "log")}
        table = {row["token"]: row for row in _table(folder, "sample")}
        windows = {name: _samples(scene, table) for name, scene in scenes.items()}
        tokens = [s["token"] for samples in windows.values() for s in samples]
        poses = _ego_poses(folder, tokens)
        annotations = _annotations(folder, tokens)
        return {
            name: NuScenesRecording(
                name,
                logs[scenes[name]["log_token"]],
                samples,
                _trajectories(samples, poses, annotations, time_range),
            )
            for name, samples in windows.items()
        }
