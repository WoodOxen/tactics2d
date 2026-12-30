# Copyright (C) 2024, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""INTERACTION dataset parser implementation."""


from pathlib import Path

import polars as pl

from tactics2d.participant.element import Cyclist, Pedestrian, Vehicle
from tactics2d.participant.guess_type import GuessType

from .identifiers import _get_file_id
from .trajectory_assembly import assemble_trajectories, observation_range
from .trajectory_parse_result import TrajectoryParseResult


class InteractionParser:
    """Read INTERACTION vehicle and pedestrian tracks.

    !!! quote "Reference"
        Zhan, Wei, et al. "Interaction dataset: An international, adversarial and cooperative motion dataset in interactive driving scenarios with semantic maps." arXiv preprint arXiv:1910.03088 (2019).
    """

    def __init__(self) -> None:
        """Initialize the classifier used only by INTERACTION trajectories."""

        self._type_guesser = GuessType()

    @staticmethod
    def _files(file, folder):
        file_id = _get_file_id(file)
        paths = []
        for kind in ("vehicle", "pedestrian"):
            path = Path(folder) / f"{kind}_tracks_{file_id:03d}.csv"
            if path.is_file():
                paths.append((kind, path))
        if not paths:
            raise FileNotFoundError(f"No INTERACTION tracks for {file_id:03d} in {folder}")
        return paths

    def get_time_range(self, file: int | str, folder: str | Path) -> tuple[int, int]:
        """Get the time range across the available vehicle and pedestrian tracks.

        Args:
            file: Recording number or filename. For recording 7, the parser looks for
                `vehicle_tracks_007.csv` and `pedestrian_tracks_007.csv`.
            folder: The path to the folder containing the trajectory data.

        Returns:
            Inclusive bounds in milliseconds or `(inf, -inf)` for no observations.

        Raises:
            FileNotFoundError: Neither track file exists for the recording.
            ValueError: The recording number is ambiguous or missing.
        """
        frames = [
            pl.read_csv(path, columns=["timestamp_ms"])["timestamp_ms"].cast(pl.Int64)
            for _, path in self._files(file, folder)
        ]
        return observation_range(pl.concat(frames))

    @staticmethod
    def _read_tracks(file_path, time_range, *, vehicles):
        table = pl.scan_csv(file_path)
        if time_range is not None:
            table = table.filter(pl.col("timestamp_ms").is_between(*time_range))
        track_id = pl.col("track_id")
        if vehicles:
            track_id = track_id.cast(pl.Int64)
            fields = [pl.col("psi_rad").alias("heading"), "agent_type", "length", "width"]
        else:
            fields = [pl.lit(0.0).alias("heading")]
        rows = table.select(
            track_id, pl.col("timestamp_ms").alias("frame"), "x", "y", "vx", "vy", *fields
        ).collect()
        return rows

    @staticmethod
    def _add_vehicles(participants, rows, trajectories):
        metadata = rows.select("track_id", "agent_type", "length", "width")
        first = metadata.unique("track_id", keep="first", maintain_order=True)
        for vehicle_id, kind, length, width in first.iter_rows():
            participants[vehicle_id] = Vehicle(
                id_=vehicle_id,
                type_=kind,
                length=length,
                width=width,
                trajectory=trajectories[vehicle_id],
            )

    def _add_pedestrians(self, participants, trajectories):
        first_id = max(participants, default=-1) + 1
        # Allocate display IDs in first-observation order after time filtering.
        for trajectory_id, (track_id, trajectory) in enumerate(
            trajectories.items(), start=first_id
        ):
            trajectory.id_ = trajectory_id
            # INTERACTION groups cyclists and pedestrians in the same file without
            # separate labels, so use the observed motion to distinguish them.
            type_ = self._type_guesser.guess_by_trajectory(trajectory)
            if type_ == "pedestrian":
                participants[trajectory_id] = Pedestrian(
                    trajectory_id, type_, trajectory=trajectory
                )
            elif type_ == "bicycle":
                participants[trajectory_id] = Cyclist(
                    trajectory_id, type_, trajectory=trajectory, length=2.0, width=0.7
                )
            else:
                continue
            participants[trajectory_id].source_id = track_id

    def parse_trajectory(
        self, file: int | str, folder: str | Path, time_range: tuple[int, int] | None = None
    ) -> TrajectoryParseResult:
        """Read INTERACTION trajectories at 10 Hz.

        The parser uses whichever vehicle and pedestrian files exist. It distinguishes
        cyclists from pedestrians by their motion. Their IDs follow first appearance
        in the selected rows, starting after the largest selected vehicle ID.
        The original track ID is kept as `source_id`.

        Args:
            file: Recording number or filename, as in `get_time_range`.
            folder: The path to the folder containing the trajectory data.
            time_range: Inclusive bounds in milliseconds. If omitted, parse the whole recording.

        Returns:
            Participants by ID and the time range across all selected track files.

        Raises:
            FileNotFoundError: Neither track file exists for the recording.
            ValueError: The recording number is ambiguous or missing.
        """
        participants = {}
        bounds = []
        for kind, path in self._files(file, folder):
            rows = self._read_tracks(path, time_range, vehicles=kind == "vehicle")
            bounds.append(observation_range(rows["frame"]))
            tracks = assemble_trajectories(rows, fps=10)
            if kind == "vehicle":
                self._add_vehicles(participants, rows, tracks)
            else:
                self._add_pedestrians(participants, tracks)
        return TrajectoryParseResult(
            participants, (min(a for a, _ in bounds), max(b for _, b in bounds))
        )
