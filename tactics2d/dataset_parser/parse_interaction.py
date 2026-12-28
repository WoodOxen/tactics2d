# Copyright (C) 2024, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""INTERACTION dataset parser implementation."""


import re
from pathlib import Path
from typing import Tuple, Union

import polars as pl

from tactics2d.participant.element import Cyclist, Pedestrian, Vehicle
from tactics2d.participant.guess_type import GuessType

from .trajectory_assembly import assemble_trajectories, observation_range
from .trajectory_parse_result import TrajectoryParseResult


class InteractionParser:
    """This class implements a parser for INTERACTION dataset.

    !!! quote "Reference"
        Zhan, Wei, et al. "Interaction dataset: An international, adversarial and cooperative motion dataset in interactive driving scenarios with semantic maps." arXiv preprint arXiv:1910.03088 (2019).
    """

    def __init__(self) -> None:
        """Initialize the classifier used only by INTERACTION trajectories."""

        self._type_guesser = GuessType()

    def _get_file_id(self, file: Union[int, str]):
        if isinstance(file, str):
            file_id = int(re.findall(r"\d+", file)[0])
        elif isinstance(file, int):
            file_id = file
        else:
            raise TypeError("The input file must be an integer or a string.")

        return file_id

    def get_time_range(self, file: str, folder: str) -> Tuple[int, int]:
        """This function gets the time range of a single trajectory data file.

        Args:
            file (str): The name of the trajectory file or the id as a string. The parser will extract the integer id from the string and parse the trajectory data from the following files: `vehicle_tracks_%03d.csv % file_id`, `pedestrian_tracks_%03d.csv % file_id`.
            folder (str): The path to the folder containing the trajectory data.

        Returns:
            actual_time_range (Tuple[int, int]): The time range of the trajectory data. The first element is the start time. The second element is the end time. The unit of time stamp is millisecond (ms).
        """
        file_id = self._get_file_id(file)
        paths = [Path(folder) / f"vehicle_tracks_{file_id:03d}.csv"]
        pedestrians = Path(folder) / f"pedestrian_tracks_{file_id:03d}.csv"
        if pedestrians.exists():
            paths.append(pedestrians)
        frames = pl.concat(
            [pl.read_csv(path, columns=["timestamp_ms"])["timestamp_ms"] for path in paths]
        )
        return observation_range(frames)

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
        return rows, observation_range(rows["frame"])

    def parse_vehicle(
        self, file_path: str, time_range: Tuple[int, int] = None
    ) -> TrajectoryParseResult:
        """This function parses the vehicle trajectory file in INTERACTION dataset.

        Args:
            file_path: The path to the vehicle trajectory file.
            time_range (Tuple[int, int], optional): The time range of the trajectory data to parse. The unit of time stamp is millisecond (ms). If the time range is not given, the parser will parse the whole trajectory data.

        Returns:
            vehicles (dict): A dictionary of vehicles. The keys are the ids of the vehicles. The values are the vehicles.
            time_range: Inclusive bounds in milliseconds or (inf, -inf) for no observations.
        """
        rows, bounds = self._read_tracks(file_path, time_range, vehicles=True)
        trajectories = assemble_trajectories(rows, fps=10)
        vehicles = {}
        metadata = rows.select("track_id", "agent_type", "length", "width")
        first = metadata.unique("track_id", keep="first", maintain_order=True)
        for vehicle_id, kind, length, width in first.iter_rows():
            vehicles[vehicle_id] = Vehicle(
                id_=vehicle_id,
                type_=kind,
                length=length,
                width=width,
                trajectory=trajectories[vehicle_id],
            )
        return TrajectoryParseResult(vehicles, bounds)

    def parse_pedestrians(
        self, participants: dict, file_path: str, time_range: Tuple[int, int] = None
    ) -> TrajectoryParseResult:
        """This function parses the pedestrian trajectory file in INTERACTION dataset. Because the original dataset does not distinguish cyclist and pedestrian, this function calls a type guesser, which is built from other datasets, to guess the type of the participants.

        Pedestrian IDs follow first appearance in the selected rows, starting after
        the largest selected vehicle ID. The original track ID is kept as `source_id`.

        Args:
            participants (dict): A dictionary of participants.
            file_path (str): The path to the pedestrian trajectory file.
            time_range (Tuple[int, int], optional): The time range of the trajectory data to parse. The unit of time stamp is millisecond (ms). If the time range is not given, the parser will parse the whole trajectory data.

        Returns:
            participants (dict): A dictionary of participants. The keys are the ids of the participants. The values are the participants.
            time_range: Inclusive bounds in milliseconds or (inf, -inf) for no observations.
        """
        first_id = (
            max((key[0] if isinstance(key, tuple) else key for key in participants), default=-1) + 1
        )
        rows, bounds = self._read_tracks(file_path, time_range, vehicles=False)
        trajectories = assemble_trajectories(rows, fps=10)
        # Allocate display IDs in first-observation order after time filtering.
        for trajectory_id, (track_id, trajectory) in enumerate(
            trajectories.items(), start=first_id
        ):
            trajectory.id_ = trajectory_id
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

        return TrajectoryParseResult(participants, bounds)

    def parse_trajectory(
        self, file: str, folder: str, time_range: Tuple[int, int] = None
    ) -> TrajectoryParseResult:
        """Parse the trajectory data of INTERACTION dataset. The states were collected at 10Hz.

        Args:
            file (str): The name of the trajectory file or the id as a string. The parser will extract the integer id from the string and parse the trajectory data from the following files: `vehicle_tracks_%03d.csv % file_id`, `pedestrian_tracks_%03d.csv % file_id`.
            folder (str): The path to the folder containing the trajectory data.
            time_range (Tuple[int, int], optional): The time range of the trajectory data to parse. The unit of time stamp is millisecond (ms). If the time range is not given, the parser will parse the whole trajectory data.

        Returns:
            participants (dict): A dictionary of participants. The keys are the ids of the participants. The values are the participants.
            time_range: Inclusive bounds in milliseconds or (inf, -inf) for no observations.
        """
        file_id = self._get_file_id(file)

        vehicles = self.parse_vehicle(
            Path(folder) / f"vehicle_tracks_{file_id:03d}.csv", time_range
        )
        path = Path(folder) / f"pedestrian_tracks_{file_id:03d}.csv"
        if not path.exists():
            return vehicles
        participants, times = self.parse_pedestrians(vehicles.participants, path, time_range)
        bounds = min(vehicles.time_range[0], times[0]), max(vehicles.time_range[1], times[1])
        return TrajectoryParseResult(participants, bounds)
