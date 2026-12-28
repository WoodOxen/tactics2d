# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Map dataset categories to traffic participants."""

from __future__ import annotations

from dataclasses import dataclass
from math import inf

from tactics2d.participant.element import Cyclist, ParticipantBase, Pedestrian
from tactics2d.participant.trajectory import Trajectory


def is_measured_dimension(value: float | None) -> bool:
    """Return whether a recorded size in metres is finite and positive."""
    return value is not None and 0 < value < inf


@dataclass(frozen=True)
class ParticipantSpec:
    """Participant class, normalized type and dataset defaults in metres."""

    participant_class: type[ParticipantBase]
    type_: str
    default_length: float | None = None
    default_width: float | None = None

    @property
    def uses_size_template(self) -> bool:
        """Identify models with a template fallback for missing measurements."""
        return self.participant_class in (Cyclist, Pedestrian)

    def build(
        self,
        trajectory: Trajectory,
        *,
        participant_id: int | str | None = None,
        length: float | None = None,
        width: float | None = None,
        height: float | None = None,
    ) -> ParticipantBase:
        """Use the track ID unless metadata supplies one. Dimensions are in metres."""
        if self.uses_size_template:
            length = length if is_measured_dimension(length) else None
            width = width if is_measured_dimension(width) else None
            height = height if is_measured_dimension(height) else None
        return self.participant_class(
            id_=trajectory.id_ if participant_id is None else participant_id,
            type_=self.type_,
            trajectory=trajectory,
            length=self.default_length if length is None else length,
            width=self.default_width if width is None else width,
            height=height,
        )
