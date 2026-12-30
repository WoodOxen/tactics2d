# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Resolve recording numbers and integer track selections without changing identity."""

import re
from numbers import Integral
from pathlib import Path

import numpy as np


def _get_file_id(file: int | str | Path) -> int:
    if isinstance(file, (str, Path)):
        # A batch directory can contain its own number. Never use it to pick a recording.
        numbers = re.findall(r"\d+", Path(file).name)
        if len(numbers) != 1:
            raise ValueError(f"Expected one recording number in {file!r}")
        return int(numbers[0])
    if isinstance(file, (bool, np.bool_)):
        raise ValueError(f"Expected a recording number, got {file!r}")
    if isinstance(file, Integral):
        return int(file)
    raise TypeError("The input file must be an integer or a filename.")


def _integer_ids(ids):
    # Keep large integer IDs exact and never truncate a fractional ID to another vehicle.
    selected = []
    for value in ids:
        try:
            key = int(value)
        except (ValueError, TypeError, OverflowError) as error:
            raise ValueError(f"Expected an integer vehicle ID, got {value!r}") from error
        if isinstance(value, (bool, np.bool_)) or (not isinstance(value, str) and value != key):
            raise ValueError(f"Expected an integer vehicle ID, got {value!r}")
        selected.append(key)
    return selected
