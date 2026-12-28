# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Run two balanced pytest groups and merge optional coverage."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cov", action="store_true", help="write combined coverage.xml")
    args = parser.parse_args()

    # Keep both DLP reads together. Balance large recordings and map I/O
    # against model imports, scenario round trips and the remaining tests.
    recordings = [
        "tests/test_dataset_parser.py",
        "tests/test_parser_scenarios.py",
        "tests/test_map_converter.py",
        "tests/test_map_parser.py",
    ]
    rest = ["tests", *(f"--ignore={path}" for path in recordings)]
    python = [sys.executable, "-m"]
    with TemporaryDirectory() as work:
        command = [*python, "pytest", "-p", "no:cacheprovider"]
        if args.cov:
            command.extend(["--cov=tactics2d", "--cov-report="])

        def start(group, paths):
            env = dict(os.environ, COVERAGE_FILE=str(Path(work) / f".coverage.{group}"))
            return subprocess.Popen([*command, *paths], env=env)

        with start("recordings", recordings) as first, start("rest", rest) as second:
            results = first.wait(), second.wait()
        if any(results):
            sys.exit(1)
        if args.cov:
            subprocess.run([*python, "coverage", "combine", work], check=True)
            subprocess.run([*python, "coverage", "xml"], check=True)


if __name__ == "__main__":
    main()
