# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Exercise all passenger edge pairs, retaining lane-level evidence and conversion warnings."""
import argparse
import csv
import math
import os
import shutil
import subprocess  # nosec B404
import xml.etree.ElementTree as ET  # nosec B405
from pathlib import Path

# All XML reads use SafeET. The standard library only builds and writes elements.
from defusedxml import ElementTree as SafeET

OPTIONS = [
    "--opendrive.curve-resolution",
    "0.25",
    "--geometry.min-dist",
    "0.3",
    "--opendrive.lane-shapes",
]


def allowed(node):
    classes = {"all", "passenger"}
    return bool(
        classes.intersection(node.get("allow", "all").split())
    ) and not classes.intersection(node.get("disallow", "").split())


def _executable(name, sumo_bin):
    """Resolve a native executable without falling back from an explicit installation."""
    if sumo_bin is None and os.environ.get("SUMO_HOME"):
        sumo_bin = Path(os.environ["SUMO_HOME"]) / "bin"
    binary = name + ".exe" if os.name == "nt" else name
    if sumo_bin is not None:
        candidates = [Path(sumo_bin).expanduser().resolve()]
    else:
        # Skip relative entries and avoid implicit current-directory searches on Windows.
        candidates = [Path(entry) for entry in os.get_exec_path() if Path(entry).is_absolute()]
    for folder in candidates:
        path = shutil.which(str(folder / binary))
        if path:
            return Path(path).resolve()
    location = str(sumo_bin) if sumo_bin is not None else "PATH"
    raise FileNotFoundError(
        f"Cannot find {binary} in {location}. Install SUMO and set --sumo-bin to its bin directory."
    )


def _run(executable, arguments, log, timeout):
    """Run a resolved tool with separate arguments and preserve diagnostics on failure."""
    with log.open("w") as out:
        try:
            # Only absolute paths to the two SUMO tools are used, with no shell.
            subprocess.run(  # nosec B603
                [executable, *arguments],
                stdout=out,
                stderr=subprocess.STDOUT,
                check=True,
                shell=False,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(f"{executable.name} timed out after {timeout} s. See {log}") from exc
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                f"{executable.name} exited with code {exc.returncode}. See {log}"
            ) from exc


def check(f, output, *, sumo_bin=None, timeout=300):
    """Return passed and total passenger connections for an OpenDRIVE file.

    The output directory must be new. Set sumo_bin to a trusted directory containing
    both executables. The positive timeout in seconds applies to each process.
    Missing tools raise FileNotFoundError. Failed or timed-out runs raise RuntimeError
    or TimeoutError with the log location.
    """
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("SUMO timeout must be positive and finite in seconds")
    netconvert = _executable("netconvert", sumo_bin)
    sumo = _executable("sumo", sumo_bin)
    output.mkdir(parents=True, exist_ok=False)
    stem = output / f.name
    site = f.stem
    net = stem.with_suffix(".net.xml")
    log = output / (site + ".convert.log")
    _run(
        netconvert,
        ["--opendrive-files", f.absolute(), *OPTIONS, "-o", net.absolute()],
        log,
        timeout,
    )
    root = SafeET.parse(net, forbid_dtd=True)
    lanes = {
        (e.get("id"), l.get("index")): l
        for e in root.findall("edge")
        if not e.get("id").startswith(":")
        for l in e.findall("lane")
        if allowed(l)
    }
    routes = ET.Element("routes")
    ET.SubElement(
        routes,
        "vType",
        id="test",
        vClass="passenger",
        sigma="0",
        lcStrategic="0",
        lcSpeedGain="0",
        lcKeepRight="0",
        lcCooperative="0",
    )
    pairs = []
    for c in root.findall("connection"):
        a, b = c.get("from"), c.get("to")
        i, j = c.get("fromLane"), c.get("toLane")
        if (a, i) not in lanes or (b, j) not in lanes or not allowed(c):
            continue
        n = len(pairs)
        v = ET.SubElement(
            routes,
            "vehicle",
            id=str(n),
            type="test",
            depart=str(n * 8),
            departLane=i,
            arrivalLane=j,
            departPos="base",
        )
        ET.SubElement(v, "route", edges=a + " " + b)
        pairs.append((a, i, b, j, c.get("dir")))
    if not pairs:
        raise ValueError(f"No passenger connections in {f}")
    p = stem.with_suffix(".rou.xml")
    ET.ElementTree(routes).write(p)
    trip = stem.with_suffix(".trips.xml")
    _run(
        sumo,
        [
            "-n",
            net.absolute(),
            "-r",
            p.absolute(),
            "--end",
            str(len(pairs) * 8 + 900),
            "--time-to-teleport",
            "-1",
            "--no-step-log",
            "--tripinfo-output",
            trip.absolute(),
            "--tripinfo-output.write-unfinished",
            "--seed",
            "2026",
        ],
        stem.with_suffix(".run.log"),
        timeout,
    )
    results = SafeET.parse(trip, forbid_dtd=True)
    res = {int(r.get("id")): r for r in results.findall("tripinfo")}
    rows = []
    for n, (a, i, b, j, d) in enumerate(pairs):
        x = res.get(n, ET.Element("missing"))
        dur = float(x.get("duration", "-1"))
        ok = (
            float(x.get("arrival", "-1")) > 0
            and not x.get("vaporized")
            and x.get("departLane") == a + "_" + i
            and x.get("arrivalLane") == b + "_" + j
        )
        rows.append(
            [
                site,
                a,
                i,
                b,
                j,
                d,
                dur,
                x.get("departLane"),
                x.get("arrivalLane"),
                "PASS" if ok else "review",
            ]
        )

    with (output / "routes.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            "site from_edge from_lane to_edge to_lane direction duration_s actual_depart actual_arrival result".split()
        )
        writer.writerows(rows)
    return sum(row[-1] == "PASS" for row in rows), len(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--sumo-bin", type=Path, help="Directory containing netconvert and sumo")
    cli.add_argument("--timeout", type=float, default=300, help="Seconds per process (default 300)")
    args = cli.parse_args()
    try:
        passed, total = check(
            args.source, args.output, sumo_bin=args.sumo_bin, timeout=args.timeout
        )
    except (OSError, RuntimeError, ValueError, SafeET.ParseError) as exc:
        cli.error(str(exc))
    print(f"{passed}/{total} passenger lane pairs passed")
    if passed != total:
        raise SystemExit(1)
