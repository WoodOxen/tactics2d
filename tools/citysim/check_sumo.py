# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Exercise all passenger edge pairs, retaining lane-level evidence and conversion warnings."""
import argparse
import csv
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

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


def check(f, output):
    """Convert one XODR in a fresh directory and report each tested connection."""
    output.mkdir(parents=True, exist_ok=False)
    stem = output / f.name
    site = f.stem
    net = stem.with_suffix(".net.xml")
    log = output / (site + ".convert.log")
    with log.open("w") as out:
        subprocess.run(
            ["netconvert", "--opendrive-files", f, *OPTIONS, "-o", net],
            stdout=out,
            stderr=subprocess.STDOUT,
            check=True,
        )
    root = ET.parse(net)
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
    with stem.with_suffix(".run.log").open("w") as out:
        subprocess.run(
            [
                "sumo",
                "-n",
                net,
                "-r",
                p,
                "--end",
                str(len(pairs) * 8 + 900),
                "--time-to-teleport",
                "-1",
                "--no-step-log",
                "--tripinfo-output",
                trip,
                "--tripinfo-output.write-unfinished",
                "--seed",
                "2026",
            ],
            stdout=out,
            stderr=subprocess.STDOUT,
            check=True,
        )
    res = {int(r.get("id")): r for r in ET.parse(trip).findall("tripinfo")}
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
    args = cli.parse_args()
    passed, total = check(args.source, args.output)
    print(f"{passed}/{total} passenger lane pairs passed")
    if passed != total:
        raise SystemExit(1)
