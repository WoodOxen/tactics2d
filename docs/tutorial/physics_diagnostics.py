# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Plot a kinematic bicycle run, its controls and the transitions rejected by verify_state."""

import argparse
from math import cos, sin

from tactics2d.participant.element import Vehicle
from tactics2d.participant.trajectory import State
from tactics2d.physics import VehicleControl

# VehicleControl(steering in radians, acceleration in m/s²), duration in milliseconds.
VEHICLE_ACTION_LIST = [
    (VehicleControl(0, 0), 1000),
    (VehicleControl(0, 1), 1000),
    (VehicleControl(0, -1), 1000),
    (VehicleControl(0, 4), 1000),
    (VehicleControl(0, -4), 1000),
    (VehicleControl(0, 15), 2000),
    (VehicleControl(0, -15), 500),
    (VehicleControl(0, 1), 1000),
    (VehicleControl(0.3, 0.1), 5000),
    (VehicleControl(-0.3, 0.1), 5000),
    (VehicleControl(0.6, 0.1), 5000),
    (VehicleControl(-0.6, 0.1), 5000),
]


def _draw_vehicle(ax, vehicle, model, state, steering):
    from matplotlib.transforms import Affine2D

    pose = Affine2D().rotate(state.heading).translate(*state.location) + ax.transData
    ax.fill(*vehicle.geometry.xy, transform=pose, color="#dcefed", ec="#16736e")
    # Wheel strokes show direction. The template gives body width, not track width.
    sides = (-vehicle.width / 2, vehicle.width / 2)
    for x, angle in [(-model.lr, 0), (model.lf, steering)]:
        ax.plot([x, x], sides, transform=pose, color="#526175")
        dx, dy = 0.3 * cos(angle), 0.3 * sin(angle)
        for y in sides:
            ax.plot([x - dx, x + dx], [y - dy, y + dy], transform=pose, color="#17273c", lw=6)
    ax.arrow(0, 0, 0.65, 0, transform=pose, width=0.04, head_width=0.22, color="#16736e")
    ax.set_aspect("equal")
    ax.set_axis_off()


def main():
    """Save a static overview and a close-up at the selected step's end time."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="Destination figure, e.g. physics.png")
    parser.add_argument("--frame-ms", type=int, default=20000, help="End of the step to inspect")
    args = parser.parse_args()
    vehicle = Vehicle(0)
    vehicle.load_from_template("medium_car")
    model = vehicle.build_physics_model(interval=100, delta_t=5)
    stop_ms = sum(duration for _, duration in VEHICLE_ACTION_LIST)
    if not 0 < args.frame_ms <= stop_ms or args.frame_ms % model.interval:
        parser.error(
            f"--frame-ms must be between {model.interval} and {stop_ms} in {model.interval} ms steps"
        )

    states = [State(0, x=10, y=10, heading=0, speed=0)]
    requested, applied, accepted = [], [], []
    for control, duration_ms in VEHICLE_ACTION_LIST:
        for _ in range(0, duration_ms, model.interval):
            previous = states[-1]
            result = model.step(previous, control)
            states.append(result.next_state)
            requested.append(control)
            applied.append(result.control)
            accepted.append(model.verify_state(result.next_state, previous))

    from matplotlib.figure import Figure

    figure = Figure(figsize=(11, 7), layout="constrained")
    axes = figure.subplot_mosaic(
        [["path", "car"], ["steering", "steering"], ["acceleration", "acceleration"]],
        width_ratios=[2, 1],
        height_ratios=[3, 1, 1],
    )
    index = args.frame_ms // model.interval - 1
    state = states[index + 1]
    rejected = [s.location for s, ok in zip(states[1:], accepted) if not ok]
    path = axes["path"]
    path.plot(*zip(*(s.location for s in states)), color="#16736e", lw=2)
    if rejected:
        path.scatter(*zip(*rejected), marker="x", color="#c02d42", label="Rejected")
    path.scatter(
        *state.location, color="#17273c", edgecolor="white", s=85, zorder=3, label="Selected step"
    )
    path.legend(loc="upper left", frameon=False)
    path.set(xlabel="x (m)", ylabel="y (m)", aspect="equal")
    path.set_title(f"SingleTrackKinematics   /   {len(rejected)} of {len(accepted)} steps rejected")
    _draw_vehicle(axes["car"], vehicle, model, state, applied[index].steering)
    axes["car"].set_title(
        f"{state.frame} ms   /   {state.speed:.2f} m/s\nverify_state = {accepted[index]}"
    )

    # A control applies over the interval ending at the corresponding state.
    times = [s.frame / 1000 for s in states]
    for field, unit in [("steering", "rad"), ("acceleration", "m/s²")]:
        ax = axes[field]
        for series, name, color, style in [
            (applied, "Applied", "#16736e", "-"),
            (requested, "Requested", "#d16d15", "--"),
        ]:
            values = [getattr(control, field) for control in series]
            ax.stairs(
                values,
                times,
                baseline=None,
                color=color,
                ls=style,
                lw=2,
                label=f"{name} {values[index]:.3f}",
            )
        ax.axvline(state.frame / 1000, color="#17273c", lw=1)
        ax.set(ylabel=f"{field.capitalize()}\n({unit})", xlim=(0, times[-1]))
        ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    axes["acceleration"].set_xlabel("Time (s)")
    figure.savefig(args.out, dpi=150)
    print(f"{args.out}  /  verify_state rejected {len(rejected)} of {len(accepted)} steps")


if __name__ == "__main__":
    main()
