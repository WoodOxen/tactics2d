<div class="page-path">Python API <span>/</span> tactics2d.participant</div>

# Traffic participants {#tactics2d.participant}

A `State` describes motion at one instant. A `Trajectory` stores these states
in time order. Bind a trajectory to a `Vehicle`, `Cyclist` or `Pedestrian`
to locate that participant on the map at a given time.

## Record and query states {#record-states}

A car travels at 5 m/s along the positive x-axis. Record its position now
and 100 milliseconds later, then check for a sample between those times.

```python
from tactics2d.participant.element import Vehicle
from tactics2d.participant.trajectory import State, Trajectory

track = Trajectory(id_=7)
track.add_state(State(frame=0, x=0.0, y=0, heading=0, speed=5.0))
track.add_state(State(frame=100, x=0.5, y=0, heading=0, speed=5.0))
car = Vehicle(id_=7, trajectory=track)

print(track.frames)
print(car.is_active(50))
print(car.get_state(100).location)
```

<div class="output-caption">Output</div>

```text
[0, 100]
False
(0.5, 0.0)
```

`frame` is a timestamp in milliseconds. This track has samples only at 0 and
100 ms, so `car.get_state(50)` raises `KeyError`. When data may have gaps,
check `car.is_active(frame)` or `track.has_state(frame)` first.

Append one state per timestamp in increasing order. If the states already form
a dictionary keyed by timestamp, `track.replace_states(states)` sorts them
and replaces the whole track. Each key must match its state's `frame`.

## Get a vehicle footprint {#vehicle-pose}

Reuse `car` from the previous example. Load a medium car template and read
the length, width and wheelbase in metres. Then locate the center of the
vehicle footprint at 100 ms.

```python
car.load_from_template("medium_car")
pose = car.get_pose(100)

print(car.length, car.width, car.wheel_base)
print(f"center ({pose.centroid.x:.1f}, {pose.centroid.y:.1f})")
```

<div class="output-caption">Output</div>

```text
4.284 1.799 2.637
center (0.5, 0.0)
```

`car.geometry` is the rectangular outline in vehicle coordinates.
`car.get_pose(frame)` rotates that outline by the heading in radians and
translates it to the car's position on the map. To advance the car, use
`car.build_physics_model()` to create a [vehicle model](physics.md#vehicle-step)
from the template.

## Participant templates {#templates-for-traffic-participants}

`load_from_template()` overwrites the properties listed in the template.
Pass `overwrite=False` to preserve existing measurements. Expand a table
to compare dimensions and motion parameters.

<span id="four-wheel-vehicle-models"></span>

??? example "Four-wheel vehicle models"

    Each [European vehicle segment](https://en.wikipedia.org/wiki/Vehicle_size_class#EEC)
    uses a representative production model. You can load a segment by its
    letter, so `car.load_from_template("C")` selects `medium_car`.
    The default maximum steering angle for `Vehicle` is approximately π/6 radians.
    Call [`list_vehicle_templates()`](#tactics2d.participant.element.list_vehicle_templates) to print the templates.

    | Segment | Prototype | Length (m) | Width (m) | Height (m) | Wheelbase (m) | Front overhang (m) | Rear overhang (m) | Kerb Weight (kg) | Max speed (m/s) | 0-100 km/h (s) | Driven mode |
    | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
    | A: Mini car | [Volkswagen Up](https://en.wikipedia.org/wiki/Volkswagen_Up) | 3.540 | 1.641 | 1.489 | 2.420 | 0.585 | 0.535 | 1070 | 44.44 | 14.4 | FWD |
    | B: Small car | [Volkswagen Polo](https://en.wikipedia.org/wiki/Volkswagen_Polo) | 4.053 | 1.751 | 1.461 | 2.548 | 0.824 | 0.681 | 1565 | 52.78 | 11.2 | FWD |
    | C: Medium car | [Volkswagen Golf](https://en.wikipedia.org/wiki/Volkswagen_Golf_Mk8) | 4.284 | 1.799 | 1.452 | 2.637 | 0.880 | 0.767 | 1620 | 69.44 | 8.9 | FWD |
    | D: Large car | [Volkswagen Passat](https://en.wikipedia.org/wiki/Volkswagen_Passat_(B8)) | 4.866 | 1.832 | 1.477 | 2.871 | 0.955 | 1.040 | 1735 | 58.33 | 8.4 | FWD |
    | E: Executive car | [Audi A6](https://en.wikipedia.org/wiki/Audi_A6) | 5.050 | 1.886 | 1.475 | 3.024 | 0.921 | 1.105 | 2175 | 63.89 | 8.1 | FWD |
    | F: Luxury car | [Audi A8](https://en.wikipedia.org/wiki/Audi_A8#Fourth_generation_(D5;_2018%E2%80%93present)) | 5.302 | 1.945 | 1.488 | 3.128 | 0.989 | 1.185 | 2520 | 69.44 | 6.7 | AWD |
    | S: Sports coupe | [Ford Mustang](https://en.wikipedia.org/wiki/Ford_Mustang) | 4.788 | 1.916 | 1.381 | 2.720 | 0.830 | 1.238 | 1740 | 63.89 | 5.3 | AWD |
    | M: MPV | [Kia Carnival](https://en.wikipedia.org/wiki/Kia_Carnival) | 5.155 | 1.995 | 1.740 | 3.090 | 0.935 | 1.130 | 2095 | 66.67 | 9.4 | 4WD |
    | J: SUV | [Jeep Grand Cherokee](https://en.wikipedia.org/wiki/Jeep_Grand_Cherokee) | 4.828 | 1.943 | 1.792 | 2.915 | 0.959 | 0.954 | 2200 | 88.89 | 3.8 | 4WD |

<span id="cyclist-models"></span>

??? example "Cyclist models"

    The template names are `cyclist`, `moped` and `motorcycle`.
    Call [`list_cyclist_templates()`](#tactics2d.participant.element.list_cyclist_templates) to print the templates.

    | Name | Length (m) | Width (m) | Height (m) | Max steer (rad) | Max speed (m/s) | Max acceleration (m/s²) | Max deceleration (m/s²) |
    | --- | --- | --- | --- | --- | --- | --- | --- |
    | Cyclist | 1.80 | 0.65 | 1.70 | 1.05 | 22.78 | 5.8 | 7.8 |
    | Moped | 2.00 | 0.70 | 1.70 | 0.35 | 13.89 | 3.5 | 7.0 |
    | Motorcycle | 2.40 | 0.80 | 1.70 | 0.44 | 75.00 | 5.0 | 10.0 |

<span id="pedestrian-models"></span>

??? example "Pedestrian models"

    The template names are `adult_male`, `adult_female`,
    `children_six_year_old` and `children_ten_year_old`.
    Call [`list_pedestrian_templates()`](#tactics2d.participant.element.list_pedestrian_templates) to print the templates.

    | Name | Length (m) | Width (m) | Height (m) | Max speed (m/s) | Max acceleration (m/s²) |
    | --- | --- | --- | --- | --- | --- |
    | Adult/male | 0.24 | 0.40 | 1.75 | 7.0 | 1.5 |
    | Adult/female | 0.22 | 0.37 | 1.65 | 6.0 | 1.5 |
    | Child (six-year old) | 0.18 | 0.25 | 1.16 | 3.5 | 1.0 |
    | Child (ten-year old) | 0.20 | 0.35 | 1.42 | 4.5 | 1.0 |

::: tactics2d.participant.trajectory
    options:
        heading_level: 2
        toc_label: State and trajectory API
        members_order: [__all__, source]
        separate_signature: true

::: tactics2d.participant.element
    options:
        heading_level: 2
        toc_label: Participant API
        members_order: [__all__, source]
        separate_signature: true
