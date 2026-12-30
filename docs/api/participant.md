<div class="page-path">Python API <span>/</span> tactics2d.participant</div>

# Traffic participants {#tactics2d.participant}

Track the position and motion of vehicles, cyclists and pedestrians over time.

[Build a trajectory for LimSim](../tutorial/behavior_limsim_demo.ipynb)

## Participant templates {#templates-for-traffic-participants}

Print the default parameters for [vehicles](#tactics2d.participant.element.list_vehicle_templates){#four-wheel-vehicle-models}, [cyclists](#tactics2d.participant.element.list_cyclist_templates){#cyclist-models} or [pedestrians](#tactics2d.participant.element.list_pedestrian_templates){#pedestrian-models}.

Cyclist and pedestrian constructors fill missing dimensions and motion limits
from their templates. For a dataset track, measured dimensions in metres take
precedence over dataset defaults, followed by the participant template.
The bicycle footprint uses length and width. The pedestrian radius is half the width.

With `verify=True`, construction raises `ValueError` if a physics model is neither
supplied nor available from the participant's parameters. Both `add_state()` and
`bind_trajectory()` raise `RuntimeError` on an infeasible transition and preserve the original trajectory.

## Sample one trajectory

<!-- --8<-- [start:resample] -->
```python
track = trajectory.resample(time_range=(0, 4000), fps=10, max_gap_ms=100)
```
<!-- --8<-- [end:resample] -->

The independent result contains only supported observations on the grid returned by
`frame_grid(0, 4000, 10)`, in absolute milliseconds. The stop is exclusive. Interpolation
uses two observations in this window and the shortest heading change. Use `max_gap_ms=0`
to keep exact matches only. Inspect `track.frames` for missing samples.
For a fixed obstacle, `Obstacle(static_time_range=(first, last), ...)` declares a constant
pose for the inclusive lifetime in milliseconds. Use `get_states(frames=...)` to sample
that pose at specific times. A `frame_range` selects recorded observations only.

::: tactics2d.participant.trajectory
    options: {toc_label: State and trajectory API}

::: tactics2d.participant.element
    options: {toc_label: Participant API}
