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

- [Trajectory.resample](#tactics2d.participant.trajectory.Trajectory.resample) uses a half-open millisecond window. Inspect `track.frames` for gaps.
- Static obstacles have an inclusive lifetime. Use [get_states](#tactics2d.participant.element.Obstacle.get_states) with `frames` to sample their pose or `frame_range` to select recorded observations.

::: tactics2d.participant.trajectory
    options: {toc_label: State and trajectory API}

::: tactics2d.participant.element
    options: {toc_label: Participant API}
