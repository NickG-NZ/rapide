# Does extra inertia improve the GAUGE cloth swing?

18 December 2026 · Rapide `c6597a5` · [Bending sensitivity](gauge-bending-stiffness.md)

At fixed drag, **every tested increase in normal inertia raised pooled
marker error** on these six trial-2 flings. The smallest changes were
less than 1%. The sign varies by fabric. This is a sensitivity check on
six clips, too little evidence to identify a physical added mass.

| Extra normal inertia as a fraction of cloth mass | 0 | 0.25 | 0.5 | 1 | 2 |
|---|---:|---:|---:|---:|---:|
| Nylon RMSE (mm) | 41.62 | 40.74 | 39.96 | 38.24 | 34.56 |
| Oxford RMSE (mm) | 46.00 | 48.83 | 50.28 | 54.91 | 89.31 |
| Six clips pooled RMSE (mm) | 58.29 | 58.64 | 58.62 | 60.15 | 73.88 |

## How the first swing can be misleading

Measure the bottom seven markers' mean position relative to the rod
along its direction of travel. A positive lead means the cloth has
swung ahead. Take the largest lead across all 181 frames and the
peak-to-peak range from 5 to 6 s. Peak times have 1/30 s resolution.

| Clip | Inertia | Peak lead (mm) | Peak time (s) | Final second range (mm) |
|---|---|---:|---:|---:|
| Oxford | Measured | 183.7 | 1.80 | 17.8 |
| Oxford | Baseline | 104.7 | 1.60 | 66.6 |
| Oxford | +50% | 177.3 | 1.67 | 128.8 |
| Nylon | Measured | 174.3 | 2.03 | 14.8 |
| Nylon | Baseline | 25.2 | 2.20 | 9.3 |
| Nylon | +50% | 38.6 | 2.20 | 17.0 |

Inertia changes the acceleration for a given force. It supplies no
dissipation. At the same speed and orientation the drag force here
stays fixed, so extra inertia reduces the deceleration due to drag.
That can increase forward travel while leaving too much motion after
the rod stops. Oxford illustrates both effects. Nylon already peaks
late and gains little of the missing forward travel.

With 50% extra inertia, Oxford marker RMSE through 2 s falls from 58.35
to 45.15 mm, then rises from 38.21 to 52.69 mm for the remaining frames.
At 2 s the simulated Oxford midpoint bow shrinks from 5.93 to 0.28 mm
against 7.54 mm measured. Nylon bow increases from 0.67 to 2.47 mm
against 13.79 mm measured. Improving peak travel alone gives little
assurance that the sheet bends correctly.

## Method

Keep the original recorded rod motion, weight, stiffness, 50 mm cells,
120 Hz timestepping and [effective drag coefficient of 4.8](gauge-drag.md).
For each triangle corner, add the following term to the incremental
potential during dynamics only.

```text
E = 0.5 f (rho_area A_rest / 3) [n · (y - x - h v)]² / h²
```

Here f is the extra fraction, n is the unit face normal at the start
of the step, h is the timestep and y is the unknown position. x and v
are the previous position and velocity. The force resists acceleration
normal to each face. There is no extra gravitational load or tangential
inertia on a flat sheet. This approximation omits coupling through the
surrounding air. Equal fractions imply different added masses per area
for different textiles. The previously fitted drag coefficient may
already compensate for omitted effects.

Score 3D Euclidean marker distances over the full six seconds, with
no time shift or spatial alignment. Pool by taking the square root of
the mean squared distance across all markers, frames and fabrics.
The [data](../validation/gauge-added-inertia/sweep.csv) also split the
score at 2 s, including frame 60 in the first window. That timestamp
comes from the nylon and Oxford examples. The rod moves for longer in
the satin and uniform cloth trials. Midpoint bow follows the definition
in the bending study.

## Reproduction

Use the [drag study cache](gauge-drag.md#reproduction) and the Release
build with CMake compile commands exported. From the repository root run

```sh
PYTHONPATH=tools/gauge uv run --locked --group viewer python .notes/validation/gauge-added-inertia/measure.py
```

The archived run used this [patch](../validation/gauge-added-inertia/normal.patch).
The current script uses the same equations in the Release `gauge_cloth` target.
It checks all six zero-fraction trajectories against cached predictions
and all 30 initial equilibria against their baselines to within 0.000001 mm.
