# Why does the sheet look too straight?

18 December 2026 · Rapide `72ae208` · [GAUGE drag study](gauge-drag.md)

The simulated nylon is too straight during part of the return swing. At 2 s
in trial 2 the midpoint bows 0.67 mm, compared with 13.79 mm measured.
Removing the hinge energy leaves the predicted bow at 0.64 mm. The bottom
marker row should be 174 mm ahead of the rod and is only 12 mm ahead.

![Nylon swing and bow at 2 s](../validation/gauge-bending-stiffness/nylon.svg)

## Varying bending stiffness

Use trial 2 of each of the six fabrics in both tests. Keep the measured
rod motion and other material parameters fixed. Use the same settings as
the examples, with Cd 4.8 for flinging and zero drag for bending. The
table shows 3D marker RMSE against motion capture in mm over the original
scoring windows. Each column multiplies only the bending stiffness D.

| Example | Zero | 0.1× | Original | 10× | 1,000× |
|---|---:|---:|---:|---:|---:|
| Nylon fling | 41.614 | 41.614 | 41.617 | 41.636 | 41.691 |
| Oxford fling | 45.994 | 45.992 | 45.997 | 45.998 | 46.197 |
| Nylon bending | 12.067 | 11.873 | 11.774 | 11.543 | 20.889 |

The RMS **change in predictions** at zero stiffness is 0.056 mm for nylon
and 0.155 mm for Oxford in the flings. Across all six flings the largest
change was 0.219 mm. Going from D to 0.1 D moved the nylon and Oxford
predictions by 0.022 and 0.070 mm with 25 mm cells, or 0.046 and 0.164 mm
at 240 Hz with the original 50 mm cells. A deliberately extreme 1,000×
control on the three examples confirms the solver responds to stiffness.
All solves converged.

## Separating shape from position and orientation

Across all 129 flings excluded from drag calibration, pooled marker RMSE
was 58.07 mm in world coordinates, 29.03 mm after subtracting the two
centroids per frame, and 5.66 mm after also fitting a proper rotation by
SVD. The latter two diagnostics remove real trajectory errors. They do
not replace the original score. No rescaling, reordering or time adjustment
is used.

For the bow diagnostic take the mean of each row of seven fling markers.
For each of the seven interior rows measure the 3D perpendicular distance
to the line through the first and last row means. The plot highlights the
fifth row at frame 60. For bending, measure each free edge separately using
the first and last markers on that edge. The unsigned RMS bow over a
whole trial can miss a timing or direction error.

A tensioned membrane can remain straight even with zero hinge stiffness.
These replays are weak tests for identifying D. To isolate D, measure
static cantilever profiles under gravity at several overhangs with known
areal mass. For the swing discrepancy, compare the lag during acceleration
and the free decay after stopping at several drive speeds.

## Reproduction

Use the build and cached `bend8` and `air-effective` runs from the linked
study. From the repository root run the command below. It writes the
[stiffness sweep](../validation/gauge-bending-stiffness/sweep.csv) and
[per-trial shape diagnostics](../validation/gauge-bending-stiffness/shape.csv).
`delta_mm` compares predictions at the same mesh and timestep against D.

```sh
PYTHONPATH=tools/gauge uv run --locked --group viewer python .notes/validation/gauge-bending-stiffness/measure.py
```
