# Do the Oxford fling parameters transfer to other motions?

19 December 2026 · Rapide `e5a5509` · [Fling calibration](gauge-damping.md)

We kept the Oxford settings fixed for two other [GAUGE textile tasks](https://github.com/Sage-PhysicalAI/GAUGE).
Both models use Cd 4.8. The combined model also uses 125% extra normal
inertia and linear normal damping at 3/s of dry mass. No additional
parameter fitting or time alignment was performed. These are Rapide
marker comparisons on the recorded drives. The experiment uses copies
of the solver headers and leaves production behavior unchanged.

| Oxford motion | Trials | Drag only (mm) | Combined (mm) |
|---|---:|---:|---:|
| Fling, trials 3–25 | 23 | 46.01 | 17.03 |
| [Two-rod bending](../validation/gauge-oxford/bending.csv) | 20 | 18.59 | 17.86 |
| [Framed probe stretching](../validation/gauge-oxford/stretching.csv) | 20 | 6.5625 | 6.5631 |

Each entry is the square root of the mean squared 3D error over all free
markers and scored frames. The tasks have very different amplitudes.
The large improvement in the fling carries over weakly to bending and
has negligible effect on the probe. Calling the two fitted parameters
material constants would go beyond the evidence.

## Two-rod bending

We prescribed both recorded rod poses on the 400 mm square and used
the [existing open-span window](gauge-cloth.md). Scoring stops before
the rod centers get closer than 100 mm, excluding folding and overlap.
There are 1,056 frames with 14 free markers. The combined model reduced
error in all 20 trials, by 3.9% pooled. Midpoint sag RMSE fell from
10.62 to 10.45 mm. Mean peak sag remains low at 155.4 mm versus
163.6 mm measured. The initial equilibrium is identical between models.

## Probe stretching

We pinned all four boundaries of a 400 mm square to the nominal
vertical frame. We used the motion-capture rod center and quaternion
to position the end of the 200 mm rod. The [replay](../validation/gauge-oxford/probe.cpp)
approximates its 10 mm diameter flat end as a prescribed octagonal disk.
It uses existing frictionless shell contact, omitting the shaft and
tangential friction. This is a test of the normal response under an
assumed frame and tip registration. It cannot identify friction or
uniquely determine stretch stiffness.

The 50 mm mesh has a vertex at every nominal checkerboard marker.
Match IDs once using the nearest initial 3D position and check that
the assignment is one-to-one. Only the frame geometry and tool motion
drive the simulation. The first frame uses static equilibrium with
the tool in place. The contact barrier activates at 0.6 mm with
stiffness 1000. Each frame has four implicit steps at 120 Hz. Bisect a
step if the prescribed tool motion alone would cross the sheet.
Only trial 1 required bisections, six for the baseline and seven for
the combined run. Both models completed all 9,032 frames, 25 markers each.

Initial position RMSE is 6.58 mm, large compared with the 3.20 mm RMS
marker displacement from the start. Comparing each marker's displacement
from its own first position gives 1.914 mm error for drag alone and
1.916 mm for the combined model. This diagnostic removes static offsets
while retaining time and amplitude errors. The combined model raised
absolute error slightly on all 20 trials. Predictions changed by just
0.24 mm RMS. Trial 1 reached 27.4 mm nominal tip depth, compared with
roughly 7.5 mm on the others. All trials are included.

## Funnel geometry check

The [23 Oxford funnel recordings](../validation/gauge-oxford/funnel.csv)
include a ball position and 40 cloth tracks. Treating the recorded position
as the sphere center, the 70 mm radius from the supplied mesh places its
bottom 4.86 to 18.87 mm above the nominal initial cloth plane at 186 mm
even at the lowest point of each trial. The cloth markers move visibly.
The nominal plane is a proxy for the surface at the impact site.
The center is unmarked. Establish the tracking-to-sphere transform
and board registration before scoring this contact and friction test.
No offset was fitted and no funnel trajectory error is reported.

## Reproduction

Use the [GAUGE build and pinned bending cache](gauge-cloth.md#reproduction)
with Release compile commands exported. From the repository root run
the following with a fresh `build/oxford` output directory.

```sh
PYTHONPATH=tools/gauge uv run --locked --group viewer python .notes/validation/gauge-oxford/oxford.py
```

The [script](../validation/gauge-oxford/oxford.py) builds the isolated
damping model, fetches the probe and funnel inputs from the same dataset
revision, and regenerates the three CSV files. For existing replay outputs
call `aggregate("bending")`, `aggregate("stretching")` and `funnel()`
from that module. Each model must have the same recording and the same
static start to 0.000001 mm. Pooled RMSE weights each trial by frame count.
