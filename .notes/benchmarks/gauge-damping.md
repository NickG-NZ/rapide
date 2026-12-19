# Does the cloth need more damping?

19 December 2026 · Rapide `e1a3f27` · [Inertia experiment](gauge-added-inertia.md)

**Oxford benefits from more damping together with extra inertia. Nylon
already loses too much motion.** Applying the same setting to both
improved all 23 Oxford repeats and worsened all 20 nylon repeats. Both
used the original [fitted quadratic drag](gauge-drag.md) with Cd 4.8.

## Isolating the two effects

For Oxford trial 2, take the largest forward displacement of the bottom
marker row relative to the rod, then its peak-to-peak range from 5 to
6 seconds. All distances and 3D marker RMSEs are in mm.

| Oxford trial 2 | Peak ahead | Peak time (s) | Final range | RMSE |
|---|---:|---:|---:|---:|
| Measured | 183.7 | 1.80 | 17.8 | — |
| Baseline | 104.7 | 1.60 | 66.6 | 46.00 |
| Linear damping only, 3/s | 63.9 | 1.73 | 0.7 | 28.27 |
| Extra inertia only, +125% | 270.4 | 1.77 | 233.9 | 60.66 |
| Both | 175.3 | 1.87 | 16.3 | 16.36 |

With the +50% inertia in the earlier video, adding damping at 1.5/s
reduced final range from 128.8 to 19.3 mm but also reduced the first
peak from 177.3 to 141.4 mm. Raising only quadratic drag from Cd 4.8 to
19.2 at +50% inertia gave a 114.4 mm peak and 38.1 mm final range.

We chose +125% and 3/s after inspecting Oxford trial 2 for a close match
to both the first swing and the remaining motion. The lowest full-clip
RMSE among tested Oxford settings was 15.50 mm at +100% and 3/s, with
a smaller 153.8 mm peak. Trial 1 had already informed Cd. The following
results use trials 3 onward with the chosen parameters fixed.

## Repeat recordings

| Fabric | Trials | Model | Peak ahead (mm) | Final range (mm) | RMSE (mm) |
|---|---:|---|---:|---:|---:|
| Oxford | 23 | Measured | 181.8 | 15.4 | — |
| Oxford | 23 | Baseline | 105.0 | 66.5 | 46.01 |
| Oxford | 23 | Both | 174.5 | 14.7 | 17.03 |
| Nylon | 20 | Measured | 181.8 | 17.3 | — |
| Nylon | 20 | Baseline | 25.3 | 9.1 | 43.22 |
| Nylon | 20 | Both | 36.0 | 5.1 | 46.89 |

The table averages per-trial peaks and ranges. RMSE pools all 63 free
markers and all 181 frames with original timing and coordinates. Nylon
trial 22, which has extra lead-in, remains in the comparison.

The combined model still peaks about 0.08 s late on Oxford. At 2 s,
mean [midpoint bow](gauge-bending-stiffness.md) increases from 6.6 to
22.7 mm against 4.3 mm measured. Getting the swing right can coexist
with larger local shape errors. On nylon trial 2, raising the damping
rate at each of 0%, +50% and +100% extra inertia consistently reduced
the peak and increased trajectory error.

## Experiment and limits

The [isolated patch](../validation/gauge-damping/damping.patch) adds
a linear force along each frozen face normal proportional to the
corner's normal velocity relative to still air. Its incremental energy
per corner, added to the earlier inertia experiment, is

```text
m = rho_area A_rest / 3
E = rate m [n · (y - x)]² / (2 h)
```

Here m is the dry mass share, h the step size, x the previous position
and y the new position. Linear resistance remains relatively important
at low speeds where quadratic pressure falls away. The damping rate
is normalized by dry mass. +125% adds 1.25 times that mass in the normal
direction while keeping the original weight. Neither parameter is an
independent measurement of the fabric or air. The same fractional
settings correspond to very different forces per area for these fabrics.
The data cannot isolate air, internal dissipation, fixture effects or
numerical damping. These runs make no change to the production solver.

## Reproduction

Use the [drag study cache](gauge-drag.md#reproduction) and a Release build
with CMake compile commands exported. From the repository root run

```sh
PYTHONPATH=tools/gauge uv run --locked --group viewer python .notes/validation/gauge-damping/sweep.py
```

Build the Release `gauge_cloth` target. The current script uses its built-in
normal response with 50 mm cells and 120 Hz stepping. It checks the original trajectories at zero
extra inertia and damping, the previous inertia-only metrics and initial
equilibria to 0.000001 mm. Results include the [two-fabric sweep](../validation/gauge-damping/sweep.csv),
[Oxford refinement and quadratic controls](../validation/gauge-damping/oxford.csv)
and [fixed parameters and controls](../validation/gauge-damping/check.csv).
Filter the last file to trials greater than 2 for the repeat comparison.
