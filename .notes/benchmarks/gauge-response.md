# Cloth motion across six GAUGE fabrics

19 December 2026 · [Simulation model](../../docs/deformable-shells.md) · [GAUGE setup](gauge-cloth.md)

Fitting normal inertia and linear air resistance separately for each fabric
cut 3D marker error on 129 repeat flings from **58.07 to 35.42 mm**. Each
repeat improved, even relative to a stronger baseline with quadratic drag
tuned by fabric. The same settings barely helped bending and made little
difference to Oxford probe stretching. All three new parameters default
to zero. No fitted values are built into the engine.

![Measured and simulated displacement of the bottom marker row in trial 2 of each fabric](../validation/gauge-response/motion.svg)

## Calibration and repeat flings

Use the same recorded rod paths, material mapping, 50 mm cells, 120 Hz
stepping and six-second window as the [drag study](gauge-drag.md). Hold
areal mass, elastic stiffnesses, attachment geometry and the time origin
fixed. The solver sees only rod poses and nominal material and geometry.
The loss pools squared 3D distances over every free marker and frame,
then takes the square root. All 63 markers, 181 frames and 129 repeats
enter the score. Earlier studies used these same recordings to investigate
model choices. This test measures repeatability on known setups. It does
not establish transfer to unseen fabrics, speeds or dimensions.

We selected the following parameters using only trial 1 of each fabric.

- Shared drag uses Cd 4.8 across all fabrics.
- [Tuned drag](../validation/gauge-response/drag.csv) selects one Cd per
  fabric from the nine [earlier settings](../validation/gauge-drag/calibration.csv).
- [Fitted response](../validation/gauge-response/flinging.csv) keeps Cd
  at 4.8 and searches a [40-point grid](../validation/gauge-response/grid.csv)
  per fabric for the lowest marker error. The last two columns give the
  added normal mass as a fraction of dry mass and the linear damping rate
  in inverse seconds at 1.2 kg/m³. Membrane damping stays off.

| Fabric | Repeats | Shared (mm) | Tuned (mm) | Fitted (mm) | Tuned Cd | Mass ratio | Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Oxford | 24 | 46.01 | 31.06 | 16.28 | 19.2 | 1 | 3 |
| Synthetic leather | 24 | 41.08 | 29.53 | 21.91 | 19.2 | 0.5 | 3 |
| Nylon taslan | 21 | 43.14 | 42.26 | 35.30 | 2.4 | 3 | 0 |
| Satin | 20 | 75.15 | 61.58 | 53.54 | 9.6 | 6 | 6 |
| Uniform cloth | 21 | 84.76 | 60.54 | 42.94 | 76.8 | 6 | 12 |
| Rayon | 19 | 46.34 | 46.34 | 33.80 | 4.8 | 4 | 0 |
| **Pooled** | **129** | **58.07** | **46.19** | **35.42** | | | |

The improvement is 39.0% against shared drag and 23.3% against tuned
drag. The fitted model has an extra degree of freedom and more grid
points. Several choices lie on search boundaries, especially the large
mass ratios for satin and uniform cloth. Treat these as effective
coefficients for this motion. They can compensate for missing physics or
incorrect fixture, density or marker assumptions. The uniform cloth and
rayon aliases remain provisional. The Oxford fit differs from the earlier
[trial 2 study](gauge-damping.md) because the loss here covers all markers
on trial 1.

[Doubling the rate to 240 Hz](../validation/gauge-response/refine.csv)
on trial 2 of each fabric changed the fitted predictions by 0.87 mm
RMS over the six runs. The largest change by fabric was 1.49 mm for rayon.
The two rates share the same initial static equilibrium.

## How much swing remains?

Take the peak-to-peak range of the lowest marker row's mean displacement
relative to the rod in the direction of travel over 5 to 6 s. A low
trajectory error can coexist with an inaccurate decay rate. The fitted
nylon and rayon sheets keep swinging too much. Uniform cloth stops too
quickly.

In a follow-up prompted by these errors, hold the fitted inertia fixed
and [sweep the damping rate](../validation/gauge-response/decay-grid.csv)
on trial 1. Among the rates within 10% of the original fit's marker RMSE,
choose the closest last-second range. The threshold is an exploratory
choice. These are [repeat results](../validation/gauge-response/decay.csv)
using the same recordings as above.

| Fabric | Measured range (mm) | Fitted range (mm) | Follow-up range (mm) | Follow-up rate (1/s) |
|---|---:|---:|---:|---:|
| Oxford | 15.5 | 11.5 | 20.3 | 2.5 |
| Synthetic leather | 18.3 | 4.1 | 20.6 | 1.5 |
| Nylon taslan | 17.2 | 66.6 | 51.3 | 1 |
| Satin | 44.3 | 25.3 | 25.3 | 6 |
| Uniform cloth | 99.9 | 12.4 | 16.0 | 9 |
| Rayon | 31.2 | 91.1 | 54.9 | 1.5 |

Mean absolute range error fell from 37.44 to 27.00 mm, while full
trajectory RMSE increased to 36.58 mm. A separate decay experiment with
the same material at several release amplitudes could distinguish low
speed damping from the effects of the moving rod.

## Transfer to other loads

Apply the first fit unchanged. The [120 bending trials](../validation/gauge-response/bending.csv)
improved from 18.71 to 18.51 mm pooled versus shared drag. Only 82 runs
improved. Nylon went from 11.36 to 11.40 mm and rayon from 18.80 to
19.08 mm. For [20 Oxford probe trials](../validation/gauge-response/stretching.csv)
with 9,032 frames and 25 markers, absolute error went from 6.56254 to
6.56260 mm. Displacement error relative to each initial marker position
went from 1.91410 to 1.91354 mm. Pool by frame count within each task.
The probe uses the [earlier prescribed tip and pinned frame](gauge-oxford.md).
No free ball trajectory or funnel data were used for fitting.

## Internal dissipation

The optional Kelvin–Voigt membrane term resists changes in Green strain.
It leaves rigid motion and shape-preserving folds undamped. In the unit
test for a small uniaxial oscillation, the analytic amplitude after one
period is 0.5318 of its initial value. At 100, 400 and 1,600 implicit steps
per period, the amplitudes are 0.4361, 0.5060 and 0.5252. This also shows
how much numerical damping can bias a material measurement.

[Compare material times of 0, 1 and 10 ms](../validation/gauge-response/membrane.csv)
with the first air fit fixed. On trial 2 of each fabric, changing from
0 to 10 ms moved the fling RMSE by less than 0.01 mm and the bending
RMSE by less than 0.08 mm. The two Oxford probe errors changed by less
than 0.001 mm. These motions cannot reliably identify the membrane
viscosity. A useful direct test would cycle a strip through measured
extension at several speeds, record force during loading and unloading,
and reserve a second rate and a bias-cut strip for validation.

## Reproduction

Use the [Release build and GAUGE cache](gauge-cloth.md#reproduction),
including exported compile commands, NumPy, the [shared drag runs](gauge-drag.md#reproduction)
in `build/air-effective` and the [Oxford probe cache](gauge-oxford.md#reproduction).
Run the following in the repository root. The higher-level scripts
use the same production executable and contact solver as the tests.

```sh
cmake --build build/Release --target gauge_cloth test_deformable test_deformable_contact
ctest --test-dir build/Release -R deformable --output-on-failure
python -m unittest discover -s tools/gauge
export PYTHONPATH=tools/gauge
study=.notes/validation/gauge-response
for stage in grid flinging drag bending refine; do
    python "$study/measure.py" "$stage"
done
python "$study/probe.py"
python "$study/membrane.py"
python "$study/decay.py"
python "$study/plot.py"
```

To replay a single fitted Oxford trial, choose a fresh output directory.

```sh
python tools/gauge/run.py build/gauge build/oxford-fit --task flinging \
    --fabric oxford --trials 1 --drag 4.8 --added-mass-ratio 1 \
    --normal-damping-rate 3 --membrane-damping-time 0
```
