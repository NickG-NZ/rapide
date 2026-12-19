# Does air drag improve the GAUGE cloth replay?

18 December 2026 · CPU Newton reference · [no-drag benchmark](gauge-cloth.md)

## Protocol

Use the same [GAUGE](https://huggingface.co/datasets/introvoyz042/GAUGE-Dataset)
revision, material mapping, geometry, measured rod trajectories and six-second
window as the original flinging benchmark. Add only
[normal pressure](../../docs/deformable-shells.md#optional-aerodynamic-drag)
in still air at an assumed 1.2 kg/m³. We kept all stiffnesses, masses and
attachment offsets fixed. The nominal mesh has 50 mm cells at 120 Hz.
The default coefficient in Rapide remains zero.

We used trial 1 of each of the six fabrics for calibration. The original
no-drag study had already scored all recordings. We excluded the remaining
129 recordings from drag selection and kept one common coefficient across
fabrics. This measures generalization to repeats of the same setups.
Performance on an unseen fabric or a new range of speeds is still unknown.

We compared an assumed coefficient of 1.2 with the best common value on
a coarse grid. The grid was extended beyond 4.8 when the initial minimum
fell on its upper bound. The high end is a sensitivity experiment.

| Coefficient | 0 | 0.6 | 1.2 | 2.4 | 4.8 | 9.6 | 19.2 | 38.4 | 76.8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Calibration RMSE (mm) | 81.40 | 74.13 | 69.58 | 63.84 | 58.64 | 58.69 | 69.71 | 91.50 | 120.55 |

The 0.05 mm margin between 4.8 and 9.6 is small. A single fitted value can
compensate for errors in the assumed areal mass, material model or fixture,
as well as omitted air effects. The experiment does not identify a unique
physical drag coefficient.

## Held-out flinging trials

Each coefficient reduced the 3D marker RMSE on **all 129 held-out trials**
relative to zero drag. The reduction was 14.17% at 1.2 and 28.03% at 4.8.
All trials converged. The following errors are in mm over 63 unpinned
markers per frame and 181 frames per recording. The vertical comparison
hangs the cloth straight down from the moving rod with no swing.

| Fabric | Trials | Vertical | Zero drag | Cd 1.2 | Cd 4.8 |
|---|---:|---:|---:|---:|---:|
| Oxford | 24 | 48.93 | 59.77 | 55.35 | 46.01 |
| Synthetic leather | 24 | 44.47 | 54.44 | 50.12 | 41.08 |
| Nylon taslan | 21 | 66.46 | 78.64 | 51.33 | 43.14 |
| Satin | 20 | 107.50 | 109.87 | 98.84 | 75.15 |
| Uniform cloth | 21 | 88.64 | 90.29 | 88.85 | 84.76 |
| Rayon | 19 | 73.55 | 85.96 | 59.96 | 46.34 |
| **Pooled** | **129** | **73.48** | **80.68** | **69.25** | **58.07** |

Mean bottom-row offsets expose limits that pooled marker error hides.
For each trial, take the mean of the lowest seven markers relative to the
rod along the travel axis. Positive lag means the row trails the rod.

| Bottom-row metric (mm) | Measured | Zero drag | Cd 1.2 | Cd 4.8 |
|---|---:|---:|---:|---:|
| Mean peak lag | 216.5 | 75.9 | 81.2 | 132.2 |
| Mean peak-to-peak range during the last second | 36.8 | 100.8 | 57.1 | 33.6 |

At 4.8 the final range looks close on average, but Oxford still swings
66.5 mm against 15.5 mm measured, while satin swings only 7.3 mm against
44.3 mm measured. Uniform cloth trails the rod by just 29.1 mm at peak,
compared with 225.3 mm measured. The range of responses suggests testing
the same specimen at multiple speeds and independently measuring areal mass
and free decay before attributing the remaining error to drag. The fabric
aliases and drive-speed differences described in the original study apply.

![Bottom row offset relative to the moving rod during trial 2 of each fabric](../validation/gauge-drag/lag.svg)

## Sensitivity and verification

- Halving the timestep to 1/240 s changed the marker predictions on the six
  calibration trials by 2.10 mm RMS at 1.2 and 1.19 mm at 4.8. Corresponding
  RMSEs against the captures were 70.15 and 58.91 mm.
- In the first open-span bending recording of each fabric, marker RMSE
  changed from 18.13 mm without drag to 18.05 mm at 1.2 and 17.89 mm at 4.8.
  Static equilibrium was unchanged.
- The six no-drag replays exactly matched the previous saved trajectories.
  Tests cover the implicit solution for a translating sheet in wind,
  winding reversal, derivatives, dissipative response, solver agreement,
  pins, static equilibrium, parameter validation and the replay interface.

## Reproduction

Use the [original build, data and shell functions](gauge-cloth.md#reproduction)
with the updated executable. Keep the original `build/fling`, `build/bend8`
and `build/fling-8-8` runs, or regenerate them using the earlier commands.
From the repository root, run the following in fresh output directories.

```sh
for c in 0 0.6 1.2 2.4 4.8 9.6 19.2 38.4 76.8; do
    gauge_replay "build/drag-$c" --task flinging --trials 1 --drag "$c"
    gauge_report "build/drag-$c" --reference build/fling
done
gauge_replay build/air-nominal --task flinging --drag 1.2
gauge_replay build/air-effective --task flinging --drag 4.8
gauge_report build/fling --first-trial 2
for run in air-nominal air-effective; do
    gauge_report "build/$run" --first-trial 2 --reference build/fling
done
for c in 1.2 4.8; do
    gauge_replay "build/drag-dt-$c" --task flinging --trials 1 --substeps 8 --drag "$c"
    gauge_report "build/drag-dt-$c" --reference "build/drag-$c"
    gauge_replay "build/drag-bend-$c" --trials 1 --drag "$c"
    gauge_report "build/drag-bend-$c" --reference build/bend8
done
```

Per-trial data are archived for the [coefficient sweep](../validation/gauge-drag/calibration.csv),
[held-out comparison](../validation/gauge-drag/held-out.csv) and
[sensitivity checks](../validation/gauge-drag/sensitivity.csv).
`ref_rmse_mm` is the matching zero-drag trial at the same timestep. The
`change_rmse_mm` field in a generated summary measures the distance between
predictions from the two runs passed to `gauge_report`.
