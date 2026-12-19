# Solver cost of independent cloth shear

19 December 2026 · `af5697e` · Apple Clang 17, arm64, Release, CPU Newton

**No clear timing penalty on these small meshes.** With independent
measured shear, time per dynamic step changed by +0.5% on flinging and
−0.2% on bending. Both differences are smaller than the variation between
repeats. The three flinging runs spanned 1.620–1.694 ms for the baseline
and 1.668–1.718 ms with measured shear. The corresponding bending ranges
were 1.219–1.316 and 1.253–1.314 ms.

| Task | Model | ms/step | Newton iterations/step | Marker RMSE (mm) |
|---|---|---:|---:|---:|
| Flinging | Baseline | 1.655 | 2.746 | 35.97 |
| Flinging | Control | 1.598 | 2.746 | 35.97 |
| Flinging | Measured | 1.664 | 2.765 | 35.95 |
| Bending | Baseline | 1.280 | 3.012 | 18.01 |
| Bending | Control | 1.257 | 3.012 | 18.01 |
| Bending | Measured | 1.278 | 3.021 | 16.90 |

All [108 timed replays](../validation/gauge-solver-time/times.csv) converged.
No dynamic iteration needed Hessian projection. The control reproduced
all baseline marker positions within 4 × 10⁻¹⁰ mm. With measured shear,
the 4,320 fling steps took 11,946 Newton iterations instead of 11,862
(+0.71%). The 1,232 bending steps took 3,722 instead of 3,711 (+0.30%).
The largest individual increase was 5.9% for rayon bending.

The bending error change was driven mostly by satin (22.00 to 15.57 mm).
Oxford and synthetic leather got slightly worse. This timing sample has
one recording per fabric per task. It cannot establish the general accuracy
gain or the cost on finer meshes, under contact, with unequal warp and
weft stiffness, or with an iterative linear solver.

## Experiment

Compare three runs of each of three models on trial 2 of every fabric in
the [GAUGE response study](gauge-response.md). Keep the 50 mm mesh,
prescribed motion, 120 Hz timestep, air parameters, elastic stretch,
Poisson ratio, bending stiffness and Newton tolerance fixed. Use 99
vertices for flinging and 81 for bending, with no self-contact.

- **Baseline** runs the current isotropic material.
- **Control** runs a prototype with four independent stiffness coefficients
  in the rest sheet's XY axes. Set C11 = C22 = 2μ + λ, C12 = λ and G = μ
  to recover the same isotropic material.
- **Measured** uses the same prototype and substitutes the GAUGE shear
  stiffness for G. The dataset supplies only one axial stiffness, so the
  two axial responses remain equal. No parameters are refitted.

With Green strain E in material axes, the energy per rest area is
½(C11 E₁₁² + C22 E₂₂²) + C12 E₁₁ E₂₂ + 2G E₁₂². The prototype precomputes
the aligned inverse edge matrix at rest for each planar triangle. The
stress and its derivative use the same constant linear map on strain.
This changes local arithmetic and can affect convergence. The number of
unknowns and the matrix sparsity pattern stay fixed.

Run the replays serially, warming up once per mode with Oxford flinging.
Rotate order so each model goes first, second and third for each recording.
Time each dynamic `ShellSimulator::step` with a monotonic clock. This
includes air forces, assembly, factorization, line search and state update.
Record initial static solve time separately. Exclude pin updates, file I/O,
process startup and marker scoring. For each recording take the median of
the three elapsed totals, then sum those medians and divide by the total
number of steps. Weight marker errors by frame count within each task.

## Reproduction

Use the [GAUGE cache and Release configuration](gauge-cloth.md#reproduction)
with exported compile commands at the revision above.
[Build both executables](../validation/gauge-solver-time/build.py) under
`build/gauge-time`. The header changes are local to the timing prototype.

```sh
export PYTHONPATH=tools/gauge:.notes/validation/gauge-response
study=.notes/validation/gauge-solver-time
python "$study/build.py"
python "$study/time_replay.py"
python "$study/summary.py"
```
