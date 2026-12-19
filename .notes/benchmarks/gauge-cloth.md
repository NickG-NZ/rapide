# Cloth validation against GAUGE

18 December 2026 · CPU Newton reference at `392782f` · Apple Clang 17, arm64, Release

**Check the attachment geometry before identifying bending stiffness.** In a
six-recording sensitivity test, moving the attachment 5 mm along the rod
changed predicted marker positions by 7.6–16.5 mm RMS. Doubling bending
stiffness moved them by 0.82 mm. The biggest discrepancy in the one-rod
experiment is the timing and size of the swing.

The [air drag follow-up](gauge-drag.md) repeats the flinging experiment
with two-sided pressure and a separate calibration set.

## Results without fitting

We replayed all 120 bending and 135 flinging recordings from
[GAUGE](https://huggingface.co/datasets/introvoyz042/GAUGE-Dataset).
We prescribed the recorded rod motion, solved the initial equilibrium under
gravity, and predicted the free cloth markers. No measured cloth positions or
velocities enter Rapide. No alignment, time shift or parameter fitting was
applied to the prediction errors. All 255 runs converged over the specified
windows. These are Rapide-specific tests using GAUGE data, with different
scoring and windows from the [published benchmark](https://arxiv.org/html/2608.05948v1).

Each error below is a 3D marker RMSE in mm. Each observation has equal weight.
The chain comparison uses an independent, inextensible 400 mm catenary on each
free edge at every frame, straight when taut. The vertical comparison holds
the sheet straight down from the moving rod without swing. Both use exactly
the simulated attachment positions.

| Fabric | Bending trials | Rapide | Chain | Fling trials | Rapide | Vertical |
|---|---:|---:|---:|---:|---:|---:|
| Oxford | 20 | 18.66 | 13.11 | 25 | 59.82 | 48.96 |
| Synthetic leather | 20 | 13.95 | 10.83 | 25 | 54.41 | 44.43 |
| Nylon taslan | 20 | 11.54 | 8.77 | 22 | 78.65 | 66.49 |
| Satin | 20 | 24.24 | 9.02 | 21 | 109.78 | 107.42 |
| Uniform cloth | 20 | 22.83 | 9.00 | 22 | 90.26 | 88.61 |
| Rayon | 20 | 18.92 | 14.56 | 20 | 85.93 | 73.51 |
| **Pooled** | **120** | **18.93** | **11.12** | **135** | **80.72** | **73.52** |

![Measured and simulated sag and swing for trial 1 of each fabric](../validation/gauge/traces.svg)

- **Bending** scored 87,934 marker positions over 6,281 frames. Static initial
  RMSE was 12.25 mm. Sag RMSE was 9.63 mm, using the mean of the two edge
  midpoint heights below the mean pin height. The largest 3D error, 101.85 mm,
  was in uniform cloth trial 5, where a tracked point also jumps about 95 mm
  in one frame. All observations were retained.
- **Flinging** scored 1,539,405 positions over 24,435 frames. Initial RMSE was
  14.02 mm. Maximum error was 356.90 mm in rayon trial 10. Mean peak lag
  of the bottom marker row behind the rod was 216.5 mm measured and 75.8 mm
  simulated. In Oxford trial 1 at 1 s, the measured row trailed by 159.6 mm
  while the simulated row led by 48.8 mm. The mean peak-to-peak range during
  the last second was 36.8 mm measured and 100.7 mm simulated. A smaller
  timestep increases the remaining motion for several fabrics. Rapide has
  implicit Euler dissipation and no explicit air drag or internal damping
  here. These trials alone cannot distinguish their contributions.
- **Repeatability** was 2.83 mm RMS for bending and 3.98 mm for flinging.
  This is the scatter of measured points around each fabric's mean trajectory,
  including variation in the drive. For this statistic alone, interpolate
  bending at the first crossing of each horizontal gap from 390 to 110 mm in
  10 mm increments. For flinging, compare five seconds starting at the first
  20 mm of rod travel. Nylon trial 22 has about 0.6 s of extra lead-in.
  No trials were dropped.

## Numerical and physical sensitivity

The nominal runs use 50 mm cells and four substeps per 30 Hz frame (120 Hz).
The change column measures the RMS distance between paired **predictions**.
The mesh check for bending covers every trial. The other checks use trial 1
of each fabric. The corresponding nominal RMSEs on those six recordings are
18.13 mm for bending and 81.40 mm for flinging.

| Task | Change from nominal | Runs | Change (mm) | RMSE against capture (mm) |
|---|---|---:|---:|---:|
| Bending | 25 mm cells | 120 | 1.76 | 18.55 |
| Bending | 240 Hz | 6 | 0.17 | 18.13 |
| Bending | Twice the bending stiffness | 6 | 0.82 | 18.09 |
| Bending | Slide moving attachment −5 mm | 6 | 7.61 | 13.08 |
| Bending | Slide moving attachment +5 mm | 6 | 16.52 | 27.12 |
| Flinging | 25 mm cells | 6 | 0.76 | 81.35 |
| Flinging | 240 Hz | 6 | 3.92 | 82.66 |

These are finite refinement checks. They do not establish asymptotic convergence.
Both simple comparisons outperform the current model for all six fabrics
over these windows. This is a test of the combined material model, fixture
assumptions and dynamics. Attributing the discrepancy to a solver defect or
any single material parameter would require more evidence.

## Inputs and assumptions

- [Dataset revision db3efbc](https://huggingface.co/datasets/introvoyz042/GAUGE-Dataset/tree/db3efbc0f4a912fa48557cabc95270cab7fc2495).
  The [bending metadata](https://huggingface.co/datasets/introvoyz042/GAUGE-Dataset/blob/main/metadata/textile/textile%20bending.json)
  and [flinging metadata](https://huggingface.co/datasets/introvoyz042/GAUGE-Dataset/blob/main/metadata/textile/textile%20flinging.json)
  give matching areal densities and stiffnesses. The recording directories
  and material keys differ. We assume `suit` maps to uniform cloth and
  `cotton` to rayon by elimination. Confirm those aliases with the dataset
  authors before treating either as calibrated.
- Match the small-strain uniaxial stiffness using the plane-stress mapping
  in Appendix A.2.2 of the paper. Use `nu = Ks/(2 Ksh) - 1` when it belongs
  to [0, 0.5), and 0.30 otherwise. Only `suit` falls inside the range.
  Thus five fabrics lose the independently measured shear response. Use
  `mu = Ks/(2(1+nu))`, `lambda = Ks nu/(1-nu²)` in N/m. Interpret the
  reported bend stiffness as an axial hinge stiffness in N m. On this
  alternating-diagonal square grid the axial hinge weight is one. This is
  a modelling assumption, and the mesh has directional bending bias.
- **Bending** uses a 400 × 400 mm sheet. Rotate local rod endpoints at
  y = ±200 mm by their measured quaternions, with inward local x offsets of
  5 mm inferred from the nominal 410 mm rod span. Pin the two edges freely
  in rotation. Score frame zero up to, but excluding, the first horizontal
  rod-centre gap below 100 mm. This isolates the open span before the rods
  cross. Later folding, rod contact and self-contact are outside this test.
- **Flinging** uses a 500 × 400 mm sheet pinned along one 400 mm edge.
  Assume the recorded quaternion rotates an x-aligned rod centred on the
  recorded translation. Score t = 0 through 6 s inclusive. The faster
  drives take about 1.5 s and the satin and uniform cloth drives about 3 s.
  Fabric and drive speed are confounded across those groups.
- Track IDs change order across files. Sort once at frame zero by row and
  then x, keeping identities through all later crossings. Bending has two
  rows of seven marks along the free edges. Flinging has nine rows of seven
  interior marks, starting 50 mm below the pin. Treat markers as massless
  points on the midsurface. Linearly interpolate pin positions in time.
  All physics is in SI units. Use gravity −9.81 m/s² along z, default
  Newton tolerances, a 300-iteration cap and mandatory convergence.

## Next experiment

Measure the actual cloth attachment lines, exposed rest length and marker
offsets in rod coordinates. Weigh a known area and use separate warp, weft
and bias tests for stretch and shear. Determine bending from cantilever
samples of several lengths. For dynamics, record the same specimen at several
rod speeds and in free decay. Fit on a calibration subset, then predict
other speeds and sizes without refitting. Keep the nominal public benchmark
unchanged for comparison.

## Reproduction

Use the repository's Release CMake configuration and the viewer dependency
group for NumPy. From the repository root, with a configured Conan profile,
run the following. The download only fetches JSON into the ignored build
directory. Each replay writes local per-marker NPZ files and a trial CSV.
Choose a fresh output directory for each run.

```sh
uv run --locked conan install . -pr:h=conan/profiles/release -pr:b=default --build=missing -o '&:with_coal=False'
uv run --locked cmake --preset conan-release
uv run --locked cmake --build build/Release --target gauge_cloth test_deformable test_deformable_contact
uv run --locked ctest --test-dir build/Release -R deformable --output-on-failure
uv run --locked --group viewer python -m unittest discover -s tools/gauge
uv run --locked python tools/gauge/fetch.py build/gauge
uv run --locked python tools/gauge/fetch.py build/gauge --task flinging

gauge_replay() {
    uv run --locked --group viewer python tools/gauge/run.py build/gauge "$@"
}
gauge_report() {
    uv run --locked --group viewer python tools/gauge/report.py "$@"
}

gauge_replay build/bend8
gauge_replay build/fling --task flinging
gauge_report build/bend8
gauge_report build/fling
```

For the supplementary runs, use the same functions.

```sh
gauge_replay build/fine --cells 16
gauge_replay build/bend8-8 --trials 1 --substeps 8
gauge_replay build/minus --trials 1 --slide-mm -5
gauge_replay build/plus --trials 1 --slide-mm 5
gauge_replay build/double --trials 1 --bend-scale 2
gauge_replay build/fling-16-4 --task flinging --trials 1 --cells 16
gauge_replay build/fling-8-8 --task flinging --trials 1 --substeps 8
for run in fine bend8-8 minus plus double; do
    gauge_report "build/$run" --reference build/bend8
done
for run in fling-16-4 fling-8-8; do
    gauge_report "build/$run" --reference build/fling
done
```

Archived CSVs combine the run directories by name. See
[bending trials](../validation/gauge/bending.csv),
[flinging trials](../validation/gauge/flinging.csv) and
[pooled errors](../validation/gauge/summary.csv).
