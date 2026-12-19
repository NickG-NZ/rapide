# Independent shear stiffness in Rapide shells

19 December 2026 · [Material API](../../docs/deformable-shells.md#woven-materials)
· [Previous air fit](gauge-response.md) · [Prototype](gauge-solver-time.md)

**The satin improvement held across all 20 bending recordings.** Its 3D
marker error fell by 31.4%. The pooled improvement across six fabrics
was 7.1%. Without satin the remaining 100 bending trials went from
17.36 to 17.42 mm. The results support exposing independent shear to
users. They give little reason to assume the recorded shear values will
improve every simulation.

## Paired measurements

Run the same 50 mm meshes, 120 Hz timesteps and per-fabric air settings
as the previous study. Use the recorded shear modulus in N/m in the axes
of the flat pattern. GAUGE supplies one stretch stiffness per material.
Keep warp and weft equal, preserve the previous Poisson coupling and
leave the hinge stiffness unchanged. No refitting. The existing
isotropic law remains the default.

Pool squared distances over all free markers and frames within each task
and take the square root. All errors are in mm. The two G columns give
the shear stiffness used by each model in N/m. Rows for uniform cloth and
rayon keep the earlier provisional dataset mapping.

| Fabric | Isotropic G | Recorded G | Bending before | Bending after | Fling before | Fling after |
|---|---:|---:|---:|---:|---:|---:|
| Oxford | 1117.14 | 2904.55 | 17.88 | 18.26 | 16.279 | 16.283 |
| Synthetic leather | 800.05 | 1950.17 | 13.59 | 14.05 | 21.914 | 21.913 |
| Nylon taslan | 478.28 | 120.00 | 11.40 | 11.02 | 35.297 | 35.298 |
| Satin | 29.68 | 1.01 | 23.36 | 16.02 | 53.541 | 53.476 |
| Uniform cloth | 333.17 | 333.17 | 22.46 | 22.46 | 42.943 | 42.943 |
| Rayon | 116.21 | 333.15 | 19.08 | 18.92 | 33.799 | 33.798 |
| **Pooled** | | | **18.51** | **17.20** | **35.417** | **35.402** |

- [Bending](../validation/gauge-shear/bending.csv) covers 120 trials with
  6,281 frames. All 60 satin, nylon and rayon trials improved. All 40
  Oxford and leather trials worsened. Uniform cloth already used the
  recorded shear modulus.
- [Flinging](../validation/gauge-shear/flinging.csv) includes all 135
  recordings. The table excludes the six trial 1 air calibration runs,
  leaving 129 repeats with 23,349 frames. The change is small relative
  to the overall motion error.
- [Oxford stretching](../validation/gauge-shear/stretching.csv) covers
  20 probe recordings with 9,032 frames. Absolute error fell from 6.563
  to 6.543 mm. Error in displacement from the initial positions rose
  from 1.914 to 1.992 mm and worsened on 19 of 20 trials. The contact
  solver subdivided 11 intervals in trial 1 to accommodate the prescribed
  tip motion. The other 19 runs needed no subdivisions.

The comparison uses the previous study's fitted baseline scores. On trial
2 of every bending and fling fabric we also reran the original law and
checked the new law at the isotropic limit. The positions agreed within
0.000001 mm. Separate axial tests in the C++ suite check unequal warp and
weft response, shear, derivatives and solver agreement. Validating
directional stiffness experimentally would require separate warp, weft
and bias measurements with the fabric orientation recorded.

## Dynamic solver cost

Repeat the [prototype timing protocol](gauge-solver-time.md#experiment)
on the production implementation. Compare the earlier binary built at
`af5697e` (same sources at `b9d5220`) with both paths of the new binary.
Use Apple Clang 17, arm64 Release, CPU Newton, no self-contact and one
recording per task per fabric. Rotate run order over three repeats after
warmup. Time the dynamic step alone. Sum each recording's median elapsed
time and divide by total steps. The range is the minimum and maximum
of the three complete passes, each pooled over the six fabrics.

| Task | Model | ms/step | Range (ms) | Newton iterations/step |
|---|---|---:|---:|---:|
| Flinging | Earlier | 1.440 | 1.429–1.498 | 2.746 |
| Flinging | Current default | 1.449 | 1.443–1.452 | 2.746 |
| Flinging | Recorded shear | 1.474 | 1.480–1.487 | 2.765 |
| Bending | Earlier | 1.067 | 1.034–1.110 | 3.012 |
| Bending | Current default | 1.061 | 1.048–1.088 | 3.012 |
| Bending | Recorded shear | 1.058 | 1.035–1.083 | 3.021 |

Medians are taken before pooling, so their sum can fall outside the range
of complete passes. Across [108 timed replays](../validation/gauge-shear/times.csv)
the default path exactly reproduced the earlier marker output and iteration
counts. Recorded shear changed step time by +2.3% for flinging and −0.8%
for bending relative to the earlier code, or +1.7% and −0.3% relative to
the current default. The differences are small compared with variation in
the earlier binary. Newton iterations rose by 0.71% and 0.30%. No dynamic
iteration needed Hessian projection. These numbers cover 99 and 81 vertices
respectively. They do not predict cost on larger meshes or under contact.

## Reproduction

Use the [GAUGE cache and Release setup](gauge-cloth.md#reproduction)
with exported compile commands, including the [Oxford data](gauge-oxford.md#reproduction).
The comparison reads the committed air fit and baseline scores. To
reproduce the full study from the root of this checkout, run

```sh
cmake --build build/Release --target gauge_cloth test_deformable test_deformable_contact
ctest --test-dir build/Release -R deformable --output-on-failure
python -m unittest discover -s tools/gauge
export PYTHONPATH=tools/gauge:.notes/validation/gauge-response:.notes/validation/gauge-solver-time
python .notes/validation/gauge-shear/compare.py
```

For one satin recording with the fitted air response, use a fresh output directory.

```sh
python tools/gauge/run.py build/gauge build/satin-shear --task bending \
    --fabric satin --trials 1 --drag 4.8 --added-mass-ratio 6 \
    --normal-damping-rate 6 --measured-shear
```

For timing, build both versions with the same compiler flags. Use the
earlier baseline binary if available or extract the prior sources under
`build` as shown here. Run on an otherwise idle machine.

```sh
mkdir -p build/gauge-time/baseline
git archive b9d5220 rapide tools/gauge/replay.cpp | tar -x -C build/gauge-time/baseline
python - <<'PY'
from pathlib import Path
from build import BUILD, compile_replay
from time_replay import main
before = BUILD / "baseline"
compile_replay(False, before, before / "tools/gauge/replay.cpp")
compile_replay(False, BUILD / "production")
main(Path(".notes/validation/gauge-shear"), production=True)
PY
python .notes/validation/gauge-solver-time/summary.py .notes/validation/gauge-shear/times.csv
```
