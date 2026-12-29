# Driven and passive holds on H100

23 December 2026 · [Interactive results](../../technical-report/driven-h100.html) · [Selected comparisons](selected.csv) · [All preset combinations](pairs.csv) · [Drive derivation](../aba-drives/protocol.md)

## Driven results

ABA/PGS led Steel in 9 of 12 driven cases on **both** H100 allocations.
The exception was H1 at all three sizes. Six-row maximal was the faster
Rapide path for driven H1 and was within 3.1% of Steel at the two larger
sizes. These are separate solver measurements. No automatic switching
or switching overhead was benchmarked.

Rates below are millions of world-steps per second. Each rate is the
geometric mean of two allocation medians. Ratios use unrounded rates.
The last column gives the iteration budget of the fastest passing Steel
preset across the two allocations.

| Robot | Worlds | ABA/PGS | Maximal | Steel | ABA/Steel | Maximal/Steel | Steel iterations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FR3 | 4,096 | 50.57 | 15.58 | 25.41 | 1.99× | 0.61× | 1 |
| FR3 | 16,384 | 104.17 | 19.12 | 51.78 | 2.01× | 0.37× | 1 |
| FR3 | 32,768 | 119.54 | 19.99 | 57.55 | 2.08× | 0.35× | 1 |
| ANYmal C | 4,096 | 12.97 | 7.05 | 6.99 | 1.86× | 1.01× | 8 |
| ANYmal C | 16,384 | 23.39 | 8.96 | 12.84 | 1.82× | 0.70× | 8 |
| ANYmal C | 32,768 | 26.41 | 9.34 | 13.07 | 2.02× | 0.71× | 8 |
| H1 | 4,096 | 2.13 | 4.48 | 3.87 | 0.55× | 1.16× | 12 |
| H1 | 16,384 | 2.56 | 5.50 | 5.64 | 0.45× | 0.98× | 12 |
| H1 | 32,768 | 2.63 | 5.67 | 5.50 | 0.48× | 1.03× | 12 |
| G1 | 4,096 | 9.79 | — | 4.25 | 2.30× | — | 8 |
| G1 | 16,384 | 13.73 | — | 6.29 | 2.18× | — | 8 |
| G1 | 32,768 | 14.33 | — | 5.81 | 2.47× | — | 8 |

**Sensitivity to accuracy.** At one iteration Steel achieved its highest
unfiltered rate on every driven fixture. Its foot cases at that setting
exceeded the penetration limit. Even against those rates, ABA/PGS reached
1.40–1.56× on ANYmal C and 1.55–1.83× on G1. FR3 used one iteration
throughout. The selected FR3, ANYmal C and G1 configurations also passed
the tighter endpoint check below in both drive conditions.

H1 is sensitive to the choice of endpoint limit. At 12 iterations the
largest driven H1 link displacement between ABA and Steel was 0.483 mm
against a 0.50 mm limit. At 64 iterations it fell to 0.084 mm. Even the
closest passive H1 result was 0.052 mm. No tested H1 pair qualified at
0.05 mm. Across all selected three-way cases, the largest separation
between the two Rapide results was 1.10e-8 m or less. Agreement between
implementations alone cannot establish physical accuracy.

## Why the H1 result changes with drives

Passive H1 achieved 3.11–3.26× Steel with ABA/PGS. Enabling the drives
reduced that ratio to 0.45–0.55×. The [untimed replay](https://modal.com/apps/nick-3/main/ap-wrdEPlkszXYT9PGQ65zVtF)
at 4,096 worlds recorded the [contact solver path](trace/trace.csv) for
eight target patterns over 50 steps per condition. For each pattern the
[replay](../../../tools/driven/trace.cpp) verified the same contact count
and iteration counts on all 512 copies. Each [summary row](trace/summary.csv) covers 400
pattern-step observations. A passive row repeats the same initial state.

| Model | Drives | Points | Sticking predictor accepted | PGS only | PGS then reduced ADMM | Mean PGS sweeps | Mean ADMM iterations |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ANYmal C | Off | 4 | 8 | 392 | 0 | 6.38 | 0 |
| ANYmal C | On | 4 | 8 | 392 | 0 | 8.025 | 0 |
| H1 | Off | 8 | 400 | 0 | 0 | 0 | 0 |
| H1 | On | 8 | 103 | 0 | 297 | 5.94 | 49.855 |
| G1 | Off | 8 | 400 | 0 | 0 | 0 | 0 |
| G1 | On | 8 | 400 | 0 | 0 | 0 | 0 |

On driven H1, at least one pattern reached reduced ADMM on every step.
Each fallback followed eight PGS sweeps and took a further 67.14 ADMM
iterations on average, with a maximum of 197. Driven G1 had the same
contact count and no fallbacks. Contact count alone would miss the
difference. A useful next experiment is to test whether a history of
failed sticking predictions warrants earlier redistribution or choosing
maximal for the whole batch. This trace counts iterations and does not
attribute wall time to individual phases.

## Scope

Each solver advances the same eight sets of static joint targets from rest,
repeated across the batch. These are 50 ms open-loop position holds. They
measure physics throughput and short-term agreement, with no inference,
walking policy, torque saturation, self-collision or changing target stream.
Keep this series separate from the original 13-case comparison.

| Model | Task | Hinges | Passive joint rows | Driven joint rows | Foot spheres |
| --- | --- | ---: | ---: | ---: | ---: |
| FR3 | Grounded arm, no contact | 7 | 35 | 42 | 0 |
| ANYmal C | Support | 12 | 60 | 72 | 4 |
| H1 | Support | 19 | 95 | 114 | 8 |
| G1 | Support | 23 | 115 | 138 | 8 |

The six-row solver rejects fully driven G1 at the separate 128-row
bilateral limit. Its failure is in the maximal logs. The total contact
budget does not change that limit. Only ABA and Steel enter those three
comparisons. G1 runs all 23 drives in both.

## Inputs and timing

* [Run A](https://modal.com/apps/nick-3/main/ap-5jHlOWaCPfuSC9lXVzOG1Z)
  and [run B](https://modal.com/apps/nick-3/main/ap-PKP6qXEdYzlqxIWKy5ybOS)
  used separate H100 80 GB HBM3 allocations. Each ran 4,096, 16,384 and
  32,768 worlds in ascending order. A started with ABA, maximal, Steel
  and rotated the first engine at each size. B reversed the order at
  each size. Both used the same Rapide binaries. Passive precedes driven
  within a model. Preset order is fixed within each engine.
* For zero-based joint `j` and world `w` the target in radians is
  `((5*j + 3*(w % 8)) % 17 - 8) / 1024`. All driven hinges have stiffness
  200 N m/rad and damping 4 N m s/rad. Target velocity and armature are zero.
  Every solver also runs an analytical single-hinge check with rotor
  inertia 0 and 0.005 kg m². Passive controls leave the drives off.
* The [C++ harness](../../../tools/driven/run.cpp) uses the same robot
  fixtures, foot layout and sphere-plane detector for both Rapide solvers.
  Both call `step_with_contacts`, including an empty input for FR3. The
  six-row build requires this entry point for drives. FR3 here does not
  measure the separate joint-only fast path. The detector uses friction
  0.6 and a 1 mm margin. Steel uses Newton's explicit foot-sphere/ground
  pairs, with a 0.5 mm gap on each shape and no contact reduction.
* The [Steel harness](../../../examples/newton_contacts/steel_driven.py)
  uses Newton `4616e85f4b6e24d8fd5205cd7a706e3e2fe0ad8b` from Steel
  0.4.0, Warp 1.20.0 and NumPy 2.5.5. Steel uses FP32, augmented drives,
  kinematic reuse, zero restitution and Baumgarte 0.01. Sweep 1, 2, 4, 8,
  12, 16, 24, 32 and 64 iterations on foot tasks. Use one iteration for
  FR3. Rapide uses the articulated solver or the controller worktree's
  automatic maximal solver, default 1e-8 tolerances, warm starts and
  stabilization 0.01. Try maximal ADMM penalties 1 and 0.03 on feet and
  1 on FR3. The ABA path uses contact PGS with the existing sticking
  predictor and reduced ADMM fallback.
* Preload targets. Warm up for ten steps, reset the solver and state, then
  time 50 steps at 1 ms with a host synchronization per step. Repeat
  three times. Include collision detection and the stepping API, exclude
  allocation, warmup, state reset, target upload and diagnostics. Steel
  replays captured graphs. Rapide submits kernels directly.

## Selection

The [analysis](../../../tools/driven/analyze.py) takes the median of three
rates per solver, preset and allocation. Require a common passing preset
combination across A and B. Select the fastest compatible Steel iteration
count by geometric mean of the two medians, then the fastest compatible
maximal penalty by the same rule. Each ratio uses that same Steel
denominator. Keep the individual rates and ratios for both allocations.
A two-allocation range is descriptive and cannot establish a confidence
interval.

Use [Table A1](../../technical-report/rapide.md#timing-and-comparison).
On foot tasks check final anchor gaps and penetration against 0.10 mm.
For the first eight worlds, which cover every target pattern, compare
all moving link origins and orientations between every pair of available
solvers with limits of 0.50 mm and 5 mrad. FR3 uses tighter limits of
0.05 mm for gaps and displacement and 0.50 mrad for orientation. The
`tight` flag applies those same limits to all models, including a
0.05 mm penetration limit. Use normalized quaternions and the shorter
rotation distance. Pose data come from the last trial. Rapide checks
anchor gaps over all worlds. Steel checks them on the eight sampled worlds.
Both check penetration over all worlds. These are endpoint checks.

Raw rate CSVs have no header. Columns are model, worlds, driven flag,
preset, three rates in world-steps/s, penetration (m), anchor gap (m),
mean final point count, RMS final joint tracking error (rad, zero for
passive), final iteration metric and status. The iteration field is the
final mean PGS sweep count, mean ADMM count or configured Steel budget,
respectively. PGS counts exclude predictor and fallback work. Pose CSVs
contain model, worlds, driven flag, preset, world, body, xyz and xyzw.

## Verification and reproduction

The [64-world pilot](https://modal.com/apps/nick-3/main/ap-ZEzqWRhFJ2MExwq07zjlVE)
preceded the paired runs. The rotor checks passed on every allocation.
The regression run passed [24 local CTest suites](regression/host.txt).
The [L4 run](https://modal.com/apps/nick-3/main/ap-ucsvUYVkv3p4eNTzIAf9n2)
passed [10 articulated cases](regression/articulated.txt) and
[62 CUDA cases](regression/cuda.txt), including distinct G1 targets,
invalid drive replacements and two contact capacities.

The measured ABA solver and fixtures are at `92c274c`. Compare the
[A](a/binaries.txt) and [B](b/binaries.txt) executable hashes. The
two directories contain rates, compressed poses and logs for every
size. The 606 preset combinations in `pairs.csv` reuse these measured
timings. Only 360 combinations pass the original endpoint checks.

The maximal code is a read-only snapshot of the in-progress controllers
worktree. [Preparation](../../../tools/driven/prepare.py) applies the
[archived delta](maximal.patch.gz) to the `rapide/` tree from `f4d39a1`
and verifies the resulting source hash. The other solver uses this
hybrid worktree. The two executables have independent include paths and
link separate libraries. No checkout of the controllers worktree is needed.

From the hybrid worktree, regenerate the comparison tables offline with

```sh
python3 tools/driven/analyze.py .notes/validation/driven-h100
```

To collect new measurements in the ignored build directory on two paid
H100 allocations, use

```sh
uv run --locked --group modal modal run -m tools.modal_driven::sweep --output-dir build/driven-h100/a
uv run --locked --group modal modal run -m tools.modal_driven::sweep --reverse --output-dir build/driven-h100/b
python3 tools/driven/analyze.py build/driven-h100
```

For the separate untimed H100 replay, use

```sh
uv run --locked --group modal modal run -m tools.modal_driven_trace
python3 tools/driven/analyze.py build/driven-trace
```
