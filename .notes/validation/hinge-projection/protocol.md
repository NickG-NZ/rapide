# Grounded hinge drift at 1 ms, 20 December 2026

[Performance notes](../../performance.md) · [250-step timing](sustained.csv) ·
[50-step controls and poses](short.csv) · [CPU convergence](convergence.csv) ·
[One-second CPU sweep](rollout.csv)

## Isolating the two curvature terms, 29 December 2026

The [CPU results](terms.csv) isolate the contributions to the three anchor
rows and the two angular alignment rows. At revision `874a11e`, the
[test patch](terms.patch) zeros either set after constructing the bias.
With neither set enabled the driver runs Standard. With both enabled
it runs the original Curvature path. No case uses pose projection.
The production solver remains unchanged.

Each of G1 arms and FR3 used the same eight model starts for all four
settings at Baumgarte factors 0.2 and 1. Each FP64 CPU run advanced 1,000
steps at 1 ms with gravity and no other loads or contact. All 128,000
world-steps contribute to the maxima in the 16 rows. Gap and angle are
the peak absolute constrained components, in meters and radians. The
first failed step is one-based, with zero denoting no failure. We continued
past the first component over 0.1 mm or 0.1 mrad. The final column is
the peak infinity norm of the velocity residual against that mode's
biased target, before integration.

At factor 1, alignment alone let G1 arms pass both limits. The anchor
term cut the remaining peak translation component from 40.007 to 0.984 µm.
Combined, the terms reduced peak translation and angular drift relative
to Standard by factors of 35.6 and 20.3 on G1 arms and 12.8 and 12.7 on
FR3. FR3 still crossed the angular limit at step 647. This experiment
isolates closure error. It does not measure speed or trajectory fidelity.
All four G1 arms Standard and Curvature rows match the original
[one-second sweep](rollout.csv) at the archived precision.

To reproduce, run the commands below from the repository root with
`EIGEN3` pointing to the directory containing `Eigen/QR`. The temporary
directory holds the tested revision and the instrumented files. The
archived run used Apple clang 17.0.0 and Eigen 3.4.0 on arm64.

```sh
d=.notes/validation/hinge-projection
t=$(mktemp -d)
git archive 874a11e rapide examples/models "$d/rollout.cpp" | tar -x -C "$t"
patch -d "$t" -p1 < "$d/terms.patch"
c++ -std=c++20 -O3 -DNDEBUG -I"$t" -isystem "$EIGEN3" \
  "$t/$d/rollout.cpp" -o "$t/terms"
"$t/terms" > "$t/terms.csv"
diff -u "$d/terms.csv" "$t/terms.csv"
```

The original protocol below describes the earlier CPU and GPU studies.

## Update

The exact linear impulse solve enforces a biased velocity target at the
current geometry. After a finite step, two anchors travelling on different
arcs can separate even if this solve is accurate. At the original 1 ms step
G1 arms first crossed the angular limit after 138 steps. Increasing the
Baumgarte factor from 0.2 to 1 by itself only delayed the failure to step 199.

For a grounded forest of revolute joints, let `wa` and `wb` be the incoming
world angular velocities and `ra` and `rb` the world offsets from the two
centres of mass to the pivot. Write `T` for the angular log Jacobian acting
on a relative world rotation. The new linear constraint target is

```text
J v_solved + beta / dt * C + dt / 2 * K = 0
K_translation = wb × (wb × rb) − wa × (wa × ra)
K_rotation    = first two components of T (wb × wa)
```

The first term in K accounts for the curvature of each anchor's path.
The angular term comes from composing two rotations over the step. It
uses the existing angular row on body B. This is a second-order estimate
of constraint motion near a compatible hinge. It does not make the whole
integrator second order. The approximation can deteriorate under large
accelerations or rapid rotation. All state, bias and residual calculations
use FP64. MixedDirect retains the existing FP32 factorization, substitution,
refinement and per-world retry rules. Its residual now checks the modified
target. The instantaneous target and the impulses can differ from Standard.

Projected additionally removes swing from the relative joint-frame
quaternion, normalizes the remaining twist and matches the anchors. It
expresses angular velocities in the corrected frames while preserving
world velocities. This geometric operation adds no impulse and makes no
claim to conserve energy or angular momentum. On CUDA, each block handles
a tile of 16 worlds. One thread per hinge builds the relative transform.
After a barrier each thread composes the path to its static root.

A host traversal checks all joints before enabling either update. It handles
reversed edges and arbitrary authoring order. A loop, a second root in a
connected component, a floating joint component or a different joint type
disables the update. CPU contact callbacks and CUDA contact steps retain
their existing integration. The two eligible benchmark models are FR3
and G1 arms. No model name or robot dimension selects a kernel.

## Protocol and reproduction

The previous executable comes from the CUDA image for `834c668`. The
new executable overlays the changed solver, tests and benchmark files.
CUDA 12.8.1 Release builds target SM89, SM90 and SM120. Native builds on
L4 and RTX PRO 6000 ran homogeneous, joint-only batches with 8 repeated
initial states, gravity, 1 ms steps, no collisions, controllers or rendering.
H100 was used for regression tests only. Raw device identities accompany
each run. All rates use 10 warmup steps, 3 timed trials starting from the
same states, synchronous stepping, and the median wall time. Upload,
download, CPU replay and CUDA event profiling were outside the timer.
The physical velocity acceptance limit is 1e-8 unless marked otherwise.

- [check](check/) contains regression output and the 250-step comparison.
  In a separate checkout apply [timed.patch](timed.patch) using
  `git apply --unidiff-zero`, rebuild `gpu_robot_benchmark` and run
  `gpu_robot_benchmark poses.csv 32768 mixed` or substitute 4096.
  Set CONTROL=1 for Standard, PROJECT=1 for Projected and leave both
  unset for Curvature. All use beta 0.2. The run order is Standard,
  Curvature, Projected, Projected, Curvature, Standard. Rates in
  [sustained.csv](sustained.csv) divide world-steps by the arithmetic
  mean of each pair of median wall times. Only the known failing control
  was allowed to report timing despite its closure failure.
- [production](production/) pairs the previous binary and an intermediate
  50-step benchmark with beta 0.2 on the same device. Use
  [beta02.patch](beta02.patch) on a clean copy to reproduce the latter.
  The final preset in [long](long/) uses beta 1 on the grounded hinges
  and beta 0.2 elsewhere. It ran on a separate allocation. Use the
  unmodified benchmark for 50 steps and [long.patch](long.patch) for
  1,000 steps. Both longer harnesses omit the untimed retry replay.
  Both still check final rank, residual, state and closure. The one-second
  command returned nonzero for FR3. Its CSV contains the passing G1 arms
  row only. The corresponding logs retain the failure.
- [short.csv](short.csv) compares the final 50-step poses against
  [the earlier Steel 0.4.0 tuned poses](../hinge-jacobian/confirm/).
  This is a replay of pose checks only. The two grounded mechanisms pass
  the 0.05 mm gap and translation limits and the 0.5 mrad rotation limit
  in all four configurations. The payload still fails against Steel tuned.
  The earlier fastest passing comparison used Steel reuse1 for that model.
- Link [trajectory.cpp](trajectory.cpp), [precision.cpp](precision.cpp)
  and [fr3.cpp](fr3.cpp) as individual executables against rapide_cuda.
  Each replay checks every step of 4,099 worlds against independent FP64
  CPU runs for the 8 starts. The partial group also exercises the tail
  of the CUDA tile. The maximum state error is the largest link position,
  orientation, linear velocity or body angular velocity norm difference.
  Gap and angle are maximum absolute constrained components. Anchor
  distance is the full 3D separation. The gate of 1e-4 applies to gap
  and angle separately. The state and impulse comparison limits are 1e-8.
- Link [convergence.cpp](convergence.cpp) and [rollout.cpp](rollout.cpp)
  as CPU programs against rapide. Run [analyze.py](analyze.py) with
  the repository Python environment to reproduce both timing summaries.
  Apply each benchmark patch independently to the final source.

## Accuracy and precision

A first experiment used only the pose projection, with the curvature bias
disabled. It closed the hinges but increased the maximum 250 ms orientation
difference from 10.61 to 50.20 mrad against Standard at 0.125 ms.
[Pose-only results](pose-only.csv) show that failure. To repeat it, skip the
hinge_bias assignment in the CPU backend when running the Projected case.

The final [convergence check](convergence.csv) uses the same fine-step
reference. At 1 ms, Curvature with beta 1 increased the maximum position
difference from 1.128 to 1.290 mm and orientation difference from 10.61
to 15.49 mrad. Linear velocity disagreement fell from 0.0109 to 0.00431
m/s and angular velocity disagreement from 0.162 to 0.0741 rad/s.
The reference is a finer simulation of the original method, not ground
truth. Better closure does not guarantee a more accurate free trajectory.

At 250 ms the original 0.196365 mm worst anchor separation fell to
0.003790 mm with Curvature at beta 0.2 and 0.0008235 mm at beta 1.
The final setting kept all 8,198,000 world-steps across the two
one-second partial-batch replays within all limits with zero retries.
The largest position difference from CPU was 1.93e-12 m. Maximum
angular velocity disagreement was 1.71e-9 rad/s. See
[RTX precision](precision/rtx-pro-6000/precision.csv) and
[L4 precision](precision/l4/precision.csv).

The original [RTX](check/rtx-pro-6000/trajectory.csv) and
[L4](check/l4/trajectory.csv) Projected replays returned status 6 at
one second. They held the anchors to about 1e-15 m, but angular velocity
diverged from CPU by 2.13e-8 and 2.26e-8 rad/s. Using 1e-11 for the
mixed solve acceptance threshold passed, with around 3.8% of worlds
retrying in FP64. At 1e-12 about 67% retried. The labels project_1e11
and project_1e12 refer to those two negative exponents. FP64 Auto
also passed. The timing table uses 1e-8 for every method, so its
Projected column should only be used for the 250-step horizon.

## FR3 stress test and regression checks

At 500 ms the selected Curvature preset passes on FR3 too. Over a full
second, the original mixed update with beta 0.2 reached 1.112 mm anchor
separation and 18.691 mrad constrained angle. Curvature at beta 1 reduced
these to 0.0241 mm and 0.342 mrad. The angular component exceeds the
0.1 mrad gate. The peak CPU/GPU body angular velocity difference grew
from about 5.35e-8 to 2.72e-7 rad/s. No tested FR3 preset passed all
one-second checks on both devices. FP64 with projection fixed closure,
but its angular velocity difference still reached 5.56e-8 rad/s.
See [RTX FR3](fr3/rtx-pro-6000/fr3.csv) and [L4 FR3](fr3/l4/fr3.csv).
The pass column in these files includes the geometry gate. In precision.csv
the pass column measures CPU agreement and the harness separately enforces
the geometry gate.

All 23 [local CPU tests](ctest.txt) passed. All 51 CUDA cases passed on
[RTX PRO 6000](check/rtx-pro-6000/test_cuda.txt), [L4](check/l4/test_cuda.txt)
and [H100](check/h100/test_cuda.txt). On L4, Compute Sanitizer reported zero
errors in [memcheck](check/l4/memcheck.txt), [initcheck](check/l4/initcheck.txt)
and [synccheck](check/l4/synccheck.txt) and zero hazards in
[racecheck](check/l4/racecheck.txt) for the grounded hinge test.
The local CPU suite also covers an extended one-second regression and
a comparison of free twist, impulse and velocity before and after projection
added after the remote builds.
