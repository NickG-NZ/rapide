# Passive rollouts of 500 and 2,000 steps on RTX PRO 6000

[Performance notes](../../performance.md) · [500 steps](500/rtx-pro-6000) ·
[2,000 steps](2000/rtx-pro-6000)

Every earlier Steel pairing ran 50 steps of 1 ms. These runs repeat the
[foot contact comparison](../transfer-rtx/protocol.md#benchmark-setup)
at 500 and 2,000 steps to see what the first 50 ms hide.

## Setup

One RTX PRO 6000 Blackwell Server Edition per rollout length, at 4,096
and 32,768 worlds. Both images were built from the working tree while
the changes between `d0a97e8` and `f4d39a1` were still uncommitted. The
exact solver source was not pinned, so rerun on a clean commit before
comparing these rates with later builds.

```
uv run --locked --group modal modal run -m tools.modal_homogeneous \
  --gpu RTX-PRO-6000 --worlds 4096,32768 --study friction --steps 500
```

* The models, start states, 1 ms step, friction 0.6, ten warmup steps
  and three reset trials match the 50-step protocol. Rapide ran its
  default and tuned presets. Steel v0.4.0 ran the same eight presets.
* Above 50 steps Rapide uses joint bias factor 0.2 in both presets, as
  in the earlier 200-step trials. Steel's presets are unchanged.
* Above 200 steps neither harness requires loaded feet at the end.
  Rapide still requires residuals within tolerance, joint gaps under
  0.1 mm and foot penetration under 0.1 mm.
* There is no controller and only the feet collide. The robots fold.
  After 500 steps the G1 pelvis is 0.68 m below its start in both
  engines. Final poses were not compared across engines.

## Results

Rates are medians of three trials in millions of world-steps/s at
default presets.

| Worlds | Case | Rapide | Steel | Rapide / Steel |
| ---: | --- | ---: | ---: | ---: |
| 4,096 | G1 support | 2.89 | 4.98 | 58% |
| 4,096 | H1 landing | 2.38 | 6.24 | 38% |
| 32,768 | G1 support | 3.26 | 7.07 | 46% |
| 32,768 | H1 landing | 2.81 | 8.73 | 32% |

At 500 steps Rapide completed only these two cases at each size. The
tuned preset completed G1 support alone (2.71 and 3.08 million).
G1 landing and both ANYmal C cases failed the final state check. H1
support stopped at the 2,000-iteration ADMM limit. The two completed
default cases averaged 11.8 and 24.4 ADMM iterations per world-step
with 22.8% and 14.7% FP64 retries. Steel completed all 48 preset and
case combinations at both sizes. Its default preset reached 0.22 mm
of foot penetration on ANYmal C landing.

At 2,000 steps Rapide completed no case at either size. Five stopped
at the iteration limit and ANYmal C support failed the final check.
Steel's default preset reported an invalid state or constraint overflow
on G1 and H1 support. Its harness then skips the remaining presets and
the landing case for that robot, so those have no data. Steel completed
ANYmal C at 8.87 and 8.88 million with 4,096 worlds and 15.73 and 16.35
million with 32,768.

## What stopped each Rapide case

Neither kind of stop is a divergence. All saved states are finite.

**Iteration limit.** The batch refuses a step when any world misses
the 1e-8 tolerance within 2,000 ADMM iterations. The stalled worlds
had residuals of 1e-6 to 1e-5. ANYmal C landing at 2,000 steps was
worse, with a complementarity error of 1.2e-2. H1 support reports
identical residuals in the 500 and 2,000-step runs, so it stalls on
the same step before step 500. The other four stall between steps
500 and 2,000. The stall happened in the timed loop, which does not
record the step number.

**Final state check.** These cases solved every step to tolerance and
then failed the benchmark's limits of 0.1 mm joint separation and
0.1 mm foot penetration. Recomputed from the saved poses of the first
eight worlds:

| Steps | Case | Joint separation | Deepest foot |
| ---: | --- | ---: | ---: |
| 500 | G1 landing | 0.118 mm | none |
| 500 | ANYmal C support | 0.043 mm | 0.72 mm |
| 500 | ANYmal C landing | 0.169 mm | 0.79 mm |
| 2,000 | ANYmal C support | 0.040 mm | 0.36 mm |

Only the feet collide, so the ANYmal C base ends 0.35 to 0.56 m below
the ground plane, hanging from its feet.

## Causes

**Stalls on sliding supports.** With planted feet the reduced contact
matrix couples the light foot links to the whole robot. On the H1
step 386 its nonzero eigenvalues span 2.8e-4 to 24. While every point
sticks, the sticking predictor solves the step in one iteration. H1's
feet start sliding at step 379 and every world then needs 100 to 1,300
iterations per step. The CPU reference ADMM needs 74,529 iterations on
step 386. On the GPU, 2,000, 20,000 and 200,000 iterations end at the
same residual, because the penalty restarts form a limit cycle. On G1
step 968 the solve was converging by a factor of four per 25
iterations when the restart at iteration 200 interrupted it.

**Stalls after the feet lift.** G1 landing, H1 landing and G1 support
past step 950 stall with the feet 2.5 to 6 mm below the plane and the
base 0.5 to 0.87 m below it, after the feet re-strike at 9 to 13 m/s.

**ANYmal C penetration.** The shanks spin at 6 to 10 rad/s about
pinned feet. Integrating that rotation moves each foot 1 to 8 µm into
the plane per step, and the contact row recovers 1% of the depth per
step.

## Newton correction on sliding supports

A semismooth Newton step on the reduced Coulomb equations solves the
H1 and G1 stall steps in 4 to 9 steps on the CPU, provided its diagonal
shift is 1e-7 or 1e-6. The kernel's existing correction used 1e-9,
ran only for grazing impacts after 600 iterations, and failed on every
saved stall. The kernel now tries shifts of 1e-7 and 1e-6 at iteration
25 and every 100 iterations from 200, and adds them as a fallback on
the grazing path. The table below is for the attempt at 25 alone
(mode 9). Mode 25 in the summaries has the later attempts too. Acceptance tests
are unchanged.

[Variant summaries](refinement/) compare 2,000-step traces at 512
worlds. Mode 0 is the kernel before the change and mode 9 the one kept.

| Case | Steps before | Mean iterations | Steps now | Mean iterations |
| --- | ---: | ---: | ---: | ---: |
| G1 support | 968 | 35.8 | 983 | 14.3 |
| G1 landing | 1,200 | 14.4 | 1,218 | 7.9 |
| ANYmal C support | 2,000 | 166.1 | 2,000 | 66.9 |
| ANYmal C landing | 1,090 | 139.1 | 1,089 | 48.3 |
| H1 support | 387 | 9.9 | 2,000 | 35.8 |
| H1 landing | 446 | 6.0 | 456 | 6.8 |

Also trying the correction at iteration 100 completes ANYmal C landing
and halves ANYmal C's iterations again, but the oblique H1 landing test
in `test_cuda_contacts.cpp` then reaches the iteration limit. The
cases that complete all 2,000 steps still exceed the benchmark's final
joint or penetration limits.

A passive rollout is not a useful long benchmark for either engine.
The next comparison needs joint controllers that keep the robots
standing.

## Regression check

[Raw results](regression/)

The kept kernel passes all 57 `test_cuda` cases on RTX PRO 6000. The
200-step runs at 4,096 worlds and penalty 0.03 are compared with
[the 920d108 runs](../transfer-rtx/confirm/extended.csv), in millions
of world-steps/s. Single runs differ by a few percent.

| Case | 920d108 | Now | Mean iterations before | Now |
| --- | ---: | ---: | ---: | ---: |
| G1 support | 4.92 | 4.97 | 1.00 | 1.00 |
| G1 landing | 4.85 | 4.92 | 1.00 | 1.00 |
| ANYmal C support | 7.82 | 8.10 | 1.00 | 1.00 |
| ANYmal C landing | 5.17 | 5.79 | 8.51 | 4.06 |
| H1 support | 5.00 | 5.04 | 1.40 | 1.40 |
| H1 landing | 5.03 | 5.08 | 1.15 | 1.15 |
| H1 distinct heights | 3.01 | 2.93 | 1.29 | 1.18 |
