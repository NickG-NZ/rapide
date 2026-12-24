# Maximal-coordinate GPU performance

## Passive rollouts of 500 and 2,000 steps, 20 December 2026

[Method and raw results](validation/long-rollout-rtx/protocol.md)

**Rapide completed two of six cases at 500 steps and none at 2,000.**
Every earlier Steel pairing ran 50 steps. With no controller and only
foot contact the robots fold, and the G1 pelvis drops 0.68 m in 500
steps. Rates are default presets on RTX PRO 6000 in millions of
world-steps/s.

| Worlds | Case | Rapide | Steel | Rapide / Steel |
| ---: | --- | ---: | ---: | ---: |
| 4,096 | G1 support | 2.89 | 4.98 | 58% |
| 4,096 | H1 landing | 2.38 | 6.24 | 38% |
| 32,768 | G1 support | 3.26 | 7.07 | 46% |
| 32,768 | H1 landing | 2.81 | 8.73 | 32% |

The completed cases averaged 12 and 24 ADMM iterations per world-step
against one over 50 steps. Of the other four, three solved every step and
then exceeded the benchmark's 0.1 mm limits on joint separation or
foot penetration. H1 support stalled at the 2,000-iteration limit with
residuals near 1e-6. No run diverged. Steel completed all its presets
at 500 steps. At 2,000 steps its default preset failed on G1 and H1
and completed ANYmal C. Long comparisons need joint controllers. [Joint
controllers and a walking policy](controllers.md) are in progress.

## H1 impact and load transfer on RTX PRO 6000, 20 December 2026

[Method and raw results](validation/transfer-rtx/protocol.md) ·
[Paired rates](validation/transfer-rtx/speedup.csv) ·
[200-step trials](validation/transfer-rtx/stress.csv) ·
[Final Steel pairs](validation/transfer-rtx/final/best.csv)

**Rapide reached 90.3% of Steel at 4,096 worlds and 66.4% at
32,768** across six homogeneous support and landing cases on one
RTX PRO 6000 Blackwell Server Edition. The [final sweep](validation/transfer-rtx/final/summary.csv)
compares `920d108` with Steel v0.4.0 in millions of world-steps/s.
The comparison uses the fastest passing Steel preset and the
fastest compatible Rapide preset per case.

| Case | 4,096 Rapide | Steel | Ratio | 32,768 Rapide | Steel | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H1 landing | 5.17 | 4.66 | 110.8% | 5.97 | 6.62 | 90.2% |
| H1 support | 5.42 | 5.53 | 98.0% | 6.21 | 8.04 | 77.2% |
| G1 landing | 4.77 | 5.50 | 86.7% | 5.52 | 8.31 | 66.5% |
| G1 support | 4.96 | 4.84 | 102.4% | 5.71 | 7.02 | 81.3% |
| ANYmal C landing | 7.85 | 10.95 | 71.7% | 9.90 | 21.91 | 45.2% |
| ANYmal C support | 8.05 | 10.29 | 78.3% | 9.99 | 19.91 | 50.2% |
| Humanoid geometric mean | 5.07 | 5.12 | 99.1% | 5.85 | 7.46 | 78.3% |
| Six-case geometric mean | 5.89 | 6.53 | 90.3% | 6.98 | 10.52 | 66.4% |

All selected pairs passed the pose check. At defaults the ratios
were 88.4% and 65.7%, including H1 landing, which missed the 0.5 mm
threshold at both sizes (0.528 mm). Rapide uses specialized
sphere–plane detection and Steel uses Newton collision detection.
The 50-step timings include friction and synchronization and exclude
controllers, rendering and full-body collision.

ANYmal C landing remains the largest gap. In its [32,768-world profile](validation/transfer-rtx/final/reference/rtx-pro-6000/32768/foot/rapide-default.csv)
the accepted ADMM solves took one iteration. Assembly and elimination
were the two largest stages at 6.78 and 6.97 ms per step summed over
streams. The streams overlap, so these times do not add up to wall
time. Those two stages are the next optimization targets.

### Predicting contact loads

**H1 landing gained 26.8% at 4,096 worlds and 27.0% at 32,768.**
The predictor in `d0a97e8` distinguishes a detected point from one
that is already carrying weight. It tries a sticking solution on first
load and screens it against both ADMM change tolerances. If several
points seem to lift, it releases the most tensile point first and
recomputes the others. All points remain in the actual friction solve.
The physical tolerances remain 1e-8.

The paired 50-step runs at penalty 0.03 compare `8fb2c86` with
`d0a97e8` in millions of world-steps/s. The six-case geometric mean
improved 4.0% and 3.9%. The repeat gained 4.2% and 4.4%.

| Case | 4,096 prior | New | 32,768 prior | New |
| --- | ---: | ---: | ---: | ---: |
| H1 landing | 4.08 | 5.17 | 4.61 | 5.86 |
| H1 support | 5.41 | 5.41 | 6.11 | 6.10 |
| G1 landing | 4.88 | 4.79 | 5.47 | 5.37 |
| G1 support | 5.00 | 4.98 | 5.62 | 5.60 |
| ANYmal C landing | 7.82 | 7.90 | 9.24 | 9.41 |
| ANYmal C support | 8.09 | 8.14 | 9.70 | 9.71 |

On H1 landing, the 32,768-world [ADMM stage](validation/transfer-rtx/stages.csv)
took 47% less time. G1 landing lost about 1.8% despite fewer iterations.
At 4,096 worlds and 200 steps H1 landing improved from 4.06 to 5.21
million with eight heights and from 2.31 to 2.88 million with 4,096
distinct heights. The latter now beats FP64 on the same build by 3.5%
in the repeat, reversing the earlier regression. After the first 20
steps, [solves exceeding 100 iterations](validation/transfer-rtx/tail.csv)
fell from 8,348 to 230. The worst initial impact still took 1,689.

The [first Steel sweep](validation/transfer-rtx/summary.csv) on
`d0a97e8` measured 90.6% and 64.4% across all six. Separate RTX
allocations vary. In a [paired comparison](validation/transfer-rtx/final/speedup.csv)
the two subsequent changes together moved the six-case geometric
mean by −0.1% and +0.6% versus `d0a97e8`.

The [sensor comparison](validation/transfer-rtx/impulses.csv)
against `0e5febe` found an H1 point impulse difference of 0.01886 N·s
and a maximum net foot difference of 0.000973 N·s. Small final pose
differences still do not establish matching sensor readings.

### Grazing impacts and larger groups

The 50-step benchmark repeats eight heights. At 32,768 **distinct**
heights, seven H1 impacts exceeded 2,000 iterations at penalty 0.03
in both `8fb2c86` and `d0a97e8`. Forcing FP64 also failed. In
`768b866`, stalled grazing contacts get a local FP64 Newton correction
starting at iteration 600. ADMM verifies the result under the same
1e-8 tolerances and 2,000-iteration cap. The extra correction work
counts toward wall time and is separate from the ADMM count.

All [200-step H1 trials](validation/transfer-rtx/heights.csv)
finished. At 32,768 heights, mixed precision reached 4.74 million
world-steps/s versus 4.25 million in FP64 (+11.5%) at penalty 0.03.
Both peaked at 1,501 iterations. At penalty 1 the mixed run reached
4.79 million and peaked at 1,401. The 4,096-height mixed run at 0.03
reached 3.00 million with an 801 peak. These are Rapide-only tests.

Graph replay and smaller factors failed to help ANYmal C at 32,768
worlds. In `920d108`, [larger groups](validation/transfer-rtx/schedule.csv)
improved landing by 4.1% (9.59 to 9.99 million) and support by 0.9%.
The small-system path uses about 182 MiB more scratch at 72 rows.
Growing the contact buffer returns it to the previous group size.
Sampled poses matched exactly. All 57 CUDA cases and 23 CPU tests
passed. NVIDIA Compute Sanitizer rejected the RTX device with
versions 12.8 and 13.1, leaving those checks inconclusive.

## Compact mixed elimination on RTX PRO 6000, 20 December 2026

[Method and raw data](validation/compact-mixed-rtx/protocol.md) ·
[Paired timings](validation/compact-mixed-rtx/final/speedup.csv) ·
[Stages](validation/compact-mixed-rtx/final/stages.csv) ·
[200-step trials](validation/compact-mixed-rtx/final/stress.csv) ·
[Steel comparison](validation/compact-mixed-rtx/final/best.csv)

**G1 and H1 gained 15.2% at 4,096 worlds and 16.6% at 32,768** across
support and landing. Including ANYmal C, the geometric mean rose 9.9%
and 10.6%. The table compares `0e5febe` with `8fb2c86` in millions of
world-steps/s at penalty 0.03 over 50 steps of 1 ms each. At each size
we ran old, new, new, old, averaging each build's two median rates.

| Case | 4,096 old | New | Gain | 32,768 old | New | Gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 support | 3.93 | 4.98 | 26.7% | 4.40 | 5.63 | 27.9% |
| G1 landing | 4.28 | 4.86 | 13.6% | 4.77 | 5.49 | 15.1% |
| H1 support | 4.45 | 5.45 | 22.5% | 4.97 | 6.15 | 23.6% |
| H1 landing | 4.05 | 4.04 | −0.1% | 4.56 | 4.63 | 1.5% |
| ANYmal C support | 8.18 | 8.26 | 1.1% | 9.76 | 9.77 | 0.0% |
| ANYmal C landing | 7.90 | 7.83 | −0.9% | 9.36 | 9.29 | −0.8% |

The existing solver now handles eligible 25-row serial sections
with up to 24 reserved contact rows. It checks each world's contact
layout. G1 and H1 both qualify with their standard feet. The joint
assembly, factor and forward solves use FP32. Keeping the projection
back to the foot points in FP64 prevented most retries on G1. For
H1, stabilizing the initial friction estimate around the last load
was also necessary. Each robot accepted 98% of support steps in
mixed precision. G1 and H1 accepted 88% and 83.25% of landing steps.
Body integration and physical checks stay FP64 at the original 1e-8
tolerances. Contact capacity and rigid joint equations are unchanged.

The single-history prototype gained more over 50 steps but slowed
down as the robots fell. Using two recent impulse vectors reduced G1
support retries from 52.5% to zero over 200 steps. At 4,096 worlds
the final build gained 26.5% and 23.1% in G1 support and landing
and 18.9% in H1 support. **H1 landing still regressed** by 3.6% with
eight heights and 14.5% with 4,096 distinct heights. In the latter
test ADMM averaged 5.25 iterations versus 2.10 in FP64 and peaked at
1,689 in both. Use `mixed_elimination = false` for that workload.
The next target is friction convergence as individual points unload.

On a second RTX allocation, G1 with 4,096 distinct heights gained
22.1% over 200 steps. H1 with eight heights lost 4.1% on landing.
The [impulse comparison](validation/compact-mixed-rtx/final/impulses.csv)
matched all 14,480 point observations from the 50-step runs. H1
redistributed up to 0.01962 N·s at one foot point on landing, or
8.3% of the foot's normal impulse on that step. The largest change
to any foot's net vector impulse was 0.000235 N·s. Per-point sensor
readings can differ even with a maximum sampled final link displacement
of 1.51e-10 m. All 56 CUDA and 23 CPU tests passed.

### Steel v0.4.0 comparison

The [second allocation](validation/compact-mixed-rtx/final/summary.csv)
repeated the fixed-penalty comparison and measured 11.2% and 10.5%
gains across all six cases. Rates below are geometric means in
millions of world-steps/s using the fastest passing Steel and
compatible Rapide settings. The last column includes failed pairs.
The two humanoids account for four of the six cases.

| Worlds | Rapide | Steel | All six / Steel | Humanoids / Steel | All six at defaults / Steel |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 5.77 | 6.61 | 87.4% | 93.8% | 82.5% |
| 32,768 | 6.51 | 10.26 | 63.5% | 74.1% | 60.9% |

G1 support at 4,096 worlds reached 5.01 million world-steps/s
versus Steel's 4.89 million. Steel was faster in the other selected
pairs. All selected pairs passed the standard pose check. With both
defaults, H1 landing differed by 0.528 mm at each size, exceeding
the 0.5 mm threshold. Rapide uses a specialized sphere–plane foot
detector and Steel uses Newton collision detection. These homogeneous
tests exclude full-body collision, rendering and controllers.

## Joint assembly and first-contact friction on RTX PRO 6000, 20 December 2026

[Method and raw runs](validation/assembly-friction-rtx/protocol.md) ·
[Fixed penalty](validation/assembly-friction-rtx/speedup.csv) ·
[Stages](validation/assembly-friction-rtx/stages.csv) ·
[Contact impulses](validation/assembly-friction-rtx/impulses.csv) ·
[Steel comparison](validation/assembly-friction-rtx/best.csv)

**All six cases improved at both batch sizes.** Against `c0fcbdd`,
`0e5febe` raised geometric mean throughput by 7.1% at 4,096 worlds
and 7.6% at 32,768. A [second allocation](validation/assembly-friction-rtx/repeat.csv)
measured 7.7% and 9.5%. The first allocation paired old and new builds
at penalty 0.03, with three timed trials per invocation. Rates below
are millions of world-steps/s over 50 steps of 1 ms each.

| Case | 4,096 old | New | Gain | 32,768 old | New | Gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 support | 3.86 | 3.96 | 2.5% | 4.33 | 4.40 | 1.7% |
| G1 landing | 3.90 | 4.30 | 10.2% | 4.41 | 4.78 | 8.4% |
| ANYmal C support | 7.62 | 8.07 | 5.9% | 9.06 | 9.82 | 8.3% |
| ANYmal C landing | 7.13 | 7.80 | 9.4% | 8.51 | 9.44 | 11.0% |
| H1 support | 4.06 | 4.44 | 9.2% | 4.55 | 4.98 | 9.4% |
| H1 landing | 3.82 | 4.04 | 5.7% | 4.32 | 4.61 | 6.8% |
| Geometric mean | 4.83 | 5.18 | 7.1% | 5.54 | 5.96 | 7.6% |

On eligible hinge systems, Rapide now assembles the scaled joint
block in FP32 and checks the physical equations directly from FP64
joint axes and body responses. It reuses the verified loads for
integration. Cold and rejected worlds rebuild in FP64. Only ANYmal C
qualified here. Assembly time fell about 18% in both cases at 32,768
worlds. The contact blocks, body state, ADMM, integration and checks
stay FP64. Both tolerances remain 1e-8.

All three robots benefit from trying a sticking solution for the
current contact points on first impact. ADMM still checks every point.
All three support cases took one ADMM iteration per step. The peak
on G1 landing fell from 84 to 12 and ANYmal C from 66 to 17. H1
landing averaged 4.39 iterations, down from 6.20, with a peak of 159.
In the [distinct-height H1 test](validation/assembly-friction-rtx/paired/heights.csv)
one solve still reached 1,689 of 2,000 iterations.

All 56 CUDA and 23 local tests passed. Against the prior build, the
largest sampled final link displacement was 5.54e-10 m. All 14,480
sampled contact observations matched by step, world, body and slot.
H1 landing redistributed up to 0.01235 N·s at a single sole point,
5.1% of that foot's normal impulse on the step. The largest change
in a foot's net impulse was 1.87e-5 N·s. Per-point load readings can
therefore differ even when the motion agrees.

### Comparison with Steel v0.4.0

The second allocation ran both Rapide presets and eight Steel
presets. These are geometric means in millions of world-steps/s for
the fastest passing Steel and compatible Rapide setting per case.
The default column includes all six cases. The two engines differed
by 0.528 mm on H1 landing at defaults, exceeding the 0.5 mm threshold.
The selected pairs all passed and four of six met the tighter threshold
at each size. Rapide uses sphere–plane foot detection and Steel uses
Newton collision detection. The timings exclude rendering and controls.

| Worlds | Rapide | Steel | Rapide / Steel | Both at defaults |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | 5.09 | 6.50 | 78.3% | 74.1% |
| 32,768 | 5.93 | 10.50 | 56.5% | 54.4% |

Steel remained faster in all six cases. At 32,768 worlds the largest
gap is ANYmal C landing at 42.3% of Steel. Its largest stage is joint
and contact assembly, closely followed by elimination. G1 spends most
time in elimination. H1 landing spends most time in friction. Target
the cost of assembly and elimination for sustained throughput and
the long tail of H1 friction solves for robustness.

## Mixed-precision contact elimination on RTX PRO 6000, 20 December 2026

[Method and runs](validation/mixed-contact-rtx/protocol.md) ·
[Fixed penalty](validation/mixed-contact-rtx/speedup.csv) ·
[Stage timings](validation/mixed-contact-rtx/stages.csv) ·
[Stress runs](validation/mixed-contact-rtx/stress.csv) ·
[Steel comparison](validation/mixed-contact-rtx/best.csv)

**ANYmal C gained 15–18% in support and 7–10% on landing.** The
six-case geometric mean improved 3.3% at 4,096 worlds and 4.3% at
32,768. A second RTX allocation measured 4.0% and 5.9%. G1 and H1
retained FP64. Their changes were within 1% on the first allocation.

`c0fcbdd` solves for the change from the previous impulse. Direct
FP32 elimination retried every support step in the pilot. Computing
the initial residual in FP64 made the correction small enough for
FP32 factorization, forward substitution and Schur products to work
on ANYmal C. ADMM still projects the full contact impulse. Assembly,
body state, recovery arithmetic and integration remain FP64. Rapide
verifies the original equations at the same 1e-8 tolerances.
A rejected world retries in FP64 with the full iteration budget.

The table uses millions of world-steps/s, a fixed penalty of 0.03,
50 steps of 1 ms, and the previous `286b8f7` build as the control.

| Worlds | ANYmal C case | FP64 | Mixed enabled | Gain | Accepted | Retried |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 4,096 | Support | 6.57 | 7.57 | 15.2% | 98% | 0% |
| 4,096 | Landing | 6.57 | 7.06 | 7.5% | 90% | 6% |
| 32,768 | Support | 7.67 | 9.03 | 17.8% | 98% | 0% |
| 32,768 | Landing | 7.73 | 8.49 | 9.8% | 90% | 6% |

The fractions count all world-steps including flight. Cold starts
and changed row counts or cone layouts go directly to FP64. The
predictor is limited to warm-started grouped SM120 batches with the
verified 20-row serial section and at most 12 reserved contact rows.
Wider contact allocations remain supported. Disable the predictor
with `mixed_elimination = false`.

All 55 CUDA and 23 local tests passed. Against the old tuned build
the largest sampled position change was 3.18e-12 m or less. At
32,768 worlds ANYmal C elimination time fell by 42% in support and
32% in landing. Recovery took 16–23% longer. The largest remaining
costs on landing are FP64 assembly and the friction solve.

In the [200-step check](validation/mixed-contact-rtx/stress.csv)
against forced FP64 at 4,096 worlds, ANYmal C gained 17.0% in support,
4.2% in landing and 6.3% with 4,096 distinct landing heights. About
13.7% of world-steps retried during the distinct-height test. Its
peak residual was 9.999972e-9 or less over 819,200 world-steps.

### Paired Steel v0.4.0 results

The second allocation ran both Rapide presets and all eight Steel
presets. Rates below are geometric means in millions of world-steps/s
over G1, H1 and ANYmal C support and landing. Use the fastest passing
Steel and compatible Rapide preset per case. The runs include
collision detection and synchronization. Rapide's detector is
specialized for sphere–plane contacts. Steel uses Newton collision
detection. The comparison excludes full-body collision and rendering.

| Worlds | Rapide | Steel | Rapide / Steel | Both at defaults |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | 4.85 | 6.54 | 74.2% | 70.7% |
| 32,768 | 5.62 | 10.54 | 53.4% | 51.6% |

Steel remained faster in all six cases at both sizes. All selected
pairs passed the endpoint checks. At defaults H1 landing exceeded
the position threshold at 0.528 mm against 0.5 mm. The largest gap
remains ANYmal C landing at 32,768 worlds, 8.58 versus 22.05 million
world-steps/s. Target assembly and the reduced contact solve next.
The low acceptance of the four-iteration predictor on G1 and H1
makes a blanket rollout unattractive.

## Deferred joint back substitution on RTX PRO 6000, 20 December 2026

[Method and runs](validation/deferred-rtx/protocol.md) ·
[Paired gains](validation/deferred-rtx/speedup.csv) ·
[All presets](validation/deferred-rtx/pairs.csv) ·
[Selected results](validation/deferred-rtx/best.csv) ·
[Stage timings](validation/deferred-rtx/stages.csv)

**Rapide gained 3.2% at 4,096 worlds and 3.5% at 32,768.** A second
allocation measured 3.0% and 2.9%. All six frictional foot cases
improved at both sizes on each allocation. The largest repeated gain
was on G1 landing, 5.7% and 5.8%. Use the same-penalty comparison to
measure the code change.

`286b8f7` builds the contact system from forward substitution alone.
Each pair of contact directions can skip joint panels unreachable
from either column. Once friction is solved, a single backward sweep
recovers the combined joint load. Profiling replays put the reduction
in elimination time at about 15%. Recovery time increased by 25–35%.
Overlapping events measure work within stages. Full-step timings use
the wall clock.

The new path runs on grouped SM120 batches with a verified 20- or
25-row serial section, at most 1,024 packed joint coefficients and
up to 32 reserved contact rows. Other layouts and larger allocations
retain the earlier solves. There is no change to the contact limits,
FP64 arithmetic or the 1e-8 tolerances. Floating-point ordering changes
slightly. Sampled positions changed by at most 7.02e-12 m versus the
previous tuned build. All 54 CUDA and 23 local tests passed. The
distinct-height H1 stress run still reached 1,689 of 2,000 iterations.

The following rates use millions of world-steps/s. A separate paired
allocation ran both Rapide presets and all eight Steel v0.4.0 presets.
Select the fastest passing Steel and compatible Rapide settings for
each model and case, then take the geometric mean. Each run uses
one model, 50 steps of 1 ms and Coulomb friction 0.6. The timings
include collision detection and synchronization. Rapide uses a
dedicated sphere–plane detector and Steel uses Newton collision
detection. Neither engine runs rendering or controllers.

| Worlds | Rapide | Steel | Rapide / Steel | Both at defaults |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | 4.63 | 6.46 | 71.6% | 67.9% |
| 32,768 | 5.17 | 10.46 | 49.4% | 47.8% |

All six selected pairs passed at both sizes. The default ratio
includes H1 landing, which exceeded the 0.5 mm position agreement
limit at 0.528 mm. Steel led all six cases. The largest gap remains
ANYmal C landing at 32,768 worlds, 7.49 versus 21.54 million
world-steps/s. The next useful measurement is how much of the
new recovery time goes to the reverse sweep, reloading the original
coefficients and verifying the equations.

## RTX PRO 6000 contact and friction update, 20 December 2026

[Protocol and raw results](validation/rtx-contacts/protocol.md) ·
[Paired gains](validation/rtx-contacts/speedup.csv) ·
[Per-case comparisons](validation/rtx-contacts/best.csv) ·
[All presets](validation/rtx-contacts/pairs.csv) ·
[Profile](validation/rtx-contacts/phases.csv)

**Rapide gained 6.8% at 4,096 worlds and 9.7% at 32,768** against the
previous solver on the same RTX PRO 6000 Blackwell Server Edition.
Steel v0.4.0 was still faster in each of the six cases at both sizes.
The largest gains came on ANYmal C, about 9% and 14% respectively.

Rates are millions of world-steps/s, geometric means across G1,
ANYmal C and H1 in support and oblique landing. The gain compares
Rapide builds at the same penalty of 0.03. The engine comparison
selects the fastest passing Steel preset and then the fastest
compatible Rapide preset for each case. Three 50-step trials include
foot detection, Coulomb friction, integration and synchronization.
Rapide uses a dedicated sphere–plane detector. Steel uses Newton's
collision pipeline. The runs exclude rendering and control.

| Worlds | Rapide gain | Rapide | Steel | Rapide / Steel | Both at defaults |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | +6.8% | 4.49 | 6.49 | 69.1% | 66.1% |
| 32,768 | +9.7% | 5.05 | 10.52 | 48.0% | 46.6% |

All six selected pairs passed the motion checks at each size. With
both engines at defaults, five passed. The largest H1 landing position
difference was 0.528 mm against a 0.5 mm threshold. The default ratios
include this case. At fixed penalty the Rapide builds produced identical
sampled poses and recorded diagnostics, including iteration counts.

`57e4c04` sizes CUDA blocks to the joint and contact workspace, skips
contact scans for bodies known to be untouched, specializes small
factorizations and overlaps more groups on SM120. It keeps FP64, both
1e-8 tolerances, the full row budget and the existing fallback.

**The largest gap is ANYmal C landing at 32,768 worlds.** Rapide ran
7.31 million world-steps/s against Steel's 21.94 million. In a separate
single-stream profile of the old build, prediction, assembly and joint
elimination took 60% of the solver time for that case. The contact
solve took 20%. The next experiment should reduce the work of forming
the joint response for each contact direction and measure the cost
of recovering the impulses afterwards.

## Contact and friction throughput, 20 December 2026

[Protocol and raw runs](validation/contact-throughput/protocol.md) ·
[Summary](validation/contact-throughput/summary.csv) ·
[Per-case results](validation/contact-throughput/best.csv) ·
[Fixed-preset changes](validation/contact-throughput/speedup.csv) ·
[Dense contacts](validation/contact-throughput/wide.csv)

**Rapide leads on H100 across the six-case average. RTX PRO 6000 and
L4 still trail Steel 0.4.0 on every case.** We measured support and
oblique landings for G1, ANYmal C and H1, with 1 ms steps, Coulomb
friction 0.6, foot collision detection and synchronization at every
step. Each batch contains one model. These are short physics rollouts
on a flat plane. Rapide has a dedicated sphere–plane detector. Steel
uses Newton's collision pipeline. Neither run includes rendering.

### Full-step throughput

Millions of world-steps/s, geometric mean across six cases. Each
individual rate uses the median of three 50-step trials. Gain compares
Rapide builds at penalty 0.03 on the same GPU allocation. The two
engine rates use the fastest passing Steel preset and then the fastest
compatible Rapide preset for each case. The baseline sweep covered
eight Steel presets. The paired rerun included all baseline winners.
See [all preset pairs](validation/contact-throughput/pairs.csv).

| GPU | Worlds | Rapide gain | Rapide | Steel | Rapide / Steel | Cases faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX PRO 6000 | 4,096 | +14.8% | 4.26 | 6.54 | 65.1% | 0/6 |
| RTX PRO 6000 | 32,768 | +9.9% | 4.72 | 10.47 | 45.1% | 0/6 |
| L4 | 4,096 | +5.5% | 1.13 | 2.21 | 51.0% | 0/6 |
| L4 | 32,768 | +14.5% | 1.14 | 1.81 | 62.7% | 0/6 |
| H100 | 4,096 | +7.4% | 6.34 | 4.67 | 135.9% | 6/6 |
| H100 | 32,768 | +4.6% | 8.01 | 7.18 | 111.5% | 4/6 |

The two H100 losses at 32,768 worlds are ANYmal C support and landing.
On RTX at that size, ANYmal C reaches 33% and 31% respectively. The
next target is the cost per world of smaller articulated systems.
[Single-stream baseline profiles](validation/contact-throughput/shares.csv)
put 54–61% of the standard step in assembly and joint elimination,
16–20% in contact ADMM and 1–6% in detection. Overlapping group timings
cannot be added to estimate end-to-end latency.

With both engines at defaults, five of six cases pass at each size
and GPU. H1 landing differs by approximately 0.528 mm at the worst
link, beyond the 0.5 mm agreement threshold. The selected pairs pass
all six cases. The worst sampled anchor gap is 0.0238 mm for Rapide
and 0.00036 mm for Steel. Worst penetration is below 0.000001 mm for
Rapide and 0.0783 mm for Steel. These measure different errors.
Matching endpoints does not establish identical friction forces or
equal numerical tolerances.

### Changes and tradeoffs

* `c85ec65` runs independent groups of worlds on concurrent CUDA streams
  on SM89 and SM120. Each stream reuses one contact scratch allocation.
  On G1 at 32,768 worlds the matrix and factor alone drop from 9.43 GiB
  to 1.18 GiB on RTX and 0.295 GiB on L4. H100 kept the full batch after
  smaller groups lost throughput. Body state, reports, warm starts and
  rollback remain per original world, with a single batch commit.
* The same change uses the sparse plan to factor independent five-row
  joint panels in FP64. It stores the contact-to-joint block once,
  materializes the transpose for fallback, packs small contact systems
  by column and writes joint reports in parallel. No per-robot solver
  dispatch, contact-point pruning or reduced row capacity was added.
  Both Rapide tolerances remain 1e-8. The largest sampled position
  change against the previous tuned build was 6.3e-12 m. Arithmetic
  order and iteration counts can differ.
* `f125cb0` reuses earlier row coefficients across four columns during
  Cholesky factorization of 33–96 reduced rows. It adds 4.6% on RTX,
  6.0% on L4 and 4.5% on H100 for 32 frictional points per world,
  relative to the grouped build. All 24 dense and mixed-density
  measurements improved and their recorded diagnostics agreed. The
  standard Steel comparison has at most 24 contact rows and gets no
  credit for these additional gains.

The slowest [distinct-height H1 landing](validation/contact-throughput/confirm/rtx-pro-6000/distinct.csv)
still reached 1,689 of 2,000 iterations. For [32 points in every G1
world](validation/contact-throughput/stress/dense-control.csv), ADMM
alone took about three quarters of the old step. A better warm start
for wide contacts and the high-iteration landing tail are separate
targets from the ANYmal C throughput gap.

## FR3 accuracy against Steel 0.4.0, 20 December 2026

[Matched one-second replay and reference checks](validation/fr3-accuracy/protocol.md)

On 4,096 passive FR3 arms at 1 ms, Steel tuned held the hinges closer
together. Peak anchor separation was 0.518 µm versus 24.14 µm with
Rapide mixed. Rapide followed the fine-step joint-coordinate reference
more closely. RMS link position error was 0.889 versus 1.378 mm over
500 ms and 42.68 versus 155.61 mm over the full second. Both trajectories
diverged substantially late in the rollout. Rapide FP64 with projection
held the hinges to roundoff and reached 19.76 mm RMS over the second.
This run measured accuracy only.

## Correcting finite-step drift in grounded hinges, 20 December 2026

**G1 arms passes a full second at the original 1 ms timestep.** The old
update first exceeded the 0.1 mrad angular limit at 138 ms. At 250 ms
the worst anchor separation fell from 0.1964 mm to 0.000824 mm. The
selected update reached a peak of 0.00110 mm and 0.0499 mrad over a
full second. We measured every step in 4,099 worlds on each GPU with
eight repeated initial states. Both runs passed the 1e-8 state and
impulse checks against the FP64 CPU solver without retries.

[Protocol and raw results](validation/hinge-projection/protocol.md) ·
[Timing controls](validation/hinge-projection/sustained.csv) ·
[Short runs](validation/hinge-projection/short.csv) ·
[CPU convergence](validation/hinge-projection/convergence.csv) ·
[Stabilization sweep](validation/hinge-projection/rollout.csv)

### G1 arms throughput

These are millions of synchronized world-steps/s on homogeneous
joint-only batches without contacts or rendering. The 250-step runs
compare the three updates at the same Baumgarte factor of 0.2 in one
binary. Standard fails the closure limit. The last column is a separate
1,000-step run with the final tuned mixed preset and a factor of 1.

| GPU | Worlds | Standard, 250 | Curvature, 250 | Projected, 250 | Curvature, 1,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTX PRO 6000 | 4,096 | 22.70 | 22.16 | 19.45 | [22.52](validation/hinge-projection/long/rtx-pro-6000/4096/long.csv) |
| RTX PRO 6000 | 32,768 | 33.55 | 32.49 | 27.13 | [32.85](validation/hinge-projection/long/rtx-pro-6000/32768/long.csv) |
| L4 | 4,096 | 7.34 | 7.11 | 5.77 | [6.91](validation/hinge-projection/long/l4/4096/long.csv) |
| L4 | 32,768 | 7.00 | 6.67 | 5.65 | [6.65](validation/hinge-projection/long/l4/32768/long.csv) |

At equal settings Curvature cost 2.4–4.7% and Projected cost 14.3–21.5%.
The new 50-step mixed poses for both affected models passed the tight
checks against archived Steel 0.4.0 tuned poses. We did not time Steel
again or establish one-second parity with it.

### What changed and what still fails

In `53b3e00` the CPU and CUDA solvers can account for how the anchors
and axes move along arcs. This changes the velocity bias and therefore
the impulses. It retains maximal body coordinates, a single rigid
impulse solve and the same FP64 acceptance check on the new target.
The tuned and mixed robot benchmarks use Curvature with beta 1 for
fixed-base hinge trees. The library default, floating models, closed
loops and contact steps keep the previous behavior.

- At beta 0.2 Curvature delayed the G1 arms angular failure to 475 ms.
  Beta 1 passed the second. Increasing beta alone failed at 199 ms.
- Optional Projected closes the poses to roundoff. At one second it
  needed a tighter 1e-11 mixed velocity tolerance or FP64 to pass the
  G1 arms CPU agreement check on both GPUs.
- Closure and trajectory accuracy are separate. Relative to a 0.125 ms
  CPU reference, the selected update reduced the 250 ms angular velocity
  difference from 0.162 to 0.074 rad/s. Maximum orientation disagreement
  increased from 10.61 to 15.49 mrad.
- FR3 passes through 500 ms. At one second its angular error fell from
  18.69 to 0.342 mrad, still above 0.1 mrad. It also misses the CPU
  agreement check. The table excludes FR3.

## One Jacobian and reuse of the checked velocities, 20 December 2026

**At 32,768 worlds the four larger hinge models gained 11.0% on RTX
PRO 6000 and 7.5% on L4.** The production kernel writes one exact
Jacobian. Integration uses the velocity changes from the last FP64
constraint check. This saves 86.25 MiB of scratch space for G1 on RTX
PRO 6000 and 10.78 MiB on L4 at that size. The joint formulation,
tolerances and timestep are unchanged.

[Protocol and raw results](validation/hinge-jacobian/protocol.md) ·
[Summary](validation/hinge-jacobian/summary.csv) ·
[Matched controls](validation/hinge-jacobian/speedup.csv) ·
[Fusion trials](validation/hinge-jacobian/experiments.csv) ·
[Tight pairs](validation/hinge-jacobian/tight.csv) ·
[Longer rollout](validation/hinge-jacobian/arms.csv)

### Throughput against the previous build and Steel 0.4.0

The gain columns compare the same mixed preset against the previous
binary on the same GPU. The four eligible models are ANYmal C, G1
arms, H1 and G1. The full set adds FR3, the bimanual payload and the
inline-four. Steel percentages are geometric means over all seven
models. 100% means parity. Each run uses homogeneous batches without
contacts, rendering or controllers. All devices use a 1 ms step.

| Device | Worlds | Four-model gain | Seven-model gain | Defaults vs Steel | Tight vs Steel |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTX PRO 6000 | 4,096 | +6.2% | +3.6% | 61.2% | 96.4% |
| RTX PRO 6000 | 16,384 | +11.4% | +7.0% | 44.0% | 70.3% |
| RTX PRO 6000 | 32,768 | +11.0% | +6.1% | 44.0% | 69.4% |
| L4 | 4,096 | +6.3% | +3.5% | 46.6% | 66.8% |
| L4 | 16,384 | +6.9% | +3.9% | 55.5% | 84.2% |
| L4 | 32,768 | +7.5% | +4.5% | 68.0% | 107.9% |

The tight comparison selects the fastest passing Steel preset, then the
fastest compatible Rapide preset. It requires at most 0.05 mm of joint
separation and inter-engine position difference and 0.5 mrad orientation
difference after 50 ms. All 42 selected pairs pass. Default pairs pass
the standard checks. The default inline-four misses the tight limits.

At 4,096 worlds G1 reached 99.4% of Steel on RTX PRO 6000. At 32,768
it rose from 15.12 to 17.40 million world-steps/s against 21.91 million
for Steel. The L4 result at 32,768 was 3.93 against 3.03 million.
H100 ran regression tests only because the affected path is disabled
on that architecture.

### Why row and matrix assembly still run separately

The fastest fused variant in the second sweep at 32,768 worlds lost
5.6% on RTX and 1.2% on L4 against the single-Jacobian implementation.
On RTX its combined prediction and assembly intervals shortened, but
the concurrent solve intervals grew. Keeping the kernels separate lets
them choose different thread counts and register budgets. The GPU
stores the final velocity changes in the matrix space once the solve
finishes. An FP64 retry rebuilds that matrix and refreshes the changes.

### Longer rollouts and joint closure

The primary mixed replays checked 37.27 million world-steps without
a retry. The maximum physical velocity residual was below 4.51e-12.
Across a separate 250-step check on all four eligible models, maximum
differences from the FP64 CPU solver stayed below 2.11e-11 for state
and 3.68e-12 for impulses.

**G1 arms failed the 250 ms closure check on both builds.** Both
produced the same 0.196 mm maximum anchor separation. In the CPU
reference an angular row first crossed the 1e-4 rad limit at 138 ms.
A [CPU timestep sweep](validation/hinge-jacobian/closure.csv) kept
the 0.2 stabilization factor and passed at 0.25 ms. We kept the
1 ms benchmark unchanged. The next accuracy target is reducing pose
drift while preserving the velocity solve and checking every step.

The 250-step timing excludes G1 arms. Across ANYmal C, H1 and G1
the new build gained 13.2% on RTX PRO 6000 and 5.3% on L4 at 32,768
worlds in the old, new, new, old repeat. These gains compare Rapide
builds only.

## FP32 matrix assembly with FP64 physical checks, 20 December 2026

**Rapide reached parity on L4 at 32,768 worlds. RTX PRO 6000 still
has the largest gap at that size.** In the mixed solver, we now build
the approximate matrix using FP32 Jacobian coefficients. The solver
checks the original constraints directly from the FP64 joint geometry
and body response. Only rejected worlds rebuild a matrix in FP64.
State, integration and impulse accumulation remain FP64.

[Protocol and experiments](validation/hinge-refinement/protocol.md) ·
[Before and after](validation/hinge-refinement/summary.csv) ·
[Matched controls](validation/hinge-refinement/speedup.csv) ·
[Defaults](validation/hinge-refinement/default.csv) ·
[Tight pairs](validation/hinge-refinement/tight.csv)

### Rapide throughput as a percentage of Steel 0.4.0

Each entry is the geometric mean of seven homogeneous joint-only
workloads. A value of 100% means parity. The tight comparison picks
the fastest Steel preset and then the fastest compatible Rapide preset
within 0.05 mm for anchor gaps and position differences and 0.5 mrad
for orientation at 50 ms. The default pairs pass the standard test.
The default inline-four misses the tight test on every GPU and size.
The engines use their own solver tolerances.

| GPU | Defaults at 4,096 | 16,384 | 32,768 | Tight at 4,096 | 16,384 | 32,768 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX PRO 6000 Blackwell | 63.4% | 44.2% | 43.6% | 93.3% | 65.0% | 65.4% |
| L4 | 46.5% | 53.5% | 66.2% | 63.4% | 79.4% | 101.3% |
| H100 | 136.8% | 112.9% | 125.1% | 126.8% | 98.9% | 114.7% |

At 32,768 worlds the tight selection won five of seven on L4 and
five on H100. On H100 six of seven selected Rapide presets used FP64.
The H100 result comes from the previous solver paths. On L4, G1
reached 3.53 million world-steps/s against Steel's 2.95 million.
The L4 aggregate is close enough to call parity on this run.

### Tight comparison at 32,768 worlds

Each cell gives Rapide / Steel in millions of world-steps per second.

| Mechanism | RTX PRO 6000 | L4 | H100 |
| --- | ---: | ---: | ---: |
| Franka FR3 | 44.04 / 84.00 | 9.90 / 13.39 | 48.40 / 57.96 |
| ANYmal C | 28.87 / 43.42 | 6.38 / 6.10 | 33.20 / 28.37 |
| G1 arms | 30.37 / 44.24 | 6.74 / 5.99 | 32.86 / 28.06 |
| H1 | 19.30 / 27.02 | 4.23 / 3.67 | 22.17 / 17.57 |
| G1 | 15.25 / 21.95 | 3.53 / 2.95 | 16.99 / 14.49 |
| Bimanual payload | 19.96 / 22.74 | 4.28 / 3.45 | 24.66 / 15.30 |
| Inline-four | 19.21 / 39.12 | 4.28 / 5.81 | 25.08 / 26.20 |

### What the change buys

Compare the same mixed preset against the previous binary on each GPU.
The four larger hinge models are ANYmal C, G1 arms, H1 and G1. FR3
is below the size threshold. The payload and engine have other joint
types. Auto still selects FP64.

| GPU | Worlds | Four larger hinge models | G1 | All seven |
| --- | ---: | ---: | ---: | ---: |
| RTX PRO 6000 | 4,096 | +13.0% | +28.7% | +7.5% |
| RTX PRO 6000 | 32,768 | +12.5% | +14.4% | +7.1% |
| L4 | 4,096 | +17.3% | +24.0% | +9.5% |
| L4 | 32,768 | +13.8% | +18.1% | +7.3% |

On Blackwell, restricting paired assembly to a register budget that
permits three resident blocks brought the payload and engine back
within 1% of their previous rates. The 32,768-world G1 step dropped
from 2.46 to 2.15 ms. The full-precision physical check now projects
impulses through bodies, avoiding two reads of the assembled matrix.
We retain an extra FP64 copy of the angular Jacobian for active groups.
This adds 86.25 MiB for G1 at that batch size on RTX PRO 6000.

The biggest Blackwell deficits at 32,768 worlds are the engine at 49.1%
of Steel and FR3 at 52.4%. Applying the experimental body projection
to the engine slowed it by 16.4% at this size. Keep that path separate.
For the larger hinge models, the next experiment should eliminate the
extra Jacobian copy by changing the row layout or fusing row production
with assembly. Recheck both the unrounded residual and the intermediate
CPU states before relaxing any correction criterion.

The mixed replays checked 55.9 million world-steps, including 21.3
million on the new path. None required a retry. The maximum physical
residual was 4.22e-12 or less at a 1e-8 limit. The maximum final
state error against the CPU was below 1.52e-12. Skipping the first
correction when the residual already passed let G1 drift to 1.67e-8
during a separate RTX rollout. Keep the correction.

These timings exclude contact, rendering and controller work. The
[5090 attempt](validation/hinge-refinement/5090.txt) was blocked by
the available GPU types. A [local runner](../docs/development.md#comparing-passing-presets-on-one-gpu)
is ready for a 5090 host. For future visual workloads, Isaac Lab
documents [custom Newton solvers](https://isaac-sim.github.io/IsaacLab/main/source/developer-tools/extending_newton_solvers.html)
and [renderers](https://isaac-sim.github.io/IsaacLab/main/source/concepts/renderers.html)
separately. Measure rendering and physics together when an adapter exists.

## Why Steel scales faster on Blackwell, 19 December 2026

**Rapide already has overlapping work on the GPU. Matrix assembly and the
joint solve are the main opportunities at 32,768 worlds.** On G1, gaps
with no running kernel totaled 17.5 µs per traced step. The untraced
step took 2,472 µs against Steel's 1,505 µs. Removing every visible
gap would cover less than 2% of that difference.

[Protocol and raw data](validation/blackwell-timeline/protocol.md) ·
[G1 stream timeline](validation/blackwell-timeline/g1.png) ·
[Full-step results](validation/blackwell-timeline/summary.csv) ·
[Scaling](validation/blackwell-timeline/scaling.csv) ·
[Stage tests](validation/blackwell-timeline/stages.csv)

### How much each engine gains

We held each engine's preset fixed across sizes on one RTX PRO 6000
Blackwell Server Edition. From 4,096 to 32,768 worlds, throughput rose
**26.9% for Rapide and 83.8% for Steel** across these four mechanisms.
Recomputing the previous seven-model suite with the same fixed presets
also reproduces its original gains of 26.6% and 78.9% to one decimal.
The difference persists when we hold solver settings constant.

Ratios below are Rapide throughput divided by Steel 0.4.0 throughput.
Savings are microseconds per 4,096 worlds, calculated by subtracting
one eighth of the large step time from the small step time. Each
unprofiled measurement uses the median of three 50-step rollouts.

| Mechanism | Ratio at 4,096 | Ratio at 32,768 | Rapide saved | Steel saved | Rapide / Steel at 32,768 (million world-steps/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Franka FR3 | 91.2% | 53.7% | 40.1 µs | 71.2 µs | 44.20 / 82.31 |
| G1 | 70.7% | 60.9% | 67.9 µs | 78.3 µs | 13.26 / 21.77 |
| Bimanual payload | 126.4% | 88.5% | 43.3 µs | 131.8 µs | 20.15 / 22.76 |
| Inline-four | 77.1% | 49.3% | 48.2 µs | 96.6 µs | 19.11 / 38.75 |
| Geometric mean of ratios | 89.0% | 61.5% | | | |

These homogeneous batches have rigid joints and no contacts. Rapide
used mixed precision with the 1e-8 physical check and FP64 fallback.
Steel used FP32 with one iteration and reuse. All eight pairs passed
the [tight endpoint checks](validation/blackwell-timeline/endpoints.csv)
at 50 ms. The solvers retain their own convergence settings.

### What overlaps

At 32,768 worlds Rapide runs 16 groups of 2,048 worlds on eight streams.
Across the four models, kernels cover 97.7–99.3% of the traced step.
At least two streams overlap for 92.2–94.5% of that covered time. On G1
we measured 2.65 active streams on average during kernel execution.
[Assembly and the solve](validation/blackwell-timeline/rapide-overlap.csv)
run simultaneously for 837 µs per step, including 285 µs with other
work. Summing kernel durations would count those intervals repeatedly.
The timeline measures overlap and leaves open how fully the kernels
use each GPU resource.

Steel uses one kernel stream and the same number of launches at both
sizes, between 35 and 47 per model. Many of its kernels handle eight
times the worlds in much less than eight times the time. Kernels averaging
at most 5 µs per launch at 4,096 account for 27–52% of its decrease
in traced kernel time per world. The [larger contributors](validation/blackwell-timeline/steel-kernels.csv)
depend on the mechanism.

* **Payload** — Steel's `rebasis_connect_rows_for_size` grew from 53.8
  to 57.0 µs. It accounts for 46.6 of the 126.0 µs saved in traced
  kernel time per 4,096 worlds. This helps explain why Rapide loses
  its lead as the batch grows.
* **G1** — Sparse factorization and drive evaluation together account
  for 34.8 of 75.1 µs saved. Rapide already trailed by 110.4 µs at
  4,096 worlds. That gap grows to 120.8 µs per 4,096 at the larger
  size. Most of G1's deficit was present at the smaller size.
* **Inline-four** — The direct loop solve and drive evaluation account
  for 22.2 of 90.8 µs saved. **FR3** gains 34.2 of 65.8 µs from the
  short kernels alone.

### Where to optimize Rapide

We repeated the same valid inputs on another RTX PRO 6000 and omitted
stages one at a time, reusing precomputed results. The table gives the
reduction in wall time at 32,768 worlds. Omitted stages change how the
others overlap, so the columns do not add. The last column uses the
unprofiled rolling simulation to show how much time Rapide must save
to reach parity. The diagnostic runs cannot advance the simulation.

| Mechanism | Skip Jacobian and RHS | Skip matrix assembly | Skip solve | Skip matrix and solve | Cut needed for parity |
| --- | ---: | ---: | ---: | ---: | ---: |
| Franka FR3 | 12.4% | 25.9% | 41.9% | 68.7% | 46.3% |
| G1 | 11.1% | 28.5% | 39.6% | 72.0% | 39.1% |
| Bimanual payload | 14.3% | 30.4% | 29.8% | 65.0% | 11.5% |
| Inline-four | 14.1% | 30.4% | 39.8% | 71.4% | 50.7% |

The solve includes factorization, substitution, correction, both FP64
residuals and the retry kernel. Even eliminating the solve entirely in
this test saves about the whole G1 deficit and falls short on FR3 and
the inline-four. On G1, skipping the solve saves 175.9 µs per 4,096
worlds in the smaller batch and 123.8 µs in the larger one. Skipping
matrix assembly saves 73.1 and 88.9 µs respectively.

**Next experiment** — measure matrix assembly with the same output
layout and a precomputed schedule of five-row joint blocks. Reuse the
body and coupling metadata across a block, retaining the general path
for irregular rows. Compare complete steps at both sizes with the same
residual, rank, impulse and trajectory checks. Earlier full fusion and
matrix-free residual experiments lost throughput.

G1 writes 247.7 MB of FP64 matrix entries per 32,768-world step. The two
residual passes reference another 930.6 MB of matrix operands. These
are [logical array volumes](validation/blackwell-timeline/traffic.csv).
Both Nsight Compute versions failed to initialize counters on Modal.
Actual DRAM traffic, cache hit rates and SM utilization remain unknown.

### Cross-check against A100 at 4,096 worlds

The archived A100 and RTX runs include the same Rapide solver source.
`4f881e3` added only notes to `b1a01ed`. Using that control on RTX
avoids attributing subsequent kernel improvements to the GPU. Results
are geometric means of millions of world-steps/s over the same seven
homogeneous joint-only models, on separate allocations.

| Solver | A100 SXM4 80 GB | RTX PRO 6000 Blackwell Server | RTX / A100 |
| --- | ---: | ---: | ---: |
| Rapide tuned FP64 | 11.55 | 10.42 | 0.90× |
| Rapide mixed | 9.44 | 12.15 | 1.29× |
| Steel 0.4.0 FP32 | 9.71 | 20.18 | 2.08× |

Use the [A100 precision comparison](validation/sparse-mixed/precision.csv)
and the old columns in the [RTX FP64](validation/sparse-substitution/fp64.csv)
and [RTX mixed](validation/sparse-substitution/speedup.csv) controls.
For Steel take `steel_steps_s` in the [A100](validation/sparse-mixed/pairs.csv)
and [RTX](validation/sparse-substitution/pairs.csv) pairs at 4,096,
filtering to Rapide tuned, Steel tuned on trees, reuse1 on the payload
and eps0.001 on the inline-four. These are short-run comparisons. There
is no corresponding current-build A100 measurement at 32,768 worlds.

On [A100 SXM 80 GB](https://www.nvidia.com/en-us/data-center/a100/),
peak conventional FP32 and FP64 throughput are 19.5 and 9.7 TFLOPS.
The [RTX PRO 6000 Server](https://www.nvidia.com/en-eu/data-center/rtx-pro-6000-blackwell-server-edition/)
offers 120 TFLOPS FP32 and about 1.88 TFLOPS FP64, derived from the
[GB202 FP64 ratio](https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/quadro-product-literature/pdf/NVIDIA-RTX-Blackwell-PRO-GPU-Architecture-v1_1.pdf#page=8).
Mixed precision costs 18.3% throughput on A100 and gains 16.6% on RTX
in this comparison. Its extra refinement work buys less on a device
with strong FP64. Peak rates alone cannot quantify how much of the
gap comes from arithmetic, memory access or scheduling.

## Concurrent world groups on 2026-12-19

**At 32,768 worlds, Rapide reached 95.9% of Steel throughput on L4
and 61.4% on RTX PRO 6000 Blackwell.** The new mixed solver improved
by 19.2% and 9.6% respectively against the previous executable on the
same GPU. On independent allocations the gains were 17.1% and 9.9%.

[Protocol and raw data](validation/world-groups/protocol.md) ·
[Summary](validation/world-groups/summary.csv) ·
[Fixed mixed settings](validation/world-groups/speedup.csv) ·
[Selected pairs](validation/world-groups/best.csv) ·
[Tight limits](validation/world-groups/tight.csv) ·
[All 540 pairs](validation/world-groups/pairs.csv)

### Full-step throughput

The first percentage compares mixed Rapide `ce50ef8` to `30890da` at
fixed settings. The remaining columns compare Rapide with Steel 0.4.0,
first with both engines at their defaults and then with their fastest
passing presets. Each number is a geometric mean of seven model ratios.
Each batch runs a single mechanism without contacts for 50 steps of 1 ms.
Throughput uses the median of three trials. Both engines ran on the
same GPU for each comparison.

| GPU | Worlds | Mixed gain | Defaults / Steel | Best / Steel | Tight / Steel |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTX PRO 6000 | 4,096 | 8.0% | 63.6% | 86.8% | 86.8% |
| RTX PRO 6000 | 16,384 | 11.1% | 44.4% | 62.1% | 62.1% |
| RTX PRO 6000 | 32,768 | 9.6% | 44.0% | 61.4% | 61.4% |
| L4 | 4,096 | 6.8% | 47.0% | 58.0% | 58.0% |
| L4 | 16,384 | 13.8% | 53.8% | 72.5% | 72.5% |
| L4 | 32,768 | 19.2% | 68.8% | 95.9% | 95.9% |

[Separate runs](validation/world-groups/repeat.csv) bracketed the new build
with two controls. At 8,192 worlds Rapide gained 9.9% on RTX and 12.4% on L4.
Those runs did not include Steel. The default Rapide solver remains FP64.

From 4,096 to 32,768 worlds the two GPUs show different scaling.
On L4 the geometric mean of absolute Rapide rates rose by 0.2% while
Steel fell by 39.4%. On RTX, Rapide rose by 26.6% and Steel by 78.9%.
These comparisons use the best passing presets at each size. Increasing
world count alone does little for Rapide throughput on L4.

### Millions of world-steps/s at 32,768 worlds

| Model | RTX Rapide / Steel | Ratio | L4 Rapide / Steel | Ratio |
| --- | ---: | ---: | ---: | ---: |
| Franka FR3 | 43.91 / 82.95 | 52.9% | 10.29 / 13.42 | 76.7% |
| ANYmal C | 26.10 / 43.17 | 60.5% | 5.94 / 6.12 | 97.0% |
| G1 dual arm | 26.90 / 44.10 | 61.0% | 6.07 / 6.02 | 100.9% |
| H1 | 16.92 / 26.70 | 63.4% | 3.80 / 3.73 | 102.0% |
| G1 | 13.30 / 21.82 | 60.9% | 3.02 / 2.98 | 101.3% |
| Bimanual payload | 20.04 / 22.50 | 89.1% | 4.37 / 3.46 | 126.5% |
| Inline-four | 19.17 / 38.96 | 49.2% | 4.39 / 5.79 | 75.8% |

On L4, G1, H1 and the dual arms were within 2% of Steel. Treat these as
near ties. G1 measured 3.02 million on the primary allocation and 2.93
million in the independent repeat. The payload's 26.5% lead was larger.
Franka and the inline-four still trailed by about a quarter. The strongest
RTX result was the payload at 4,096 worlds, 16.64 versus 13.13 million
world-steps/s.

### What changed

Running small groups one after another helped L4 and hurt Blackwell.
At 32,768 worlds the [serial 4,096-world groups](validation/world-groups/pilots.csv)
gained 7.4% on L4 and lost 17.4% on RTX. Running independent groups
concurrently let the GPU work on different stages of several groups at
once. For RTX the chosen group size is 2,048 worlds and the stream
count rises to eight. L4 uses two streams with 1,024 or 2,048 worlds
per group. The planner uses GPU architecture, batch size and sparse
matrix size. The 4,096-world RTX Franka run stays on the original path
because splitting it lost 9.9% in the pilot.

The solver keeps maximal body states, the FP64 physical matrix,
one mixed correction, the 1e-8 tolerance and per-world FP64 retries.
Each stream reuses its own scratch buffers. Full-batch storage is still
reserved for contact solves. States and reports commit together only
after every group succeeds. Summed CUDA-event stage times now include
overlap across streams and cannot be interpreted as a wall-time breakdown.

All primary mixed replays completed **37,273,600 world-steps without a retry**.
Maximum state error against CPU was 1.52e-12 and physical residual was
at most 1.06e-12. Sampled poses were identical to the previous build at
CSV precision. All 42 selected pairs also passed tight limits of 0.05 mm
on anchor gaps and position differences and 0.5 mrad on angular
differences across eight distinct starts. The engines use their own
solver settings.

### Next measurement

Profile the overlapping kernels on RTX using a GPU timeline. Measure
idle gaps between groups and memory traffic for Franka, G1 and the
inline-four. A timeline can distinguish work hidden by another stream
from work that extends the step. The current event totals cannot.

## Matrix-free residuals and 32,768 worlds on 2026-12-19

**At 32,768 worlds Rapide reached 56.2% of Steel throughput on RTX PRO
6000 Blackwell and 78.9% on L4.** These are geometric means over seven
homogeneous joint-only mechanisms. The bimanual payload was near parity
on L4, ahead by 1.5% and 2.4% on two allocations. Steel led on the
other 13 model and GPU combinations. We kept the existing solver.

[Protocol and raw data](validation/matrix-free/protocol.md) ·
[Summary](validation/matrix-free/summary.csv) ·
[Selected pairs](validation/matrix-free/best.csv) ·
[All 180 pairs](validation/matrix-free/pairs.csv) ·
[Repeat](validation/matrix-free/repeat.csv)

### Scaling against Steel 0.4.0

| GPU | [4,096 best](validation/branch-panels/best.csv) | [16,384 best](validation/branch-panels/best.csv) | 32,768 best | 32,768 defaults |
| --- | ---: | ---: | ---: | ---: |
| RTX PRO 6000 | 80.4% | 55.8% | 56.2% | 43.8% |
| L4 | 57.1% | 64.8% | 78.9% | 66.8% |

The smaller sizes come from the previous measurements of the same solver.
From 16,384 to 32,768, throughput on RTX rose by 4.1% for Rapide and
3.2% for Steel. On L4 it fell by 5.7% and 22.5% respectively. A second
L4 running both sizes in reverse order showed the same pattern on G1
and the payload. The larger batch closes part of the relative gap on
L4 while lowering absolute throughput.

### Millions of world-steps/s at 32,768 worlds

| Mechanism | RTX Rapide / Steel | Ratio | L4 Rapide / Steel | Ratio |
| --- | ---: | ---: | ---: | ---: |
| Franka FR3 | 41.54 / 82.77 | 50.2% | 8.68 / 13.20 | 65.8% |
| ANYmal C | 23.52 / 43.13 | 54.5% | 4.76 / 6.03 | 78.8% |
| G1 dual arm | 24.31 / 43.65 | 55.7% | 4.77 / 5.97 | 79.9% |
| H1 | 15.58 / 26.80 | 58.1% | 3.13 / 3.67 | 85.2% |
| G1 | 12.22 / 21.79 | 56.1% | 2.50 / 2.94 | 84.8% |
| Bimanual payload | 17.99 / 22.62 | 79.5% | **3.49 / 3.43** | **101.5%** |
| Inline-four | 17.39 / 38.74 | 44.9% | 3.62 / 5.76 | 62.8% |

Each rate uses the median of three 50-step trials. Each world advances
by 1 ms per step. Both engines run on the same device for each pair.
All 14 selected pairs used mixed Rapide and passed the tight checks
of 0.05 mm for anchor gaps and position differences and 0.5 mrad for
angular differences. These limits compare final outcomes on eight
distinct starts or loads. They do not equalize solver settings.
Rapide kept its 1e-8 tolerance. There were no FP64 retries in 22,937,600
world-steps of mixed diagnostic replays. No contacts were active.

### Computing the residual through bodies

We tried replacing both FP64 matrix-vector products with
`J (M⁻¹ (Jᵀ p)) − b`. The direct solve still factors the sparse matrix.
The experiment writes scaled FP32 entries and only reconstructs a full
FP64 matrix for a rejected world. Of four [layouts](validation/matrix-free/pilots.csv),
the fastest stored each world's Jacobian contiguously during assembly.
The cost of writing this extra copy outweighed the savings across the suite.

| GPU | Worlds | Full-step throughput change | Assembly plus solve time change |
| --- | ---: | ---: | ---: |
| RTX PRO 6000 | 4,096 | −11.2% | +18.8% |
| RTX PRO 6000 | 32,768 | −11.2% | +18.4% |
| L4 | 4,096 | −10.7% | +15.4% |
| L4 | 32,768 | −10.6% | +18.2% |

[G1 on RTX](validation/matrix-free/changes.csv) gained 8.2% at 4,096.
At 32,768 the solve fell from 1.124 to 1.105 ms while assembly rose
from 0.752 to 0.840 ms. Throughput fell 2.4%. Across the matrix-free
variants, per-step impulse differences from the original arithmetic
stayed below 4.07e-13 on the nine-world accuracy runs. CPU state error
stayed below 2.16e-12. All ranks matched, including 53 of 65 rows on
the inline-four.

### Where to look next

At 32,768, [stage replays](validation/matrix-free/stages.csv) put
39.5% of RTX time in the solve, 28.9% in matrix assembly, 19.8% in
prediction and rows, and 11.7% in integration. On six of seven RTX
models the other stages together still exceed Steel's entire wall
time even if the solve were free. G1 takes 1.562 ms outside the solve
against 1.504 ms for Steel's whole step.

Test processing successive groups of worlds through all four stages
within one synchronized step. Measure whether reusing the same temporary
buffers keeps the Jacobian and physical matrix in cache long enough to
offset the added kernel launches. Compare 4,096, 8,192 and 16,384 worlds
per group at 32,768 total, retaining per-world retry and rollback.

## Register elimination along independent branches on 2026-12-19

**Rapide reached 80.4% of Steel throughput on RTX PRO 6000 at 4,096
worlds and 55.8% at 16,384.** The previous measurements were 74.1%
and 51.1%. All 28 mixed-precision cases improved against the previous
Rapide executable on the same GPU. The largest gain was Franka on L4
at 16,384 worlds, up 27.3%. The bimanual payload beat Steel by 18.5%
on RTX at 4,096. Steel was faster on the other 27 cases.

[Protocol and raw runs](validation/branch-panels/protocol.md) ·
[Summary](validation/branch-panels/summary.csv) ·
[Selected pairs](validation/branch-panels/best.csv) ·
[Tighter endpoints](validation/branch-panels/tight.csv) ·
[All 360 pairs](validation/branch-panels/pairs.csv)

### Full-step throughput and solve time

Each batch repeats one joint-only mechanism with eight distinct starts
or loads. Each result uses the median of three trials of 50 steps at
1 ms. Each model has equal weight in the geometric mean. We repeated
the mixed control and candidate at 4,096. At 16,384 there is one
triplet per preset. The first two measurements below compare mixed
Rapide `1b9c251` to `f502349` on one allocation per GPU. The last
two compare Rapide with Steel 0.4.0. Auto continues to select FP64.

| GPU | Worlds | [Mixed throughput gain](validation/branch-panels/speedup.csv) | Mixed solve time saved | Defaults / Steel | Best / Steel |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTX PRO 6000 | 4,096 | 9.4% | 18.5% | 63.9% | 80.4% |
| RTX PRO 6000 | 16,384 | 10.3% | 19.9% | 44.2% | 55.8% |
| L4 | 4,096 | 10.6% | 18.6% | 46.8% | 57.1% |
| L4 | 16,384 | 12.1% | 22.9% | 56.0% | 64.8% |

### Millions of world-steps/s, Rapide / Steel

We selected the fastest passing Steel setting first and then the fastest
compatible Rapide setting. MixedDirect won all 28 Rapide selections.
The [tuned FP64 controls](validation/branch-panels/fp64.csv) use the
original numerical algorithm. No contacts or heterogeneous batches are
included. A100 testing remains paused.

| Mechanism | RTX 4,096 | RTX 16,384 | L4 4,096 | L4 16,384 |
| --- | ---: | ---: | ---: | ---: |
| Franka FR3 | 30.30 / 33.87 | 40.77 / 75.19 | 10.30 / 20.04 | 9.45 / 16.60 |
| ANYmal C | 18.95 / 23.26 | 22.08 / 41.81 | 6.04 / 10.77 | 5.09 / 7.76 |
| G1 dual arm | 20.06 / 24.74 | 23.57 / 44.36 | 6.32 / 11.66 | 5.07 / 7.81 |
| H1 | 11.87 / 17.80 | 15.03 / 26.70 | 3.79 / 6.64 | 3.27 / 4.82 |
| G1 | 10.16 / 15.11 | 11.65 / 22.12 | 2.96 / 5.35 | 2.61 / 3.87 |
| Bimanual payload | **15.41 / 13.00** | 17.19 / 22.19 | 4.33 / 5.36 | 3.65 / 4.20 |
| Inline-four | 14.00 / 20.23 | 16.75 / 34.92 | 4.33 / 8.78 | 3.85 / 7.73 |

All default and selected pairs passed the common endpoint checks.
The tighter criteria changed one choice. At 16,384 worlds on RTX, the
inline-four with Steel's fastest preset differed by 0.064 mm and
1.47 mrad. Steel's tuned preset passed at 34.79 million steps/s. This
changed the geometric mean by 0.03 percentage points. The selection
compares outcomes over 50 steps, with each engine's own solver settings.

The mixed diagnostics covered 14,336,000 world-steps with zero retries.
The maximum CPU state error was 1.52e-12 and maximum residual was
1.06e-12. Across the eight distinct starts, the [old and new mixed
endpoints](validation/branch-panels/assembly.csv) differed by at most
3.15e-16 m and 1.02e-14 rad. All 48 CUDA cases passed on both GPUs.
Compute Sanitizer passed on L4. Three sanitizer versions reported an
unsupported device on the RTX allocation.


### How the branch optimization works

The planner finds independent five-row groups at the start of the existing
pivot schedule. Each group removes a joint block and updates one neighbor.
The warp holds the numbers in registers for five pivots before writing the
results back. This saves shared memory traffic and synchronization during
factorization and both directions of substitution. The remaining rows
use the general solver. Selection uses the [matrix layout](validation/branch-panels/layout.csv)
and applies to trees and closed loops alike. On G1 it covers 90 of 115
rows and adds 160 bytes to the shared model plan. There is no additional
per-world storage.

We tried eliminating the first blocks while assembling the rest of the
matrix. Even the fastest [overlap trials](validation/branch-panels/pilots.csv)
lost 4.1% on RTX and 6.4% on L4. The final implementation keeps full
FP64 matrix assembly ahead of elimination. On Blackwell we also limited
the register count of the new kernel after the uncapped build regressed
at 4,096. The final kernel uses 77 registers per thread on SM120.

### Remaining gap

At 16,384 worlds on RTX, [G1](validation/branch-panels/stages.csv) spent
0.244 ms on prediction and joint rows, 0.380 ms on matrix assembly,
0.631 ms on the solve and 0.149 ms applying impulses and integrating.
Assembly and solve now cost about the same. The sum outside the solver
was 0.773 ms against Steel's full 0.741 ms step. That estimate still
exceeded Steel's wall time on six of seven mechanisms. Stage times come
from separate CUDA event replays.

**Next experiment** — evaluate the FP64 residual through the bodies as
`J (M⁻¹ (Jᵀ p)) - b`. Measure whether this permits writing only scaled
FP32 factors in the common case and rebuilding the original matrix only
for rejected worlds. Compare total step time, rank, impulses and CPU
trajectory errors, including the redundant engine loops.

## Paired sparse assembly on RTX PRO 6000 and L4 on 2026-12-19

**Rapide reached 74.1% of Steel throughput at 4,096 worlds and 51.1%
at 16,384 on RTX PRO 6000 Blackwell Server Edition.** The previous
measurements were 69.0% and 47.3%. Rapide beat Steel in one of 28 cases,
the bimanual payload at 4,096 on RTX, by 10.8%. To reach parity across
the seven mechanisms on RTX, Rapide still needs about 1.35× its current
throughput at 4,096 and 1.96× at 16,384.

[Protocol and raw runs](validation/paired-assembly/protocol.md) ·
[Summary](validation/paired-assembly/summary.csv) ·
[Best pairs](validation/paired-assembly/best.csv) ·
[Tighter checks](validation/paired-assembly/tight.csv) ·
[All 360 comparisons](validation/paired-assembly/pairs.csv)

Each batch repeats one joint-only mechanism with eight starts or loads.
Both engines used the same GPU and fixed world count. One world-step
advances 1 ms. Results are geometric means of per-model ratios. The
first three columns of measurements compare Rapide `653f923` against
`4b8102e` on the same allocation. The last two compare Rapide with
Steel 0.4.0. At 4,096 we repeated both mixed runs. At 16,384 each
preset had one set of three timing trials. Small gains can vary.

| GPU | Worlds | [Assembly time saved, mixed](validation/paired-assembly/assembly.csv) | [Mixed throughput gain](validation/paired-assembly/speedup.csv) | [Tuned FP64 gain](validation/paired-assembly/fp64.csv) | Defaults / Steel | Best / Steel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX PRO 6000 | 4,096 | 12.1% | 7.2% | 4.0% | 64.3% | 74.1% |
| RTX PRO 6000 | 16,384 | 10.8% | 7.1% | 3.8% | 44.6% | 51.1% |
| L4 | 4,096 | 5.7% | 2.8% | 2.0% | 46.2% | 51.1% |
| L4 | 16,384 | 5.7% | 3.2% | 2.7% | 56.1% | 59.6% |

### Millions of world-steps/s, Rapide / Steel

We selected the fastest passing Steel preset first, then the fastest
compatible Rapide preset. MixedDirect won all 28 Rapide selections.
It remains opt-in. Auto uses FP64.

| Mechanism | RTX 4,096 | RTX 16,384 | L4 4,096 | L4 16,384 |
| --- | ---: | ---: | ---: | ---: |
| Franka FR3 | 25.66 / 33.48 | 33.35 / 74.75 | 8.31 / 19.98 | 7.85 / 16.97 |
| ANYmal C | 17.84 / 23.13 | 21.27 / 41.47 | 5.76 / 11.05 | 5.00 / 7.92 |
| G1 dual arm | 18.14 / 24.60 | 20.68 / 43.88 | 5.63 / 11.69 | 4.66 / 7.97 |
| H1 | 11.10 / 17.88 | 14.01 / 26.64 | 3.50 / 6.88 | 3.15 / 4.91 |
| G1 | 9.19 / 15.05 | 10.63 / 22.06 | 2.74 / 5.42 | 2.51 / 3.99 |
| Bimanual payload | **14.50 / 13.08** | 15.67 / 22.10 | 3.95 / 5.51 | 3.49 / 4.33 |
| Inline-four | 13.58 / 20.23 | 16.22 / 34.74 | 4.16 / 8.83 | 3.88 / 8.04 |

All 28 default pairs and all 28 selections passed the shared endpoint
checks. With the tighter 0.05 mm and 0.5 mrad criteria, only the large
RTX inline-four selection changed. Its original difference was 0.064 mm
and 1.47 mrad. Steel's tuned preset passed at 34.66 million world-steps/s.
The aggregate ratio changed by 0.015 percentage points. These checks
compare outcomes over 50 steps. Each engine retains its own solver settings.

In 14,336,000 mixed diagnostic world-steps, no world needed an FP64
retry. Maximum physical residual was 1.23e-12 and maximum CPU state
error was 1.78e-12. Across the eight starts, the largest mixed endpoint
changes against the previous executable were 3.15e-16 m and 1.35e-14 rad
or less. There is no contact, four-bar or heterogeneous batch result in
this sweep. A100 remains paused.

### What changed and where time remains

One CUDA block now assembles two independent sparse systems. Neighboring
threads read the same Jacobian component from adjacent worlds. For
hinge-only models we also skip arithmetic with known zero components.
SM120 prefetches four factor updates per lane in FP32. The equations,
128-row limit, mixed refinement and coupled contact path are unchanged.
The changes use mechanism structure without dispatching on robot names.
[Fusing rows and matrix assembly](validation/paired-assembly/pilots.csv)
lost at least 15% of throughput across the suite, so they remain separate.

The [G1 stage profile](validation/paired-assembly/stages.csv) on RTX
at 16,384 worlds was 0.243 ms for prediction and joint rows, 0.377 ms for
the matrix, 0.768 ms for the solve and 0.149 ms for integration. Even
with a free solve, the other stages total 0.768 ms against Steel's entire
0.743 ms step. This estimate exceeds Steel wall time in six of seven
cases at 16,384, versus zero at 4,096. Stage times come from a separate
replay. The [first-pass measurements](validation/paired-assembly/refinement/summary.csv)
also rule out simply removing the mixed correction. Only 1,222 out of
2,800 samples met the current tolerance before refinement.

**Next target** — test eliminating joint blocks along independent branches
before writing the complete sparse matrix. Measure combined assembly and
solve time on G1, then verify closed-loop rank, impulses and CPU trajectories
on the payload and cranktrain. Reducing both stages matters at 16,384.

## Sparse substitution on RTX PRO 6000 Blackwell and L4 on 2026-12-19

**Rapide reached 69.0% of Steel's throughput at 4,096 worlds and
47.3% at 16,384 on RTX PRO 6000 Blackwell Server Edition.** These are
geometric means over seven homogeneous, joint-only models. Each engine
ran on the same GPU at the same world count. The bimanual payload at
4,096 was close to parity. Steel scaled better on all seven models on
this GPU. These are fixed-size measurements at 1 ms per step. Skild's
[published results](https://skild.ai/blogs/loops-of-steel) use peak
world-frames/s with mechanism-specific accuracy checks.

[Protocol and reproduction](validation/sparse-substitution/protocol.md) ·
[Aggregate results](validation/sparse-substitution/summary.csv) ·
[Selected pairs](validation/sparse-substitution/best.csv) ·
[Tighter endpoints](validation/sparse-substitution/tight.csv) ·
[All 360 comparisons](validation/sparse-substitution/pairs.csv)

### Change in Rapide throughput and comparison with Steel 0.4.0

The first three metrics compare the same Rapide settings before and
after `3338d99`. Positive solve savings mean less time in the mixed solver.
The last two columns show Rapide throughput divided by Steel throughput.
All 28 default pairs passed. We selected the fastest passing Steel
preset first, then the fastest compatible Rapide preset. MixedDirect
is opt-in. Auto stays in FP64.

| GPU | Worlds | [Mixed gain](validation/sparse-substitution/speedup.csv) | Mixed solve time saved | [Tuned FP64 gain](validation/sparse-substitution/fp64.csv) | Defaults / Steel | Best / Steel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX PRO 6000 | 4,096 | 14.8% | 25.0% | 3.2% | 61.2% | 69.0% |
| RTX PRO 6000 | 16,384 | 16.9% | 27.5% | 2.6% | 42.8% | 47.3% |
| L4 | 4,096 | 6.8% | 16.8% | 1.1% | 45.5% | 48.9% |
| L4 | 16,384 | 5.5% | 15.9% | -0.5% | 53.2% | 55.7% |

All 28 selected pairs also passed the tighter endpoint limits. The
largest cross-engine position difference was 0.026 mm and the largest
orientation difference was 0.44 mrad. Across 14,336,000 mixed diagnostic
world-steps there were no FP64 retries. On the L4 at 16,384 worlds,
tuned FP64 was 0.5% slower on average, with FR3 and the payload down
2.3%. Treat changes of a few percent cautiously.

### Millions of world-steps/s, Rapide / Steel

Each entry uses the best passing presets. Small differences can change
sign between runs. H1 on RTX PRO 6000 at 4,096 used tuned FP64 and
finished within 1% of mixed.

| Mechanism | RTX 4,096 | RTX 16,384 | L4 4,096 | L4 16,384 |
| --- | ---: | ---: | ---: | ---: |
| Franka FR3 | 23.06 / 33.80 | 29.82 / 74.78 | 7.94 / 19.91 | 7.05 / 16.44 |
| ANYmal C | 17.08 / 23.24 | 20.02 / 41.68 | 5.27 / 11.08 | 4.56 / 7.80 |
| G1 dual arm | 16.38 / 24.70 | 18.60 / 43.81 | 5.01 / 11.57 | 4.23 / 7.83 |
| H1 | 10.27 / 17.77 | 12.97 / 26.69 | 3.31 / 6.53 | 2.86 / 4.81 |
| G1 | 8.77 / 15.10 | 10.09 / 22.02 | 2.53 / 5.14 | 2.31 / 3.82 |
| Bimanual payload | 13.40 / 13.00 | 14.72 / 22.11 | 3.74 / 5.18 | 3.21 / 4.22 |
| Inline-four | 13.13 / 20.19 | 15.53 / 35.24 | 3.90 / 8.64 | 3.53 / 7.83 |

### Where G1 spends time

Rapide now reads the next several sets of row indices together. The
warp still processes the pivots in order. The same code handles all
models, with shorter groups on SM89 and for FP64. The model plan uses
12.5 KiB extra for G1 across all worlds. The equations, tolerances,
FP64 residual checks and individual FP64 retries are unchanged.

The [internal profile](validation/sparse-substitution/phases.csv) measures
the fraction of elapsed warp cycles in the mixed solve at 4,096 worlds.
Factorization includes the first forward elimination. The substitution
column includes both back passes and the forward correction. Setup
includes the final report in this table.

| Device | Version | Setup and reporting | Factorization | Substitution | FP64 residuals |
| --- | --- | ---: | ---: | ---: | ---: |
| RTX PRO 6000 | Before | 9.5% | 20.0% | 45.9% | 24.6% |
| RTX PRO 6000 | After | 13.5% | 28.5% | 31.6% | 26.4% |
| L4 | Before | 13.9% | 23.5% | 38.8% | 23.8% |
| L4 | After | 16.9% | 29.0% | 28.7% | 25.4% |

At 16,384 worlds on RTX PRO 6000, [G1 stage timings](validation/sparse-substitution/stages.csv)
were 0.282 ms for joint rows, 0.401 ms for matrix assembly, 0.789 ms
for the solve and 0.150 ms for integration. Even excluding the whole
solve, the remaining 0.833 ms exceeded Steel's 0.744 ms wall time.
This held for six of seven mechanisms. The payload was the exception.
The stage timings come from separate CUDA event replays, so this is
a diagnostic estimate.

**Next target** — reduce data movement between the joint row and matrix kernels.
Measure how much traffic comes from writing each world's Jacobian
and reading it back. Test computing and reusing angular terms in one block
while keeping the FP64 physical matrix available for refinement.

## Mixed precision for 33–128 joint rows on 2026-12-19

**MixedDirect improved L4 throughput by 18.6% at 4,096 worlds and
10.7% at 16,384. FP64 was faster on A100.** These are geometric means
over the seven large joint-only cases, comparing identical settings
with only solver precision changed. Mixed throughput was 81.7% and
85.9% of FP64 on A100 at the two batch sizes. Keep `Auto` in FP64 and
request `JointSolver::MixedDirect` for the L4. The coupled contact solver
continues to run in FP64. No RTX PRO 6000 Blackwell was measured.

[Fixed-preset timings](validation/sparse-mixed/precision.csv) ·
[Best passing pairs](validation/sparse-mixed/best.csv) ·
[All 180 comparisons](validation/sparse-mixed/pairs.csv) ·
[Method, controls, experiments and reproduction](validation/sparse-mixed/protocol.md)

### L4 at 4,096 worlds

Rates are millions of world-steps/s. The fixed-preset columns combine
two readings each with the same stabilization and 1e-8 tolerance.

| Mechanism | FP64 | Mixed | Gain | Solve, FP64 → mixed (ms) |
| --- | ---: | ---: | ---: | ---: |
| Franka FR3 | 5.82 | 7.41 | 27.4% | 0.461 → 0.309 |
| ANYmal C | 4.16 | 5.23 | 25.5% | 0.590 → 0.361 |
| G1 dual arm | 3.95 | 4.90 | 24.1% | 0.611 → 0.386 |
| H1 | 2.75 | 3.15 | 14.5% | 0.826 → 0.610 |
| G1 | 2.21 | 2.42 | 9.7% | 1.050 → 0.852 |
| Bimanual payload | 3.08 | 3.65 | 18.5% | 0.743 → 0.500 |
| Inline-four | 3.28 | 3.66 | 11.7% | 0.690 → 0.536 |

The mixed solve, including refinement and validation, still takes 51%
of G1 stage time and 49% of inline-four stage time. Row and matrix
assembly together account for another 36% and 42% respectively. The
next profiling question is how much of the solve remains in elimination,
substitution and the two FP64 residual passes.

### Fresh Steel 0.4.0 comparison

These are the first timing triplets per preset, before adding repeat
controls. We chose both engines' fastest passing settings per mechanism.
MixedDirect won the Rapide sweep on L4. FP64 won on A100. The means cover
the same seven cases on each device. The four-bar and feet are excluded.

| Mechanism | Rapide / Steel on L4 | Rapide / Steel on A100 |
| --- | ---: | ---: |
| Franka FR3 | 0.371× | 1.257× |
| ANYmal C | 0.476× | 1.350× |
| G1 dual arm | 0.422× | 1.240× |
| H1 | 0.470× | 1.193× |
| G1 | 0.459× | 1.061× |
| Bimanual payload | 0.691× | 1.588× |
| Inline-four | 0.419× | 1.015× |
| **Geometric mean** | **0.464×** | **1.231×** |

The first A100 G1 result was 7.46M versus Steel's 7.03M. The FP64
repeat fell to 6.31M, so this does not establish a sustained lead.
The A100 inline-four is also close to parity. Its selected default
Rapide preset passes the standard checks but misses the tighter joint
gap target. The 16,384-world runs compare Rapide precisions only.

### Accuracy and implementation

In `b1a01ed` MixedDirect uses the sparse graph schedule above 32 rows.
It factors and substitutes in FP32, evaluates every original equation
in FP64 and reuses the factors for one correction. It checks the
corrected impulses again before integration. All 14,336,000 primary
replay world-steps passed without an FP64 retry. The largest mixed
residual was 9.36e-13 or less. Maximum final state error relative to CPU
was below 1.19e-12. The 1e-4 FP32 pivot floor can still drop weak
directions. Only worlds failing validation retry in FP64.

Skipping correction at 1e-8 failed Franka and G1 trajectory checks.
Instead we reused shared scale storage for FP64 impulses and interleaved
the residual indices across 32 rows. The latter preserves each physical
equation's summation order. All 64 tests passed on both GPUs, including
forced retries, rollback and switching between joint and contact steps.

## Closed loops and fastest passing presets on 2026-12-19

**Across the three closed loops at 4,096 worlds, Rapide reached 0.52×
Steel on L4 and 1.46× on A100.** The inline-four is close to parity on
A100. On L4 it is still 2.67 times slower. The changes in `82a038c`
speed up the assembly and application of joint impulses for mechanisms
that combine hinges, sliders, ball joints or fixed joints. They retain
FP64 maximal coordinates and the same rigid joint equations.

[Selected results](validation/closed-loops/best.csv) ·
[All 672 preset comparisons](validation/closed-loops/pairs.csv) ·
[Validation and reproduction](validation/closed-loops/protocol.md) ·
[Sustained A100 comparison](validation/closed-loops/sustained.csv)

| Workload | Rapide L4 | Steel L4 | Ratio | Rapide A100 | Steel A100 | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Four-bar | 16.04 | 24.40 | 0.658× | 33.11 | 15.91 | 2.081× |
| Bimanual payload | 3.07 | 5.44 | 0.564× | 10.13 | 6.62 | 1.529× |
| Inline-four | 3.28 | 8.74 | 0.375× | 10.24 | 10.38 | 0.986× |

Rates are millions of world-steps/s. Each ratio is Rapide divided by
Steel 0.4.0 on the same GPU. We chose the fastest measured settings per
task and GPU passing the shared endpoint checks, retaining Rapide's 1e-8
tolerances. The wider search changes both sides of the comparison.
For example, the Steel payload uses iterative closure with reuse and
one iteration, which was faster than its previous default comparison.
The inline-four models the cranktrain under a piston load without combustion.

| Geometric means by family | Cases | L4 | A100 |
| --- | ---: | ---: | ---: |
| Joint-only trees | 5 | 0.366× | 1.189× |
| Closed loops | 3 | 0.518× | 1.464× |
| Foot support and landing | 6 | 0.486× | 1.085× |
| All cases | 14 | 0.445× | 1.195× |

All selected pairs passed. Rapide led on 10 A100 tasks and zero L4
tasks. The foot runs check sole spheres against a plane. Their timing
includes detection but cannot establish performance for arbitrary mesh
collision, whole-body falls or self-contact.

### Mixed precision

The prior default and tuned sweeps used FP64. The new sweep also tries
MixedDirect on the four-bar. It factors and substitutes in FP32, refines
once against the FP64 residual and checks every physical row. The L4 rate
rose from 10.03M to 16.04M. On A100, Direct reached 33.11M versus 31.03M
mixed. Neither GPU needed any retry in 204,800 replayed world-steps.
The peak mixed residual was 3.52e-10. Only the four-bar fits the 32-row
MixedDirect limit in this suite. There is no all-FP32 Rapide timing here.

### Why the larger loops improved

The engine has 65 rows of rank 53. The payload has 76 independent rows.
Previously both fell outside the hinge-only optimization. We now store
one linear direction per row and use the opposite sign for the other
endpoint. Adjacent worlds read and write adjacent components. One block
per world computes each angular response to inverse inertia once, then
reuses it across the matrix. The topology determines shared endpoints.
The current pose still determines each slider's axis. No model names or
special crank geometry enter the solver.

In paired repeats at fixed settings, L4 engine throughput rose 46% and
the payload rose 52%. On A100 the gains were 44% and 48%. For the L4
engine, row and matrix assembly fell from 0.903 to 0.455 ms per step.
Applying impulses and integrating fell from 0.242 to 0.100 ms. Solve
and reconstruction stayed near 0.69 ms, now 55% of stage time. Sparse
factorization and substitution are the next place to profile.

### Sustained cross-check

In a separate paired A100 run with 60 timed windows of 50 steps after
500 warmup steps, G1 reached 7.21M against Steel's 7.35M. The engine
reached 10.21M against 10.42M and the payload 10.09M against 6.62M.
These use the selected short-run presets. The short G1 comparison was
6.33M against 7.31M. Its gap narrowed to 1.8% with sustained work.
The table above retains the same short protocol for all 14 cases.

## Faster GPU defaults and wider contact solves on 2026-12-19

**Across 14 homogeneous tasks at 4,096 worlds, the new defaults were
2.11× faster on L4 and 1.65× on A100 than the previous Rapide defaults.**
The four-bar accounts for much of the difference. Excluding it gives
1.55× and 1.34×. The six foot cases alone improved 2.57× and 2.16×.

[Default speeds by task](validation/gpu-defaults/defaults.csv) ·
[All 164 timing and endpoint comparisons](validation/gpu-defaults/comparison.csv) ·
[Method, raw data and reproduction](validation/gpu-defaults/protocol.md)

| 4,096 worlds, geometric mean | L4 | A100 | Endpoint checks per GPU |
| --- | ---: | ---: | ---: |
| Rapide / Steel 0.4.0, both defaults | 0.451× | 1.223× | 13/14 |
| Rapide / Steel, previous primary sweep's screened presets | 0.438× | 1.219× | 14/14 |

We reran each engine and the previous Rapide build on the same GPU.
Rapide beat Steel in 10 of 14 screened cases on A100 and none on L4.
The largest remaining deficit was the L4 inline-four at 0.252×. Default
H1 landing differed by 0.528 mm between engines on both GPUs, above our
0.5 mm limit. The screened H1 comparison uses matched stabilization,
32 Steel iterations and warm Rapide contacts at penalty 0.03. The previous
finer iteration sweep used different Steel settings and fresh GPU
allocations, so changes since that run cannot be attributed solely to
Rapide. The speedups here come mainly from making previously optional
settings automatic.

### Where the gains came from

| Millions of world-steps/s with library defaults | L4 before | L4 after | A100 before | A100 after |
| --- | ---: | ---: | ---: | ---: |
| Four-bar | 0.088 | 10.004 | 1.332 | 33.801 |
| G1 landing | 0.556 | 0.893 | 2.010 | 2.913 |
| ANYmal C landing | 0.687 | 1.539 | 2.631 | 4.544 |
| H1 landing | 0.220 | 0.839 | 0.858 | 2.735 |

* **Small mechanisms.** Auto uses FP64 Direct through 32 joint rows and
  retries rejected worlds through Eigen. Four-bar decomposition on L4
  fell from 45.39 to 0.23 ms per step. Direct can distribute impulses
  differently across redundant constraints. Request Eigen explicitly
  for minimum norm in scaled coordinates. Larger systems continue to
  use SparseDirect through 128 joint rows.
* **Contacts.** Screen previous impulses against the current problem.
  This cut mean H1 landing iterations from 162.55 to 7.18. The initial
  penalty stays at 1, both tolerances at 1e-8 and the cap at 2,000.
  Set `warm_start = false` to opt out. The 200-step H1 landing with
  4,096 distinct heights and joint stabilization 0.2 passed on both
  GPUs, averaging 2.88 iterations with a peak of 1,680.
* **Representation.** The solver retains FP64 maximal coordinates,
  rigid joints and checks on the original equations. Eliminating a
  full-rank joint block changes the linear algebra within the step.
  It preserves the contact points and recovers every joint impulse.

Short A100 joint-only runs varied substantially across allocations and
repeats. The G1 median was 15–18% slower in two short repeat series.
In the [sustained check](validation/gpu-defaults/protocol.md#a100-variation-in-the-joint-only-runs)
the new and previous builds reached 7.215 and 7.221 million steps/s
respectively. We retained the short paired runs for the Steel comparison.

In the L4 joint-only replay, the sparse solve and impulse reconstruction
accounted for 65% of FR3 time and 57% of G1 time. The inline-four had a
different split. Building rows and the system matrix took 0.91 ms per
step, versus 0.68 ms for the solve and reconstruction. Assembly is the
larger target on the mechanism with the biggest screened deficit.

### Contact capacity and cost

The total active budget rose from 160 to 224 rows per world. For G1's
115 joint rows, the reduced solve now handles 32 frictional points
(previously 10). Points 33–36 fit full ADMM, subject to convergence.
A larger input buffer is allowed. Actual overflow or nonconvergence
rolls back the batch. Rebuild users of the public `ContactSolveReport`
because its fixed impulse array grew.

| G1 sole points, million world-steps/s | L4 support | L4 landing | A100 support | A100 landing |
| --- | ---: | ---: | ---: | ---: |
| 8 in every world | 0.883 | 0.929 | 2.822 | 2.912 |
| 32 in 1/32 of worlds, 8 elsewhere | 0.535 | 0.564 | 1.668 | 1.743 |
| 11 in every world | 0.362 | 0.377 | 1.523 | 1.579 |
| 16 in every world | 0.288 | 0.303 | 1.208 | 1.264 |
| 32 in every world | 0.072 | 0.083 | 0.327 | 0.376 |

The dense tests add distinct points along the soles. They cover larger
contact sets and unequal counts within a batch. Whole-body falls, object
manipulation, self-collision and a general collision pipeline remain untested.
The two dense FP64 work matrices alone take 1.18 GiB at 139 reserved rows
and 2.72 GiB at 211 rows for 4,096 worlds. They cost 3.06 GiB at the limit,
even when only a few worlds have many points.

At eight points on L4, assembly and elimination together took 2.81 ms
per support step versus 0.70 ms in ADMM. At 32 points ADMM took 39.33 ms
of 57.02 ms in the stage replay, followed by elimination at 9.65 ms.
The immediate target for dense contact is the shifted factorization and
triangular solves. Separately, the [duplicate-contact stress case](validation/gpu-defaults/boundary/)
needed 2,234 iterations at 96 frictionless rows and 4,905 at 97. Both
would fail under the default limit. The [protocol](validation/gpu-defaults/protocol.md)
records the diagnostic budget and the cases covered by the regression suite.

## Homogeneous Rapide versus Steel 0.4.0 on 2026-12-19

**At 4,096 worlds, Rapide reached 0.42× Steel on L4 and 1.13× on
A100** across 14 workloads in the follow-up with the finer Steel iteration
sweep. The ratios are geometric means of per-workload world-steps/s,
Rapide divided by Steel. Rapide was faster on 0 of 14 L4 cases and 10 of 14
A100 cases. The largest deficit was the L4 inline-four at 0.26×, about
3.85 times slower. All 14 cleared the common endpoint checks on both GPUs.
This meets the order-of-magnitude goal for these settings and fixtures.
The L4 four-bar with library defaults misses it by a wide margin.

[Timings by case, size and GPU](validation/homogeneous-steel/results.md) ·
[Protocol, reproduction and Skild's published task list](validation/homogeneous-steel/protocol.md) ·
[Primary measurements and errors](validation/homogeneous-steel/comparison.csv) ·
[Joint repeats](validation/homogeneous-steel/repeat/comparison.csv) ·
[Contact repeats](validation/homogeneous-steel/repeat-contact/comparison.csv)

### What we compared

Rapide at `23af5ad` uses FP64, maximal coordinates, rigid joints and
residual-checked impulses. [Steel 0.4.0](https://skild.ai/blogs/loops-of-steel)
uses FP32, generalized coordinates, graph replay and fixed iteration
budgets. Each comparison ran sequentially on one Modal L4 or A100 SXM4
40 GB. Each engine ran 10 warmup steps and three timed 50-step trials
from reset at 1 ms per step, synchronizing at each step. Medians cover
physics, including collision where present, through host return.

Five passive joint-only robots, three loaded closed loops and six passive
foot-contact cases make up the suite. We ported the inline-four cranktrain
and the dual-arm payload for the loop comparison. The contact cases
use Rapide's specialized sphere-plane collision path against Newton's
explicit collision pipeline. No single timing represents whole-body
locomotion or contact-rich manipulation. Each batch repeats one model.

Steel has no equivalent of Rapide's ADMM tolerance. We therefore report
both defaults and common *output* checks. The standard checks require
final joint gaps and penetrations up to 0.1 mm, maximum link disagreement
up to 0.5 mm and 5 mrad, and an analytic reference for the four-bar.
This tests endpoint agreement over 50 ms. It cannot establish impulse
equivalence or bound errors throughout a long rollout.

### Scaling at fixed world counts

| GPU | Worlds | Default, raw | Five trees | Three loops | Six contact cases | Screened, all 14 | Faster cases |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L4 | 1,024 | 0.284 | 0.516 | 0.630 | 0.656 | 0.597 | 0 |
| L4 | 4,096 | 0.207 | 0.359 | 0.356 | 0.562 | 0.434 | 0 |
| L4 | 16,384 | 0.236 | 0.474 | 0.368 | 0.596 | 0.495 | 0 |
| A100 | 1,024 | 1.046 | 1.586 | 2.141 | 1.787 | 1.780 | 14 |
| A100 | 4,096 | 0.702 | 1.191 | 1.367 | 1.291 | 1.270 | 11 |
| A100 | 16,384 | 0.550 | 0.881 | 0.857 | 1.151 | 0.982 | 5 |

The primary sweep uses the same presets on both GPUs at each size. Raw
defaults include an H1 landing that missed the endpoint check. The
screened view uses Rapide direct four-bar, both defaults for shared
payload, and warm-started Rapide contacts at 1e-8 against Steel with
matched stabilization and 12 iterations for ANYmal C and G1 or 32 for H1.
The finer 4,096-world repeats below test cheaper configurations for Steel.
The two sets use different GPU allocations. In the joint repeats,
Steel's A100 FR3 throughput moved from 15.0 to 19.3 million steps/s.
Small differences around parity should be treated as ties.

At **65,536 worlds**, the separate joint-only G1 run reached
2.010 million world-steps/s on L4 against Steel's 2.832 (0.710×).
A100 reached 7.564 million against 7.435 (1.017×). These are the tuned
settings. Steel's default was faster than its tuned run on both GPUs
at this size (2.911 million on L4 and 7.950 million on A100).

### How much does accuracy change the 4,096-world comparison?

| Fresh allocations | L4 | A100 |
| --- | ---: | ---: |
| Five joint-only robots, standard check | 0.366× | 1.061× |
| Three loops, standard check | 0.343× | 1.232× |
| Six foot cases, standard check | 0.508× | 1.142× |
| All 14, standard check | 0.415× | 1.130× |
| All 14, tight check | 0.526× | 1.424× |

We kept Rapide contacts at 1e-8 and chose the lowest tested Steel
iteration count passing each check with the same 0.01 stabilization.
G1 took 12 iterations, ANYmal C 8, H1 support 16 and H1 landing 24.
Tightening the gap and position limits to 0.05 mm and rotation to
0.5 mrad raised the H1 counts to 128 and 256. These are the lowest
passing counts in this grid. They are sensitive to the choice of
contact stabilization and error metric.

On the shared payload, the sparse direct Steel setting gave a 0.780 mm
maximum position and 10.21 mrad rotation difference despite a 0.002 mm
joint gap. Changing the iteration count or kinematics reuse alone barely
moved that discrepancy. The direct compliance sweep from 1e-5 to 1e-3
missed the angle check throughout. Using Steel's iterative closure with
reuse and one iteration instead gave 0.015 mm and 0.050 mrad. We use
that faster passing iterative setting for the repeats.

### What to change next

1. **Make good choices automatic.** At 4,096 worlds on L4 the four-bar
   went from 0.088 million steps/s on auto to 10.05 million on direct.
   The default eigensolver alone took 45.4 ms per step. Exercise direct
   first with rank, residual and per-world fallback checks. For contacts,
   test warm starts and penalty selection across different mass scales.
   L4 H1 landing dropped from 162.5 to 6.2 mean ADMM iterations with warm
   starts and penalty 0.03. Relaxing both tolerances from 1e-8 to 1e-5
   bought less than 1% on average in the follow-up on either GPU.
2. **Measure the cost of generality.** Stress fallen humanoids, variable
   active contacts, self-collision and manipulation with objects. Record
   overflow, retries and memory alongside throughput. G1 uses 115 of 160
   rows before contacts. Ten three-row contacts fit the reduced fast
   solve and 15 fit the total buffer. The eight-sphere fixture never
   reaches either boundary. Add a general collision comparison with the
   same collision input path on both sides where possible.
3. **Keep profiling the joint work.** In the L4 tuned G1 landing replay,
   assembly and elimination together accounted for about 60% of profiled
   stage time and ADMM 18%. The joint-only G1 solve and reconstruction
   accounted for 56%. Revisit those costs after the new workloads. A
   different mix of contacts could change which part dominates.

## Serial torso panels on 2026-12-19

**At 4,096 worlds, joint elimination took 2.5–7.2% less time in all
26 comparisons against `4e762e7`. Full-step throughput rose by a
median 1.3%.** The largest elimination gain was on G1. A separate
200-step repeat improved throughput by 0.5–1.4% on every workload.
Only forward substitution changed. The solver retains maximal
coordinates, rigid joints, the FP64 pivot order and the original
physical checks. These comparisons are between Rapide builds.

### Foot contacts at 4,096 worlds

The [benchmark](../examples/gpu_foot_benchmark.cpp) uses 1 ms steps,
Coulomb friction, warm starts, penalty 0.03, 1e-8 tolerances and at most
2,000 iterations. Joint stabilization is 0.01 over 50 steps and 0.2
over 200. Landings alternate among eight heights except for the last
row, which uses 4,096 distinct heights. After a ten-step warmup, each
of three wall trials starts from a reset. Throughput is the median in
millions of world-steps/s including detection, solve, integration and
synchronization. Elimination times per batch come from a separate
CUDA event replay. Absolute values are from the first GPU.

The [first L4](validation/serial-panels-l4/gpu.txt) ran the 50-step
[control](validation/serial-panels-l4/baseline.csv) and
[new build](validation/serial-panels-l4/final.csv), then the 200-step
[new build](validation/serial-panels-l4/extended.csv) and
[control](validation/serial-panels-l4/baseline-extended.csv), followed
by the distinct-height [control](validation/serial-panels-l4/baseline-distinct.csv)
and [new build](validation/serial-panels-l4/distinct.csv).
The [second L4](validation/serial-panels-l4/reverse-gpu.txt) reversed
each pair. Its files start with `reverse-` in the
[results directory](validation/serial-panels-l4/). Savings measure
the percentage decrease in elimination time.

| Workload | Steps | Throughput | Gain 1 | Gain 2 | Elimination ms | Saved 1 | Saved 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 support | 50 | 0.838 → 0.850 | +1.5% | +2.8% | 1.75 → 1.65 | 5.6% | 6.8% |
| G1 landing | 50 | 0.860 → 0.878 | +2.1% | +2.9% | 1.70 → 1.59 | 6.6% | 6.0% |
| ANYmal C support | 50 | 1.528 → 1.540 | +0.8% | +2.3% | 0.94 → 0.89 | 4.5% | 4.6% |
| ANYmal C landing | 50 | 1.583 → 1.580 | -0.2% | +1.2% | 0.87 → 0.84 | 2.9% | 3.9% |
| H1 support | 50 | 0.885 → 0.892 | +0.7% | +2.0% | 1.50 → 1.46 | 2.7% | 2.7% |
| H1 landing | 50 | 0.859 → 0.867 | +1.0% | +0.4% | 1.46 → 1.41 | 3.0% | 2.6% |
| G1 support | 200 | 0.831 → 0.829 | -0.3% | +1.6% | 1.75 → 1.65 | 5.4% | 7.2% |
| G1 landing | 200 | 0.833 → 0.836 | +0.4% | +2.1% | 1.73 → 1.64 | 5.5% | 6.7% |
| ANYmal C support | 200 | 1.519 → 1.517 | -0.1% | +1.8% | 0.92 → 0.90 | 2.5% | 4.2% |
| ANYmal C landing | 200 | 1.212 → 1.229 | +1.4% | +1.7% | 0.91 → 0.88 | 3.7% | 3.9% |
| H1 support | 200 | 0.883 → 0.884 | +0.1% | +2.8% | 1.50 → 1.45 | 3.0% | 2.6% |
| H1 landing | 200 | 0.901 → 0.898 | -0.3% | +3.0% | 1.48 → 1.44 | 3.1% | 3.2% |
| H1 distinct heights | 200 | 0.804 → 0.812 | +0.9% | +0.8% | 1.49 → 1.45 | 2.8% | 2.9% |

Throughput increased in 22 of 26 pairs. Four runs on the first
allocation were 0.1–0.3% slower, so we repeated the six standard
200-step workloads on a [third L4](validation/serial-panels-l4/abba-gpu.txt)
in [control](validation/serial-panels-l4/abba-a1.csv),
[new](validation/serial-panels-l4/abba-b1.csv),
[new](validation/serial-panels-l4/abba-b2.csv),
[control](validation/serial-panels-l4/abba-a2.csv) order. Comparing
medians of six trials per build, G1 improved 0.8% in support and 1.4%
in landing. ANYmal C improved 0.5% and 0.6%, H1 0.9% and 1.3%.
The full-step effect is small relative to run-to-run variation.

### Serial forward substitution

The [updated solver](../rapide/gpu/contact_schur.cuh) assigns one lane
to each right-hand side across the last few forward panels. These
pivots have only one active branch. The lane keeps the intermediate
values in registers across the panel boundaries, updates each target
in the original pivot order and writes the unscaled values back for
reverse substitution. Factorization, the free response and the reverse
sweep keep their previous schedules.

The [planner](../rapide/gpu/sparse_plan.hpp) checks the packed factor
at model setup. ANYmal C ends with a dense 20-row triangle. G1 and
H1 each end with two 15-row triangles sharing five rows. The first
ten pivots update the shared rows and the second triangle consumes
them. The check requires consecutive slots, one active branch and
the exact target order for every pivot. Other layouts retain the
previous path. No model ID enters the decision.

The [profile](validation/serial-panels-l4/phases.csv) covers 50 support
and 50 landing steps per robot on separate [control](validation/serial-panels-l4/baseline-profile-gpu.txt)
and [new](validation/serial-panels-l4/final-profile-gpu.txt) L4 allocations.
CUDA events measure the full response kernel. Cycle counts below
are means per world with contacts in support. They measure lane zero
with `clock64`, including synchronization, so they indicate where
the kernel waits or works. They do not measure full-step time.
On the general path the control samples the first serial panel reached
by column zero. The new code samples the transition after the parallel
paths finish. The serial forward interval includes the wait at its end.

| Robot | Response ms | All forward cycles | Serial forward cycles | All reverse cycles | Serial reverse cycles |
| --- | ---: | ---: | ---: | ---: | ---: |
| G1 | 1.106 → 0.981 | 43,029 → 34,872 | 22,293 → 12,874 | 48,377 → 46,745 | 24,494 → 26,100 |
| ANYmal C | 0.532 → 0.491 | 40,869 → 32,710 | 29,068 → 20,048 | 44,356 → 44,169 | 30,381 → 32,082 |
| H1 | 0.929 → 0.873 | 43,897 → 36,020 | 25,296 → 16,229 | 49,026 → 48,353 | 26,830 → 28,729 |

Serial forward cycles fell 31–42%. Serial reverse cycles rose 6–7%
even though the complete reverse sweep stayed about level or fell
slightly. Combining both sweeps across the entire serial section
slowed complete steps by 5.8–8.2% in the [experiments](validation/serial-panels-l4/experiments.md).
The [378 timing rows](validation/serial-panels-l4/experiments.csv)
exclude [failed prototypes](validation/serial-panels-l4/rejected.txt).
The physical checks caught both an incorrect packed offset and a
general-path indexing error during development.

### Verification

- All non-timing fields matched at CSV precision across the two builds
  and both timing orders. Maximum residual was 9.99966e-9, maximum
  final joint gap 0.0373 mm and peak iteration count 1,689.
- The [H1 replay](validation/serial-panels-l4/deltas.csv) recorded zero
  difference in every component of body pose, linear and angular
  velocity, joint and contact impulses, and in contact counts over
  819,200 distinct-height world-steps. The [11 stress cases](validation/serial-panels-l4/stress.csv)
  matched [previous diagnostics](validation/forward-paths-l4/stress.csv).
  The low-stabilization case still has 0.306 mm final drift, above the
  0.1 mm benchmark gate.
- The [joint-only benchmark](validation/serial-panels-l4/robots.csv)
  and its [control](validation/serial-panels-l4/baseline-robots.csv)
  produced identical pose files in both orders through 65,536 worlds.
- All 23 local CTest targets passed. The L4 passed
  [45 CUDA cases](validation/serial-panels-l4/cuda.txt),
  [13 packing cases](validation/serial-panels-l4/packing.txt) and
  [three model cases](validation/serial-panels-l4/models.txt).
  The added test builds both panel layouts with nonconsecutive hinge
  numbers and rejects a matching-size triangle with swapped targets.
- [Memcheck](validation/serial-panels-l4/memcheck.txt),
  [initcheck](validation/serial-panels-l4/initcheck.txt) and
  [synccheck](validation/serial-panels-l4/synccheck.txt) passed 15
  targeted cases. [Racecheck](validation/serial-panels-l4/racecheck.txt)
  reported zero hazards in the response kernel.

### Remaining bottleneck

For 50-step G1 support the largest stage is still elimination at
1.65 ms per batch, followed by assembly at 1.14 ms. For H1 with
distinct landing heights, ADMM takes 1.53 ms and elimination 1.45 ms.
The serial reverse panels now account for 20–31% of response cycles.
Before another change to the sweep order, measure register usage,
local-memory spills and shared-memory stalls in reverse substitution.
The current measurements establish the cost of fusion without
explaining which resource limits it.

## Packed joint responses and physical residuals on 2026-12-19

**At 4,096 worlds, full-step throughput rose by a median 2.0% across
26 paired comparisons against `e538535`.** Elimination took 1.0–3.8%
less time and recovery took 4.8–22.6% less time. ANYmal C benefited
most, with 4.3% median throughput improvement. The solver retains the
full reverse sweep, rigid joints, FP64 accumulation order and all
physical acceptance tests. These measurements compare two Rapide builds.

### Foot contacts at 4,096 worlds

The [benchmark](../examples/gpu_foot_benchmark.cpp) uses maximal
coordinates, warm starts, 1 ms steps, Coulomb friction, penalty 0.03,
1e-8 tolerances and a 2,000-iteration cap. Joint stabilization is 0.01
for 50 steps and 0.2 for 200. Landings cycle through eight heights,
except the last row where every world has its own height. Each run
warms up for ten steps and resets before each of three trials. Throughput
is the median in millions of world-steps/s, including detection, solve,
integration and synchronization. Stage times in ms per batch come from
a separate replay. Absolute values use the first GPU.

The [first L4](validation/reverse-sweep-l4/gpu.txt) ran the 50-step
[control](validation/reverse-sweep-l4/baseline.csv) and
[new build](validation/reverse-sweep-l4/final.csv), then the 200-step
[new build](validation/reverse-sweep-l4/extended.csv) and
[control](validation/reverse-sweep-l4/baseline-extended.csv), followed by
distinct-height [control](validation/reverse-sweep-l4/baseline-distinct.csv)
and [new build](validation/reverse-sweep-l4/distinct.csv).
The [second L4](validation/reverse-sweep-l4/reverse-gpu.txt) reversed
each pair. Its files have the `reverse-` prefix in the
[results directory](validation/reverse-sweep-l4/).

| Workload | Steps | Throughput | Gain 1 | Gain 2 | Elimination ms | Recovery ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 support | 50 | 0.870 → 0.888 | +2.0% | +2.6% | 1.815 → 1.749 | 0.642 → 0.609 |
| G1 landing | 50 | 0.891 → 0.903 | +1.4% | +2.1% | 1.735 → 1.690 | 0.578 → 0.541 |
| ANYmal C support | 50 | 1.533 → 1.612 | +5.1% | +4.3% | 0.946 → 0.910 | 0.439 → 0.340 |
| ANYmal C landing | 50 | 1.583 → 1.649 | +4.1% | +4.3% | 0.881 → 0.861 | 0.385 → 0.301 |
| H1 support | 50 | 0.928 → 0.940 | +1.3% | +2.2% | 1.541 → 1.504 | 0.586 → 0.558 |
| H1 landing | 50 | 0.892 → 0.899 | +0.8% | +1.8% | 1.480 → 1.448 | 0.520 → 0.490 |
| G1 support | 200 | 0.851 → 0.875 | +2.9% | -0.5% | 1.805 → 1.744 | 0.643 → 0.609 |
| G1 landing | 200 | 0.855 → 0.877 | +2.6% | +0.4% | 1.787 → 1.730 | 0.626 → 0.593 |
| ANYmal C support | 200 | 1.527 → 1.603 | +5.0% | +0.9% | 0.950 → 0.924 | 0.438 → 0.340 |
| ANYmal C landing | 200 | 1.219 → 1.271 | +4.3% | +1.8% | 0.931 → 0.906 | 0.427 → 0.333 |
| H1 support | 200 | 0.901 → 0.930 | +3.2% | -0.7% | 1.531 → 1.502 | 0.594 → 0.559 |
| H1 landing | 200 | 0.912 → 0.941 | +3.2% | -0.4% | 1.515 → 1.487 | 0.579 → 0.543 |
| H1 distinct heights | 200 | 0.807 → 0.820 | +1.6% | +1.0% | 1.513 → 1.480 | 0.575 → 0.541 |

In 23 of the 26 pairs, wall-clock throughput increased. The second
L4 recorded 0.4–0.7% lower throughput in three 200-step humanoid
cases even though both modified stages ran faster.
A [third L4](validation/reverse-sweep-l4/abba-gpu.txt) repeated the six
standard 200-step workloads in [control](validation/reverse-sweep-l4/abba-a1.csv),
[new](validation/reverse-sweep-l4/abba-b1.csv),
[new](validation/reverse-sweep-l4/abba-b2.csv),
[control](validation/reverse-sweep-l4/abba-a2.csv) order. Comparing
medians of six trials per build, G1 gained 1.6% in support and 2.2%
in landing. ANYmal C gained 5.5% and 3.8%, and H1 gained 3.6% and 3.8%.
All diagnostics matched. The small humanoid regressions did not repeat.

### Where the time went

[Phase traces](validation/reverse-sweep-l4/phases.csv) cover support
and landing for 50 steps per model on separate
[control](validation/reverse-sweep-l4/baseline-profile-gpu.txt) and
[new](validation/reverse-sweep-l4/final-profile-gpu.txt) L4 allocations.
Factor and response times use CUDA events. The percentages below use
`clock64` intervals summed over worlds with contacts for support.
The counters add synchronization and indicate the distribution within
one kernel. They cannot directly apportion full-step wall time.

| Model | Factor ms | Response ms | Forward | Reverse | Store | Schur product |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 | 0.661 → 0.656 | 1.150 → 1.104 | 28.4 → 29.6% | 31.7 → 33.5% | 2.1 → 0.5% | 23.3 → 22.3% |
| ANYmal C | 0.400 → 0.399 | 0.571 → 0.549 | 34.4 → 36.5% | 38.2 → 40.3% | 2.1 → 0.9% | 11.6 → 9.7% |
| H1 | 0.596 → 0.597 | 0.949 → 0.934 | 29.0 → 29.8% | 31.8 → 33.3% | 1.9 → 0.6% | 24.3 → 23.7% |

Setup accounts for the remaining response cycles. In recovery the
original residual calculation initially accounted for 34.4% on G1,
48.1% on ANYmal C and 33.1% on H1. Reading and contracting the
response took only 11.4–12.3%. The new code moves coefficient loads
into setup. The residual calculation now accounts for 24.0%, 28.5%
and 23.2% respectively.

- In the [seven experiment groups](validation/reverse-sweep-l4/experiments.md)
  the split reverse sweeps and register reuse across limb panels
  failed to improve full-step timing. The serial part still limits
  parallelism. The existing branch schedule stays in place.
- Each lane now writes one joint row across columns. Both response
  kernels pack the columns without padding, and recovery contracts the
  ten-column basis or the active contact columns in their original order.
  This leaves the global allocation size and reduced matrix unchanged.
- For up to 1,024 packed coefficients, each recovery block loads the
  original joint matrix in order into 8 KiB of shared memory. It checks
  both endpoints of each physical pair in the original order. Larger
  matrices retain direct reads. Three error reductions share the
  existing finiteness barrier. This removes six block barriers.

### Verification

- All non-timing fields for the 13 contact workloads matched at CSV
  precision across builds and orders. The largest physical residual was
  9.99966e-9, the largest final joint gap 0.0373 mm and the maximum
  iteration count 1,689. The [H1 replay](validation/reverse-sweep-l4/deltas.csv)
  recorded zero difference in body positions, quaternions, velocities,
  all joint and contact impulse components and contact counts over
  819,200 distinct-height world-steps. The [11 stress cases](validation/reverse-sweep-l4/stress.csv)
  matched [earlier diagnostics](validation/forward-paths-l4/stress.csv).
  The low-stabilization case still drifts 0.306 mm, outside the 0.1 mm
  benchmark gate.
- Joint-only [control](validation/reverse-sweep-l4/baseline-robots.csv)
  and [new](validation/reverse-sweep-l4/robots.csv) pose files matched
  byte for byte in both orders, including G1 through 65,536 worlds.
  This change only affects the contact path.
- The expanded CUDA test alternates nine and twelve rows, and tests
  dense joint matrices of 630 and 1,275 entries. At the three-point
  transition, both the [control](validation/reverse-sweep-l4/control-check.txt)
  and [new GPU build](validation/reverse-sweep-l4/new-check.txt)
  differed from the original CPU reference by 3.44e-7 in angular
  velocity, exceeding the 3e-7 comparison bound. Both solvers used 1e-8
  residual tolerances. Varying the two solver tolerances
  independently [confirmed](validation/reverse-sweep-l4/tighter-reference-check.txt)
  that tightening the reference alone to 1e-9 sufficed. Only this test's
  CPU reference changed. GPU tolerances and the comparison bound stayed
  fixed.
- All 23 local CTest targets passed. On the [test L4](validation/reverse-sweep-l4/tests-gpu.txt)
  all [45 CUDA cases](validation/reverse-sweep-l4/cuda.txt),
  [12 packing cases](validation/reverse-sweep-l4/packing.txt) and
  [three model cases](validation/reverse-sweep-l4/models.txt) passed.
  The [12 joint elimination cases](validation/reverse-sweep-l4/contacts.txt)
  also passed separately.
  [Memcheck](validation/reverse-sweep-l4/memcheck.txt),
  [initcheck](validation/reverse-sweep-l4/initcheck.txt) and
  [synccheck](validation/reverse-sweep-l4/synccheck.txt) reported zero
  errors across 15 targeted cases. [Racecheck](validation/reverse-sweep-l4/racecheck.txt)
  reported zero hazards for `eliminate_contacts` and `recover_contacts`.

### Remaining bottleneck

The two triangular sweeps together account for 63–77% of response
cycles. For G1 support, elimination still leads at 1.75 ms per batch,
followed by assembly at 1.14 ms. For H1 with distinct landing heights,
ADMM takes 1.53 ms and elimination 1.48 ms. The next experiment should
separate the serial torso panels from limb work in the cycle profile
and check factor and column access costs before adding another schedule.

## Sparse hinge and contact assembly on 2026-12-19

**Across 13 foot-contact workloads at 4,096 worlds, assembly took
12.8–21.5% less time and complete steps ran 3.3–8.2% faster.**
Throughput improved in both orders on two Modal L4s. The largest
assembly savings came from keeping ANYmal C contact rows in one warp.
All recorded physics diagnostics matched the control. These are
comparisons between Rapide builds.

### Contact benchmarks at 4,096 worlds

The control is `bc1dd4e`. The [foot benchmark](../examples/gpu_foot_benchmark.cpp)
uses maximal coordinates, FP64, rigid joints, 1 ms steps, warm starts,
Coulomb friction, penalty 0.03, 1e-8 tolerances and 2,000 iterations
maximum. Joint stabilization is 0.01 over 50 steps and 0.2 over 200.
Standard landings cycle through eight heights. Distinct heights use
4,096 offsets. The benchmark warms up for ten steps and resets before
each of three wall-clock trials. Throughput includes collision detection,
the solve, integration and synchronization. Assembly times are per
batch from a separate diagnostic replay.

The [first L4](validation/assembly-reuse-l4/gpu.txt) ran the 50-step
[control](validation/assembly-reuse-l4/baseline.csv) and [new build](validation/assembly-reuse-l4/final.csv),
then the standard 200-step [new build](validation/assembly-reuse-l4/extended.csv)
and [control](validation/assembly-reuse-l4/baseline-extended.csv),
then distinct-height [control](validation/assembly-reuse-l4/baseline-distinct.csv)
and [new build](validation/assembly-reuse-l4/distinct.csv).
The [second L4](validation/assembly-reuse-l4/reverse-gpu.txt) reversed
each pair. The [results directory](validation/assembly-reuse-l4/) includes
both orders. Absolute numbers are from the first L4. Throughput is
the median in millions of world-steps/s. Positive savings mean less
time in assembly.

| Workload | Steps | Throughput | Gain 1 | Gain 2 | Assembly ms | Saved 1 | Saved 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 support | 50 | 0.809 → 0.843 | +4.2% | +5.6% | 1.31 → 1.13 | 13.4% | 13.7% |
| G1 landing | 50 | 0.834 → 0.865 | +3.8% | +4.8% | 1.21 → 1.05 | 12.9% | 12.9% |
| ANYmal C support | 50 | 1.412 → 1.494 | +5.8% | +5.8% | 0.77 → 0.61 | 21.0% | 19.9% |
| ANYmal C landing | 50 | 1.477 → 1.543 | +4.5% | +5.7% | 0.70 → 0.56 | 19.8% | 19.6% |
| H1 support | 50 | 0.856 → 0.893 | +4.3% | +6.1% | 1.17 → 1.01 | 13.8% | 13.5% |
| H1 landing | 50 | 0.835 → 0.865 | +3.5% | +3.9% | 1.07 → 0.93 | 13.2% | 13.1% |
| G1 support | 200 | 0.785 → 0.827 | +5.2% | +6.0% | 1.30 → 1.13 | 13.0% | 13.9% |
| G1 landing | 200 | 0.793 → 0.824 | +3.8% | +7.0% | 1.28 → 1.11 | 12.8% | 14.2% |
| ANYmal C support | 200 | 1.406 → 1.466 | +4.3% | +8.2% | 0.76 → 0.61 | 20.1% | 21.5% |
| ANYmal C landing | 200 | 1.144 → 1.182 | +3.3% | +5.5% | 0.74 → 0.59 | 20.6% | 20.9% |
| H1 support | 200 | 0.840 → 0.871 | +3.7% | +7.0% | 1.16 → 1.01 | 13.4% | 13.4% |
| H1 landing | 200 | 0.854 → 0.882 | +3.3% | +6.1% | 1.14 → 0.99 | 13.4% | 13.2% |
| H1 distinct heights | 200 | 0.767 → 0.796 | +3.8% | +3.6% | 1.14 → 0.99 | 13.0% | 13.2% |

### What changed

Each sparse hinge coefficient now has a four-byte record shared
across worlds. It specifies the matching endpoints, number of moving
bodies in common and sign of the linear term. G1 needs 3,780 extra
bytes per model. The GPU evaluates at most two products in their
original order, with zero products for fill. It still rebuilds the
angular Jacobians and inertia responses every step.

For prepared systems with up to 32 active contact rows, the last warp
handles all contact rows together. It holds the unscaled right-hand
side in registers and finds the common triplet scale with shuffles.
If every contact has one moving endpoint, the warp caches its angular
response and signed row in shared memory. Different moving bodies give
zero coupling in the contact triangle. The joint-contact border keeps
the original evaluation order. A contact between moving bodies selects
the general matrix calculation for that world.

The [paired CUDA event trace](validation/assembly-reuse-l4/profile.csv)
isolates four stages. These are means over 50 steps in ms per batch.

| Workload | Prediction | Joint rows | Joint matrix | Contacts |
| --- | ---: | ---: | ---: | ---: |
| G1 support | 0.044 → 0.044 | 0.222 → 0.223 | 0.451 → 0.365 | 0.597 → 0.511 |
| G1 landing | 0.043 → 0.043 | 0.223 → 0.223 | 0.451 → 0.365 | 0.496 → 0.425 |
| ANYmal C support | 0.029 → 0.028 | 0.121 → 0.122 | 0.231 → 0.198 | 0.391 → 0.258 |
| ANYmal C landing | 0.029 → 0.029 | 0.121 → 0.122 | 0.231 → 0.199 | 0.321 → 0.221 |
| H1 support | 0.039 → 0.039 | 0.189 → 0.189 | 0.362 → 0.293 | 0.581 → 0.496 |
| H1 landing | 0.038 → 0.038 | 0.191 → 0.191 | 0.363 → 0.293 | 0.482 → 0.413 |

The [six experiment groups](validation/assembly-reuse-l4/experiments.md)
include [864 timing rows](validation/assembly-reuse-l4/experiments.csv),
[stage means](validation/assembly-reuse-l4/assembly.csv) and [raw step
events](validation/assembly-reuse-l4/events.csv). Direct endpoint indices
outperformed masks. Padding and tiling the angular Jacobian had little
effect. Reversing the product in the joint-contact border changed
diagnostics, so that variant was dropped. The production code keeps
the simpler general border.

### Joint-only scaling and verification

The [joint-only benchmark](../examples/gpu_robot_benchmark.cpp) ran
the [new solver](validation/assembly-reuse-l4/robots.csv) before the
[control](validation/assembly-reuse-l4/baseline-robots.csv), then
[control](validation/assembly-reuse-l4/reverse-baseline-robots.csv) before
[new](validation/assembly-reuse-l4/reverse-robots.csv) on the second L4.
At 4,096 worlds the five hinge trees gained 2.3–5.7%. The payload and
inline-four use the general matrix kernel and changed by −0.5% to +0.1%.
At 65,536 worlds G1 rose from 1.889M to 2.002M world-steps/s on one
L4 and 1.878M to 1.945M on the other. Joint-only pose files matched
byte for byte in both comparisons.

- All 13 contact workloads matched between builds and allocations at
  CSV precision for every non-timing field. The maximum physical
  residual was 9.99966e-9, the maximum final joint gap 0.0373 mm and
  the most difficult H1 impact still took 1,689 iterations.

- The [H1 comparison](validation/assembly-reuse-l4/deltas.csv) found
  zero difference in every recorded component of position, quaternion,
  linear and angular velocity, joint impulse, normal impulse and
  tangential impulse in all 819,200 distinct-height world-steps.
  The [11 stress cases](validation/assembly-reuse-l4/stress.csv)
  matched the [previous diagnostics](validation/forward-paths-l4/stress.csv)
  at CSV precision. The deliberately low stabilization case still
  has 0.306 mm final drift and is outside the 0.1 mm benchmark gate.
- All 23 local CTest targets passed. On Modal, [45 CUDA](validation/assembly-reuse-l4/cuda.txt),
  [12 packing](validation/assembly-reuse-l4/packing.txt) and
  [three robot model](validation/assembly-reuse-l4/models.txt) cases passed.
  The [joint elimination tests](validation/assembly-reuse-l4/contacts.txt)
  include alternating endpoint order within a contact manifold.
- [Memcheck](validation/assembly-reuse-l4/memcheck.txt),
  [initcheck](validation/assembly-reuse-l4/initcheck.txt) and
  [synccheck](validation/assembly-reuse-l4/synccheck.txt) reported
  zero errors across 15 targeted cases. [Racecheck](validation/assembly-reuse-l4/racecheck.txt)
  reported zero hazards in `assemble_hinges` and `assemble_contacts`.

### Remaining bottleneck

In G1 support over 50 steps, elimination takes 1.82 ms per batch,
assembly 1.13 ms and ADMM 0.65 ms. For the standard 200-step H1 landing,
elimination takes 1.53 ms, assembly 0.99 ms and ADMM 0.86 ms. With
distinct heights H1 spends 1.53 ms in ADMM and 1.52 ms in elimination.
The compact response kernel is the next shared target. Profile reverse
substitution and the cost of materializing the full response basis before
changing the order of the solve.

## Sparse forward paths and H1 load transfer on 2026-12-19

**With 4,096 distinct H1 landing heights, throughput rose 21.6–23.7%
on two Modal L4s.** The median increased from 626k to 774k world-steps/s
on one allocation and from 608k to 739k on the other. ADMM fell from
2.81 to 1.53 ms per batch. Most of the gain came after the first
impact. The worst single impact still took 1,689 iterations.

### End-to-end comparison with c762f5a

The [foot benchmark](../examples/gpu_foot_benchmark.cpp) includes
collision detection, stepping and synchronization. Both builds use
FP64 maximal coordinates, rigid joints, Coulomb friction, warm starts,
a 1 ms timestep, initial penalty 0.03, 1e-8 tolerances and a cap of
2,000 iterations. The standard landing repeats eight heights. The
200-step runs use joint stabilization of 0.2, the 50-step runs 0.01.
Each test warms up for ten steps and resets before each of three timed
trials. Medians are in millions of world-steps/s. Elimination times
come from a separate profiled replay.

The [first allocation](validation/forward-paths-l4/gpu.txt) ran the
baseline first for 50 steps and distinct heights, and the new build
first for standard 200-step runs. The [second](validation/forward-paths-l4/reverse-gpu.txt)
reversed each pair. Absolute values refer to the first allocation.
The [raw results](validation/forward-paths-l4/) include the distinct
height comparisons in [original](validation/forward-paths-l4/baseline-distinct.csv)
and [updated](validation/forward-paths-l4/distinct.csv) form, plus the
[second baseline](validation/forward-paths-l4/reverse-baseline-distinct.csv)
and [second updated run](validation/forward-paths-l4/reverse-distinct.csv).

| Workload | Steps | Throughput | Gain 1 | Gain 2 | Elimination ms | Saved 1 | Saved 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 support | 50 | 0.827 → 0.825 | -0.2% | +1.4% | 1.81 → 1.81 | 0.0% | 0.5% |
| G1 landing | 50 | 0.854 → 0.845 | -1.1% | +0.2% | 1.74 → 1.74 | -0.3% | 0.8% |
| ANYmal C support | 50 | 1.407 → 1.444 | +2.6% | +2.6% | 1.02 → 0.95 | 6.7% | 8.0% |
| ANYmal C landing | 50 | 1.474 → 1.503 | +2.0% | +2.1% | 0.93 → 0.89 | 5.2% | 6.0% |
| H1 support | 50 | 0.877 → 0.877 | 0.0% | +0.6% | 1.54 → 1.54 | 0.4% | -0.5% |
| H1 landing | 50 | 0.856 → 0.850 | -0.7% | 0.0% | 1.49 → 1.48 | 0.4% | 0.1% |
| G1 support | 200 | 0.803 → 0.810 | +0.9% | -2.6% | 1.82 → 1.81 | 0.6% | 0.2% |
| G1 landing | 200 | 0.808 → 0.816 | +1.0% | -2.1% | 1.82 → 1.80 | 0.9% | -0.3% |
| ANYmal C support | 200 | 1.403 → 1.442 | +2.8% | -0.6% | 1.02 → 0.95 | 6.7% | 7.0% |
| ANYmal C landing | 200 | 1.145 → 1.165 | +1.7% | -0.3% | 1.00 → 0.93 | 6.5% | 7.1% |
| H1 support | 200 | 0.859 → 0.862 | +0.4% | -3.0% | 1.55 → 1.53 | 0.8% | -0.5% |
| H1 landing | 200 | 0.870 → 0.871 | +0.1% | -3.0% | 1.53 → 1.53 | 0.2% | -0.8% |
| H1 distinct heights | 200 | 0.626 → 0.774 | +23.7% | +21.6% | 1.52 → 1.52 | 0.4% | -0.1% |

The standard 200-step results changed sign across allocations, so a
[third L4](validation/forward-paths-l4/repeat-gpu.txt) ran [four more
pairs](validation/forward-paths-l4/repeat.csv). The baseline ran first
in pairs 1 and 4. Each percentage below is the median of the four
paired changes in throughput. The diagnostic values matched the
corresponding builds on the first two allocations.

| Standard 200-step run | Support | Landing |
| --- | ---: | ---: |
| G1 | −0.32% | −0.94% |
| ANYmal C | +1.15% | +0.73% |
| H1 | −0.68% | −0.80% |

Every pair saved 6.0–7.2% of ANYmal C elimination time. The smaller
wall-clock changes varied in sign for every model and workload. The
standard humanoids show a small median slowdown. The repeat runs
give no evidence of a general speedup for them.

### Forward substitution

[270 trial rows](validation/forward-paths-l4/experiments.csv) cover
three sets of 50-step comparisons. All non-timing fields agree with
the respective controls at CSV precision. The first set tested masks
per wave, per-column masks, warp shuffles, shared memory and splitting
branches across half warps. The second also tested path lists, unrolling
and carrying five values through chains. No compact variant consistently
improved both humanoids. Their ten basis columns keep the branch-parallel
sweep.

The final isolated change precomputes reachable panels for each source
in the filled joint factor. A lane follows that list for one general
contact column, with a full list for wider supports. The reverse sweep
still visits all panels. In isolation ANYmal C elimination fell from
1.019 to 0.957 ms in support and 0.941 to 0.888 ms in landing. The
benefit is small compared with the full step.

### Slow H1 contacts

The [baseline trace](validation/forward-paths-l4/baseline-steps.csv)
shows why mean iterations are misleading. In steps 15–70 only 353 of
229,376 world-steps needed more than 200 iterations. Yet 46 of the 56
batches had a world above 1,000. This window cost 357 ms of 561 ms in
ADMM for the entire run.

The [penalty and prediction sweeps](validation/forward-paths-l4/trials.csv)
tested 188 combinations of case and settings. Moving redistribution
earlier for every contact failed an angled first impact. A previous
positive normal load distinguished follow-up solves more reliably
than the residual magnitudes. A single 25-iteration interval at
iteration 100 leaves short solves alone and avoids repeatedly
perturbing later iterations. This is the main speed change.

One new case still exhausted the budget on the baseline and after
early redistribution. At 4.525 mm height with horizontal velocity
0.12 m/s at −0.205 radians, step 15 had a primal error below 2e-15
and complementarity error 3.96e-8. [Successive cycles](validation/forward-paths-l4/drift.csv)
of 50 iterations moved the impulse by nearly the same amount. An estimate based
on the change between these increments was unreliable. Changing the
late penalty alone, taking a fixed large step or projecting a jump
and continuing the cycles all failed. The solver now [predicts the
first friction limit](gpu-admm.md), moves the proximal reference
with the impulse and returns to residual balancing. ADMM verifies
the guess. The [regression](../test/test_cuda_contacts.cpp) includes
this case, the angled first impact and a late load transfer.

In the [new trace](validation/forward-paths-l4/steps.csv), steps 15–70
cost 113 ms with a maximum of 313 iterations. Across all 200 batches
the number containing a world above 1,000 iterations fell from 53 to 5.
The number of individual world-steps above that threshold fell from
156 to 6. The remaining five batches are steps 10–14. They cost 64 ms
in the new trace and 61 ms in the original.

### Accuracy and coverage

- The [stress suite](validation/forward-paths-l4/stress.csv) covers
  [eleven H1 scenarios](validation/forward-paths-l4/trials.md) for
  200 steps each. All converged within tolerance. The mixed case
  peaked at 1,383 iterations. Its largest final joint gap was 0.0404 mm.
  The deliberately weak stabilization run (0.01) retained the baseline's
  0.306 mm drift. This diagnostic omits the 0.1 mm final closure gate.
  Every other case passed the gate.
- All contact benchmark diagnostics repeat across allocations within
  each build at CSV precision. Only the 200-step ANYmal C landing and
  distinct-height H1 run changed diagnostics between builds. ANYmal C
  mean iterations rose from 9.05 to 9.18 and the peak from 122 to 149.
  Distinct H1 mean iterations fell from 2.83 to 2.55. The largest physical
  residual across benchmark replays was 9.99966e-9. The largest final
  joint gap was 0.0373 mm.
- [Joint-only runs](validation/forward-paths-l4/robots.csv) matched
  [baseline](validation/forward-paths-l4/baseline-robots.csv) pose
  files byte for byte on both allocations. Seven mechanisms at 4,096
  worlds and G1 up to 65,536 worlds showed throughput changes from
  −0.9% to +2.0%. The joint-only solver never uses the new paths.
- A [paired replay](validation/forward-paths-l4/deltas.csv) compared
  every body and impulse in all 819,200 distinct-height world-steps.
  Each row gives maximum absolute component differences for that
  step, with contact impulses compared by slot. Contact counts always
  matched. Position differed by up to 0.152 µm and linear velocity by
  0.116 mm/s. The redundant constraints permit different point loads.
  At step 72 one normal impulse changed by 0.150 N·s. The largest
  change in the total normal impulse across both feet over all steps
  was 1.48e-5 N·s. Individual point impulses should not be treated as
  invariant across solver changes.
- All 23 local CTest targets passed. The Modal build passed
  [45 CUDA](validation/forward-paths-l4/cuda.txt),
  [11 packing](validation/forward-paths-l4/packing.txt) and
  [three robot model](validation/forward-paths-l4/models.txt) cases.
  The 12 joint elimination cases and the [H1 regression](validation/forward-paths-l4/landing.txt)
  passed [memcheck](validation/forward-paths-l4/memcheck.txt),
  [initcheck](validation/forward-paths-l4/initcheck.txt) and
  [synccheck](validation/forward-paths-l4/synccheck.txt).
  [Racecheck](validation/forward-paths-l4/racecheck.txt) reported
  zero hazards in `eliminate_contacts` and `solve_contacts` on those cases.

### Remaining cost

For the distinct-height H1 run, elimination and ADMM each take about
1.53 ms per batch. Assembly takes 1.13 ms. For standard H1 landing
the same elimination work dominates the 0.87 ms ADMM solve. For G1
support over 50 steps, elimination and assembly take 1.81 and 1.31 ms.
A change to humanoid assembly would benefit both workloads. Measure
the cost of loading the same body data for neighboring contact and
joint rows. Keep first-impact timings separate from later load transfer.

## Sparse joint factorization and response order on 2026-12-19

**Joint elimination fell 6.4–12.6% per batch across the 4,096-world
foot-contact benchmarks on two L4s.** End-to-end throughput rose 2.3–5.2%
over 50 steps and 4.3–6.3% over 200 steps on the standard workloads.
With 4,096 distinct H1 heights the gain was 1.6–1.7%. The solver
prefetches the indices for each wave of sparse updates, then visits
worlds in reverse block order when computing the contact responses.

### Foot contacts on two L4s

The [benchmark](../examples/gpu_foot_benchmark.cpp) measures passive
support and landing. Both builds include the new `--distinct-heights`
option, which reproduces the earlier [H1 height sweep](#distinct-height-stress-test).
The baseline solver is `6aba96d`. All runs use FP64, maximal coordinates,
rigid joints, 1 ms steps, warm starts, an initial penalty of 0.03,
1e-8 tolerances and a 2,000-iteration cap. Joint stabilization is 0.01
for 50 steps and 0.2 for 200 steps. The standard landings repeat eight
heights. Each trial resets the initial states after a ten-step warmup.

On the [first L4](validation/joint-prefetch-l4/gpu.txt), the 50-step
[baseline](validation/joint-prefetch-l4/baseline.csv) ran before the
[new build](validation/joint-prefetch-l4/final.csv), followed by the
200-step [new](validation/joint-prefetch-l4/extended.csv) and
[baseline](validation/joint-prefetch-l4/baseline-extended.csv) runs
and the distinct-height [baseline](validation/joint-prefetch-l4/baseline-distinct.csv)
and [new](validation/joint-prefetch-l4/distinct.csv) runs.
The [second L4](validation/joint-prefetch-l4/reverse-gpu.txt) reversed
each pair. It ran the 50-step [new](validation/joint-prefetch-l4/reverse-final.csv)
and [baseline](validation/joint-prefetch-l4/reverse-baseline.csv),
200-step [baseline](validation/joint-prefetch-l4/reverse-baseline-extended.csv)
and [new](validation/joint-prefetch-l4/reverse-extended.csv), then
distinct-height [new](validation/joint-prefetch-l4/reverse-distinct.csv)
and [baseline](validation/joint-prefetch-l4/reverse-baseline-distinct.csv).

Throughput is the median of three trials in millions of world-steps/s,
including foot collision detection, integration and synchronization.
Elimination time comes from a separate diagnostic replay in ms per batch.
Absolute values refer to the first L4. The two percentage columns in each
group give the relative change on each L4. Positive savings mean less
GPU time.

| Workload | Steps | Throughput | Gain 1 | Gain 2 | Elimination ms | Saved 1 | Saved 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 support | 50 | 0.783 → 0.809 | +3.4% | +4.6% | 2.04 → 1.81 | 11.3% | 10.9% |
| G1 landing | 50 | 0.805 → 0.835 | +3.7% | +4.5% | 1.95 → 1.74 | 10.7% | 11.2% |
| ANYmal C support | 50 | 1.338 → 1.394 | +4.2% | +4.8% | 1.10 → 1.01 | 7.5% | 8.6% |
| ANYmal C landing | 50 | 1.406 → 1.457 | +3.6% | +5.2% | 1.01 → 0.94 | 7.4% | 8.0% |
| H1 support | 50 | 0.844 → 0.864 | +2.3% | +3.5% | 1.65 → 1.53 | 7.1% | 7.2% |
| H1 landing | 50 | 0.823 → 0.844 | +2.5% | +3.2% | 1.59 → 1.48 | 6.8% | 6.6% |
| G1 support | 200 | 0.754 → 0.792 | +5.1% | +4.9% | 2.03 → 1.80 | 11.0% | 12.6% |
| G1 landing | 200 | 0.754 → 0.795 | +5.4% | +5.9% | 2.00 → 1.79 | 10.6% | 10.4% |
| ANYmal C support | 200 | 1.298 → 1.376 | +6.0% | +6.3% | 1.10 → 1.02 | 6.6% | 7.4% |
| ANYmal C landing | 200 | 1.082 → 1.130 | +4.5% | +4.9% | 1.07 → 0.99 | 7.0% | 7.6% |
| H1 support | 200 | 0.802 → 0.838 | +4.4% | +5.3% | 1.65 → 1.53 | 7.2% | 7.1% |
| H1 landing | 200 | 0.809 → 0.847 | +4.7% | +4.3% | 1.64 → 1.52 | 7.2% | 6.4% |
| H1 distinct heights | 200 | 0.603 → 0.612 | +1.6% | +1.7% | 1.63 → 1.52 | 6.9% | 6.9% |

For G1 support over 50 steps the largest stages are now elimination
at 1.81 ms and assembly at 1.31 ms. The 200-step H1 landing spends
1.52 ms in elimination, 1.14 ms in assembly and 0.85 ms in ADMM.
The distinct-height landing spends the same 1.52 ms in elimination,
but ADMM costs 2.81 ms and dominates the step.

### Joint-only comparison

The [robot benchmark](../examples/gpu_robot_benchmark.cpp) uses the same
factor routine, including in the rank-deficient inline-four mechanism.
The [new build](validation/joint-prefetch-l4/robots.csv) ran before
the [baseline](validation/joint-prefetch-l4/baseline-robots.csv) on the first
L4. The second L4 ran the [baseline](validation/joint-prefetch-l4/reverse-baseline-robots.csv)
before the [new build](validation/joint-prefetch-l4/reverse-robots.csv).
The units and columns follow the previous table. Here solve
time includes decomposition and reconstruction. The benchmark uses
50 steps per trial with joint stabilization of 0.2.

| Model | Worlds | Throughput | Gain 1 | Gain 2 | Solve ms | Saved 1 | Saved 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fr3 | 4,096 | 5.616 → 5.573 | -0.8% | -0.6% | 0.45 → 0.46 | -1.2% | -1.2% |
| anymal_c | 4,096 | 3.961 → 3.970 | +0.2% | -0.7% | 0.60 → 0.60 | 0.3% | 0.4% |
| g1_arms | 4,096 | 3.605 → 3.664 | +1.6% | +1.1% | 0.63 → 0.62 | 2.9% | 2.6% |
| h1 | 4,096 | 2.480 → 2.568 | +3.5% | +1.6% | 0.88 → 0.83 | 5.7% | 5.2% |
| g1 | 4,096 | 1.963 → 2.044 | +4.1% | +3.0% | 1.16 → 1.06 | 8.4% | 8.2% |
| payload | 4,096 | 1.924 → 1.934 | +0.5% | -0.8% | 0.78 → 0.76 | 2.3% | 2.1% |
| inline_four | 4,096 | 2.114 → 2.182 | +3.2% | +2.2% | 0.76 → 0.69 | 8.9% | 8.7% |
| g1 | 8,192 | 1.894 → 1.958 | +3.4% | +2.3% | 2.40 → 2.24 | 6.8% | 5.2% |
| g1 | 16,384 | 1.842 → 1.897 | +3.0% | +0.9% | 4.82 → 4.52 | 6.3% | 4.0% |
| g1 | 32,768 | 1.809 → 1.863 | +3.0% | +0.4% | 9.78 → 9.22 | 5.7% | 3.2% |
| g1 | 65,536 | 1.777 → 1.811 | +1.9% | +0.3% | 19.99 → 19.08 | 4.5% | 3.9% |

G1 gained 3.0–4.1% at 4,096 worlds. At 65,536 worlds its solve time
fell 3.9–4.5% while throughput gained 0.3–1.9%. Assembly took longer
in the larger runs. The seven-joint FR3 arm lost 0.6–0.8% throughput
with an extra 0.005 ms per batch in its 35-row solve. ANYmal C and the
shared payload showed small changes in opposite directions across the
two runs. A smaller prefetch group for short chains is worth measuring
if the FR3 cost matters.

### What changed in elimination

The sparse factorization now reads seven update descriptors per lane
before computing the pivot reciprocals. The largest wave on G1, H1 and
ANYmal C contains 216 updates, from four independent pivots with nine
neighbors each. The first 224 descriptors fit in one group. Short waves
repeat the final valid index for otherwise idle lanes, which skip the
arithmetic. Empty waves still process the pivots. Wider waves stream the
remaining updates after the first group. The same code runs during
joint-only solves. Pivot order, FP64 products, rank decisions, barriers
and physical acceptance checks are unchanged.

The response kernel maps blocks to worlds in the opposite order from
factorization. This favors reuse of recently written factors in L2.
Each block still reads and writes only its own world. No particular
execution order is required. The timing and cycle measurements are
consistent with better reuse, though they do not measure cache hit rate.

The [instrumented replays](validation/joint-prefetch-l4/phases.csv)
used CUDA events around the two stages. The [baseline](validation/joint-prefetch-l4/baseline-profile-gpu.txt)
and [optimized](validation/joint-prefetch-l4/final-profile-gpu.txt) traces
ran separately with added timing barriers. The table averages 50 support
steps. The last three columns report fractions of response cycles from
per-block `clock64` readings summed over worlds with contacts. Setup
loads the factors and initializes the response columns. The remaining
cycles cover storing the results and forming the Schur product.

| Model | Factor ms | Response ms | Setup | Forward | Backward |
| --- | ---: | ---: | ---: | ---: | ---: |
| G1 | 0.786 → 0.659 | 1.228 → 1.139 | 18.7 → 14.6% | 28.4% | 31.6% |
| ANYmal C | 0.442 → 0.395 | 0.665 → 0.625 | 16.2 → 12.7% | 38.6% | 36.0% |
| H1 | 0.655 → 0.582 | 0.990 → 0.935 | 17.4 → 13.0% | 29.0% | 31.8% |

The triangular sweeps account for 60–75% of the remaining response
cycles. On G1 the factorization still spends 76% of its cycles on pivots
and updates. For the distinct-height H1 landing, a few slow contact
solves remain the leading cost. The peak is 1,689 iterations with a
mean of 2.83. Track this workload alongside the repeated-height cases.

### Kernel experiments

The [trial log](validation/joint-prefetch-l4/experiments.csv) records
all three wall trials and the separate replay per workload. Each group
ran the baseline first and compared variants in a single executable on
one L4. Elimination timings guided the selection. Use the independent
builds and reversed order above to assess full-step throughput.

- [Pivot schedules](validation/joint-prefetch-l4/pivot-gpu.txt) tried
  reading the first descriptor early, distributing wave bounds across
  lanes, unrolling the wave loop and fetching four descriptors together.
  The last change took G1 support from 2.025 to 1.926 ms.
- [Group sizes](validation/joint-prefetch-l4/group-gpu.txt) tested three,
  five and seven entries per lane. Seven reduced G1 support to 1.907 ms
  from 2.031. Guarding individual loads cost more. Prefetching numerical
  values too (`fast4` and `fast7`) slowed all six cases.
- [Load timing](validation/joint-prefetch-l4/piped-gpu.txt) compared
  guarded empty waves, loop unrolling, wave shuffles and moving the
  pivot column load outside the active-lane branch. The final code uses
  the early column load and skips descriptor loads on empty waves.
- [Response variants](validation/joint-prefetch-l4/resp-gpu.txt) changed
  loop unrolling, row assignment and which triangle supplied the coupling
  coefficients. None gave a repeatable gain across the three models.
  [Hub variants](validation/joint-prefetch-l4/hubs-gpu.txt) specialized
  the reverse sweep for 5, 10 or 15 external rows. Staging ten external
  values slowed all six cases. Summing external rows first (`reorder`)
  changed diagnostics at CSV precision and gave little speed benefit.
- [Memory layout](validation/joint-prefetch-l4/layout-gpu.txt) varied
  alignment in doubles (`a`) and reversed the response (bit 0 of `r`)
  or recovery (bit 1) block mapping. Reversing only the responses
  saved 0.090 ms on G1 support and 0.049 ms on H1. Padding to 16 doubles
  slowed ANYmal C. The final build keeps the original allocation sizes.
- [World groups](validation/joint-prefetch-l4/tiles-gpu.txt) issued
  factorization and responses for 512, 1,024, 2,048 or 4,096 worlds per
  launch, with either response order. The single 4,096-world group with
  reversed response mapping was fastest for all six elimination timings.

### Validation

- All non-timing fields matched at CSV precision across both builds and
  both L4s on the 13 foot workloads and 11 joint-only configurations.
  The foot runs matched the prior solver's standard and distinct-height
  results. The maximum recorded physical residual was 9.99965521e-9.
  The largest sampled final joint gap was 37.28 µm. The standard replay
  checks closure on eight worlds. The distinct-height replay checks all
  4,096 and reached 35.05 µm. The [eight-world probe](validation/joint-prefetch-l4/probe.csv)
  also matched the baseline.
- The joint-only benchmark checks each world against a CPU trajectory.
  The pose files for the first eight worlds per model at 4,096 worlds
  were byte-identical between executables on each GPU.
- The [new regression](validation/joint-prefetch-l4/dense.txt) checks a
  35-row moving hub with 629 updates in the first wave and none in the
  last. The resulting state matches the CPU contact solve. The full
  [CUDA suite](validation/joint-prefetch-l4/cuda.txt) passed 45 cases,
  [packing](validation/joint-prefetch-l4/packing.txt) passed ten,
  [robot models](validation/joint-prefetch-l4/models.txt) passed three
  and local CTest passed 23.
- On a [separate L4](validation/joint-prefetch-l4/sanitizer-gpu.txt),
  [memcheck](validation/joint-prefetch-l4/memcheck.txt),
  [initcheck](validation/joint-prefetch-l4/initcheck.txt),
  [synccheck](validation/joint-prefetch-l4/synccheck.txt) and
  [racecheck](validation/joint-prefetch-l4/racecheck.txt) reported no
  errors or hazards on the moving hub, the chain tests and the 128-row
  rank-deficient system.

## H1 contact load transfer on 2026-12-18

**H1 landing gained 63.1–69.8% over 200 steps at 4,096 worlds.**
The first L4 went from 485,194 to 791,571 world-steps/s. Mean
ADMM iterations fell from 28.96 to 2.38 and the peak from 553 to 159.
On the standard 50-step landing the gain was 2.3–2.7%. The expensive
load transfers occur after that shorter benchmark ends.

An additional [4,096-height sweep](validation/load-transfer-l4/wide.csv)
completed all 200 steps at 617,469 world-steps/s. The peak rose to
1,689 iterations. Rare grazing impacts remain more expensive than the
standard landing with eight distinct heights.

### Paired L4 runs at 4,096 worlds

The [benchmark](../examples/gpu_foot_benchmark.cpp) measures passive
support and oblique landing with foot contact detection, solving,
integration and synchronization. Each trial resets the initial states.
The throughput column gives the median of three timed trials in millions
of world-steps/s after ten warmup steps. ADMM time is in ms per batch
from a separate replay, including predictor work. The mean and peak
iteration counts cover ADMM itself. All runs use maximal coordinates,
rigid joints, FP64, 1 ms steps, warm starts, an initial penalty of 0.03,
1e-8 tolerances and a cap of 2,000 iterations. Joint stabilization is
0.01 at 50 steps and 0.2 at 200 steps.

On the [first L4](validation/load-transfer-l4/gpu.txt), the 200-step
[new build](validation/load-transfer-l4/extended.csv) ran before the
[baseline at 46cdfff](validation/load-transfer-l4/baseline-extended.csv).
The 50-step [baseline](validation/load-transfer-l4/baseline.csv) ran
before the [new build](validation/load-transfer-l4/final.csv). A
[second L4](validation/load-transfer-l4/reverse-gpu.txt) reversed the
order for both pairs, running the 50-step [new](validation/load-transfer-l4/reverse-final.csv)
and [baseline](validation/load-transfer-l4/reverse-baseline.csv)
executables, then the 200-step [baseline](validation/load-transfer-l4/reverse-baseline-extended.csv)
and [new](validation/load-transfer-l4/reverse-extended.csv) executables.
The repeat column shows the second allocation's throughput change.
All other columns refer to the first allocation.

| Workload | Steps | Throughput | Gain | Repeat | ADMM ms | Mean iterations | Peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 support | 50 | 0.755 → 0.757 | +0.3% | +0.7% | 0.64 → 0.66 | 1.20 → 1.20 | 11 → 11 |
| G1 landing | 50 | 0.782 → 0.786 | +0.6% | +0.4% | 0.78 → 0.79 | 2.87 → 2.86 | 84 → 84 |
| ANYmal C support | 50 | 1.299 → 1.301 | +0.1% | +0.7% | 0.44 → 0.44 | 1.26 → 1.26 | 14 → 14 |
| ANYmal C landing | 50 | 1.362 → 1.366 | +0.3% | +0.2% | 0.52 → 0.52 | 2.61 → 2.59 | 66 → 66 |
| H1 support | 50 | 0.768 → 0.820 | +6.8% | +7.0% | 1.21 → 0.87 | 4.56 → 3.58 | 130 → 130 |
| H1 landing | 50 | 0.789 → 0.808 | +2.3% | +2.7% | 1.41 → 1.27 | 6.72 → 6.21 | 159 → 159 |
| G1 support | 200 | 0.725 → 0.749 | +3.3% | -0.3% | 0.62 → 0.63 | 1.05 → 1.05 | 11 → 11 |
| G1 landing | 200 | 0.731 → 0.738 | +1.0% | +0.1% | 0.65 → 0.67 | 1.47 → 1.46 | 84 → 84 |
| ANYmal C support | 200 | 1.262 → 1.279 | +1.3% | +1.4% | 0.42 → 0.42 | 1.06 → 1.06 | 14 → 14 |
| ANYmal C landing | 200 | 1.070 → 1.068 | -0.2% | +0.7% | 1.11 → 1.13 | 9.05 → 9.05 | 122 → 122 |
| H1 support | 200 | 0.764 → 0.786 | +2.9% | +5.9% | 1.03 → 0.87 | 2.64 → 1.96 | 130 → 130 |
| H1 landing | 200 | 0.485 → 0.792 | +63.1% | +69.8% | 4.43 → 0.87 | 28.96 → 2.38 | 553 → 159 |

On the first L4, H1 landing took 5.17 ms per batch over 200 steps,
down from 8.44 ms. ADMM fell from 4.43 to 0.87 ms. Joint elimination
is now the largest stage at 1.65 ms, followed by assembly at 1.15 ms.
With 4,096 distinct heights, ADMM is still the largest stage at 2.82 ms
per batch, ahead of joint elimination at 1.63 ms.

G1 and ANYmal C show little change. The new penalty schedule starts
at iteration 200. The updated solver peaked at 159 in the eight-height
H1 landing, so the speedup in that workload comes from warm starts.

Across all 12 model, duration and workload combinations, the largest
changes in final mean root x and z were below 2.8e-10 m. Mean total
normal impulse changed by at most 1.71e-8 N·s. The final number of
contacts matched. The peak recorded residual was below 1e-8 and the
largest sampled joint gap was 37.28 µm. The benchmark samples final
joint closure in the first eight worlds. Other diagnostics cover all
worlds in the replay.

### Why H1 was slow

The [original trace](validation/load-transfer-l4/slow-steps.csv) used
the eight distinct initial landing heights on a [separate L4](validation/load-transfer-l4/trace-gpu.txt).
It includes solves above 100 iterations and the step before the worst
case. Bit i indicates a positive normal impulse at sole point i or, for
the violation column, a prediction outside its cone. The residual is the
largest absolute predicted velocity error on previously loaded rows.

- At step 133 in world 0, the predictor put weight on all eight points.
  Three points unloaded by convergence. ADMM took 553 iterations even
  though the initial guess passed the projection screen.
- At step 183, a tiny positive impulse kept a point in the prediction.
  The next sticking solve required tension at that point. The old solver
  rejected the guess and took 508 iterations.
- A light point can also support a positive normal load while its
  predicted tangential impulse exceeds the Coulomb limit. Other loaded
  points can sometimes provide enough traction.

The [predictor](gpu-admm.md) now uses a 1e-9 diagonal shift and can
revise its rows twice. It removes points that require tension first.
Otherwise it removes the two tangents of each point that exceeds the
friction limit and keeps its normal. A warp barrier separates the last
reads of one factor from writes of the next. The full projection screen
and ADMM still include every point. The physical solver keeps its 1e-6
proximal shift for friction and all five acceptance tests.

In the [eight-height replay](validation/load-transfer-l4/iterations.csv),
all 800 solves over steps 101–200 finished in one ADMM iteration. The
[window counts](validation/load-transfer-l4/windows.csv) show 141 solves
above 100 iterations before and eight after. The new peak occurs at
step 12 during impact. The load mask changes when a different set of
contact slots has positive normal impulses on consecutive steps with
the same nonzero point count. The impulses at redundant contacts need not be
unique, and the timings of load changes differ between builds.

### Height, speed and direction checks

A [separate test](validation/load-transfer-l4/stress.csv) varied the
H1 landing conditions over 200 steps. The [old](validation/load-transfer-l4/stress-base-gpu.txt)
and [new](validation/load-transfer-l4/stress-final-gpu.txt) runs logged
closure for every world. The standard eight heights start at 3 mm and
increase by 0.2 mm. The height sweep subdivides each interval into
eight increments of 0.025 mm. The other two sweeps use the standard
heights with eight directions or horizontal speeds. The vertical speed
is −0.25 m/s. Stabilization is 0.2 throughout this table.

| Sweep | Worlds | Mean iterations | Peak |
| --- | ---: | ---: | ---: |
| Heights | 64 | failed → 2.80 | 2,000 cap → 934 |
| Heading −0.4 to 0.3 radians in 0.1 increments at 0.12 m/s | 64 | 21.24 → 5.82 | 1,938 → 1,720 |
| Speed 0.06 to 0.20 m/s in 0.02 increments | 64 | 48.14 → 3.95 | 1,327 → 581 |

The [baseline failures](validation/load-transfer-l4/stress-failures.txt)
all occurred on step 14 (zero-based index 13) at 4.525 mm, world 47.
The [captured system](validation/load-transfer-l4/impact-system.csv)
on a [diagnostic L4](validation/load-transfer-l4/impact-gpu.txt) has 24
scaled rows, zero initial impulses and duals, friction 0.6 and initial
penalty 0.03. On this impact one foot sticks while the other slides.
A local FP64 replay using the recorded matrix and an increased diagnostic
budget needed 21,057 iterations. At 2,000 it reproduced the GPU friction
error of 2.69e-6. The runtime cap remains 2,000.

The new solver completed all four height sweeps at stabilization
0.01, 0.2, 0.5 and 1.0. The maximum final joint gaps were 306.3,
35.0, 14.2 and 7.1 µm. As in earlier probes, 0.01 exceeds the
0.1 mm position threshold at 200 steps despite converging on impulses.
The diagnostic sweeps recorded joint drift separately. The timed
benchmarks still enforce the position threshold.

### Distinct-height stress test

In [this L4 run](validation/load-transfer-l4/wide-gpu.txt), each world
starts at a different height. Start with the standard height of world
`w % 8` and add `0.2 * floor(w / 8) / 512` mm. This gives 4,096 evenly
spaced heights starting at 3 mm, in a different order from a sorted grid.
The benchmark uses the same protocol as the 200-step landing and checks
final joint closure for every world. The [three timed trials](validation/load-transfer-l4/wide.csv)
ran at 617,220–618,814 world-steps/s. The diagnostic replay averaged
2.83 iterations with a maximum residual of 9.999655e-09 and a maximum
final joint gap of 35.05 µm.

The [first version](validation/load-transfer-l4/distinct-gpu.txt) with
only the late penalty rule [failed](validation/load-transfer-l4/distinct-failure.txt)
on step 10. A [short replay](validation/load-transfer-l4/dense-impact-gpu.txt)
counted [seven capped worlds](validation/load-transfer-l4/dense-impact.csv)
on that step with the predictor alone. The late penalty change reduced
that to two, worlds 720 and 728, at 3.03515625 and 3.035546875 mm.
The first failed step ends the run, so these counts cover only that step.

### Predictor and impact trials

The [predictor trials](validation/load-transfer-l4/probes.csv) used
eight-world probes. On the [first L4](validation/load-transfer-l4/h1shift-gpu.txt),
`partial` reduced the shift only when some points carried no load.
`cut` ignored normal impulses below a fraction of the previous peak.
`drop-negative` allowed one revision to remove points needing tension.
At 1e-9 and without the partial restriction, this alone raised mean
H1 landing iterations to 39.53. On the [second L4](validation/load-transfer-l4/h1pivot-gpu.txt)
`revise` also removed tangents when appropriate. `single` allowed four
revisions with one negative point removed at a time. At 1e-9 these gave
the same mean and peak. The simpler two-revision version was kept.
The exploratory predictor initially lacked a warp barrier before
refactorization. Racecheck caught conflicting accesses. The fixed
implementation reproduced the selected iteration results.

The [impact trials](validation/load-transfer-l4/impact-trials.csv) record
both successful and rejected settings. Failed step indices start at one.
The [initial and late penalty probes](validation/load-transfer-l4/h1impact-gpu.txt)
tried changing the start on unloaded points (modes 1–3), tracing the
baseline (4), fixing a late penalty (5) and applying a floor or ceiling
(6–7). [Momentum](validation/load-transfer-l4/h1momentum-gpu.txt)
extrapolated all variables (1), the two primal variables (2), the
projected impulse alone (5) or the scaled dual alone (7).
[Short secants](validation/load-transfer-l4/h1secant-gpu.txt) estimated
a bounded extrapolation from successive iteration changes every 2–6
iterations. Modes above 8 used only impulse changes, with 8 subtracted
to get the spacing. None completed the height sweep.

[Alternating penalties](validation/load-transfer-l4/h1cycle-gpu.txt)
held 1e-5 for 25 iterations every 100, then restored the trial penalty
and resumed balancing. Mode gives the starting iteration. Starting at
1,200 worked on the smaller sweeps but still failed on the denser grid.
The [16-step impact comparison](validation/load-transfer-l4/cycle-trials.csv)
on [another L4](validation/load-transfer-l4/coarse-gpu.txt) alternated
1e-4 and 0.1 for 25 iterations each and sampled every 50 iterations.
A zero limit disables extrapolation. A limit of 25 starting at iteration
200 finished the dense grid. Applying that rule to all slow solves
failed on a sideways landing. The [final rule](gpu-admm.md) targets
grazing impacts and slow follow-up steps. Every third cycle sample
provides a bounded extrapolation of impulses and duals. The projected
guess still has to pass ADMM on all physical rows.

The [200-step comparison](validation/load-transfer-l4/follow.csv) on
[a separate L4](validation/load-transfer-l4/follow-gpu.txt) tested when
to switch schedules. Mode 0 keeps the cycle for grazing impacts and
slow follow-up solves. Other slow worlds can use the brief penalty
reduction from iteration 1,200. The penalty column gives the restored
value for those worlds. Positive modes applied cycles to every slow
world starting at that iteration and failed on the sideways case.
Mode −1200 stopped cycling at iteration 1,200 and failed on the dense
grid. Mode 0 with 0.2 completed both sweeps. The settings are empirical
and do not guarantee convergence for arbitrary impacts.

### Regression checks

All [44 CUDA tests](validation/load-transfer-l4/cuda.txt),
[three model tests](validation/load-transfer-l4/models.txt),
[ten packing tests](validation/load-transfer-l4/packing.txt) and 23 local
CTest cases passed. A [two-point regression](validation/load-transfer-l4/transfer.txt)
compares GPU states with the full CPU solve through load transfer, lift-off
and recontact. The light point first sheds tangential load and then lifts
off. Each change converges in one ADMM iteration. The 200-step H1
regression includes the original eight heights plus 4.525 mm and
3.03515625 mm.

[Memcheck](validation/load-transfer-l4/memcheck.txt),
[initcheck](validation/load-transfer-l4/initcheck.txt) and
[synccheck](validation/load-transfer-l4/synccheck.txt) ran on the 11
joint elimination tests and the H1 regression on a [separate L4](validation/load-transfer-l4/sanitizer-gpu.txt).
[Racecheck](validation/load-transfer-l4/racecheck.txt) covered the
contact solve kernel in the two load transfer tests and the H1 regression
on [another L4](validation/load-transfer-l4/racecheck-gpu.txt).

## Scaling during sparse joint assembly on 2026-12-18

**G1 gained 3.1–4.5% and H1 gained 1.4–2.9% over 50 steps on two
L4s. ANYmal C saw no consistent GPU time saving.** The contact solver
now skips a read and a write of every packed joint coefficient. G1
has 945 of these per world. At 4,096 worlds in FP64 that
removes 59.1 MiB of explicit loads and stores per batch, before caching.
The [joint kernel](../rapide/gpu/kernels.cu) multiplies by both row scales
in the same order as before, while they are still in shared memory for
hinge models. [Mixed joints](../rapide/gpu/sparse.cuh) use the scales
from row assembly. Joint-only steps still write the unscaled coefficients
for physical residuals. All paths retain maximal coordinates and rigid
bilateral constraints.

### Paired foot-contact benchmarks

The [baseline](validation/fused-assembly-l4/baseline.csv) at `e697283`
and [fused build](validation/fused-assembly-l4/final.csv) ran back to back
on [one L4](validation/fused-assembly-l4/gpu.txt). The 200-step pair ran
in the opposite order, [fused](validation/fused-assembly-l4/extended.csv)
then [baseline](validation/fused-assembly-l4/baseline-extended.csv).
The [benchmark](../examples/gpu_foot_benchmark.cpp) uses 4,096 worlds,
FP64, 1 ms steps, warm starts, an initial penalty of 0.03, a 2,000-iteration
limit and 1e-8 tolerances. The joint stabilization factor is 0.01 for
50 steps and 0.2 for 200. Each model runs passive support and an oblique
landing with eight initial heights. G1 and H1 have eight foot points
each. ANYmal C has four.

Throughput is the median of three trials in millions of world-steps/s
after ten warmup steps. Each trial resets the initial state. Wall time
includes detection through integration and synchronization. Assembly
is timed in a separate replay. Both times are ms per 4,096-world step.
The last column gives the throughput change from [a second L4](validation/fused-assembly-l4/reverse-gpu.txt)
with both pairs reversed. It ran the [new build](validation/fused-assembly-l4/reverse-final.csv)
first for [50 steps](validation/fused-assembly-l4/reverse-baseline.csv)
and the [baseline](validation/fused-assembly-l4/reverse-baseline-extended.csv)
first for [200 steps](validation/fused-assembly-l4/reverse-extended.csv).

| Workload | Steps | Before | After | Gain | Wall ms | Assembly ms | Repeat gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 support | 50 | 0.742 | 0.765 | +3.10% | 5.521 → 5.355 | 1.488 → 1.311 | +4.03% |
| G1 landing | 50 | 0.767 | 0.793 | +3.34% | 5.338 → 5.165 | 1.392 → 1.204 | +4.47% |
| ANYmal C support | 50 | 1.308 | 1.307 | -0.05% | 3.132 → 3.134 | 0.784 → 0.768 | +0.86% |
| ANYmal C landing | 50 | 1.375 | 1.375 | -0.01% | 2.978 → 2.979 | 0.712 → 0.699 | +0.87% |
| H1 support | 50 | 0.754 | 0.772 | +2.43% | 5.432 → 5.303 | 1.297 → 1.166 | +2.87% |
| H1 landing | 50 | 0.779 | 0.790 | +1.39% | 5.257 → 5.185 | 1.189 → 1.068 | +2.61% |
| G1 support | 200 | 0.712 | 0.750 | +5.42% | 5.755 → 5.460 | 1.515 → 1.306 | +1.46% |
| G1 landing | 200 | 0.713 | 0.756 | +5.94% | 5.743 → 5.421 | 1.494 → 1.269 | +2.63% |
| ANYmal C support | 200 | 1.257 | 1.292 | +2.80% | 3.259 → 3.170 | 0.775 → 0.760 | +0.27% |
| ANYmal C landing | 200 | 1.063 | 1.081 | +1.65% | 3.852 → 3.790 | 0.760 → 0.744 | +0.21% |
| H1 support | 200 | 0.745 | 0.772 | +3.66% | 5.497 → 5.303 | 1.292 → 1.160 | +3.44% |
| H1 landing | 200 | 0.476 | 0.485 | +1.90% | 8.608 → 8.448 | 1.265 → 1.135 | +2.20% |

The 200-step wall times varied more between runs, particularly for G1.
For G1 support, assembly fell by 0.21 ms on the first L4 and 0.18 ms
on the second. The total throughput gain varied from 5.42% to 1.46%.
For ANYmal C the largest apparent gain was 2.80%, but the sum of
profiled GPU stages was unchanged to 0.001 ms in that case. Treat its
throughput as flat.

The [archived Steel 0.4.0 measurements](validation/feet-l4/steel.csv)
on another L4 reached 1.25–1.95× the new 50-step throughput at 32 fixed
iterations and 1.92–3.05× at 12. This is a historical comparison across
different solver accuracy controls. No new Steel timings were taken.

### Where the time went

The [previous](validation/response-panels-l4/assembly.csv) and
[new](validation/fused-assembly-l4/assembly.csv) 50-step CUDA event
traces use separate L4 allocations. The [new trace](validation/fused-assembly-l4/profile-gpu.txt)
isolates the four kernels in assembly. Times are mean ms per batch.
Use the paired runs above for end-to-end gains.

| Workload | Prediction | Joint rows | Joint matrix | Contact assembly |
| --- | ---: | ---: | ---: | ---: |
| G1 support | 0.043 | 0.221 | 0.415 → 0.450 | 0.810 → 0.594 |
| G1 landing | 0.043 | 0.222 | 0.415 → 0.450 | 0.712 → 0.486 |
| ANYmal C support | 0.028 | 0.121 | 0.208 → 0.231 | 0.424 → 0.391 |
| ANYmal C landing | 0.028 | 0.121 | 0.208 → 0.231 | 0.355 → 0.320 |
| H1 support | 0.038 | 0.188 | 0.328 → 0.362 | 0.739 → 0.579 |
| H1 landing | 0.038 | 0.189 | 0.328 → 0.361 | 0.632 → 0.478 |

On G1 support the matrix kernel costs an extra 0.035 ms and the contact
kernel saves 0.216 ms. The first paired run puts joint elimination at
2.02 ms, still the largest stage, followed by assembly at 1.31 ms.
For ANYmal C support the 0.016 ms assembly saving and 0.017 ms increase
in elimination cancel. The largest single remaining cost on the long
H1 landing is ADMM, 4.43 ms out of 8.45 ms. It averages 29 iterations
with a peak of 553. Profile the slow steps during load transfer to see
which changes in the loaded foot points cause long solves.

### Experiments and validation

The [trial data](validation/fused-assembly-l4/experiments.csv) compare
variants within each allocation. The [hinges](validation/fused-assembly-l4/hinges-gpu.txt)
variant checked coefficient finiteness in a separate specialization
of the hinge kernel. The [all](validation/fused-assembly-l4/all-gpu.txt)
variant checks during factor loading or dense expansion, supports mixed
joints and gets similar assembly times on the three hinge models. This
is the selected implementation. The [cache](validation/fused-assembly-l4/cache-gpu.txt)
variant also staged contact rows and endpoint indices in shared memory
for up to 32 contact rows. It changed assembly by less than 0.004 ms
in every workload, so the extra code was dropped.

All 12 combinations of workload and duration matched at CSV precision
for every recorded field other than timings and throughput across both
executables and both allocations. This includes mean and peak iteration
counts, root motion, normal impulse, sole gap, sampled joint closure and
maximum residual. The largest residual was 9.99994e-9 and the largest
final joint gap was 3.73e-5 m. The benchmark samples joint closure on
the first eight worlds.

The [CUDA suite](validation/fused-assembly-l4/cuda.txt) passed 43 cases.
New tests alternate reduced contact, joint-only and full contact solves
on the same simulator for hinge and mixed-joint models. Another test
forces overflow of a scaled coefficient with finite row scales. With
one and 33 contact rows it reports failure before iteration and preserves
the original state and time. The [model](validation/fused-assembly-l4/models.txt)
and [packing](validation/fused-assembly-l4/packing.txt) suites passed
three and ten cases respectively. All 23 local CTest cases passed.
All ten joint elimination cases passed [memcheck](validation/fused-assembly-l4/memcheck.txt),
[initcheck](validation/fused-assembly-l4/initcheck.txt),
[synccheck](validation/fused-assembly-l4/synccheck.txt) and
[racecheck](validation/fused-assembly-l4/racecheck.txt) on a
[separate L4](validation/fused-assembly-l4/sanitizer-gpu.txt).

## Five-row response solves on 2026-12-18

**G1 gained 6.9–7.3% end to end, H1 gained 5.2–5.9% and ANYmal C
gained 4.5–4.8% over 50 steps.** G1 support saved 0.40 ms per batch
in joint elimination. The solver groups five consecutive joint pivots
when their external dependencies match. It still solves for every
joint and contact impulse in maximal coordinates.

### Throughput with foot contacts

The [baseline](validation/response-panels-l4/baseline.csv) is `eef33c0`.
The [new executable](validation/response-panels-l4/final.csv) ran next
on the [same L4](validation/response-panels-l4/gpu.txt). Both used the
same passive sole-sphere workloads, 4,096 worlds, FP64, 1 ms steps,
warm starts, configured penalty of 0.03, 1e-8 tolerances and the
2,000-iteration cap. Each executable warmed up for ten steps, then
reset the initial states before each of three timed trials. Throughput
is the median in millions of world-steps/s. Wall time includes collision
detection through integration and synchronization. Elimination is timed
in a separate replay. Both time columns use milliseconds per batch.

The 50-step benchmark uses the default joint stabilization of 0.01.

| Workload | Before | After | Gain | Wall ms | Elimination ms | Elimination change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 support | 0.699 | 0.750 | +7.3% | 5.86 → 5.46 | 2.43 → 2.03 | -16.3% |
| G1 landing | 0.723 | 0.773 | +6.9% | 5.67 → 5.30 | 2.31 → 1.95 | -15.6% |
| ANYmal C support | 1.265 | 1.322 | +4.5% | 3.24 → 3.10 | 1.22 → 1.10 | -10.2% |
| ANYmal C landing | 1.325 | 1.389 | +4.8% | 3.09 → 2.95 | 1.14 → 1.01 | -11.6% |
| H1 support | 0.725 | 0.763 | +5.2% | 5.65 → 5.37 | 1.93 → 1.66 | -13.9% |
| H1 landing | 0.742 | 0.786 | +5.9% | 5.52 → 5.21 | 1.84 → 1.58 | -14.1% |

The archived [Steel 0.4.0 trials](validation/feet-l4/steel.csv) on
another L4 ran 1.27–1.93× faster at 32 iterations and 1.96–3.02× at
12 iterations. Steel uses fixed iteration counts. The engines have
different accuracy controls. This comparison covers passive support
and oblique landing with eight starting heights repeated across the landing batch.

The 200-step benchmark sets joint stabilization to 0.2. This time the
[new solver](validation/response-panels-l4/extended.csv) ran before the
[baseline](validation/response-panels-l4/baseline-extended.csv).

| Workload | Before | After | Gain | Wall ms | Elimination ms | Elimination change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 support | 0.665 | 0.736 | +10.7% | 6.16 → 5.56 | 2.42 → 2.03 | -16.4% |
| G1 landing | 0.666 | 0.738 | +10.8% | 6.15 → 5.55 | 2.40 → 2.00 | -16.5% |
| ANYmal C support | 1.201 | 1.299 | +8.1% | 3.41 → 3.15 | 1.22 → 1.09 | -10.5% |
| ANYmal C landing | 1.029 | 1.087 | +5.6% | 3.98 → 3.77 | 1.20 → 1.07 | -10.8% |
| H1 support | 0.706 | 0.763 | +8.0% | 5.80 → 5.37 | 1.92 → 1.66 | -13.8% |
| H1 landing | 0.462 | 0.481 | +4.1% | 8.86 → 8.52 | 1.90 → 1.64 | -13.8% |

Some gains in the longer runs exceed the measured device savings. On G1
support the median batch time fell by 0.60 ms. Elimination accounts for
0.40 ms and all other profiled stages together changed by less than
0.01 ms. The remainder is outside the measured kernel improvement.
Use the roughly 10–16% drop in elimination time as the repeatable result across
the two durations.

### What the response kernel spends time on

The [phase traces](validation/response-panels-l4/phases.csv) split
elimination into factorization and response construction with CUDA events.
Within the latter, the percentages show the share of per-block GPU
cycles measured with `clock64` around the two substitution sweeps, storing
responses and forming the Schur product. Setup loads the factors and
initializes the columns. The cycle counts sum over worlds with contacts.
Separate blocks can run concurrently, so percentages describe how a
block spends its cycles. The event timings include all worlds. The
[scalar](validation/response-panels-l4/scalar-profile-gpu.txt),
[full-warp panel](validation/response-panels-l4/full-warp-profile-gpu.txt)
and [final panel](validation/response-panels-l4/panels-profile-gpu.txt)
traces used separate L4 allocations with additional timing barriers. Use the paired
runs above for speedups.

| Support | Solver | Factor ms | Response ms | Setup | Forward | Back | Store | Schur |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 support | scalar | 0.77 | 1.65 | 8.9% | 40.1% | 39.5% | 0.9% | 10.5% |
| G1 support | full-warp | 0.79 | 1.26 | 8.7% | 37.8% | 41.1% | 1.0% | 11.3% |
| G1 support | panels | 0.79 | 1.23 | 18.8% | 26.3% | 29.4% | 1.9% | 23.6% |
| ANYmal C support | scalar | 0.42 | 0.81 | 6.9% | 48.8% | 38.3% | 0.8% | 5.2% |
| ANYmal C support | full-warp | 0.41 | 0.73 | 7.9% | 44.9% | 38.9% | 0.9% | 7.4% |
| ANYmal C support | panels | 0.42 | 0.67 | 16.5% | 36.0% | 33.2% | 1.7% | 12.6% |
| H1 support | scalar | 0.66 | 1.27 | 7.0% | 42.2% | 39.4% | 0.9% | 10.5% |
| H1 support | full-warp | 0.66 | 1.04 | 7.4% | 38.8% | 40.8% | 1.0% | 12.1% |
| H1 support | panels | 0.67 | 0.99 | 17.5% | 27.0% | 29.6% | 1.8% | 24.2% |

The two triangular sweeps take 80–87% of the scalar kernel's cycles
and 56–69% in the final panel kernel. With two branches sharing a warp,
fewer threads share the setup and Schur work. These stages account for
a larger fraction of the shorter response kernel.
The [structural reach](validation/response-panels-l4/reach.csv) follows
each unit load through the symbolic factor in wave order, treating every
structurally present coefficient as nonzero. Across the five unit loads
per incident hinge, G1 reaches 41–50 of 115 rows going forward. H1
reaches 36–45 of 95. ANYmal C reaches 11–30 of 60. The reverse sweep
can reach every row on all three models.

The [panel check](gpu-admm.md) runs once at model setup. Five consecutive
pivots must form a dense triangle with the same external rows, in the
same order. A lane then updates five values in registers and synchronizes
once per group. G1 drops from 50 to 10 barriers per sweep, H1 from
45 to 9 and ANYmal C from 30 to 6. A branch uses 16 lanes for ten shared hinge
responses or a general reservation of at most 15 columns, leaving space
for the free response. Wider general systems retain 32 lanes. The sparse
factorization, Schur product, ADMM and physical acceptance tests are
unchanged.

### Experiments and checks

Compare variants within each run of the [experiment table](validation/response-panels-l4/experiments.csv).
The [first prototype](validation/response-panels-l4/missing-forward-state.txt)
failed because the backward sweep needed the unscaled forward values
within each panel. The corrected `prototype` retained them. The
`panels` run added automatic layout checks and exercised the scalar
fallback. `limb` specialized the single-neighbor limb case. It changed
elimination time by less than 0.01 ms in every case. `cache` copied panel
descriptors and target row indices into shared memory. Throughput changed
by less than 1% in either direction.

A [second comparison](validation/response-panels-l4/full-warp-gpu.txt)
with [one warp per branch](validation/response-panels-l4/full-warp-final.csv)
gained 2.2–5.5% over the [scalar baseline](validation/response-panels-l4/full-warp-baseline.csv)
at 50 steps. The corresponding 200-step
[panel](validation/response-panels-l4/full-warp-extended.csv) and
[baseline](validation/response-panels-l4/full-warp-baseline-extended.csv)
trials gained 2.4–7.3%.

Each of these last three experiments compared against the full-warp
panel solver in the same run.

- `half-group` paired branches in one warp and loaded contiguous blocks
  of five external rows. It gained 1.0–2.5% in the standard benchmark.
- `half` paired the branches and kept individual target indices. It
  saved 0.02–0.08 ms of elimination time, with similar stage times to
  `half-group`. The final solver keeps this simpler addressing scheme
  so the external rows need not be contiguous.
- `weights` cached five contact coefficients per column for the compact
  Schur product. It moved elimination by less than 0.01 ms per batch.
  The final build retains the existing product.

### Validation

All 12 workload and duration combinations had matching diagnostics at
CSV precision, including mean and peak iterations, maximum residual,
minimum sole gap, sampled joint gaps, root coordinates and total normal
impulse. Each combination has three timed trials per executable and one
separate diagnostic replay.
The replay covers all worlds except the final joint gap check, which
samples the first eight.

All [41 CUDA cases](validation/response-panels-l4/cuda.txt),
[ten packing cases](validation/response-panels-l4/packing.txt),
[three robot model cases](validation/response-panels-l4/models.txt) and
23 local CTest cases passed. The eight joint elimination cases passed
[memcheck](validation/response-panels-l4/memcheck.txt),
[initcheck](validation/response-panels-l4/initcheck.txt),
[synccheck](validation/response-panels-l4/synccheck.txt) and
[racecheck](validation/response-panels-l4/racecheck.txt).
The capacity regression compares CPU and GPU states on both pivot paths
while changing the contact count from 32 to 33 and back across worlds.

An [additional host check](validation/response-panels-l4/host-check.txt)
ran the device helper as ordinary C++ with floating-point contraction
disabled. It compared the forward intermediates and reverse outputs
against scalar substitution for 1,200 random graphs with 7–25 dense
five-row blocks and four different column strides. All 10,552,300
entries matched exactly. This isolates the indexing and arithmetic.
The GPU tests cover synchronization and device execution.

### Remaining costs

On G1 support, joint elimination remains the largest stage at 2.03 ms
per batch, followed by assembly at 1.49 ms. On the 200-step H1 landing
the largest cost is still ADMM at 4.43 ms of an 8.52 ms step.

A separate [assembly trace](validation/response-panels-l4/assembly.csv)
uses CUDA events around each kernel in the 50-step replay. Times are
mean milliseconds per 4,096-world batch.

| Workload | Predict | Joint rows | Joint matrix | Contact assembly |
| --- | ---: | ---: | ---: | ---: |
| G1 support | 0.043 | 0.221 | 0.415 | 0.810 |
| G1 landing | 0.042 | 0.221 | 0.415 | 0.712 |
| ANYmal C support | 0.027 | 0.121 | 0.208 | 0.424 |
| ANYmal C landing | 0.027 | 0.121 | 0.208 | 0.355 |
| H1 support | 0.038 | 0.188 | 0.328 | 0.739 |
| H1 landing | 0.037 | 0.189 | 0.328 | 0.632 |

The contact kernel takes 54% of G1 support assembly. It computes the
contact Jacobians and matrix entries and also scales the 945 stored joint
coefficients per world. Test scaling during hinge matrix assembly for
contact steps. This could save a read and write of every coefficient.
Measure the net effect on assembly and wall time. Keep the unscaled
joint-only path and validate both reduced and full-system ADMM.

## Loaded contact prediction on 2026-12-18

**Throughput more than doubled for H1 over 200 steps.** Support rose
from 328,000 to 721,000 world-steps/s. Landing rose from 229,000 to
466,000. The solver uses the previous load pattern to predict sticking
and carries part of the ADMM penalty reduction into the next step.
These changes improved all six workloads at both durations.

### Sustained support and landing

The [baseline](validation/loaded-contacts-l4/baseline-extended.csv) is
`654ab7d`. Both versions ran on [one L4](validation/loaded-contacts-l4/gpu.txt).
The [extended benchmark](validation/loaded-contacts-l4/extended.csv) uses
4,096 worlds, FP64, 200 steps of 1 ms and joint stabilization of 0.2.
Rates are medians of three trials in millions of world-steps/s. ADMM time
is milliseconds per 4,096-world batch in a separate replay and includes
predictor work. Iteration counts cover ADMM alone.

| Workload | Before | After | Gain | Mean iterations | Peak iterations | ADMM ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 support | 0.583 | 0.663 | +13.7% | 9.06 → 1.05 | 11 → 11 | 1.70 → 0.63 |
| G1 landing | 0.600 | 0.671 | +11.8% | 8.67 → 1.47 | 84 → 84 | 1.56 → 0.66 |
| ANYmal C support | 0.978 | 1.223 | +25.1% | 12.12 → 1.07 | 14 → 14 | 1.42 → 0.42 |
| ANYmal C landing | 0.889 | 1.041 | +17.1% | 18.38 → 9.06 | 92 → 122 | 1.91 → 1.10 |
| H1 support | 0.328 | 0.721 | +119.8% | 80.62 → 2.64 | 132 → 130 | 8.22 → 1.03 |
| H1 landing | 0.229 | 0.466 | +104.0% | 130.36 → 28.96 | 1154 → 553 | 13.67 → 4.43 |

### Standard comparison

The [50-step baseline](validation/loaded-contacts-l4/baseline.csv) and
[new build](validation/loaded-contacts-l4/final.csv) use the default joint
stabilization of 0.01. Both durations use the same maximal-coordinate
rigid joints, contact geometry, warm starts and configured penalty of
0.03. Timing includes detection through integration and step synchronization.
Each executable warms up for ten steps, then resets state before each trial.
Landing varies initial height over eight values repeated across the batch.
Support starts every world in the same pose.

| Workload | Before | After | Gain | Steel 12 | Steel 32 | Steel 32 / Rapide |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 support | 0.610 | 0.678 | +11.2% | 1.467 | 0.955 | 1.41× |
| G1 landing | 0.647 | 0.707 | +9.2% | 1.764 | 1.159 | 1.64× |
| ANYmal C support | 0.961 | 1.225 | +27.4% | 3.688 | 2.261 | 1.85× |
| ANYmal C landing | 1.056 | 1.291 | +22.2% | 4.196 | 2.685 | 2.08× |
| H1 support | 0.586 | 0.707 | +20.7% | 1.706 | 1.016 | 1.44× |
| H1 landing | 0.564 | 0.724 | +28.4% | 2.082 | 1.252 | 1.73× |

[Steel 0.4.0](validation/feet-l4/steel.csv) ran on a different L4 for
50 steps with 12 or 32 fixed iterations. The rates give context for
these passive sole-sphere tests. They do not establish equal accuracy
or predict throughput for a walking controller, self-collision or 200 steps.

### Where the savings come from

On the [instrumented eight-world replay](validation/loaded-contacts-l4/h1-windows.csv)
of H1 landing, the old solver rejected every warm start during steps 161–200.
In the last 20 steps, 1.81 of eight points on average were unloaded.
Peak slip on loaded points averaged 2.8e-9 m/s. The feet were nearly
sticking while the point impulses continued to redistribute.

1. **Predict which contacts stick.** Take the slots with positive normal
   impulse on the previous step. Solve for the normal and both tangents
   on those slots using the current reduced contact matrix. Reuse the
   shifted LDLᵀ factor for one correction. Check all current cones and
   screen the full projection, including the unloaded points. The
   [predictor alone](validation/loaded-contacts-l4/predictor-extended.csv)
   cut mean H1 landing iterations from 130.36 to 61.26, but raised the
   peak from 1,154 to 1,228.
2. **Reuse part of the penalty reduction.** For matching reduced systems
   with friction, start at `min(configured, max(1e-4, previous))`. This
   avoids repeating several factor changes on persistent contacts. It
   also avoids carrying the smallest late penalties into the next impact.
   In the last 20 H1 landing steps the mean number of full ADMM factors
   fell from 11.47 to 4.31, with 46% of warm guesses passing the screen.
   The predictor adds at most one restricted factorization per step.
   ANYmal C landing's peak rose from 92 to 122 iterations.

The [warm-start algorithm](gpu-admm.md) applies only when requested.
The shift changes the initializer. Acceptance still checks the original
physical problem, including all contacts. The benchmarks retain the 1e-8
tolerances and 2,000-iteration cap.

### Remaining work per batch

Times below are milliseconds per batch over 50 steps. Stage measurements
come from a separate replay. Wall time includes host work, detection,
integration and synchronization.

| Workload | Assembly | Eliminate | ADMM | Recover | Wall | Mean iterations | Peak iterations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 support | 1.49 → 1.49 | 2.41 → 2.42 | 1.39 → 0.64 | 0.66 → 0.66 | 6.71 → 6.04 | 7.66 → 1.20 | 11 → 11 |
| G1 landing | 1.40 → 1.40 | 2.31 → 2.30 | 1.37 → 0.78 | 0.58 → 0.59 | 6.33 → 5.79 | 8.26 → 2.87 | 84 → 84 |
| ANYmal C support | 0.79 → 0.78 | 1.23 → 1.21 | 1.45 → 0.44 | 0.50 → 0.51 | 4.26 → 3.34 | 12.74 → 1.26 | 14 → 14 |
| ANYmal C landing | 0.71 → 0.71 | 1.13 → 1.13 | 1.35 → 0.52 | 0.44 → 0.44 | 3.88 → 3.17 | 12.41 → 2.61 | 66 → 66 |
| H1 support | 1.29 → 1.30 | 1.92 → 1.93 | 2.46 → 1.23 | 0.60 → 0.60 | 6.99 → 5.79 | 16.40 → 4.56 | 130 → 130 |
| H1 landing | 1.19 → 1.19 | 1.84 → 1.84 | 3.15 → 1.41 | 0.53 → 0.53 | 7.26 → 5.66 | 24.11 → 6.72 | 159 → 159 |

A [separate event trace](validation/loaded-contacts-l4/elimination.csv)
on the baseline splits joint elimination into factorization and the
response solves plus Schur product. For support these took 0.80 and
1.63 ms on G1, 0.42 and 0.79 ms on ANYmal C, and 0.67 and 1.25 ms on
H1. The response solves and Schur product take about two thirds of this
stage. A [two-lane substitution](validation/loaded-contacts-l4/kernel-trials.csv)
saved 0.10 ms on G1 support. Packing the triangular contact factor cost
slightly more ADMM time. Neither kernel change shipped. Compare each
experiment to the `before` executable in the same run.

Joint elimination now dominates all six 50-step cases. On G1 support
it accounts for 2.42 ms of 6.04 ms, followed by assembly at 1.49 ms.
Measure the forward and backward sweeps separately from the Schur product,
then count which rows each unit load actually reaches. Over 200 steps,
H1 landing still spends 4.43 ms of 8.78 ms in ADMM. The slow steps cluster
around changes in which foot points carry the load.

### Validation and scope

Every timed workload passed the benchmark's physical checks in its
diagnostic replay. Across both durations the largest change in final
mean root x or z was below 5.3e-10 m. The final minimum sole gap changed
by less than 1e-9 m, the maximum sampled joint gap by less than 4.6e-12 m
and the mean total normal impulse by less than 1.47e-8 N·s. The largest
sampled final joint gap was 37.27 µm. The joint gap check covers
the first eight worlds. Aggregate agreement permits differences in how
redundant points share the load.

The [stabilization probes](validation/loaded-contacts-l4/stabilization.csv)
tracked the final joint gap separately from impulse convergence. The
200-step H1 landing finished within 577 iterations across joint stabilization
values of 0.01, 0.2, 0.5 and 1.0. As before, the default 0.01 allowed
more than 0.1 mm of drift in all six cases by 200 ms. At 0.2, 0.5 and
1.0 every probe passed the 0.1 mm check. These eight-world runs logged
the gap without aborting. Both timed benchmarks still enforce the gap
threshold.

All [41 CUDA cases](validation/loaded-contacts-l4/cuda.txt),
[three model cases](validation/loaded-contacts-l4/models.txt) and
[nine packing cases](validation/loaded-contacts-l4/packing.txt) passed.
The new test alternates which five of ten contacts carry load while
retaining 30 rows. It compares every state to the full CPU solve and
checks one-iteration convergence on load changes with a stable pattern.
The eight joint elimination cases passed
[memcheck](validation/loaded-contacts-l4/memcheck.txt),
[initcheck](validation/loaded-contacts-l4/initcheck.txt),
[synccheck](validation/loaded-contacts-l4/synccheck.txt) and
[racecheck](validation/loaded-contacts-l4/racecheck.txt).
All 23 local CTest cases passed.

The Modal client session expired before it saved the return value.
The four timing CSVs and test output came from the streamed run log.
The racecheck summary came from the same app's server log. The GPU
record is the app configuration. Each timing CSV contains all 18
expected rows. Throughput was checked against elapsed time and the
world-step count for each trial.

### Rejected predictors and penalty settings

The [probe table](validation/loaded-contacts-l4/probes.csv) records
selected 200-step, eight-world instrumented replays at 0.2 stabilization.
They cover all eight distinct initial landing heights. The
[window summaries](validation/loaded-contacts-l4/h1-windows.csv) exclude
world-steps without contacts. Unloaded means normal impulse below
1e-10 N·s. The rim count includes loaded points within 1e-9 N·s of the
friction bound. Peak slip uses points with a scaled normal above 1e-9.

- For `late-check` the parameter is the first iteration eligible for the
  late penalty rule. The solver still checks every 25 iterations.
  `late-check 200` is the baseline. In `carry` and `carry-after-25`
  the parameter is a lower bound on the inherited penalty. The latter
  requires at least 25 iterations on the preceding step. Carrying the
  penalty alone left H1 landing above 124 iterations on average.
- For `correct-old`, `refine`, `refine-twice`, `refine-thrice` and
  `all-slots` the parameter is the diagonal shift. The first corrects
  the old impulses. The middle three solve from zero on previously
  loaded points and apply one, two or three corrections. The last
  solves on every slot without refinement. Extra corrections gave
  inconsistent gains. The [50-step](validation/loaded-contacts-l4/predictor-final.csv)
  and [200-step](validation/loaded-contacts-l4/predictor-extended.csv)
  predictor-only runs used [another L4](validation/loaded-contacts-l4/predictor-gpu.txt).
- `force-fallback` and `force-split` forced a penalty of 1e-4 after
  a rejected correction of the old impulses. The latter used 4e-5
  with unloaded points. Both [hit the iteration cap](validation/loaded-contacts-l4/rejected.csv)
  on H1 landing with a shift of 1e-6. `carry-fallback` instead reused the
  previous penalty with a floor of 1e-4 after rejection.
- The remaining variants use one refinement at 1e-6. The parameter
  bounds penalty reuse from below on a feasible prediction
  (`carry-on-prediction`), otherwise (`carry-without-prediction`), or
  both (`carry-with-refinement`). `fixed-on-prediction` instead caps
  the starting penalty on a feasible prediction. The selected
  `carry-with-refinement` at 1e-4 had the lowest mean and peak H1
  landing iterations among these settings.

## Shared hinge responses and contact convergence on 2026-12-18

**G1 gained 17%, ANYmal C gained 30–31% and H1 gained 44–54% at 4,096
worlds.** H1 landing benefited from both changes. Joint elimination took
0.79 ms less per batch and contact ADMM saved another 3.19 ms.

### Throughput with foot contacts

Millions of world-steps/s. The [baseline](validation/hinge-admm-l4/baseline.csv)
from `392782f` and [optimized executable](validation/hinge-admm-l4/final.csv)
ran in that order on [the same L4](validation/hinge-admm-l4/gpu.txt).
The figures are medians of three 50-step trials at 1 ms after ten warm-up
steps. Timings include collision detection, integration and per-step
synchronization. Both runs use maximal coordinates, FP64, warm starts,
an initial penalty of 0.03 and the same 1e-8 tolerances.

| Workload | Before | After | Gain | Steel 12 | Steel 32 | Steel 12 / Rapide | Steel 32 / Rapide |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 support | 0.518 | 0.604 | +16.6% | 1.467 | 0.955 | 2.43× | 1.58× |
| G1 landing | 0.547 | 0.642 | +17.4% | 1.764 | 1.159 | 2.75× | 1.81× |
| ANYmal C support | 0.740 | 0.960 | +29.8% | 3.688 | 2.261 | 3.84× | 2.35× |
| ANYmal C landing | 0.799 | 1.047 | +31.1% | 4.196 | 2.685 | 4.01× | 2.56× |
| H1 support | 0.404 | 0.581 | +44.0% | 1.706 | 1.016 | 2.93× | 1.75× |
| H1 landing | 0.362 | 0.557 | +54.0% | 2.082 | 1.252 | 3.74× | 2.25× |

The [Steel 0.4.0 trials](validation/feet-l4/steel.csv) used a different
L4 and fixed iteration budgets. The two engines have different accuracy
controls. These [passive foot cases](#frictional-foot-contacts-on-2026-12-18)
use sole spheres against a plane, with no gait controller or self-collision.
The oblique landing rate includes flight.

### Time and ADMM iterations

Each cell compares the baseline with the optimized build. The first four
columns give milliseconds per 4,096-world batch. Wall time comes from the
timed trials. GPU stages and iteration counts come from a separate replay.

| Workload | Eliminate | ADMM | Recover | Wall | Mean iterations | Peak iterations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 support | 3.36 → 2.44 | 1.43 → 1.40 | 0.96 → 0.66 | 7.91 → 6.78 | 12.30 → 7.66 | 25 → 11 |
| G1 landing | 3.05 → 2.31 | 1.62 → 1.38 | 0.84 → 0.59 | 7.49 → 6.38 | 14.21 → 8.26 | 130 → 84 |
| ANYmal C support | 1.21 → 1.23 | 2.78 → 1.46 | 0.50 → 0.50 | 5.54 → 4.26 | 37.24 → 12.74 | 44 → 14 |
| ANYmal C landing | 1.12 → 1.14 | 2.62 → 1.35 | 0.44 → 0.44 | 5.13 → 3.91 | 34.71 → 12.41 | 108 → 66 |
| H1 support | 2.93 → 1.92 | 4.55 → 2.47 | 0.86 → 0.60 | 10.14 → 7.05 | 46.34 → 16.40 | 229 → 130 |
| H1 landing | 2.63 → 1.84 | 6.35 → 3.16 | 0.74 → 0.53 | 11.32 → 7.35 | 63.12 → 24.11 | 259 → 159 |

G1 support spends 2.44 ms in joint elimination, 1.49 ms in assembly and
1.40 ms in ADMM. Forming the reduced system remains the largest stage.
On H1 landing ADMM still costs 3.16 ms, or 43% of the step. ANYmal C
support splits most of its time between ADMM (1.46 ms) and elimination
(1.23 ms).

### Why these changes helped

1. **Share hinge responses.** G1 and H1 have four points per foot. The
   previous solver computed 24 contact response columns. It now solves
   for ten unit loads, one per incident joint row. Only the ten rows
   needed for the Schur product are expanded. Recovery combines the
   contact impulses before applying the responses. Each point retains
   its own friction cone. The [algebra](../docs/design.md#contact-solve)
   is exact up to floating-point rounding. Worlds with three or more
   incident hinges, including ANYmal C, keep the general path.
2. **Balance residuals earlier.** A sticking contact can satisfy consensus
   while the impulse is still changing. The previous solver waited until
   iteration 25 to adjust the penalty. Reduced frictional systems now
   also check at iterations 4 and 8. When the dual-change norm exceeds
   ten times the consensus norm, the early update quarters the penalty.
   The reverse imbalance doubles it. Every change requires a new
   factorization, so fewer iterations do not always save time. G1 support
   illustrates this trade-off.

The [earlier L4 allocation](validation/hinge-admm-l4/first-gpu.txt) ran
the [baseline](validation/hinge-admm-l4/first-baseline.csv) and the
[first combined version](validation/hinge-admm-l4/first-optimized.csv)
before the longer regression tests. Gains were 17% on G1, 28–29% on
ANYmal C and 44–55% on H1. None of the six workloads reached the
200-iteration threshold for the later change in the optimized build.

The [experiment log](validation/hinge-admm-l4/experiments.csv) groups
executables by L4 allocation in the `run` column. Compare variants within
one run. The `baseline` variant is `392782f`.

- `cg` enabled the sticking predictor. Iteration counts were unchanged
  and ANYmal C landing slowed by 7%. `sweep` unrolled both triangular
  solves and used warp votes, moving throughput by less than 1%.
- `basis` tried two warps for the ten responses against `sweep`.
  `cache` used four warps with cached destination rows. `small` then
  retained the ten columns through recovery. G1 support recovery dropped
  from 0.96 to 0.65 ms in that last comparison.
- `inv` cached a shifted inverse instead of repeating triangular solves.
  H1 landing ADMM rose from 6.37 to 7.06 ms. `warm` retained a primal
  guess with zero dual for some rejected warm starts. It pushed the
  H1 landing peak from 259 to 497 iterations. Neither change shipped.
- `early` checked every five iterations through 20. In `tune`, variant
  names encode the interval, last early check and penalty divisor.
  Across the six cases, `t4-8-4` and `t3-6-4` had nearly equal total
  ADMM time. The former kept G1 support at 1.42 ms compared with 1.60 ms
  for the latter.

### Validation

At 50 steps every replay passed the original physical checks. Across all
six cases, final mean root x and z changed by less than 1e-10 m, minimum
sole gap by less than 1.3e-10 m and sampled maximum joint gap by less
than 3.5e-12 m. The largest change in mean total normal impulse was
1.77e-8 N·s or less. These aggregate checks allow different load sharing
among redundant points.

### Longer trajectories and the late penalty change

The [eight-world probes](validation/hinge-admm-l4/trajectories.csv)
used the same starting heights and `--probe 0.03`, with builds for 50,
100, 150 and 200 steps. The file records the solver options and whether
the original final-state checks passed. Timings are excluded. The
[rejected steps](validation/hinge-admm-l4/failed-steps.txt) are separate
because there was no final state to report.

- `baseline` is `392782f`. `before_late` adds the shared responses and early
  penalty changes. At the default joint Baumgarte factor of 0.01, both
  reached a 0.102 mm G1 landing joint gap at 100 ms. The benchmark requires
  less than 0.1 mm. The minimum sole gap was positive. Even with converged
  velocity constraints, the joint position error accumulated over time.
- Increasing joint stabilization to 0.2 reduced the five completed
  200 ms trials' joint gaps to under 0.04 mm. H1 landing still exhausted
  its 2,000 iterations. At 0.01 it stopped on zero-based step 133 in
  `baseline` and 135 in `before_late`. A diagnostic 20,000-iteration
  budget let both finish, with peaks of 7,339 and 6,914 iterations.
  The final mean root coordinates differed by less than 3.5e-10 m between
  these builds. Both still exceeded the position limit.
- `guard_probe` adds the late penalty change. Frictional systems that
  reach iteration 200 with small consensus and dual changes can still
  have unacceptable friction errors. Every 25 iterations from there
  the solver sets the penalty to 1e-5 if both scaled norms are within
  ten times their respective tolerances. Ordinary balancing resumes if
  either grows. H1 landing now finished within 1,192 iterations at 0.01
  and 1,117 at 0.2. However, this version prevented a penalty increase
  during the [mixed-hinge sliding test](validation/hinge-admm-l4/guard-sliding-rejected.txt).
  After 2,000 iterations its consensus error was still 7.63e-8.
- `priority` is the final rule. A consensus norm over ten times the
  dual-change norm always triggers a penalty increase first. The sliding
  test passed. H1 landing took at most 1,178 iterations at 0.01 and
  1,154 at 0.2. All six cases finished within the original iteration
  cap at each of 0.01, 0.2, 0.5 and 1.0. All six exceeded the 0.1 mm
  joint gap limit at 0.01. Each of the other three settings passed.

The [late-iteration trials](validation/hinge-admm-l4/late-trials.csv)
cover H1 landing at 200 ms. `slow` varied over-relaxation above one and
the residual ratio. `accel` tried fixed penalties, fractions of the
current penalty (negative entries) and extrapolation of impulse changes.
In `balance`, mode 0 forced a fixed late penalty, modes 1–3 required
consensus error no greater than dual change, and mode 4 checked both
norms independently. Forcing 1e-5 also completed these cases, with
no way to respond if the residuals grew. The final rule adds the
consensus check to mode 4.

### Extended benchmark

The [extended trials](validation/hinge-admm-l4/extended.csv) use 4,096
worlds and the same median-of-three protocol over 200 steps. Run
`gpu_foot_benchmark --extended`. It sets the joint Baumgarte factor to
0.2 for these longer passive falls. The standard benchmark and simulator
keep 0.01. Both runs keep the same 2,000 iteration limit and physical
checks. Steel was measured only on the standard 50-step workload.

| Workload | M world-steps/s | Mean iterations | Peak iterations | Final joint gap (µm) |
| --- | ---: | ---: | ---: | ---: |
| G1 support | 0.561 | 9.05 | 11 | 22.59 |
| G1 landing | 0.582 | 8.67 | 84 | 37.27 |
| ANYmal C support | 0.957 | 12.12 | 14 | 9.28 |
| ANYmal C landing | 0.878 | 18.38 | 92 | 10.89 |
| H1 support | 0.327 | 80.62 | 132 | 14.22 |
| H1 landing | 0.228 | 130.36 | 1154 | 34.92 |

H1 landing averages 130 ADMM iterations across 200 ms, compared with 24
in the standard test. ADMM alone costs 13.72 ms, about 76% of the
17.97 ms batch. Investigate the evolution of load and slip at redundant
points from 130 ms onward, holding stabilization fixed when comparing
intervals.

The [CUDA suite](validation/hinge-admm-l4/cuda.txt) includes a CPU
comparison that switches worlds between one, two and three incident
hinges with warm starts and a fixed row count. A second test simulates
all eight H1 landing variants for 200 steps and verifies the physical
residuals in every world at every step. See the
[model](validation/hinge-admm-l4/models.txt) and
[packing](validation/hinge-admm-l4/packing.txt) tests.
All seven elimination tests passed under Compute Sanitizer with clean
[memory](validation/hinge-admm-l4/memcheck.txt),
[initialization](validation/hinge-admm-l4/initcheck.txt),
[race](validation/hinge-admm-l4/racecheck.txt) and
[synchronization](validation/hinge-admm-l4/synccheck.txt) checks.

Reproduce the throughput comparison with the
[foot benchmark](../docs/development.md#gpu-foot-contact-benchmarks)
built in Release for each revision, using the same GPU. The Modal runs
used CUDA 12.8.1 and architectures 80 and 89.

## Faster assembly and joint elimination with foot contacts on 2026-12-18

**G1 support rose from 264k to 499k world-steps/s at 4,096 worlds.
Assembly plus joint elimination fell from 9.81 to 4.90 ms per batch.**

### End-to-end throughput

Millions of world-steps per second, median of three 50-step trials on
[one L4](validation/foot-assembly-l4/gpu.txt). The same allocation ran
the [previous executable](validation/foot-assembly-l4/baseline.csv)
from `2ad1874` followed by the
[revised executable](validation/foot-assembly-l4/final.csv).
Each workload uses 4,096 worlds, a 1 ms step and synchronized wall time
including foot detection and integration. The previous run's
[Steel 0.4.0 trials](validation/feet-l4/steel.csv) used a separate L4.
Steel uses fixed iteration counts. Rapide uses FP64, warm starting, an
initial penalty of 0.03 and 1e-8 stopping tolerances throughout.

| Workload | Before | After | Gain | Steel 12 | Steel 32 | Steel 12 / Rapide | Steel 32 / Rapide |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 support | 0.264 | 0.499 | +88.8% | 1.467 | 0.955 | 2.94× | 1.92× |
| G1 landing | 0.282 | 0.534 | +89.1% | 1.764 | 1.159 | 3.30× | 2.17× |
| ANYmal C support | 0.529 | 0.735 | +38.9% | 3.688 | 2.261 | 5.01× | 3.07× |
| ANYmal C landing | 0.567 | 0.799 | +40.8% | 4.196 | 2.685 | 5.25× | 3.36× |
| H1 support | 0.255 | 0.397 | +55.8% | 1.706 | 1.016 | 4.30× | 2.56× |
| H1 landing | 0.246 | 0.361 | +46.6% | 2.082 | 1.252 | 5.77× | 3.47× |

These are the [same passive support and landing cases](#frictional-foot-contacts-on-2026-12-18).
The landing interval includes flight. G1 and ANYmal C use their source foot
spheres. H1 uses four spheres per sole in both engines. None of the
workloads includes a walking controller or self-collision.

### G1 support profile

Milliseconds per 4,096-world batch. The five solver stages use CUDA
events in a separate replay. Detection includes device pose export.
The measured wall time also includes host synchronization.

| Stage | Before | After | Change |
| --- | ---: | ---: | ---: |
| Detection | 0.06 | 0.06 | -1.7% |
| Assembly | 3.85 | 1.51 | -60.9% |
| Joint elimination | 5.95 | 3.39 | -43.0% |
| ADMM | 1.58 | 1.46 | -7.4% |
| Recovery and verification | 1.67 | 0.97 | -42.0% |
| Impulse application and integration | 1.50 | 0.36 | -75.9% |
| **Full step, wall time** | **15.50** | **8.21** | **-47.0%** |

Joint elimination still takes 41% of the G1 support step. Four points on
each foot share the same five incident joint rows. The next experiment
could solve for five basis responses per foot instead of twelve contact
columns, then measure the cost of combining them for each contact.

### Stage timings across robots

Milliseconds per 4,096-world batch after the change. Wall time includes
detection and synchronization. The profiled stages come from a separate
replay and need not sum to the wall time.

| Workload | Assembly | Elimination | ADMM | Recovery | Application | Wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 support | 1.51 | 3.39 | 1.46 | 0.97 | 0.36 | 8.21 |
| G1 landing | 1.41 | 3.05 | 1.64 | 0.84 | 0.34 | 7.67 |
| ANYmal C support | 0.77 | 1.21 | 2.80 | 0.50 | 0.20 | 5.57 |
| ANYmal C landing | 0.71 | 1.11 | 2.62 | 0.44 | 0.20 | 5.13 |
| H1 support | 1.30 | 2.92 | 4.55 | 0.86 | 0.31 | 10.32 |
| H1 landing | 1.19 | 2.62 | 6.38 | 0.74 | 0.29 | 11.35 |

ADMM now dominates both ANYmal C and H1 workloads. H1 landing spends
more time in ADMM alone than G1 landing spends in assembly and elimination
combined. Test the sticking predictor on the reduced system and measure
its behavior at touchdown and during sliding.

### Changes and checks

- Contact steps eligible for joint elimination now reuse the joint-only
  prediction, Jacobians, sparse matrix assembly and per-body impulse
  accumulation. A hinge shares its geometry across five rows.
- Each contact caches the range of incident joint rows on both moving
  bodies. On G1 each foot attaches through a single hinge, so each
  contact column needs 5 of 115 possible entries. That takes the coupling
  block from 2,760 entries to 120. The inverse response still spans the
  robot. The Schur product and residual check skip only structural zeros.
- A separate warp factors the joint block before the wider triangular
  solves reserve shared memory. Forward substitution skips exactly zero
  updates. In reverse, a spare lane handles the free response. The
  [solver design](../docs/design.md#contact-solve) describes the fallback
  and physical checks.
- The [experiment log](validation/foot-assembly-l4/experiments.csv)
  pairs each candidate with its comparison executable in the same run.
  `span` narrowed the Schur product and cached row products. `fused`
  combined the factor and forward pass, which had little effect on wall
  time and increased G1 elimination time. We continued from `span`.
  `border` skipped writes and reads of missing coupling entries.
  `prepare` reused joint-only kernels, replacing the temporary row cache.
  `unroll` changed the triangular sweeps and `split` separated factorization.
  `plan` cached the pivot schedule and row indices. Each pair used a
  separate L4 allocation, so only compare binaries within one run.

A [separate L4 run](validation/foot-assembly-l4/cache-gpu.txt) compared
the [previous executable](validation/foot-assembly-l4/cache-baseline.csv),
the [row cache](validation/foot-assembly-l4/rows.csv),
a [version without a schedule cache](validation/foot-assembly-l4/uncached.csv)
and a [version caching the schedule and row indices](validation/foot-assembly-l4/plan.csv).
G1 support improved from 284k to 528k world-steps/s on that allocation.
Elimination took 3.58 ms without caching, 3.82 ms with the full schedule
and 3.36 ms with just the row indices. Storing the row indices costs
945 extra bytes of shared memory per G1 block. The full cache was faster
for H1 support at 2.67 versus 2.93 ms.
The row-only version improved on uncached elimination in all six cases
without a robot-specific selection rule. It uses the uncached path if the
indices would exceed the 48 KiB limit.

### Validation

Every measured step met the original 1e-8 physical acceptance tests.
Across the six cases the final mean root x and z coordinates changed
by at most 2.6e-13 m. The minimum sole gap and sampled maximum joint
gap changed by less than 2e-16 m. The mean total normal impulse at the
final step changed by less than 2e-9 N·s. These comparisons cover
aggregate motion and loading. Individual contact forces can differ.

The [CUDA suite](validation/foot-assembly-l4/cuda.txt) includes CPU
comparisons for contacts moving between links, two moving endpoints,
noncontiguous incident joints, unattached bodies and transitions between
32 and 33 active contact rows. The [joint-only sweep](validation/foot-assembly-l4/joints.csv)
checks the shared implementation against the CPU through 65,536 G1 worlds.
See also the [model](validation/foot-assembly-l4/models.txt) and
[packing](validation/foot-assembly-l4/packing.txt) tests.

The first initialization check flagged 19 reads during report downloads.
Kernels set fields individually, leaving padding in the scratch report
buffer uninitialized. Both report buffers are now cleared at allocation,
outside the timed steps. This was the only change after the cache comparison.

Compute Sanitizer reported no errors in the six contact elimination
tests for [memory access](validation/foot-assembly-l4/memcheck.txt),
[initialization](validation/foot-assembly-l4/initcheck.txt),
[races](validation/foot-assembly-l4/racecheck.txt) or
[synchronization](validation/foot-assembly-l4/synccheck.txt).

Reproduce with the [foot benchmark commands](../docs/development.md#gpu-foot-contact-benchmarks).
Use separate build trees for `2ad1874` and the revised source, with
the same CUDA architecture and build options. Run both executables on a
single GPU before comparing their CSVs.

## Frictional foot contacts on 2026-12-18

**All six passive foot-contact cases are within a factor of ten of Steel.
Steel leads by 5.07–7.95× at 12 iterations and 3.31–4.78× at 32.**

### Matched comparison

Median throughput in millions of world-steps/s at 4,096 worlds. Each engine
ran on a separate NVIDIA L4 allocation. The reference is
[Steel 0.4.0](https://github.com/skild-ai/steel/blob/v0.4.0/examples/pyproject.toml)
with its [pinned Newton fork](validation/feet-l4/newton.txt) and Warp 1.20.0.
Both engines synchronize each step. Times include collision detection,
constraint assembly, impulse solve and integration.

| Workload | Rapide | Steel 12 | Steel 32 | Steel 12 / Rapide | Steel 32 / Rapide |
| --- | ---: | ---: | ---: | ---: | ---: |
| G1 support | 0.289 | 1.467 | 0.955 | 5.07× | 3.31× |
| G1 landing | 0.310 | 1.764 | 1.159 | 5.69× | 3.74× |
| ANYmal C support | 0.547 | 3.688 | 2.261 | 6.74× | 4.13× |
| ANYmal C landing | 0.586 | 4.196 | 2.685 | 7.17× | 4.58× |
| H1 support | 0.276 | 1.706 | 1.016 | 6.18× | 3.68× |
| H1 landing | 0.262 | 2.082 | 1.252 | 7.95× | 4.78× |

The [Rapide trials](validation/feet-l4/feet.csv) use FP64 with warm start,
an initial ADMM penalty of 0.03 and the default 1e-8 tolerances. The
[Steel trials](validation/feet-l4/steel.csv) use fixed iteration budgets,
kinematics reuse, CUDA graph replay, explicit collision pairs and no contact
reduction. These are two different accuracy controls. Compare both speed
and motion. The workloads share geometry, mass properties, gravity, initial
conditions and timestep. Rapide detects sphere-plane contacts in a dedicated
kernel. Steel uses Newton's collision pipeline.

- **Support** begins at rest on a horizontal plane. There is no pose
  controller. The limbs can move and the base can settle under gravity.
- **Landing** starts at eight clearances from 3.0 through 4.4 mm with
  0.12 m/s forward and 0.25 m/s downward velocity. Worlds enter contact
  at different steps. The reported rate includes the airborne interval.
- Both cases run for 50 steps at 1 ms, with three trials and a reset after
  warm-up. The 10 warm-up steps, model construction, state transfers and
  diagnostics are outside the wall clock. Both use friction coefficient
  0.6, zero restitution and a 1 mm detection envelope.
- The [asset converter](../tools/convert_robot_assets.py) retains all eight
  G1 foot spheres and four ANYmal C foot spheres, including the transforms
  through welded links. Both engines represent each H1 sole box by four
  5 mm corner spheres. There are no other colliders, joint limits, motors,
  self-collisions or gait policy in these runs.

### Accuracy and contact load

The first three columns show the lowest signed sphere-plane gap in µm in
the **final state** over all worlds. Negative values mean penetration.
The joint column gives the largest final Rapide attachment gap in µm over
the eight starting variants. The last column counts ADMM iterations over
all worlds and steps including flight. A tiny sole gap alone says little
about joint position drift.

| Workload | Rapide | Steel 12 | Steel 32 | Joint gap | Mean / max iterations |
| --- | ---: | ---: | ---: | ---: | ---: |
| G1 support | -0.000382 | -4.51 | -0.355 | 7.98 | 12.3 / 25 |
| G1 landing | +0.00969 | -9.04 | -0.9 | 23.69 | 14.2 / 130 |
| ANYmal C support | +0.168 | +0.149 | +0.211 | 4.00 | 37.2 / 44 |
| ANYmal C landing | +0.244 | +0.72 | +0.671 | 11.38 | 34.7 / 108 |
| H1 support | -0.000189 | -25 | -0.903 | 6.36 | 46.3 / 229 |
| H1 landing | +0.00986 | -34.3 | -3.28 | 18.82 | 63.1 / 259 |

Every Rapide step passed the 1e-8 physical residual tests. This is a
velocity-level solve with finite integration drift. The largest sampled
final joint gap was 23.69 µm during G1 landing. The final average root
positions along x and z differed from Steel at 32 iterations by at most
9.89 µm across the six cases. That aggregate can hide differences between
worlds. We did not compare individual contact forces or peak penetration
during touchdown. The final G1 support step had eight contact candidates
and 0.319 N·s of summed normal impulse per world. All final states had
the expected candidate count and Rapide had positive total normal load
in every workload.

### Where the time goes

Mean milliseconds per **batch step** from a separate 50-step replay.
Detection includes synchronous device pose export and contact generation.
The next five columns are CUDA event timings. Recovery includes checking
the original coupled equations. Wall time is the median uninstrumented
trial divided by 50. Stage times can differ from the timed sum.

| Workload | Detect | Assemble | Eliminate | ADMM | Recover and verify | Apply | Wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 support | 0.06 | 3.56 | 5.44 | 1.43 | 1.66 | 1.41 | 14.17 |
| G1 landing | 0.06 | 3.33 | 4.99 | 1.62 | 1.40 | 1.36 | 13.21 |
| ANYmal C support | 0.06 | 1.89 | 1.62 | 2.79 | 0.59 | 0.55 | 7.49 |
| ANYmal C landing | 0.06 | 1.74 | 1.52 | 2.62 | 0.51 | 0.55 | 6.99 |
| H1 support | 0.06 | 2.97 | 4.65 | 4.54 | 1.38 | 1.02 | 14.83 |
| H1 landing | 0.06 | 2.77 | 4.26 | 6.38 | 1.16 | 1.00 | 15.65 |

On G1 support, forming the reduced system costs 5.44 ms and assembly
takes 3.56 ms. Together they account for about 64% of wall time. Even
eliminating all ADMM iterations could save only about 10%. Next exploit
the sparse coupling of each foot to its incident joints when constructing
the contact response columns. On ANYmal C and H1 landing, ADMM is the
largest single cost. Measure a sticking predictor on the reduced problem
and watch the worst sliding cases as well as steady support.

### Solver and validation

The G1 uses 115 joint rows plus 24 contact rows. The previous 128-row
contact limit could only reserve four frictional points. The new 160-row
limit admits all eight. The joint-only limit remains 128. The solver
retains maximal body states and rigid joint equations. It factors the
bilateral block and uses its response to form a 24-row
[Schur complement](../docs/design.md#contact-solve). The 115 joint impulses
are recovered after ADMM. A deficient block or more than 32 active contact
rows routes that world to full ADMM. Dense fallback storage still scales
quadratically in the reserved row count.

The [first reduced solve](validation/feet-l4/initial.csv) handled the
contact columns in a single warp. The [parallel version](validation/feet-l4/parallel.csv)
used four warps to process independent branches, skipped structural
joint zeros in assembly and coalesced the recovery reads. The final
version keeps the original scaled joint coefficients in packed form for
factorization and physical residual checks. On G1 support, recovery and
verification went from 6.46 to 3.23 to 1.66 ms. Throughput climbed from
162k to 250k to 289k world-steps/s. The first measurement already used
joint elimination. There is no old eight-contact G1 baseline at 128 rows.
Each variant used a separate L4 allocation, so these are indicative
changes. See [initial hardware](validation/feet-l4/initial-gpu.txt),
[parallel hardware](validation/feet-l4/parallel-gpu.txt),
[final hardware](validation/feet-l4/gpu.txt) and
[Steel hardware](validation/feet-l4/steel-gpu.txt).

The [eight-world penalty sweep](validation/feet-l4/probe-0.03.csv) checked
convergence before the timed run. A smaller penalty reduced ANYmal C
iterations but increased H1 landing iterations. See
[0.003](validation/feet-l4/probe-0.003.csv), [0.01](validation/feet-l4/probe-0.01.csv)
and [0.1](validation/feet-l4/probe-0.1.csv). Probe wall times are zero by
design. Only the 4,096-world runs measure throughput.

[CUDA tests](validation/feet-l4/cuda.txt) cover CPU parity in flight,
sticking and sliding, singular fallback, alternating per-world solver
selection, rollback and G1 momentum balance. The [fixture tests](validation/feet-l4/models.txt)
check the initial heights and joint assembly. Compute Sanitizer reported
no [memory errors](validation/feet-l4/memcheck.txt),
[races](validation/feet-l4/racecheck.txt) or
[synchronization errors](validation/feet-l4/synccheck.txt) in the new tests.
Run the [two launchers](../docs/development.md#gpu-foot-contact-benchmarks)
with `--feet` to reproduce the comparison.

## Parallel branch elimination on 2026-12-18

**G1 throughput improved 48.1% at 4,096 worlds and 39.9% at 65,536 worlds.**
On the [same L4](validation/branches-l4/gpu.txt), the 4,096-world step
fell from 3.017 to 2.037 ms. The FP64 sparse solve fell from
2.118 to 1.148 ms. The model still uses maximal coordinates and rigid
joints. The solver checks all 115 original equations before committing.

### Matched L4 measurements

Throughput is millions of world-steps/s. The baseline is commit
`0939b08`. All executables used identical inputs on one allocation.
The runtime-selection variant ran first, followed by the
[parallel solver](validation/branches-l4/parallel.csv) with specialized
memory access, then the [baseline](validation/branches-l4/baseline.csv).
Each measurement uses the median of three 50-step trials with a 1 ms timestep
and per-step synchronization. Ten warm-up steps, construction, resets
and state transfers are outside the timing. These are joint-only cases
without collision, ground contact or a control policy.

| 4,096 worlds | Baseline | Parallel | Gain | Solve before, ms | Solve after, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Franka FR3 | 5.277 | 5.616 | +6.4% | 0.500 | 0.454 |
| ANYmal C | 2.814 | 4.041 | +43.6% | 1.032 | 0.588 |
| G1 dual arm | 2.535 | 3.676 | +45.0% | 1.132 | 0.629 |
| Unitree H1 | 1.781 | 2.535 | +42.4% | 1.571 | 0.876 |
| Unitree G1 | 1.358 | 2.011 | +48.1% | 2.118 | 1.148 |
| Two-wrist payload | 1.690 | 1.991 | +17.8% | 1.128 | 0.768 |
| Inline-four | 1.868 | 2.170 | +16.1% | 1.066 | 0.755 |

The reference is the [earlier Steel 0.4.0 G1 sweep](validation/robots-l4/steel-g1/robots.csv)
on a different L4. The ratio is Steel throughput divided by current
Rapide throughput.

| G1 worlds | Baseline | Parallel | Gain | Steel | Ratio |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 1.358 | 2.011 | +48.1% | 5.416 | 2.69× |
| 8,192 | 1.331 | 1.936 | +45.4% | 4.589 | 2.37× |
| 16,384 | 1.321 | 1.886 | +42.8% | 3.970 | 2.10× |
| 32,768 | 1.311 | 1.856 | +41.6% | 3.018 | 1.63× |
| 65,536 | 1.292 | 1.808 | +39.9% | 2.866 | 1.59× |

The solve accounts for 56.2% of the final profiled G1 step at 4,096
worlds. Prediction and Jacobian assembly take 0.267 ms, matrix assembly
takes 0.419 ms, and impulse application and integration take 0.207 ms.
These CUDA events come from a separate pass. The next useful measurement
is the split between forward elimination, back substitution and residual
validation within the solve.

### What changed

The host still uses minimum-degree ordering and includes fill. For each
pivot it finds the earliest wave in which no other column touches any of
its rows. This check includes the remaining neighbors, since two limbs
can update the same diagonal or right-hand side at a junction. Each wave
has at most four pivots. One warp per world computes their reciprocals,
shares all Schur and right-hand side updates across 32 lanes, then
traverses the waves in reverse with eight lanes per column. Factor and
right-hand side indices fit in 16 bits even for a dense 128-row system.
All floating-point operations and the final physical residual check
remain FP64.

The schedule is derived from the actual connectivity. G1 needs 50 waves
for 115 pivots, H1 needs 45 for 95, ANYmal C needs 30 for 60, and the
dual-arm fixture needs 35 for 70. The single FR3 chain still needs 35 for
35. Its improvement comes from the kernel and data layout alone.

### Choosing how to split the work

Each experiment used a separate L4, with controls on the same device as
its candidate. Each row below reports G1 throughput in millions of
world-steps/s at 4,096 worlds. The experimental runner executed the
candidate, a forced single-branch variant, the scalar control and the
candidate again. Each observation is a median of three trials.

| Experiment | Parallel | Forced serial | Scalar control | Parallel repeat |
| --- | ---: | ---: | ---: | ---: |
| [One warp per five-row panel](validation/branches-l4/panels/parallel.csv) | 1.413 | 1.392 | 1.363 | 1.416 |
| [One warp shared across pivots](validation/branches-l4/waves/parallel.csv) | 1.980 | 1.392 | 1.358 | 1.975 |
| [Fixed column slots per wave](validation/branches-l4/compact/parallel.csv) | 2.026 | 1.375 | 1.357 | 2.024 |

The first design also slowed FR3 and ANYmal C. Sharing the warp improved
utilization on short columns. With the compact schedule, allowing four
pivots together raised G1 throughput by 47% over its
[forced serial control](validation/branches-l4/compact/serial.csv).
The production kernel uses this schedule for all sparse joint systems.

An [update order experiment](validation/branches-l4/order/trials.csv)
kept the kernels fixed and varied the update list at setup. Mode 0
interleaved the RHS and matrix updates, mode 1 grouped the RHS updates
first within each pivot, and mode 2 grouped them first within each wave.
Modes 3 and 4 sorted by destination and source respectively. The run
cycled through all five modes, then reversed the order. Mean G1 throughput
differed from mode 0 by less than 0.3% in all cases, so the solver emits
the updates directly in mode 0 order.

The [first complete sweep](validation/branches-l4/first/parallel.csv)
used one kernel that selected shared or device memory at runtime.
For the final sweep the host selects a specialized kernel at launch.
Relative to the [runtime-selection kernel](validation/branches-l4/original.csv)
on the same GPU, this added 4.8% on G1 at 4,096 worlds and 4.6% at
65,536. FR3 was 0.6% slower than the runtime-selection kernel. The
specialization keeps the existing 48 KiB shared-memory limit. Large dense
systems use a separate allocation for the factor and RHS.

### Correctness checks

Every final world passed the CPU maximal trajectory check. Across all
eleven rows of the suite, maximum state error was below 1.38e-12 and
the largest final unscaled residual was below 2.85e-14. The
[pose comparison](validation/branches-l4/pose-delta.csv) covers 624
final authored link frames from the five common robot trees. The largest
rotation difference relative to the baseline was below 2.1e-15 radians.

An [independent host check](validation/branches-l4/check_schedule.cpp)
replayed the packed operations for 768 systems from 1 to 128 rows,
including 407 with fill. The known-solution test checked for overlapping
writes and dependencies inside each wave. The [maximum solution error](validation/branches-l4/check_schedule.txt)
was 2.34e-15 or less.

All 23 local test suites and [32 CUDA test cases](validation/branches-l4/cuda.txt)
passed. Tests check independent writes, packed factor bounds, rank,
individual loaded robot impulses and rollback after rejection in the last
branch. CUDA Compute Sanitizer reported no errors in
[memcheck](validation/branches-l4/memcheck.txt),
[racecheck](validation/branches-l4/racecheck.txt) or
[synccheck](validation/branches-l4/synccheck.txt) on the targeted cases.

Reproduce the robot sweep with the [benchmark commands](../docs/development.md#larger-batches-and-articulated-mechanisms).
Use the following commands with the CUDA test executable to check the
branch kernel.

```bash
compute-sanitizer --tool memcheck --error-exitcode 7 build/Release/test_cuda 'CUDA branch*,CUDA sparse solve*,CUDA sparse joints*'
compute-sanitizer --tool racecheck --error-exitcode 7 build/Release/test_cuda 'CUDA branch*'
compute-sanitizer --tool synccheck --error-exitcode 7 build/Release/test_cuda 'CUDA branch*'
```

## Large robots and world-count sweeps on 2026-12-18

The 23-joint floating Unitree G1 now runs in maximal coordinates on the L4
at **1.36M world-steps/s at 4,096 worlds** and **1.29M at 65,536**.
In the matched size sweep Steel ran 3.98× and 2.22× faster respectively.
Rapide retained 95% of its 4,096-world throughput at 65,536 worlds.
Steel retained 53%. These are passive joint dynamics experiments without
ground contacts, control policies or rendering.

### Articulated mechanisms at 4,096 worlds

Numbers are millions of world-steps/s. The ratio is Steel throughput
divided by Rapide throughput. Bodies count moving links after fixed-link
aggregation. The initial column is the first working sparse solver.
The previous 32-row solver could not run these cases.

| Mechanism | Bodies | Rows | Rank | Initial | Rapide | Steel | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Franka FR3 | 7 | 35 | 35 | 3.327 | 5.277 | 20.046 | 3.80× |
| ANYmal C | 13 | 60 | 60 | 1.705 | 2.809 | 11.300 | 4.02× |
| G1 dual arm | 14 | 70 | 70 | 1.535 | 2.532 | 11.435 | 4.52× |
| Unitree H1 | 20 | 95 | 95 | 1.078 | 1.780 | 6.743 | 3.79× |
| Unitree G1 | 24 | 115 | 115 | 0.833 | 1.360 | 5.272 | 3.88× |
| G1 arms holding one payload | 15 | 76 | 76 | 1.446 | 1.713 | — | — |
| Inline-four crank mechanism | 9 | 65 | 53 | 1.677 | 1.869 | — | — |

The [five shared robot descriptions](../examples/models/robots/SOURCES.md)
come from a pinned Newton Assets revision. Both engines read the same
physical parameters, joint frames and eight sets of initial joint rates.
G1, H1 and ANYmal float under gravity. The arm bases are fixed.
The last two cases are Rapide-only closed loops. A 1 kg payload connects
both wrists through ball joints. The engine has four slider-cranks and a
prescribed piston force. Its 54 body velocities and 53 independent
constraints leave one degree of freedom. There is no combustion model.

[Initial run](validation/robots-l4/initial/robots.csv) ·
[Rapide results](validation/robots-l4/rapide/robots.csv) ·
[Steel trials](validation/robots-l4/steel/robots.csv) ·
[Final link pose comparison](validation/robots-l4/pose-errors.csv)

### Throughput versus world count

G1 uses FP64 SparseDirect. Four-bar uses MixedDirect with retries enabled.
Each pair of columns reports millions of world-steps/s followed by the
Steel/Rapide ratio. Steel's G1 size sweep was a separate run from the
five-robot suite, so the two 4,096-world observations differ.

| Worlds | G1 Rapide | G1 Steel | Ratio | Four-bar Rapide | Four-bar Steel | Ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 1.360 | 5.416 | 3.98× | 16.07 | 24.19 | 1.51× |
| 8,192 | 1.340 | 4.589 | 3.42× | 18.08 | 31.00 | 1.71× |
| 16,384 | 1.334 | 3.970 | 2.98× | 17.21 | 28.34 | 1.65× |
| 32,768 | 1.324 | 3.018 | 2.28× | 16.22 | 24.89 | 1.53× |
| 65,536 | 1.293 | 2.866 | 2.22× | 14.96 | 21.79 | 1.46× |

[Rapide four-bar](validation/robots-l4/rapide/scale.csv) ·
[Steel four-bar](validation/robots-l4/steel-four-bar/four-bar.csv) ·
[Steel G1](validation/robots-l4/steel-g1/robots.csv)

### Where the G1 time goes

At 4,096 worlds the median unprofiled step fell from 4.919 to 3.013 ms
across two L4 runs. The changes together raised throughput 63%.
These were separate allocations, so the comparison cannot isolate the
effect of one kernel change. Stage times are per batch step from
separately instrumented CUDA events.

| Stage | Initial ms | Final ms | Final share of profiled time |
| --- | ---: | ---: | ---: |
| Prediction and Jacobian rows | 0.435 | 0.266 | 8.9% |
| Matrix assembly and scaling | 0.888 | 0.416 | 13.9% |
| Factorization, substitution and residual | 2.733 | 2.116 | 70.4% |
| Impulse application and integration | 0.858 | 0.206 | 6.9% |

The first solver already used minimum-degree elimination and 945 physical
entries per G1 world out of 6,670 possible lower-triangle entries. It
needed no further fill. The optimized version reuses inverse-inertia
products across hinge rows, stores only the angular parts of their
Jacobians, applies only incident joint impulses to each body, encodes
row pairs with a fixed stride and reuses pivot reciprocals.

**Next target** is the serial sweep through 115 pivots. Test concurrent
elimination of independent limb branches or small joint blocks before
combining them at the torso. Preserve FP64 checks of every original row,
including redundant ones. SparseDirect has no dense retry. The separate
coupled ADMM path still budgets 128 total rows, leaving room for at most
four frictional contact slots on G1.

### Method and validation

- [Reproduction commands](../docs/development.md#larger-batches-and-articulated-mechanisms)
  use separate NVIDIA L4 allocations. Each observation is a median of
  three 50-step trials at 1 ms after warm-up. Timing includes synchronization
  per step and excludes construction, reset and state transfers. Use the
  stepping column in the four-bar CSV. The round-trip column also includes
  transfers.
- The reference uses [Steel 0.4.0's Newton pin](https://github.com/skild-ai/steel/blob/v0.4.0/examples/pyproject.toml),
  Warp 1.20.0, kinematic trees, one solver iteration and captured CUDA
  graphs. Steel's four-bar uses its sparse closure solver with
  `closure_direct_eps=1e-4`. These are matched local scenarios using the
  two engines' respective numerical methods, independent of published
  aggregate benchmark scores.
- Every final Rapide world was checked against its CPU maximal trajectory.
  Across the robot and engine suite the maximum state difference was
  1.38e-12 or less and the maximum final unscaled equation residual was
  below 2.85e-14. The largest final joint gap was 15.8 µm on the engine.
  Across 624 shared final link poses sampled at 4,096 worlds the largest
  Rapide–Steel differences were 20.6 µm and 1.14e-4 radians or less.
  All Steel four-bar trials passed the analytic closure and angle checks.
- [CUDA](validation/robots-l4/rapide/cuda.txt),
  [packing](validation/robots-l4/rapide/packing.txt) and
  [fixture](validation/robots-l4/rapide/models.txt) tests passed. Coverage
  includes the 128-row dense boundary, inconsistent redundant rows,
  rollback and per-row CPU impulse comparisons on 35- and 115-row chains.

## Per-world joint retries on 2026-12-18

**One near-singular four-bar in 4,096 now costs 8.7 µs per step.** The
previous penalty was 245.3 µs. With one rejection, throughput rose from
8.17M to **15.26M world-steps/s** on the [same NVIDIA L4](validation/per-world-l4/gpu.txt).
That retains 96.8% of the new no-retry rate. With no retries the new
path took 3.6 µs longer than the baseline, a 1.4% throughput loss.

### Matched 4,096-world results

The [raw trials](validation/per-world-l4/retry.csv) compare `2ea60f6`
with the original fallback build `00de748`, measured before rebasing
onto the 128-row solver changes. Rates are in millions of world-steps
per second.
All four matched pairs met the targets for 0, 1, 64 and 4,096 rejections
(15.7M, 15M, 14M and 8M/s respectively).

| Worlds rejected | Before, M/s | After, M/s | Before, µs/step | After, µs/step | Rate change |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 15.99 | 15.77 | 256.2 | 259.8 | −1.4% |
| 1 | 8.17 | 15.26 | 501.6 | 268.5 | +86.8% |
| 16 | 8.17 | 15.23 | 501.4 | 268.9 | +86.4% |
| 41 | 8.16 | 15.27 | 501.8 | 268.2 | +87.1% |
| 64 | 8.16 | 15.27 | 502.2 | 268.3 | +87.2% |
| 410 | 8.16 | 14.39 | 501.8 | 284.6 | +76.3% |
| 2,048 | 8.16 | 10.93 | 502.0 | 374.7 | +34.0% |
| 4,096 | 8.16 | 8.40 | 501.7 | 487.7 | +2.9% |

One through 64 rejections cost about the same. The FP64 work fits in a
small parallel launch. At 10%, 50% and 100% rejected, the incremental
costs rose to 24.8, 114.9 and 227.9 µs. At full rejection the new path
still saves a host round trip and an impulse application launch that
would have exited early.

### Scaling with rejection count

Each column gives the number or fraction of worlds that failed MixedDirect.
Values are millions of world-steps per second. The [CSV](validation/per-world-l4/retry.csv)
also gives exact counts, wall times, memory use and accuracy for each case.

| Worlds | Build | 0 | 1 | 16 | 64 | 1% | 10% | 50% | 100% |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | Before | 15.99 | 8.17 | 8.17 | 8.16 | 8.16 | 8.16 | 8.16 | 8.16 |
| 4,096 | After | 15.77 | 15.26 | 15.23 | 15.27 | 15.27 | 14.39 | 10.93 | 8.40 |
| 8,192 | Before | 17.93 | 8.85 | 8.85 | 8.81 | 8.79 | 8.84 | 8.85 | 8.88 |
| 8,192 | After | 17.89 | 17.55 | 17.35 | 17.31 | 17.32 | 16.15 | 11.86 | 8.94 |
| 16,384 | Before | 17.41 | 8.94 | 8.96 | 8.95 | 8.95 | 8.94 | 8.94 | 8.92 |
| 16,384 | After | 17.18 | 16.85 | 16.83 | 16.89 | 16.81 | 15.59 | 11.70 | 8.88 |
| 32,768 | Before | 16.37 | 8.66 | 8.68 | 8.69 | 8.67 | 8.67 | 8.64 | 8.67 |
| 32,768 | After | 16.43 | 16.29 | 16.29 | 16.36 | 16.18 | 15.14 | 11.48 | 8.59 |
| 65,536 | Before | 15.10 | 8.38 | 8.38 | 8.37 | 8.37 | 8.36 | 8.35 | 8.35 |
| 65,536 | After | 15.05 | 15.02 | 15.06 | 15.12 | 15.04 | 14.12 | 10.80 | 8.28 |

With one rejection the new solver retained 96.8–99.8% of its no-retry
rate. At 65,536 worlds the step took 4,363.7 µs with one rejection
and 4,354.0 µs with none. The small reversals at 16 and 64 rejections
are within the variation between trials. At 100% rejection, throughput
fell 0.5–0.9% below the baseline for the three largest sizes. A smaller
retry grid favors batches with few rejections.

**Retry frequency.** The healthy batches required no retries in 50
diagnostic steps. Every other case retried on all 50 steps. With N
near-singular starts the new solver retried exactly N worlds in FP64
Direct per step. The baseline retried every world. For one rejection
among 4,096, that is 50 Direct world solves across the pass, down from
204,800. Neither version invoked Eigen on this workload. The Eigen path
is exercised separately in the CUDA tests.

**Accuracy.** Both builds reported rank 17 throughout. The maximum
physical residual across all reported steps was 1.81e-16 and the
maximum final state error against CPU was 4.20e-14 for both builds.
All 20 original equations, including the three dependent rows, retained
the 1e-8 FP64 acceptance test. The rigid constraints have no compliance
or diagonal shift.

**Device memory.** The drop in free GPU memory was identical for both
builds at the resolution of `cudaMemGetInfo`. In ascending batch size
it was 116, 192, 340, 624 and 1,192 MiB. This measures the change from
just before construction through warmup, after initializing CUDA and
cuSOLVER with a one-world simulator. It includes allocator rounding and
does not measure peak memory. One additional 32-bit index per world
costs 16–256 KiB. The first queue reuses existing storage, and there
are no per-step allocations for retries.

### Choosing the FP64 launch

MixedDirect now submits a bounded FP64 kernel on the same stream. Each
warp reads the queue length on the device. An empty queue costs a kernel
launch and performs no FP64 solves. Direct and PCG leave only their
rejections for cuSOLVER. An Eigen retry is the only path that adds another
synchronized status read. The [solver design](../docs/design.md#gpu-backend)
describes the mapping back to each world's original impulses and report.

The [first sweep](validation/per-world-l4/initial.csv) on an
[L4](validation/per-world-l4/initial-gpu.txt) used four warps per retry
block, capped at 1,024 blocks. With 4,096 worlds it took 270 µs for
one rejection but 299 µs for 64, missing the 14M/s target for 64.
The first 64 rejected worlds occupied just 16 blocks.

A separate [launch sweep](validation/per-world-l4/launch.csv) on
[one L4](validation/per-world-l4/launch-gpu.txt) tested nine thread and
block limits in forward and reverse order. With one warp per block, the
same 64 worlds occupied 64 blocks. The 512-block limit kept the empty
launch short. Longer queues use a grid-stride loop. Times here average
the two three-trial medians for each configuration. The full-batch case
shows the tradeoff in choosing a smaller grid.

| Threads × max blocks | No retries, µs | 1 retry, µs | 64 retries, µs | 4,096 retries, µs |
| --- | ---: | ---: | ---: | ---: |
| 128 × 1,024 | 260.0 | 268.4 | 294.4 | 480.4 |
| 64 × 1,024 | 258.2 | 267.7 | 277.8 | 480.4 |
| **32 × 512** | **258.5** | **268.3** | **268.4** | **488.0** |

### Protocol and checks

The [Modal runner](validation/joint-retry/modal_retry.py) uses the
repository's CUDA image and links the same [benchmark](validation/joint-retry/retry.cpp)
against the checked-out library and the four baseline joint
solver files from `2ea60f6`. Run it from the repository root with access
to Modal and the baseline Git revision. The run uses billed L4 time.

```sh
uv run --locked --group modal modal run .notes/validation/joint-retry/modal_retry.py --output-dir build/retry-l4
```

Each world has a planar four-bar with three moving bodies and four spatial
hinges. Gravity is zero and the crank torque is 1 N·m. The last N worlds
start at 0.002 rad and the others at 0.7 rad. The step is 1 ms with
Baumgarte factor 0.2. Percentage counts round to the nearest integer.
Each case warms up for 10 steps. Each of three timed trials resets the
initial states and measures 50 synchronized steps with data resident on
the GPU. Uploads, final downloads and the diagnostic pass are outside
these intervals. The CSV records all three wall times in ms and derives
the per-step time and rate from their median. At 4,096 worlds the two
binaries alternate order over four matched pairs. The tables use the
mean of the four median times and compute throughput from that mean.
Each larger batch size uses one pair.

An untimed 50-step pass checks every world's fallback flag, rank and
maximum unscaled FP64 residual on every step. For MixedDirect, each
`used_fallback` marks one Direct retry. A linker wrapper counts systems
actually passed to cuSOLVER. The `direct_steps` and `eigen_steps` columns
count steps with at least one retry at that level. The corresponding
`*_world_steps` columns sum the numbers of worlds retried.
The two distinct inputs have independent CPU maximal-coordinate
trajectories. Every trial and the diagnostic pass compare every body's
final position, orientation, linear velocity and angular velocity with
the matching CPU result.

The [CUDA suite](validation/per-world-l4/cuda.txt) passed 591,356 assertions
in 28 cases on the benchmark device. All [seven packing cases](validation/per-world-l4/packing.txt)
passed. Tests compare accepted impulses and diagnostics with strict
single-world GPU runs and compare resulting motion against independent
CPU worlds. Both Eigen reconstruction layouts handle noncontiguous
retries. Tests also exercise strict rejection, two consecutive failed
steps, subsequent recovery and overflow after successful solves.

All [22 local CTest suites](validation/per-world-l4/ctest.txt) passed.
[CUDA Compute Sanitizer](validation/per-world-l4/memcheck.txt) reported
zero memory errors on a [separate L4](validation/per-world-l4/memcheck-gpu.txt).
The five tests covered the 4,099-world sparse and full retries, compact
hinge recovery, PCG iteration exhaustion, integration overflow and a
67-world batch with three different final solvers. Reproduce the memory
check in the CUDA image with the following command.

```sh
compute-sanitizer --tool memcheck --error-exitcode 7 build/Release/test_cuda 'CUDA sparse*,CUDA selective*,CUDA compact hinges recover*,CUDA PCG iteration*,CUDA joint integration overflow*'
```

## Deferred retry checks and shared hinge responses on 2026-12-18

At 4,096 tilted four-bars, **MixedDirect with retries went from 14.79M
to 16.32M world-steps/s (+10.4%)** in a matched L4 comparison. Deferring
the status read saved 13.9 µs per batch step. Reusing the angular response
for diagonal scaling saved another 12.2 µs. Both changes improved the
mixed and FP64 direct results in all six rounds. The mechanism still
uses maximal body coordinates, rigid hinges and an FP64 acceptance check
of all 20 original equations with a 1e-8 tolerance.

| Millions of world-steps/s | 9220606 | Deferred read | Also share response | Total gain | Max final error vs CPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| PCG | 3.08 | 3.12 | 3.12 | +1.3% | 1.23e-9 |
| Direct | 9.46 | 9.82 | 10.05 | +6.3% | 2.48e-13 |
| MixedDirect | 14.79 | 15.57 | 16.32 | +10.4% | 2.13e-10 |
| MixedDirect, retries disabled | 15.55 | 15.49 | 16.31 | +4.9% | 2.13e-10 |

The [paired measurements](validation/joint-retry-l4/paired.csv) used
[one L4](validation/joint-retry-l4/comparison-gpu.txt) for all three builds.
The [prior Steel 0.4.0 run](validation/steel-l4/steel/four-bar.csv) on a
separate L4 reached 24.20M/s, **1.48×** the new paired MixedDirect rate.
Steel used FP32 and graph replay. Rapide synchronized each step. Both
passed the same final crank angle and loop closure checks on this
[joint-only workload](benchmarks/steel.md).

Independent standard sweeps from 1 to 4,096 worlds confirmed
[15.58M/s with the deferred read](validation/joint-retry-l4/benchmark.csv)
and [16.30M/s with both changes](validation/joint-retry-l4/response-standard-benchmark.csv)
at the largest batch size. Including one upload of states and forces
and the final state download over 50 steps gave 11.36M/s and 10.96M/s.
Transfers varied between the two L4 runs, from 4.88 to 6.12 ms. The
paired speedup above measures stepping with data resident on the device.

### Where the mixed step goes

| µs per 4,096-world step | 9220606 | Deferred read | Both changes | Final profile share |
| --- | ---: | ---: | ---: | ---: |
| Body prediction, Jacobians and right-hand side | 90.4 | 90.9 | 65.3 | 26.5% |
| Matrix assembly | 67.4 | 67.4 | 81.4 | 33.0% |
| Factor, solve, refine and check residual | 82.9 | 71.6 | 71.6 | 29.0% |
| Empty reconstruction interval | 2.1 | 1.8 | 1.9 | 0.8% |
| Impulse application and integration | 27.9 | 26.5 | 26.4 | 10.7% |
| **Synchronized wall time** | **277.0** | **263.1** | **250.9** | |

CUDA event profiles run separately from wall timing. The first solve
interval includes the status read. Diagonal scaling moved from the row
kernel to the matrix kernel in the last build. Compare the first two
intervals together. They fell from 158.4 to 146.7 µs with response reuse.
The matrix kernel now takes the largest share. Within the compact
four-hinge path, 20 threads each handle both endpoints of one row. The
same 40 inverse-inertia products supply the diagonal and the rest of the
matrix. The block stores 20 scales in 160 additional shared bytes.

### One near-singular world can halve throughput

In the [retry measurements](validation/joint-retry-l4/retry.csv), a single
near-singular four-bar requiring FP64 every step took almost as long as
4,096 such mechanisms. That version retried the entire batch in FP64.
These cases measure the cost when a retry is needed, independent of how
often it occurs in a typical simulation.

| Near-singular worlds out of 4,096 | 9220606, M/s | Deferred read, M/s | Both changes, M/s | Steps retried |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 14.55 | 15.37 | 16.01 | 0/50 |
| 1 | 7.78 | 7.96 | 8.18 | 50/50 |
| 64 | 7.77 | 7.97 | 8.17 | 50/50 |
| 4,096 | 7.77 | 7.98 | 8.16 | 50/50 |

Every checked report had rank 17. The largest unscaled residual was
1.81e-16 and the largest final state error against CPU was 4.20e-14.
The per-world measurements above revisit this case with selective retries.

### Execution and validation

The host now queues solve and integration together. Stream ordering makes
the completed solve flag visible to the impulse kernel. If any world
fails, that kernel returns before modifying predicted state. The host
reads separate solve and integration flags in one 8-byte transfer. This
allows whole-batch retries from the same prediction. An overflow during
integration aborts the step. All physical equations still have to pass
the FP64 check before the simulator commits time, state and reports.

The deferred read passed [CUDA tests](validation/joint-retry-l4/cuda.txt)
and [packing tests](validation/joint-retry-l4/packing.txt). With both
changes, all [26 CUDA cases](validation/joint-retry-l4/response-standard-cuda.txt)
and [7 packing cases](validation/joint-retry-l4/response-standard-packing.txt)
passed on the L4. These include forced eigen recovery, a single rejected
world with 256 other worlds in motion and integration overflow after a
successful solve.

### Local checks

An instrumented CPU harness counted calls to `cudaStreamSynchronize`
inside `step` on two four-bars. The [status trace](validation/joint-retry/host-status.csv)
also records the number and size of status transfers. The before column
uses 9220606. The after column includes the device guard.

| Step | Waits before | Waits after |
| --- | ---: | ---: |
| Successful PCG, Direct or MixedDirect with retries | 2 | 1 |
| MixedDirect with one near-singular world, successful FP64 retry | 3 | 2 |
| MixedDirect with retries disabled, success or rejection | 1 | 1 |

All 22 local CTest suites passed. A temporary macOS arm64 harness ran
[six targeted cases](validation/joint-retry/host-cases.txt) with the C++
batch implementation, CPU substitutes for runtime calls, 32 host threads
for warp operations and Eigen for cuSOLVER. The tests include one rejected
world out of 257, motion in the other worlds, an integration overflow
after a successful solve, strict rollback and dense eigen recovery.
Clang parsed the host and device code using stand-in CUDA declarations.

A [two-world emulation](validation/joint-retry/host-retry.csv) of the
retry benchmark used one warmup step, one 50-step trial and one 50-step
diagnostic pass. With either one or two near-singular starts, the batch
retried on all 50 steps. With two ordinary starts it never retried.
Maximum final error vs CPU was 1.65e-14 across these runs. Emulation
timings are omitted.

### Reproducing the GPU comparisons

Build three binaries with identical optimization flags. The CSV label
`before` denotes 9220606, `after` denotes f0bc0d8 and `response` applies
the [shared response patch](validation/joint-retry/shared-response.patch)
to f0bc0d8. That patch is now in the production kernel. Run all six
permutations of the three binaries on one L4, once per order. For each
mode, warm up for 10 steps and take the median of three synchronized
50-step trials at 1 ms. Compute throughput as 204,800 world-steps divided
by the mean of the six median times in seconds.

- Apply the [paired benchmark patch](validation/hinge-rows-l4/paired.patch)
  to each build. Compile with `CPLUS_INCLUDE_PATH=/usr/local/cuda/include`.
  The CPU reference repeats across 129 distinct starts and loads.
- Build the original retry benchmark from
  `git show 2ea60f6:.notes/validation/joint-retry/retry.cpp` as a separate
  executable linked like `gpu_joint_benchmark`. It uses 4,096
  planar four-bars, zero gravity and a unit crank torque. Near-singular
  worlds start at 0.002 rad and the others at 0.7 rad. An untimed pass
  checks fallback, rank and residual every step. Each final state must
  agree with the CPU within 1e-8.

In a [local assembly check](validation/joint-retry/host-assembly.csv),
the prototype and control produced identical bytes for the 20 scales,
20 right-hand sides and both sets of 135 matrix entries per world.
Each of three batches had 4,096 tilted four-bars, with angles uniformly
spaced from 1e-5 to π − 1e-5 radians. Coupler mass and inertia were scaled
by 0.001, 1 or 1,000. This check used CPU arithmetic for the kernels.

## Hinge Jacobians and impulse application on 2026-12-18

At 4,096 tilted four-bars on an NVIDIA L4, **MixedDirect reached 14.76M
world-steps/s** with retries enabled. The [standard benchmark](validation/hinge-rows-l4/benchmark.csv)
on [this L4](validation/hinge-rows-l4/gpu.txt) swept 1 to 4,096 worlds.
At the largest batch FP64 direct reached 9.42M/s and mixed with
retries disabled reached 15.60M/s. Including one upload
of states and forces and a final state download, mixed with retries
enabled reached 9.98M/s.

[Steel 0.4.0](validation/steel-l4/steel/four-bar.csv) reached 24.20M/s
on a separate L4 with FP32 dynamics and graph replay, 1.64×
the new mixed result. Rapide synchronized every step. Both engines
kept final closure gap below 1e-4 m and crank angle error below 1e-4 rad.
The [comparison protocol](benchmarks/steel.md) describes the three moving
links, four spatial hinges, 1 ms step and different
internal solvers. This comparison excludes contacts.

### Paired comparison with 41787e7

| Solver | Before, M world-steps/s | After, M world-steps/s | Change | After, ms/step | Max final error vs CPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| PCG | 3.05 | 3.08 | +1.0% | 1.330 | 1.23e-09 |
| Direct | 8.44 | 9.41 | +11.5% | 0.435 | 2.48e-13 |
| MixedDirect | 12.42 | 14.68 | +18.2% | 0.279 | 2.13e-10 |
| MixedDirect, retries disabled | 13.07 | 15.57 | +19.1% | 0.263 | 2.13e-10 |

The [paired run](validation/hinge-rows-l4/paired.csv) used a second
[L4](validation/hinge-rows-l4/paired-gpu.txt) for both versions. Apply
the [benchmark patch](validation/hinge-rows-l4/paired.patch) to both
versions, build `gpu_joint_benchmark` with
`CPLUS_INCLUDE_PATH=/usr/local/cuda/include` and run the binaries in
old, new, new, old order twice. The CSV adds the `version` column.
The harness repeats CPU references for the 129 distinct starts and loads.
Each run warms up for 10 steps and takes the median of three synchronized
50-step trials. Compute throughput from the mean of four median wall
times per version, excluding transfers.

| MixedDirect interval, µs per batch step | Before | After | New share |
| --- | ---: | ---: | ---: |
| Predict bodies, assemble rows, RHS and scales | 119.5 | 90.5 | 33.2% |
| Form scaled and physical matrices | 67.1 | 67.4 | 24.7% |
| Factor, solve, refine, check residual and decide retry | 85.2 | 84.5 | 31.0% |
| Unused eigen reconstruction interval | 2.1 | 2.2 | 0.8% |
| Apply impulses and integrate | 49.4 | 28.2 | 10.3% |

Prediction and row assembly now take about as long as the solve and
retry decision. With retries disabled, the solve interval took 71.6 µs.
The 12.9 µs difference estimates the opportunity from avoiding a mid-step
status read on successful steps. These are separate CUDA event profiles,
so the difference can include scheduling and timing overhead. Throughput
comes from synchronized wall timing with profiling off.

### Changes to the kernels

The five rows of each hinge share their endpoints' rotation matrices.
The logarithm and the inverse left Jacobian use the same quaternion
half-angle. The linear axes are fixed, so the compact path stores only
the angular components, with adjacent worlds contiguous in memory. The
integration kernel applies all five impulses of a hinge together.

The Jacobian row buffer fell from 8.125 MiB to 3.75 MiB. For the entire
mixed batch, the drop in free device memory from just before construction
through warmup went from 122 to 116 MiB. This includes allocator rounding.
We did not measure peak usage.

### Accuracy

The [CUDA tests](validation/hinge-rows-l4/cuda.txt) include an additional
33-world chain with offset centers of mass, rotated attachment frames,
alternating joint endpoint order and different loads. Both direct modes
must match the CPU within 1e-8 after 50 steps with retries disabled.
Forced eigen retries cover both thread and warp reconstruction after
recovering the fixed axes. The [packing tests](validation/hinge-rows-l4/packing.txt)
check the rotation logarithm and inverse left Jacobian at zero, either
side of the series switch and near π for both quaternion signs.
All 22 local CTest suites passed. Direct modes still check every original
equation in FP64 at 1e-8. The bodies retain maximal coordinates and the
hinge impulses remain unregularized. The default solver remains Eigen. Select
[`JointSolver::MixedDirect`](../docs/development.md#joint-solver-options)
for the fastest measured mode with retries.

### Separating prediction and joint rows

Before changing the kernels, [event probes](validation/hinge-rows-l4/breakdown.csv)
put body prediction at **11.0 µs** and row assembly at **108.2 µs**. To
study row costs, an extra kernel did part of the work on the predicted
poses. The complete row kernel then overwrote the probe results before
solving. Each line below times just that first kernel in a profiled pass.

| Probe on the original four-bar | µs/step |
| --- | ---: |
| Full row kernel replica | 108.3 |
| Skip diagonal and scale | 95.7 |
| Omit Jacobian row writes, keep RHS and scales | 97.4 |
| Keep RHS only | 73.4 |
| Joint geometry, saving moment arms, gap, angular error and coefficient | 35.4 |

Skipping scales saved about 13 µs and omitting the row writes saved about
11 µs in isolation. Removing both saved 35 µs. These estimates overlap
because changing the kernel changes register use, scheduling and the
instructions the compiler can eliminate. Only the variants that do all
the work count as throughput results.

### What helped

The exploratory runs disabled retries. Each sweep used one L4 and ran
variants in forward and reverse order. The times below average both
three-trial medians, with independent CUDA event measurements for stages.
The `m_` and `d_` prefixes denote mixed and FP64 direct solves. The
`probe_ms` column measures an empty event interval outside the five
diagnostic variants.

- In the [row sweep](validation/hinge-rows-l4/breakdown.csv), writing only
  angular coefficients, specializing the hinge diagonal and reusing the
  quaternion half-angle cut mixed row assembly to 89.0 µs from 108.2 µs.
- In the [storage sweep](validation/hinge-rows-l4/layout.csv), the
  `world_last` variant stored each angular component contiguously across
  worlds. It also applied five impulses per hinge together. Application
  and integration took 25.9 µs vs 47.1 µs for the original layout. The full
  mixed step took 268 µs vs 313 µs. The sweep compared six layouts for
  storing the same six doubles per row.
- In the [rotation sweep](validation/hinge-rows-l4/geometry.csv), holding
  the layout fixed, sharing rotation matrices across the five rows cut
  row assembly from 87.9 to 75.3 µs. A version assuming identity joint
  frames reached 68.6 µs on this mechanism. We kept the general transform
  to support arbitrary attachment orientations with one implementation.

## Earlier compact four-hinge matrices on 2026-12-18

At 4,096 tilted four-bars on one NVIDIA L4, sharing angular responses and
packing connected blocks increased **mixed throughput by 20.7%** and
**FP64 direct throughput by 15.1%**. Mixed matrix assembly fell from
134.2 to 66.7 µs per step. Both modes still use independent body state,
unregularized joint impulses and an FP64 check of all 20 physical equations
against 1e-8. The solver selection is unchanged. Use
[`JointSolver::MixedDirect`](../docs/development.md#joint-solver-options)
for the fastest mode with retries.

| Paired runs, 1 ms timestep | Dense, M world-steps/s | Compact, M world-steps/s | Compact ms/step | Max error vs CPU |
| --- | ---: | ---: | ---: | ---: |
| Direct | 7.35 | 8.46 | 0.484 | 2.62e-13 |
| MixedDirect | 10.28 | 12.41 | 0.330 | 2.13e-10 |
| MixedDirect, retries disabled | 10.75 | 13.20 | 0.310 | 2.13e-10 |

For the [paired comparison](validation/hinge-band-l4/paired.csv) a
[benchmark patch](validation/hinge-band-l4/paired.patch) toggled only
the compact path in the same binary on [one L4](validation/hinge-band-l4/paired-gpu.txt).
Each mode ran dense, compact, compact, dense, repeated twice. Rates use the
mean of the four median stepping times per layout, excluding transfers.
The dense control retains the 20-row banded factorization from 63031aa.
CPU references for the 129 distinct starting configurations and loads
repeat across the batch. Build the patched benchmark with
`CPLUS_INCLUDE_PATH=/usr/local/cuda/include` for the memory probe.

The earlier [Steel 0.4.0 direct loop result](validation/steel-l4/steel/four-bar.csv)
was 24.20M/s on a separate L4, **1.95×** the paired MixedDirect result
with retries enabled. Steel ran in FP32 with graph replay, three tree
hinges and a loop constraint. Both engines passed the common closure and
crank angle checks. This measures a single joint-only scene. See the
[protocol](benchmarks/steel.md) for the differences from Skild's metrics.

### Where the time goes

| MixedDirect CUDA interval, µs/step | Dense | Compact | Compact share |
| --- | ---: | ---: | ---: |
| Predict and assemble rows, RHS and scales | 119.4 | 119.9 | 37.3% |
| Assemble matrices | 134.2 | 66.7 | 20.7% |
| Factor, solve, refine, check residual and decide retry | 85.2 | 82.8 | 25.8% |
| Unused eigen reconstruction interval | 2.2 | 2.2 | 0.7% |
| Apply impulses and integrate | 49.5 | 49.9 | 15.5% |

These are separate profiled passes. Event times can differ from synchronized
wall time. Prediction and row assembly were the largest mixed interval.
This motivated the row measurements above. FP64 spent half the profiled
step in the factorization and solve interval.

### Storage, retries and correctness

Direct modes select compact storage for four hinges with the full block
tridiagonal pattern of shared moving bodies in model order. A moving hub,
a missing neighbor connection or a different joint layout keeps the general path.
The compact kernel writes 135 scaled and 135 physical doubles per world,
8.44 MiB total at 4,096 worlds. With retries enabled it reserves 12.5 MiB
to fit a dense eigen input, down from two 12.5 MiB buffers. On eigen retry
the original rows and scales rebuild that input in place. Strict modes
skip eigensolver setup and workspace allocation.

The [paired CSV](validation/hinge-band-l4/paired.csv) records the change
in free device memory from just before batch construction to the end of
warmup. It fell from 136 to 122 MiB with retries and from 54 to 36 MiB
for strict mixed precision. This includes other
batch allocations and allocator rounding. It does not measure peak usage.
Both strict controls in this comparison omit the eigen workspace.

The [unpatched benchmark](validation/hinge-band-l4/benchmark.csv) on
[a separate L4](validation/hinge-band-l4/gpu.txt) swept 1 to 4,096 worlds.
Each run used 10 warmup steps and three synchronized 50-step trials.
At 4,096 worlds, median stepping rates were 8.41M/s for FP64, 12.38M/s
for mixed precision and 13.04M/s for strict mixed precision. Including
one upload and final download, mixed reached 9.90M/s. All trials matched
the CPU within 1e-8. Direct modes reported rank 17 and no final-step retry.
The strict run would reject a failed solve at any step.

All 22 local CTest suites, [packing tests](validation/hinge-band-l4/packing.txt)
and [24 CUDA cases](validation/hinge-band-l4/cuda.txt) passed. The new
checks cover every packed address and inactive warp lane, two consecutive
forced eigen retries in a five-link chain, strict rollback and a return
to a successful compact step after either outcome.

### Storage and assembly experiments

Packing by itself did little for throughput. Reusing the angular response
of each joint endpoint accounted for most of the gain. One CUDA block
computes 40 inverse-inertia products per world and shares them across
the 135 distinct matrix entries. Hinge translation rows are signed unit
axes, so matching axes determine the linear contribution. Each solve warp
keeps the unscaled rows for refinement and the final FP64 residual.

| Experimental variant at 4,096 worlds | Mixed ms/step | FP64 ms/step |
| --- | ---: | ---: |
| [Storage sweep](validation/hinge-band-l4/compact.csv), dense control | 0.383 | 0.540 |
| Only 135 unscaled entries, rescale in solve | 0.400 | 0.555 |
| Both sets of 135 entries, original assembly | 0.384 | 0.537 |
| [Assembly sweep](validation/hinge-band-l4/tiles.csv), dense control | 0.383 | 0.543 |
| 135 entries per matrix, simplify linear terms | 0.363 | 0.515 |
| Also share angular responses | 0.318 | 0.472 |
| [Scale placement sweep](validation/hinge-band-l4/reuse.csv), shared with dense output | 0.314 | 0.477 |
| Shared with 135 entries per matrix | 0.317 | 0.469 |
| Move scaling into matrix assembly, 250 entries per matrix | 0.314 | 0.470 |

The dense and 250-entry alternatives gained less than 1% over 135 entries
in mixed precision and needed larger buffers. These experiments disabled
retries and used the mean of the two median step times from forward and
reverse variant orders on one L4 per sweep. In the CSVs, `m_` and `d_`
denote mixed and FP64 direct, respectively. Numeric suffixes count slots
per matrix. `single` stores only physical entries, `dual` stores both,
`axis` simplifies hinge linear terms and `tile` shares angular responses.
`lazy` moves diagonal computation out of row assembly, `scale` computes
both matrices inside the block and `plain` retains general linear dot
products. Use `204800000 / wall_ms` for stepping throughput in these
sweeps. The original throughput field includes transfers.

## Earlier mixed-precision results on 2026-12-18

At 4,096 tilted four-bars on an NVIDIA L4, **MixedDirect reached
10.28M world-steps/s** with retries enabled. That is 1.75×
the earlier FP64 direct baseline and 1.41× the new FP64 direct mode.
Steel 0.4.0 was 2.35× faster on this joint-only workload. The default
remains Eigen. Select `gpu::JointSolver::MixedDirect` in
[`JointSolverOptions`](../docs/development.md#joint-solver-options)
to use the mixed path.

| Tilted four-bar, 1 ms timestep | Batch ms/step | World-steps/s | Steel / Rapide | Max final state error vs CPU |
| --- | ---: | ---: | ---: | ---: |
| [Earlier FP64 direct](validation/direct-l4/benchmark.csv) | 0.697 | 5,872,920 | 4.12× | 2.62e-13 |
| FP64 direct | 0.560 | 7,312,079 | 3.31× | 2.62e-13 |
| Mixed direct | 0.398 | 10,284,073 | 2.35× | 2.13e-10 |
| Mixed direct, retries disabled | 0.382 | 10,730,106 | 2.26× | 2.13e-10 |
| [Steel 0.4.0, direct loop](validation/steel-l4/steel/four-bar.csv) | 0.169 | 24,199,802 | 1× | — |

[Rapide measurements](validation/mixed-l4/benchmark.csv) use the median
of three 50-step runs after 10 warmup steps. Each step synchronizes.
`stepping_world_steps_per_second` excludes transfers. Including a state
and force upload and a final state download, mixed throughput was
8.44M/s. The three new modes ran on [one L4](validation/mixed-l4/gpu.txt).
The baseline and Steel used separate L4 instances. Steel used FP32, three
tree hinges, one closure and CUDA graph replay. Both engines passed the
same final closure and crank-angle checks. This comparison covers one
mechanism and excludes contacts. See the [benchmark protocol](benchmarks/steel.md)
for how it differs from Skild's published metrics.

### Where the time went before compact assembly

| CUDA interval per batch step | FP64 direct, ms | Mixed direct, ms | Mixed share |
| --- | ---: | ---: | ---: |
| Predict bodies, assemble rows, RHS and scales | 0.1205 | 0.1204 | 30.7% |
| Assemble the constraint matrix | 0.1347 | 0.1346 | 34.3% |
| Factor, solve, refine if mixed, check residual and decide retry | 0.2441 | 0.0859 | 21.9% |
| Unused eigen reconstruction interval | 0.0021 | 0.0021 | 0.5% |
| Apply impulses and integrate | 0.0499 | 0.0495 | 12.6% |

Assembly accounts for **65.0%** of profiled mixed time. The matrix is
the largest single interval. Row and matrix assembly alone take 0.255 ms
against Steel's entire 0.169 ms step. These stages come from a separate
instrumented pass and can include host launch gaps. This motivated the compact assembly
experiment above.

### Accuracy and retries

Body poses and twists stay independent. The new direct schedule checks
which rows share moving bodies before skipping off-band updates. A 20-row
hub with four attached links still uses dense elimination. All-revolute
models can unroll the five rows per hinge independently of this choice.

MixedDirect factors and solves in FP32, then solves once more with the
same factors for the correction from the FP64 residual. Assembly, state,
impulse accumulation, integration and the final check on **every** unscaled
equation stay FP64. No compliance is added. The FP32 scaled pivot cutoff
has a 1e-4 floor. A weak independent direction can be omitted when its
residual is already within tolerance, so rank and individual impulses
can differ from FP64. A failed check retries the batch with FP64 direct,
then Eigen. An exhausted retry chain or failed strict step rolls back.

The [CUDA suite](validation/mixed-l4/cuda.txt) covered 300 steps with 129
four-bars and retries disabled, a 20-row moving hub, a weak-pivot case
that required a full-batch FP64 retry, and rollback for incompatible rows.
A separate 50-step test compared against Eigen down to a 1e-4 rad starting
angle with retries enabled for mixed precision. The benchmark verified
rank 17 and no final-step retry on the direct paths. The strict mixed
run completed every step with retries disabled. The [packing tests](validation/mixed-l4/packing.txt)
and all 22 local CTest suites passed.

### Which changes helped

Each experiment ran on an L4 with retries disabled. Timings below are
for complete 4,096-world steps, excluding transfers. For each paired
comparison, we averaged the two median wall times from the forward and
reverse orders on the same GPU. Each median covers three 50-step trials.
The [pivot experiment](validation/mixed-l4/pivots.csv) ran the successful
mixed mode once for three trials. The scratch benchmarks reused the 129
distinct CPU references across the repeated starts and loads.

| Experiment | Control, ms | Candidate, ms | Decision |
| --- | ---: | ---: | --- |
| [20 rows and block elimination](validation/mixed-l4/fusion.csv) vs 24-row FP64 kernel | 0.677 | 0.564 | Use the guarded 20-row schedule |
| Fuse FP64 matrix assembly and elimination | 0.564 | 0.581 | Keep separate kernels |
| [Mixed with one correction](validation/mixed-l4/storage.csv) vs banded FP64 | 0.578 | 0.402 | Offer mixed precision explicitly |
| Fuse matrix assembly with mixed solve | 0.402 | 0.425 | Keep separate kernels |
| Keep only the unscaled matrix, rescale during mixed solve | 0.402 | 0.411 | Keep both matrices |
| Preserve structural zeros between mixed steps | 0.402 | 0.390 | Clear initially and after any eigen attempt |
| [Unroll hinge rows and group by world](validation/mixed-l4/hinges.csv) | 0.393 | 0.382 | Apply to all-revolute batches |
| Add a warp per 5×5 matrix block to that hinge kernel | 0.382 | 0.377 | Leave experimental for a roughly 1% gain |

Unrefined FP32 [failed the velocity check](validation/mixed-l4/fusion.txt).
A [sample of rejected worlds](validation/mixed-l4/pivots.txt) shows a
4.29e-7 residual. After one correction, sampled residuals were below
1.73e-10, but rounding on redundant rows produced scaled pivots as
negative as −2.35e-5. Raising the FP32 pivot cutoff from 1e-5 to 1e-4
allowed all 50 steps to pass at 10.16M/s. The final physical tolerance
stayed at 1e-8. The [first production run](validation/mixed-l4/before-hinges-benchmark.csv)
without the hinge assembly change reached 9.90M/s with retries enabled.
The scratch CSV throughput fields include transfers. Derive stepping
throughput from `204800000 / wall_ms` for these 4,096-world runs.

## Earlier FP64 joint results on 2026-12-18

At 4,096 worlds, the new FP64 direct solver reached **5.87 million
world-steps/s** on the tilted four-bar. That is 3.55× the previous PCG
throughput and within a factor of 4.12 of Steel 0.4.0's direct loop solver.
The optimized PCG path also cleared the 10× target. The default remains
the eigen solver.

| Four-bar, 1 ms timestep | Batch ms/step | World-steps/s | Steel / Rapide | Max state error vs CPU |
| --- | ---: | ---: | ---: | ---: |
| Previous PCG with fallback | 2.474 | 1,655,509 | 14.62× | 1.24e-9 |
| Shared assembly, PCG with fallback | 1.369 | 2,992,811 | 8.09× | 1.24e-9 |
| Shared assembly, direct with fallback | 0.697 | 5,872,920 | 4.12× | 2.62e-13 |
| Steel 0.4.0, direct loop | 0.169 | 24,199,802 | 1× | — |

Each entry uses the median stepping time for three 50-step runs,
synchronized each step. The two new Rapide modes ran on the same L4.
The earlier baseline and Steel ran on other L4 instances.
Both engines passed the same closure and crank-angle thresholds.
Rapide also checks each body against the CPU maximal solver. Steel uses
FP32 and graph replay with three tree hinges and a closure constraint.
These numbers describe one mechanism. They do not measure jointed robots
in contact or Skild's heterogeneous benchmark.

Set `options.solver = gpu::JointSolver::Direct` on the
`gpu::JointSolverOptions` passed to `gpu::BatchSimulator`. The [benchmark
CSV](validation/direct-l4/benchmark.csv) includes transfers in its throughput
column. For comparison with Steel use 204,800,000 divided by `wall_ms` at
4,096 worlds. Including transfers, the direct run reached 5.03M/s.
See the [original comparison and commands](benchmarks/steel.md),
[device](validation/direct-l4/gpu.txt), [CUDA tests](validation/direct-l4/cuda.txt)
and [assembly tests](validation/direct-l4/packing.txt).

### Time per batch step on the new direct path

| CUDA interval | ms | Share of profiled time |
| --- | ---: | ---: |
| Predict bodies and assemble joint rows, RHS and scale | 0.133 | 19.2% |
| Fill constraint matrix | 0.148 | 21.5% |
| Eliminate, back-substitute, check physical residual and decide fallback | 0.357 | 51.8% |
| Unused eigen reconstruction interval | 0.002 | 0.3% |
| Apply impulses and integrate | 0.050 | 7.2% |

Events in a separate pass total 0.691 ms. The equivalent PCG solve interval
now takes 1.030 ms. Assembly fell from 0.773 to 0.281 ms. Both assembly
and solving still matter for closing the remaining gap.

### Four-bar kernel experiment on 2026-12-18

**The earlier direct path spent most of its time in elimination and
back-substitution.** A four-bar-specific kernel improved throughput by
20% in a diagnostic build of 7919466. This experiment preceded production dispatch.

| 4,096 worlds on one L4 | Solve and checks, ms | Full step, ms | World-steps/s | Steel / Rapide |
| --- | ---: | ---: | ---: | ---: |
| Earlier 24-row kernel | 0.355 | 0.695 | 5,897,599 | 4.10× |
| Exact 20-row kernel | 0.288 | 0.624 | 6,563,882 | 3.69× |
| 20 rows with four-bar sparsity | 0.242 | 0.579 | 7,074,245 | 3.42× |
| Earlier 24-row kernel, fallback disabled | 0.343 | 0.677 | 6,047,707 | 4.00× |

Each hinge has five rows. In model order, only neighboring hinges share
a moving body. The fixed chassis contributes zero inverse mass. The four
diagonal 5×5 blocks and their neighbors form a block tridiagonal system.
Eliminating from one end preserves this pattern. In the zero-based pivot
loop, only update columns through the end of the next block. This reduces
the number of inner-loop column updates per warp from 276 with padding to
190 at exact size and 115 with the block pattern. The solver still processes
all 20 equations and checks every physical residual, including dependent
rows. Production now selects the schedule using model connectivity.
The row count alone is insufficient.

**Separating the solve costs.** A diagnostic pass launched two kernels on
each assembled system. The second always ran the full checked solve before
integration. In [probe 3](validation/four-bar-kernels-l4/kernel.txt) the
first kernel computed and stored impulses without a residual. In probe 4
both kernels performed the full check. Comparing the first launches gave
0.323 ms for loading, elimination, back-substitution and impulse writes,
versus 0.343 ms with residual and reporting. The difference of about 0.019 ms
is an estimate because the compiler can change register use and eliminate
unused diagnostics. The difference between the 0.355 ms solve interval and
0.343 ms checked kernel is consistent with about 0.012 ms for fallback
coordination. Disabling fallback only gained 2.5% in wall throughput.

**Bottleneck in this experiment.** On the specialized path, prediction and row assembly
took 0.132 ms, matrix assembly 0.147 ms, solve and checks 0.242 ms, and
application and integration 0.049 ms. Combined assembly now exceeds the
solve. Even removing the whole solve interval from the original 0.695 ms
step leaves 0.340 ms, twice Steel's 0.169 ms. Test forming only the connected
blocks and solving in the same kernel, with a physical residual from the
body impulses. The two dense 20×20 FP64 buffers occupy 25 MiB together at
4,096 worlds. Rebuild an eigen input only on fallback. Keep independent
body coordinates, the 1e-8 acceptance check and rollback.

**Method.** The [benchmark-only patch](validation/four-bar-kernels-l4/probe.patch)
applies to 7919466. Build `gpu_joint_benchmark` with the CUDA include path
available to the host compiler. The [L4 run](validation/four-bar-kernels-l4/gpu.txt)
used the usual 10 warmup steps, then three synchronized 50-step trials per
variant in forward and reverse variant order. The table averages each pair
of median wall times from the [CSV](validation/four-bar-kernels-l4/joint.csv)
and computes stepping throughput excluding state transfers. The solve
intervals use separate event-instrumented passes. All variants passed
closure and crank-angle checks, had final rank 17 without fallback on the
last step and a maximum CPU state difference of 2.62e-13. The 129 distinct
initial conditions and loads repeat across worlds, so this experiment
reused their CPU references. The [Steel timing](validation/steel-l4/steel/four-bar.csv)
is from the earlier L4 comparison.

### What changed in the joint-only timestep

Rapide already used independent body poses and twists, with hard bilateral
joints. The joint-only step solves
`J M⁻¹ Jᵀ λ = −J v_pred − β g / dt` with no compliance or diagonal shift.
The acceptance check bounds the maximum unscaled velocity residual by
1e-8, including dependent rows. Baumgarte stabilization corrects pose error
through velocity, so finite timesteps still allow some drift.

- Predict each body once. Reuse its twist through assembly and integration.
  The attachment frames and connectivity are fixed. Recompute rotated moment
  arms, gaps and orientation derivatives once per joint as the poses change.
- Precompute the lower-triangle entries of rows sharing a dynamic body.
  This mechanism evaluates 135 entries instead of 400, mirrors the result,
  and saves unscaled entries for the physical residual. The extra dense
  FP64 buffer costs 12.5 MiB at 4,096 worlds and 20 rows.
- Use one warp per world for symmetric elimination in model order with
  a 16, 24 or 32 row specialization. For a dependent row, set its free
  impulse to zero and check the original equation. Individual impulses in
  redundant systems can differ from the minimum-norm solution. The reported
  rank counts accepted scaled pivots, which can differ from the eigenvalue
  cutoff near singularities. On failure, retry the batch with eigen unless
  fallback is disabled. Failed steps leave committed state unchanged.
- The direct benchmark checked rank 17 and no fallback on the final step.
  A separate 300-step CUDA test disabled fallback throughout, with 129
  starting conditions and CPU parity to 1e-8. The joint-only row limit
  remains 32. Coupled contact steps still use iterative ADMM.

## Contact results on 2026-12-18

At 4,096 worlds, the frictional box reached **2.07 million world-steps/s**,
14.58× the cold baseline at 44e09f6. Steel 0.4.0 reached 3.20M/s on a
separate L4, a gap of **1.54×**. Both passed the final resting height and
velocity checks. This meets the 10× goal on the box and on the four-bar
above. These workloads isolate different work. Neither exercises a robot
with both loop closures and intermittent ground contact.

| 4,096 worlds, friction 0.6 | Cold steps/s | Warm steps/s | Warm batch ms/step | Steel / warm |
| --- | ---: | ---: | ---: | ---: |
| [Baseline](validation/contact-warm-l4/cold.csv), [warm start](validation/contact-warm-l4/warm.csv) | 142,060 | 1,693,340 | 2.419 | 1.89× |
| [Defer factorization](validation/contact-warm-l4/deferred-cold.csv), [warm](validation/contact-warm-l4/deferred-warm.csv) | 142,091 | 1,747,832 | 2.343 | 1.83× |
| [Add warp LDLᵀ](validation/contact-warm-l4/ldl-cold.csv), [warm](validation/contact-warm-l4/ldl-warm.csv) | 192,117 | 1,957,259 | 2.093 | 1.63× |
| [Add symmetric assembly and parallel report clearing](validation/contact-warm-l4/assembly-cold.csv), [warm](validation/contact-warm-l4/assembly-warm.csv) | 193,053 | 2,070,699 | 1.978 | 1.54× |

- **Matched comparison.** The final warm and cold trials ran consecutively
  on the [same L4](validation/contact-warm-l4/assembly-gpu.txt), warm first.
  Reusing the previous impulses alone improved throughput by 10.73× in
  the final build. The three warm trials spanned 2.035M–2.071M/s.
  Across builds the L4 instances differed. The initial warm and cold
  trials also ran on separate instances. Small changes warrant repetition.
- **Frictionless sliding.** The final build reached 1,930,210 steps/s warm
  and 568,852 cold. The preceding build reached 1,958,817 warm. The final
  assembly change gained 5.8% with friction and lost 1.5% without friction
  by the observed medians. The frictionless trial ranges overlap. The
  [Steel trials](validation/steel-l4/steel/steel.csv) without friction
  missed the vertical-speed limit, so there is no qualifying ratio.
- **Time per step.** In the median frictional trial, pose export took
  0.016 ms, collision and packing 0.197 ms, and assembly, solve and
  integration together 1.765 ms. The last interval is 89.2% of wall time.
  These are synchronous host intervals. They do not separate individual
  device kernels.

### What changed

Set `ContactSolverOptions::warm_start` and `sticking_predictor` to true to
use the measured configuration. Both are opt-in. The predictor was on for
both columns. Cold means no impulse history. The joint-only direct solver
does not participate in `step_with_contacts`.

1. Reuse the last committed impulses for a matching contact layout of at
   most 32 rows. Recompute the dual using the current matrix and friction
   model. Reject a poor guess via a projection check. Slot order is a
   heuristic, so changing contacts can reduce the gain.
2. A seed with that dual already solves the first shifted linear system.
   Defer factorization until another iteration is needed. Projection and
   all physical checks still run. A small change of load in the regression
   suite forces more iterations.
3. Factor each small shifted system using FP64 LDLᵀ with register storage
   and warp shuffles. Reuse the lower factor and inverse diagonal for
   successive right-hand sides. Larger systems retain Cholesky. The shift
   belongs to the ADMM iteration. The physical residual still checks the
   original constraints.
4. Evaluate each symmetric matrix entry once and mirror it. At seven
   frictional contacts this cuts pairwise evaluations from 441 to 231.
   Clear unused impulse slots using all 128 threads in the block.

### Accuracy and iteration counts

A separate diagnostic pass used the same 17 initial heights and both
friction settings in 4,096 worlds, with 20 warmup and 200 measured steps.
After each measured step it downloaded reports and states, averaged
iterations across worlds and took the largest reported errors. Those
transfers were excluded from the throughput runs. See the final
[cold trace](validation/contact-warm-l4/assembly-cold-trace.csv) and
[warm trace](validation/contact-warm-l4/assembly-warm-trace.csv).

| Mean ADMM iterations per world | Cold | Warm |
| --- | ---: | ---: |
| Friction 0.6, all 200 steps | 225.32 | 7.36 |
| Friction 0.6, first 20 steps including impact | 128.80 | 34.78 |
| Friction 0.6, remaining 180 steps | 236.04 | 4.32 |
| Frictionless, all 200 steps | 173.07 | 33.02 |

The warm frictional run peaked at 454 iterations near impact. After the
first 20 measured steps every world took five or fewer iterations. This
explains why a scene dominated by repeated impacts may see less benefit.
The maximum warm frictional feasibility, complementarity and friction
errors were 9.73e-8, 2.76e-8 and 9.999e-8 or less, all within 1e-7.
In all final frictional timing trials with history, the worst final
height error was under 9.81 µm, normal speed under 2.55e-8 m/s and
horizontal speed under 1.59e-8 m/s.

The [CUDA suite](validation/contact-warm-l4/assembly-cuda.txt) passed
49,509 assertions in 21 cases, including warm-start rollback, changing
loads, near-singular mechanisms and the 8/16/24/32 row boundaries.
[Newton contact integration](validation/contact-warm-l4/assembly-admm.txt)
and [geometry tests](validation/contact-warm-l4/assembly-complex.txt) passed.
The [box protocol](benchmarks/gpu-contacts.md) retains the two-triangle
floor, single explicit collision pair, 5 ms timestep, 10 µm slop and
1e-7 impulse and residual tolerances.

For the L4 comparison, run the two commands on the same revision. The
benchmark CSV identifies the setting in the final column. The runner
uploads build inputs to Modal and uses billed GPU time.

```sh
uv run --locked --group modal modal run tools/modal_cuda.py --newton --benchmark --output-dir build/modal-cold
uv run --locked --group modal modal run tools/modal_cuda.py --newton --benchmark --warm-start --output-dir build/modal-warm
```

The [earlier CPU emulation](validation/host-check/contacts.txt) exercised
the arithmetic of a single contact. The [near-singular loop check](validation/host-check/loop.txt)
compared the direct solver against an independent CPU eigensolve over 50
steps, with a maximum position or velocity difference of 2.43e-12 at
0.0001 rad. The L4 tests above now exercise these cases on device.

## Earlier PCG baseline and the instantaneous solve estimate

On the 4,096-world tilted four-bar, Rapide took **2.474 ms** per batch
step and Steel 0.4.0 took **0.169 ms**. Both passed the common final
closure and crank-angle checks. These are medians of three synchronized
stepping trials on separate NVIDIA L4 instances, excluding state transfers.

“Instant linear solve” means that once the matrix and right-hand side
exist, the impulses are available for free. For an optimistic bound, also
remove the residual check and fallback decision. Hold all other work fixed.

| Rapide stage | ms per batch step | Share of profiled time |
| --- | ---: | ---: |
| Build constraint rows, predict velocities, form RHS and diagonal scaling | 0.347 | 14.1% |
| Assemble scaled dense constraint matrix | 0.425 | 17.3% |
| PCG, physical residual and fallback decision | 1.635 | 66.3% |
| Reconstruction interval, effectively empty on PCG success | 0.002 | 0.1% |
| Apply impulses and integrate bodies | 0.056 | 2.3% |

- **Free solve only.** Subtracting 1.635 from 2.474 leaves roughly
  0.839 ms, about 3× faster than that PCG baseline and still 5× Steel's
  full step time. Assembly alone costs 0.773 ms, or 4.6× Steel's step.
- **Free assembly and solve.** Subtracting all three intervals leaves
  about 0.066 ms. That would beat Steel under the same assumptions.
  With those remaining costs, assembly and solving together would
  have roughly 0.10 ms to match Steel.

These are estimates. The [benchmark](../examples/gpu_joint_benchmark.cpp)
records CUDA events in a separate pass. Those intervals sum to 2.466 ms.
Host wall time also includes the final status read and synchronization.
Fusion or a different algorithm can change several intervals at once.

## What counts as solving

The [timing code](../rapide/gpu/batch.cpp) calls the interval
`decomposition_ms` for all joint solvers. Successful preconditioned
conjugate gradient (PCG) uses diagonal scaling and **no factorization**.
The interval includes the iterations, recomputation of the unscaled
physical residual and the host decision about eigen fallback. If fallback
runs, the eigendecomposition is also inside this interval. The eigen path
measures impulse reconstruction separately. For a direct solver, count
numerical factorization and back-substitution in the cost of obtaining
impulses from an assembled system.

The original [contact benchmark](benchmarks/steel.md) groups assembly, ADMM
(including Cholesky), impulse application and integration together.
Its 99.25% combined share for the frictional box cannot identify the
cost of factorization or integration individually.

## Further optimizations

The new timing breakdown points to two useful experiments.

1. Fuse matrix assembly, elimination and the physical residual check. Try
   evaluating the residual as `J (M⁻¹ (Jᵀ λ)) − b` to eliminate the second
   dense buffer. Preserve validation of every original equation.
2. For larger mechanisms, compare sparse elimination of the maximal
   body/constraint system with tree elimination and a small loop Schur
   complement. Include an articulated landing with changing contact sets
   and track fallback frequency, memory and drift over longer trajectories.

See the [comparison and reproduction commands](benchmarks/steel.md),
[Rapide stage data](validation/steel-l4/joints/benchmark.csv) and
[Steel four-bar trials](validation/steel-l4/steel/four-bar.csv).
