# Mixed elimination for compact hinge contacts on RTX PRO 6000

[Performance](../../performance.md) · [Final comparison](#final-comparison) ·
[Paired rates](final/speedup.csv) · [Stages](final/stages.csv) ·
[Repeat](final/repeat.csv) · [Stress](final/stress.csv) ·
[Impulses](final/impulses.csv) · [Steel](final/summary.csv) ·
[Selected settings](final/best.csv) · [All settings](final/pairs.csv)

## Two separate causes of retries

The [earlier trials](../mixed-contact-rtx/protocol.md#experiments)
lost 24–31% on the two humanoids. The [previous build](../assembly-friction-rtx/protocol.md)
therefore used FP64 elimination on G1 and H1. Two changes let the
[solver](../../../rapide/gpu/contact_schur.cuh) extend mixed precision
to their contact layout.

1. Keep the final projection onto the contact directions in double
   precision. Write the scaled joint block as A and the joint-contact
   coupling as E W. E selects the five hinge rows at each of up to two
   endpoints. The contact matrix after elimination is C − Wᵀ G W, where
   G = Eᵀ A⁻¹ E. Use an FP32 factor and forward solve to form G and the
   response to the joint RHS. The two products with W and the subtraction
   from C use FP64. In particular **store G W in FP64**. Rounding it
   before the second product spoils cancellation between contact
   directions on the same foot. The implementation reuses the retired
   shared matrix, so this needs no additional global allocation.
2. Stabilize the initial sticking estimate around the last scaled load.
   The old 1e-9 diagonal shift was insufficient for H1. Raising it on
   its own also failed. Use a 1e-5 shift on the **change** from the
   previous impulse under full support and 1e-9 under partial support,
   then apply one refinement against the unshifted
   equations. Only the initial estimate uses this shift. See the
   [equations](../../gpu-admm.md) and [implementation](../../../rapide/gpu/contact_kernels.cu).
   All rows still participate in the contact solve and physical checks.

The new dispatch requires the grouped SM120 deferred solver, warm
starts, joint elimination, an all-hinge plan with a verified 25-row
serial section, at most 1,024 packed coefficients and 11–24 reserved
contact rows. It inspects each world's **current** contact spans. A
matching warm world with more than ten active contact rows must pass
the compact basis check. In flight there are no response columns and
the free joint solution suffices. Other layouts, including nonempty
sets of ten rows or fewer, use ordinary FP64 elimination. The 20-row
path with up to 12 reserved rows retains its direct mixed response.

FP32 assembly has the same additional constraints as before, including
at most 32 bodies and at least six packed entries per body. Both
humanoids qualify. The FP64 physical check still uses the original
Jacobian and unshifted system. A failed trial or more than four ADMM
iterations sends that world to the regular solver with its original
budget. Disabling `ContactSolverOptions::mixed_elimination` opts out.
No test of a model name, reduction of contact capacity, change to
body coordinates or relaxation of either 1e-8 tolerance is involved.

## Pilots

[Raw trials](pilots.csv.gz) and [timing ratios](pilots-summary.csv)
use the median of three 50-step timings per case. The denominator is
the mean of the two medians from the bracketing `0e5febe` controls.
The suffix after the run index is the mode. Pilot geomeans cover only
G1 and H1. The pilots allowed general mixed response columns on the
25-row path. The production version omits that launch and restricts
the new path to the measured compact case and flight.

* `compact` compared FP32 joint assembly (1) and FP64 assembly (2)
  with FP32 factorization and a double contact projection. Modes 5
  and 6 respectively limited speculation to one iteration. Mode 0
  left the 25-row predictor off. At 4,096 worlds mode 1 gained 24%
  and 14% on G1 but lost 18% and 20% on H1. H1 retried 48% of support
  and 50% of landing. Limiting speculation did not fix this.
* `isolate` repeated 1 and 2 with diagnostics. Adding 8 rounded G W
  to float before the final product. On G1 that increased the fraction
  of world-steps retried from 0% to 98% in support and 6% to 77.25%
  on landing. With FP32 assembly and a double projection, H1 support
  retries all occurred before recovery. The `recovery` column counts
  world-steps rejected during final verification. The other error
  counters can overlap and include reduced-solve failures.
* `spring` swept the initial estimate at 4,096 worlds with FP32
  assembly and the double projection. For mode 1 + 16 i + 128 j, i
  indexes shifts 1e-9, 1e-7, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4 and 1e-3.
  With j = 0 the shift pulls the estimate toward zero. With j = 1
  it pulls toward the last impulse. Both refine once. With j = 2 the
  estimate uses the last impulse without refinement. Mode 65 (1e-5,
  zero center) retried 98% of H1 support. Mode 193 with the same
  shift centered on prior load retried 0%. We selected 193 inside
  the range 3e-6 to 1e-4 with 0% and 6% H1 retries. Pilot speeds
  within a few percent of one another are difficult to distinguish.

## Measurement

The [first allocation](paired) compares `0e5febe` with `5ba3798` using
a fixed penalty of 0.03 on one RTX PRO 6000 Blackwell Server Edition.
At each batch size, run the prior build, new, new and prior in that
order. Each invocation warms up for ten steps and times three trials
of 50 steps each, resetting before each trial. Average the two median
rates per build and case. Aggregate case ratios by geometric mean.
In the archived files the two prior invocations are `control` and
`previous` and the new ones are `tuned` and `repeat`. Timings include
detection, dynamics and synchronization. Stage times sum overlapping
streams in a separate replay. Use wall time for throughput.

The [second allocation](reference/rtx-pro-6000) ran the prior tuned
build, new tuned and default settings, then the same eight Steel
v0.4.0 presets as [before](../contact-throughput/protocol.md). The
[benchmark setup](../rtx-contacts/protocol.md) uses CUDA 12.8.1 and
Newton revision `4616e85f4b6e24d8fd5205cd7a706e3e2fe0ad8b`.
Both engines simulate a homogeneous robot batch at a 1 ms step with
gravity and Coulomb friction 0.6. Rapide uses specialized sphere–plane
foot detection. Steel uses Newton collision detection. There is no
rendering, controller or general body collision.

Check final link positions and orientations in the first eight worlds.
Joint separation and penetration must each stay within 0.1 mm for
each engine. The [comparison](../../../tools/compare_homogeneous.py)
picks the fastest passing Steel preset then the fastest compatible
Rapide one. Matched endpoints must agree within 0.5 mm and 5 mrad,
or 0.05 mm and 0.5 mrad for the tight flag. This checks similar
outcomes across two different contact solvers. The default ratios
include failures.

All [56 CUDA cases](paired/cuda.txt) and [23 local tests](ctest.txt)
passed. The [expanded regression](../../../test/test_cuda_contacts.cpp)
runs 4,097 worlds on G1, H1 and ANYmal C. Within the same batch it
checks normal support, an isolated impact, two moving bodies, flight,
partial support and a change of contact count in the last group.
It compares states with forced FP64, tests the acceptance and retry
flags and verifies rollback when the last world has invalid input.

## First build and longer motion

With a single previous impulse as the correction origin, [the first
comparison](summary.csv) of `5ba3798` against `0e5febe`
gained 18.7% and 20.7% across the four humanoid cases at 4,096 and
32,768 worlds. The six-case suite gained 12.2% and 13.5%. On the
second allocation the six-case gains were 10.8% and 13.2%, reaching
87.7% and 63.6% of Steel. These are the **50-step** measurements.
At most 6% retried and all three robots accepted 98% of support and
90% of landing world-steps, including flight in the denominator.

However, [200 steps](stress.csv) at 4,096 worlds with joint Baumgarte
0.2 exposed a regression. On the first allocation G1 retried 52.5%
of support, H1 retried 42.3% of landing and H1 with 4,096 different
starting heights ran at just 63.1% of the prior speed. The original
impulse could be a poor estimate of the next load as the robot fell.
Forces at individual H1 contact points also differed. The largest
50-step sampled change was 0.0186 N·s at one point during landing
and 0.000244 N·s for a whole foot's vector impulse.

## Tracking a moving load

The subsequent version changes the origin of the mixed correction on
the 25-row path. When the two committed contact layouts match and
both solves took at most four iterations, use the physical impulse
vector from the last step plus its change from the preceding step.
The existing history check still compares against the current layout.
A sudden impact or missing second sample selects the prior impulse.
The extrapolation assumes comparable consecutive timesteps. A change
of identity within a matching layout can make it a poor estimate.
All predicted impulses remain subject to the same full verification.

The old report is available in the scratch slot about to be cleared.
Read it before reusing that slot and store the prediction in the final
row of factor scratch. For a stride s = nb + q with nb > 32 and
11 ≤ q ≤ 24, the reduced matrix and RHS take m(m+1) entries after
nb s, where m ≤ q. Even with m = q, this is at most (q−1)s. Thus the
final row is free until the check completes. A failed submission
invalidates the older history before any subsequent attempt. A state
upload clears warm starts. Neither a new allocation per world nor a
CPU synchronization is needed.

The initial linear extrapolation pilot reduced retries on G1 to
0% and 2%. In a [replay of the first eight worlds](load-history.csv.gz),
H1 landing in world zero still retried 78 consecutive steps from
step 122. Only five of eight points carried load during that interval.
The [longer sweep](rolling-summary.csv) compared three 200-step
trials per case at 4,096 worlds against the mean of bracketing
controls. H1 and G1 use joint Baumgarte 0.2 and penalty 0.03.
The [raw data](rolling.csv.gz) also includes the initial linear pilot,
which had no check on the two prior iteration counts and ran on a
different allocation.

For the longer sweep the mode's low three bits choose 1e-5, 3e-6,
1e-6, 3e-5 or 1e-4 for values 0 through 4. Bit 8 centers the sticking
estimate on the extrapolated load instead of the previous one.
Bit 16 adds another refinement with an explicit residual. Bit 32
restores the small 1e-9 shift for partial support. Mode 32 reduced H1
landing retries from 40.44% to 5.63% and preserved the gains in
the other cases. We retained this rule. The extrapolation origin for
the mixed correction is distinct from the center of the sticking
estimate. ADMM always solves for absolute loads.

## Final comparison

The [final paired allocation](final/paired) compares `8fb2c86`
against the original `0e5febe` control. A [second allocation](final/reference/rtx-pro-6000)
runs both against Steel with the same protocol. The [paired rates](final/speedup.csv),
[stages](final/stages.csv), [repeat](final/repeat.csv), [matched presets](final/best.csv),
[all pairs](final/pairs.csv), [long trials](final/stress.csv) and
[summary](final/summary.csv) describe this final build. All
[56 CUDA tests](final/paired/cuda.txt) and [23 CPU tests](final/ctest.txt)
passed. The rollback test now also advances two more steps after a
failed submission, first without older history, then with it.

At both sizes, 98% of support steps used mixed precision and 2% were
cold. G1 accepted 88% of landing steps and retried 8%. H1 accepted
83.25% and retried 12.75%. The denominator includes flight and the
remaining 4% went directly to FP64. Since extrapolation can overshoot
during a rapid load change, these short landing cases saw more
retries than the single-history prototype. The longer runs motivated
the choice. All reported residuals use the same acceptance thresholds.

Across the four humanoid cases the final build gained 15.2% at 4,096
worlds and 16.6% at 32,768. Across all six cases the gains were
9.9% and 10.6%. At 32,768 worlds the largest support improvements
came from elimination (36% lower on G1 and 35% on H1) and assembly
(22% and 19% lower). On H1 landing, elimination fell only 9% while
ADMM took 13% longer and verification and recovery took 39% longer.
Overlapping streams mean these percentages do not add to wall time.

Over 200 steps the [paired stress test](final/stress.csv) gained
26.5% and 23.1% on G1 support and landing and 18.9% on H1 support.
H1 landing lost 3.6%, rising to a 14.5% loss for 4,096 different
starting heights. On the latter workload the accepted ADMM solve
averaged 5.25 iterations versus 2.10 for FP64 and both peaked at
1,689. The maximum residual was 9.999988e-9 or less. The maximum
endpoint joint separation was about 0.035 mm in both cases.
For this specific workload prefer `mixed_elimination = false`.
The [larger manifold regression](final/paired/manifold.csv) exercised
32 contacts every 64th G1 world and eight elsewhere using FP64.

The second allocation repeated the 50-step fixed-penalty test at
+11.2% and +10.5% overall. In the 200-step comparison against the
same build with mixed elimination disabled, G1 gained 22.1% across
4,096 distinct landing heights. H1 landing at eight heights lost
4.1%. The [Steel sweep](final/best.csv) measured 93.8% and 74.1%
of Steel's throughput across the humanoids, or 87.4% and 63.5% across
all six cases. Four and three selected pairs respectively passed the
tight test. All selected pairs passed the ordinary test. At defaults
H1 landing missed the 0.5 mm threshold by 0.028 mm at both sizes.

The [impulse traces](final/impulses.csv) matched all 14,480 points.
H1 landing at zero-based step 49 in world 2 showed the largest
redistribution. Body 11, slot 7 changed from 0.03655 to 0.01693 N·s
while the total normal impulse on that foot remained 0.23518 N·s to
five decimal places. Across all sampled steps the largest vector
change was 0.000235 N·s per foot and the largest angular change was
0.0002025 N·m·s or less. The largest final pose differences against
`0e5febe` were 1.51e-10 m and 2.34e-10 rad or less. A small pose
difference alone is insufficient to establish sensor equivalence.

## Reproduction

From the repository root, regenerate both sets of results from the
archive or rerun the standard suite on Modal.

```sh
uv run --locked --group viewer python .notes/validation/compact-mixed-rtx/report.py
uv run --locked --group viewer python tools/compare_homogeneous.py --best .notes/validation/compact-mixed-rtx/final/reference
uv run --locked --group modal modal run -m tools.modal_homogeneous --study friction --gpu RTX-PRO-6000 --worlds 4096,32768
```

For the paired timing runs use the Release executable
`gpu_foot_benchmark poses.csv WORLDS tuned` in the order given above
and save each pose file. Run `--extended .03` and
`--distinct-heights .03` on each build and `--manifold 32 64 4096` on
the candidate. The second allocation used the [same temporary stress
harness](../mixed-contact-rtx/protocol.md#reproduction) with the
distinct-height filter changed from H1 to G1, both with and without
`FORCE_DOUBLE=1`. Ordinary timings precede this harness change.

Compare the [original](../assembly-friction-rtx/trace-new.csv.gz)
and [final](final/trace-new.csv.gz) contact histories using the
[previous instrumentation](../assembly-friction-rtx/protocol.md#checking-contact-loads).
Both are separate diagnostic replays of the first eight worlds in
the 4,096-world tuned run. Match each point by case, step, world,
foot body and slot. Report maxima for individual impulses, sums by
foot and moments about the world origin.
