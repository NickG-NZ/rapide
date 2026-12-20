# Joint assembly and first-contact friction on RTX PRO 6000

[Performance notes](../../performance.md) · [Fixed penalty](speedup.csv) ·
[Repeat](repeat.csv) · [Stages](stages.csv) · [Impulse histories](impulses.csv) ·
[Steel summary](summary.csv) · [Selected pairs](best.csv) · [All pairs](pairs.csv)

## What changed in 0e5febe

The [previous solver](../mixed-contact-rtx/protocol.md) used FP32
elimination for qualifying warm starts. It assembled every joint
coefficient in FP64. Here the [assembly kernel](../../../rapide/gpu/kernels.cu)
also interleaves the scaled joint systems of two worlds on grouped
SM120 hinge batches. Lanes share the model's inverse masses and keep
separate axes, inertia responses, scales and numerical entries. The
last block handles an odd group size.

FP32 matrix assembly requires the previous mixed elimination selection
and a hinge-only model with at most 32 bodies and at least six packed
matrix entries per body. This currently selects ANYmal C in the foot
suite. The other conditions include at least 4,096 worlds, a verified
20-row serial tail, a sparse forward plan, at most 1,024 packed entries
and at most 12 reserved contact rows. The implementation checks
dimensions and topology. It does not check robot names.

The Jacobian axes and physical RHS stay in FP64. Row scales for the
joint block are computed in FP32. The mixed solve uses them as a
change of variables. To form the initial residual, evaluate the
joint response directly from the original axes and physical impulses.
For each moving body compute the sum of incident angular and linear
impulses, multiply by inverse inertia and mass, then project the
velocity change back onto each joint row. The [shared helpers](../../../rapide/gpu/sparse_impulse.cuh)
also serve the joint-only solver. The contact border and the contact
block remain FP64.

Repeat the response calculation for the final impulses to check
the original physical equations in FP64. At this point the FP32
matrix is no longer needed. Store the joint loads there for integration
so that the existing application order for contact impulses is preserved.
A cold or rejected world reconstructs its joint block in FP64 from
the saved axes and uses the same row scales as its border and RHS.
The four-iteration speculative limit, full 2,000 iteration budget,
1e-8 stopping tolerances and per-world retries are unchanged. Setting
`mixed_elimination = false` disables both FP32 stages.

For a contact against a static surface, the hinge border reuses the
moving body's angular response. Two moving bodies keep the general
coupling calculation. When a compact deferred projection touches up to
two hinges, the [Schur kernel](../../../rapide/gpu/contact_schur.cuh)
forms only one triangle of the symmetric projected matrix and mirrors
the entries. This changes floating-point ordering. Wider manifolds
and general systems retain their original capacities.

## First contact

With warm starts enabled, a grouped SM120 reduced friction solve
of at most 32 rows can begin with a sticking estimate even if the
prior contact layout is missing or incompatible. The [predictor](../../../rapide/gpu/contact_kernels.cu)
initially allows every point to carry load. It can discard a point
that requires tension or release tangents that demand excess traction.
An unusable prediction falls back to zero. Matching layouts still
start from the previously loaded points. Both paths keep the full
contact set in the projection screen, ADMM and the final physical
checks. Neither carries a constraint over to a later step.

With penalty 0.03, measured ADMM iteration counts over 50 steps
changed as follows at both sizes. Each support case now converges
in a single ADMM iteration at each step. The sticking solve and its
refinement take additional work, included in the timed step.

| Case | Old mean | New mean | Old peak | New peak |
| --- | ---: | ---: | ---: | ---: |
| G1 support | 1.20 | 1.00 | 11 | 1 |
| G1 landing | 2.86 | 1.22 | 84 | 12 |
| ANYmal C support | 1.26 | 1.00 | 14 | 1 |
| ANYmal C landing | 2.59 | 1.31 | 66 | 17 |
| H1 support | 3.58 | 1.00 | 130 | 1 |
| H1 landing | 6.20 | 4.39 | 159 | 159 |

## Pilot comparisons

[Raw pilots](pilots.csv.gz) and [summary](pilots-summary.csv)
compare each executable invocation's median rate against the mean of
the two bracketing control medians at that size. The suffix after the
run index is the variant. The control is `c0fcbdd`. A zero suffix
selects an instrumented control in sweeps with runtime choices.

* `rows` tested two-world joint assembly (1), specialized hinge
  arithmetic (2), and both (3). Pairing alone gained 0.7% at 4,096.
* `tight` sized shared factor storage to the reserved row count.
  Bit 1 packed active rows, bit 2 removed the predictor refinement and
  bit 4 reduced its shift to 1e-10. Packing did little. Removing the
  refinement increased ADMM iterations and cost about 7% overall.
* `fast` fused forward substitution into predictor factorization and
  unrolled the 12- and 24-row solves. Throughput fell by 1%.
* `edge` reused the moving contact's inertia response and mirrored the
  compact projection. It gained about 1% overall.
* `matrix` variant 1 used FP32 assembly and FP64 checks through body
  responses. The cost of recovery limited the full-step gain.
* `reuse` retained the joint loads for integration. Bit 1 stored hinge
  axes by world for all eligible systems, bit 2 selected FP32 assembly
  and reuse where possible, and bit 4 paired the remaining matrix
  assemblies. Variant 6 gained 5.2% on ANYmal C support and 2.2% on
  landing at 32,768 worlds. Other models changed by less than 1%.
* `cold` used bit 1 for the first-contact predictor. A value of 2,
  4 or 6 added to the mode capped the starting penalty of an
  unseeded impact at 0.01, 0.003 or 0.001 respectively. With prediction,
  the iteration counts matched across the four penalty choices.
  We retained the existing penalty. The [longer pilots](pilots) also
  exercised distinct H1 heights.

## Throughput and validation protocol

The [paired allocation](paired) used an RTX PRO 6000 Blackwell Server
Edition with CUDA 12.8.1. Each homogeneous batch used a 1 ms step,
Coulomb friction 0.6 and gravity. The 50-step wall time includes
collision detection, dynamics and synchronization. The executable
warms up for ten steps and resets before each of three timed trials.
At each size run old (`control`), new (`tuned`), new (`repeat`) and
old (`previous`) with penalty 0.03. Average each build's two median
rates within a case. The aggregate speedup is the geometric mean of
the six ratios. Profiling runs separately and sums durations of
overlapping streams. Their sum cannot be used as wall time.

The [second allocation](reference/rtx-pro-6000) repeated both tuned builds,
the new default and the eight Steel v0.4.0 settings. See the
[pinned Newton setup](../rtx-contacts/protocol.md) and [preset definitions](../contact-throughput/protocol.md).
Rapide uses a sphere–plane detector, Steel uses Newton collision
detection. Rendering, controllers and general body collision are excluded.
Select the fastest passing Steel and compatible Rapide setting per case.
Check final positions and orientations for every moving link in eight
worlds. Each engine must keep joint separation and penetration within
0.1 mm. Differences must stay within 0.5 mm and 5 mrad. The tight flag
uses 0.05 mm and 0.5 mrad. Default ratios include failures.

The [paired results](speedup.csv) gained 7.1% at 4,096 worlds and
7.6% at 32,768. The [repeat](repeat.csv) gained 7.7% and 9.5%.
All six cases improved on both allocations. At 32,768 worlds
[average stage times](stages.csv) for ANYmal C assembly fell by
18.2% in support and 17.8% in landing. Elimination on landing cost
8.2% more, including retries. Across all world-steps, 98% of support
and 90% of landing accepted a mixed prediction. Another 6% of landing
retried in FP64. The balance, including steps without matching history,
went straight to FP64. The denominator includes flight.

The [Steel comparison](summary.csv) reached 78.3% and 56.5% of Steel,
respectively. All selected pairs passed, including four tight passes
at each size. Steel was faster in each case. At defaults H1 landing
differed by 0.528 mm at both sizes. Switching Steel to 24 iterations
and using Rapide's 0.03 penalty gave 0.453 mm. Passing the position
and orientation thresholds does not establish agreement in contact
loads or identical solver tolerances.

## Checking contact loads

The largest change in sampled final pose between the two Rapide
builds was 5.54e-10 m or 8.39e-10 rad. To check whether similar
motion hid a change in load distribution, record every reported point
in the first eight worlds over all 50 steps at 4,096 worlds and
penalty 0.03. Compare [old](trace-control.csv.gz) and
[new](trace-new.csv.gz) by robot, case, zero-based step, world, foot
body and contact slot. The positive Z ground normal produces X and Y
tangents. Record the impulse on the foot in world coordinates, sum
by foot and sum the moments about the world origin.

All 14,480 [observations](impulses.csv) matched. The largest change
in a point's normal impulse was on H1 landing at step 43 in world 4,
foot 6, slot 3. It rose about 75%, from 0.016427 to 0.028778 N·s.
Other points on that foot
compensated. Its total normal impulse changed from 0.24118895 to
0.24118905 N·s. Over the sampled histories the largest change in a
foot's net impulse was 1.87e-5 N·s and the largest change in angular
impulse was 1.61e-5 N·m·s. This is consistent with different load
distributions satisfying the same rigid multicontact constraints.
Applications using individual sole sensors should account for that
sensitivity. The trace compares the combined changes. H1 uses FP64
for both builds.

## Tests and stress runs

All [56 CUDA tests](paired/cuda.txt) and [23 CPU tests](ctest.txt)
passed. The [tests](../../../test/test_cuda_contacts.cpp) compare a
4,097-world H1 support step against an unseeded solve. The mixed
regression exercises two moving contact bodies, an impact retry,
a changed contact count, invalid input and whole-step rollback.

The [200-step trials](paired/extended.csv) used joint Baumgarte 0.2
and penalty 0.03. The largest sampled endpoint joint gap was 0.0373 mm.
With [4,096 distinct H1 heights](paired/heights.csv), the mean ADMM
count was 2.10 and the peak was 1,689 of 2,000. Peak residual was
9.999636e-9 or less. The [G1 manifold test](paired/manifold.csv)
kept 32 points every 64th world and eight elsewhere at default settings.

The [longer ANYmal C comparison](stress.csv) used the **new** build
with mixed assembly and elimination enabled or disabled. Both modes
used first-contact prediction. Over 200 steps, enabling mixed
precision gained 21.2% in support, 6.6% in landing and 7.7% with
4,096 distinct heights. In the last case 85.27% accepted a prediction,
13.73% retried and 1% went straight to FP64. The peak residual stayed
below 1e-8. ADMM took at most 501 iterations.

## Reproduction

Regenerate the summaries from the archived data, or run a fresh
friction sweep from the repository root.

```sh
uv run --locked --group viewer python .notes/validation/assembly-friction-rtx/report.py
uv run --locked --group modal modal run -m tools.modal_homogeneous --study friction --gpu RTX-PRO-6000 --worlds 4096,32768
uv run --locked --group viewer python tools/compare_homogeneous.py --best build/homogeneous/friction
```

For the fixed-penalty comparison run both Release executables as
`gpu_foot_benchmark poses.csv WORLDS tuned` in the order above,
keeping the poses for each run. The extended and stress trials use
the [previous harness instructions](../mixed-contact-rtx/protocol.md#reproduction)
with the new solver library. For the separate load traces, replace
the line `for (const auto &r : profile.contact_reports()) {` in
[gpu_foot_benchmark.cpp](../../../examples/gpu_foot_benchmark.cpp)
with [this snippet](trace.inc). Rebuild and run at 4,096 worlds
with the tuned preset for each solver. Save each trace.csv separately.
These extra copies only run in the profiling replay.
