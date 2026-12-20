# Mixed-precision contact elimination on RTX PRO 6000

[Performance notes](../../performance.md) · [Fixed penalty](speedup.csv) ·
[Repeat](repeat.csv) · [Stage times](stages.csv) · [Steel comparison](summary.csv) ·
[Selected pairs](best.csv) · [All pairs](pairs.csv)

## Solving for the change in impulse

Directly converting the joint factor, response columns and contact
products to FP32 lost too much accuracy. Even the weight supported
by a stationary robot incurred fresh roundoff on every step. The
joint equations in particular need to satisfy the full physical
tolerance after contact impulses have been applied.

Let H be the current scaled system with joint block A, joint-contact
coupling B and contact block C. Let z₀ be the previous **physical**
impulses divided by the **current** row scales. The current right
hand side is b. Compute r = b − H z₀ in FP64 using the original
sparse joint coefficients and contact terms. For A = L D Lᵀ, the
mixed path uses FP32 for the factor, forward substitutions and inner
products in

```text
Y = L⁻¹ B       f = L⁻¹ r_j
S = C − Yᵀ D⁻¹ Y
g = r_c − Yᵀ D⁻¹ f
```

For the contact solve use S with right hand side g + S z0_c so that
friction and unilateral constraints apply to the absolute impulses.
After the FP64 ADMM solve returns z_c, recover the joints with one FP64
back substitution using the saved predictor factors and columns.

```text
z_j = z0_j + L⁻ᵀ D⁻¹ (f − Y (z_c − z0_c))
```

The linear equations above describe the elimination. The actual
contact problem includes Coulomb friction and complementarity. ADMM
must pass its stopping tests. Then Rapide recomputes the unshifted
residual using the original FP64 matrix and RHS and checks feasibility,
complementarity, friction and finiteness. State, assembly, integration
and the global scratch arrays remain FP64. The mixed path reuses
the impulse scratch for r. It needs no extra world-sized allocation.

A small or invalid pivot, failure to converge within four speculative
iterations, or a failed physical check triggers the ordinary FP64
pass with the original input and full iteration budget in that world.
This includes the existing full-system fallback for deficient rank.
Invalid input or a failed final solve still vetoes the whole step.
The predictor never writes to committed state. There is no CPU readback
between passes.

## Selection and diagnostics

The [dispatch](../../../rapide/gpu/contact_kernels.cu) requires the
[deferred layout](../deferred-rtx/protocol.md), a 20-row serial
section, at most 12 allocated contact rows, warm starts and joint
elimination enabled. This currently means grouped SM120 batches of
at least 4,096 worlds with a verified sparse plan and at most 1,024
packed joint coefficients. The reserved width can stay large after a
previous wide step. A larger reservation keeps the FP64 path. No
point is dropped. Selection uses the plan and workspace dimensions.
Only ANYmal C qualified in this suite.

A first step or a change in row count or cone layout goes straight
to FP64. Matching the counts does not establish contact identity.
A point or ordering change can make the initial estimate poor and
increase retries. Use `ContactSolverOptions::mixed_elimination = false`
to disable prediction. The benchmark's `mixed_fraction` and
`retry_fraction` count accepted predictions and FP64 retries over all
world-steps in the diagnostic replay. The balance went directly to
FP64. Iterations describe the final solve. Stage times sum both
passes, including the launches that skip already accepted worlds.

## Experiments

[Raw pilot trials](pilots.csv.gz) and [per-case ratios](pilots-summary.csv)
use the old binary at the beginning and end of each sweep as the
control. Each candidate uses the same 0.03 penalty and 1e-8 residual
and impulse tolerances. Ratios compare median trial rates to the mean
of the two control medians. The first three sweeps attempted all three
robot layouts at 4,096 worlds. The last component of the run ID
identifies the variant within its sweep.

* `screen` solved for absolute impulses. Variant 0 was the instrumented
  double control. Variant 1 used FP32 factorization, forward solves
  and products. Variant 2 retained an FP64 factor. Variant 3 used FP32
  only in the products. Variant 4 used FP32 only in factorization.
  Variant 5 used FP32 response solves with FP64 products and factor.
  Variant 1 retried every support step and 77.25% of landing steps
  across the three robots. The six-case rate fell from 4.65 to
  0.64 million world-steps/s. No absolute variant won.
* `centered` formed the initial residual in FP64 and solved the
  correction problem. Variants 0, 1 and 2 have the same precision
  assignments as above. ANYmal C gained 14% in support and 8% in
  landing for variant 1. G1 and H1 incurred long speculative solves.
* `capped` limited variants 1 and 2 to four speculative iterations.
  Variant 3 used variant 1 with one iteration. In this sweep `retry`
  includes cold and changed layouts. Variant 1 gained 18% and 10%
  on ANYmal C. Both humanoids lost 24–31% across their two cases.
  The final dispatch avoids predicting on their configurations.
* `clean` narrowed dispatch and separated retries from direct FP64
  solves at both batch sizes. Its elimination timer includes the
  entire predictor. Use the [final stage data](stages.csv) for
  attribution. The final build specializes the prediction code at
  compile time and separates its elimination, ADMM and recovery events.

## Method

[Paired runs](paired) used the prior `286b8f7` Release executable
and the updated build on a single RTX PRO 6000 Blackwell Server
Edition, CUDA 12.8.1, SM120. Each 4,096 or 32,768 world run used
one robot per batch and 50 physics steps of 1 ms. G1, ANYmal C and
H1 had separate support and oblique landing runs with Coulomb friction
0.6. The order was old (`control`), new (`tuned`), new (`repeat`),
old (`previous`). After ten warmup steps the benchmark reset the
state for each of three timed trials. Average the two median rates
per build and case and take the geometric mean of the six ratios.
The wall clock includes collision detection through synchronization.
Separate diagnostic replays sum stage durations across overlapping
CUDA streams, so those durations cannot be added to obtain step time.

The [second allocation](reference/rtx-pro-6000) repeated the old and
new tuned runs, the new default and all eight Steel v0.4.0 presets.
See the [reference setup](../rtx-contacts/protocol.md) for the pinned
Newton fork and the [preset definitions](../contact-throughput/protocol.md).
Rapide uses a dedicated foot sphere–plane detector, Steel uses Newton
collision detection. Both omit controllers, rendering and full-body
collision. The tuned and default Rapide penalties are 0.03 and 1.
The mixed fraction includes airborne steps during the landings.

For each case take the fastest passing Steel preset and fastest
compatible Rapide preset. Require anchor separation and penetration
within 0.1 mm in each engine and final pose differences within 0.5 mm
and 5 mrad on all moving links of eight sampled worlds. The tight
flag requires 0.05 mm on all distances and 0.5 mrad on angles. The
default comparison includes failed pairs. Endpoint agreement cannot
establish identical force histories or equivalent solver tolerances.

## Results and regression checks

The fixed-penalty comparison used `c0fcbdd`. Rates are millions
of world-steps per second. The six-case rows are geometric means.
The last column repeats the fixed-penalty comparison on the Steel
allocation with one set of three trials per build.

| Worlds | Case | Old | New | Gain | Repeat gain |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4,096 | ANYmal C support | 6.57 | 7.57 | 15.2% | 15.1% |
| 4,096 | ANYmal C landing | 6.57 | 7.06 | 7.5% | 8.0% |
| 4,096 | Six cases | 4.65 | 4.80 | 3.3% | 4.0% |
| 32,768 | ANYmal C support | 7.67 | 9.03 | 17.8% | 20.0% |
| 32,768 | ANYmal C landing | 7.73 | 8.49 | 9.8% | 11.0% |
| 32,768 | Six cases | 5.31 | 5.54 | 4.3% | 5.9% |

The main comparison measured changes between −0.84% and +0.48%
on G1 and H1. Both stayed in FP64. On the second allocation their
changes ranged from −0.11% to +2.69%. These small differences cannot
be attributed to FP32. On ANYmal C the 50-step support runs used
accepted predictions on 98% of world-steps with no retries.
Landings accepted 90%, retried 6% and took the direct FP64 path on
4%. At 32,768 worlds the elimination stage fell by 42% in support and
32% in landing, while recovery increased by 16% and 23%. Assembly
and ADMM now dominate the landing replay.

The 50-step comparisons with the prior build deviated by at most
3.18e-12 m and 1.63e-11 rad in sampled poses. The [55 CUDA tests](paired/cuda.txt)
include a 4,097-world check of a successful prediction, an impact
requiring a retry and a changed contact count in a partial group.
It compares body states against forced FP64 and verifies rollback
on invalid input. All [23 local tests](ctest.txt) passed.

The [extended runs](paired/extended.csv) used 200 steps with joint
Baumgarte 0.2. Peak joint gap was 0.0373 mm. The H1
[distinct-height test](paired/heights.csv) still needed up to 1,689
of 2,000 iterations. [G1 dense contacts](paired/manifold.csv) used
32 points in every 64th world and eight elsewhere. Both tests took
the existing FP64 path.

The additional ANYmal C 200-step comparison against forced FP64
gained 17.0% in support, 4.2% in landing and 6.3% in landing with
4,096 distinct starting heights. The distinct-height run accepted
85.27% of all world-steps in mixed precision and retried 13.73%.
Peak residual was 9.999972e-9 or less and peak iteration count was
501 for both modes.

The [Steel comparison](summary.csv) reached 74.2% of Steel at
4,096 worlds and 53.4% at 32,768. Six selected pairs passed at each
size. Three and four respectively met the tight threshold. Steel
was faster in all selected pairs. With both defaults the ratios were
70.7% and 51.6%. H1 landing failed at defaults by 0.028 mm beyond
the 0.5 mm position threshold at both batch sizes.

## Reproduction

From the repository root, regenerate the summaries from the archived
data or rerun the standard friction sweep.

```sh
uv run --locked --group viewer python .notes/validation/mixed-contact-rtx/report.py
uv run --locked --group modal modal run -m tools.modal_homogeneous --study friction --gpu RTX-PRO-6000 --worlds 4096,32768
uv run --locked --group viewer python tools/compare_homogeneous.py --best build/homogeneous/friction
```

For the fixed-penalty comparison, keep both Release executables
and invoke each with `poses.csv WORLDS tuned` in the order above,
saving the poses separately after every run. Use `--extended .03`,
`--distinct-heights .03` and `--manifold 32 64 4096` for the three
regression runs.

The [additional stress comparison](stress.csv) used a temporary
benchmark harness on the second allocation after the Steel comparison.
To reproduce it, in [gpu_foot_benchmark.cpp](../../../examples/gpu_foot_benchmark.cpp)
change only the distinct-height filter from `"h1"` to `"anymal_c"`.
Include `<cstdlib>` and set
`options.mixed_elimination = !std::getenv("FORCE_DOUBLE")` after
declaring the contact options. Rebuild the benchmark against the same
solver library. Run both `--distinct-heights .03` and `--extended .03`
first with `FORCE_DOUBLE=1` and then with the variable unset. The
harness changes no library code. Each distinct landing starts from
one of 4,096 different heights spread over the same 1.6 mm range
as the original eight intervals.
