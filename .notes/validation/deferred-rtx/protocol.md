# Deferring joint back substitution on RTX PRO 6000

[Performance notes](../../performance.md) · [Summary](summary.csv) ·
[Fixed-penalty changes](speedup.csv) · [Selected presets](best.csv) ·
[All combinations](pairs.csv) · [Pilot comparisons](pilots-summary.csv)

## What the kernel computes

Use the same scaled joint block A, contact coupling B and contact
block C as in the previous solver. Write A = L D Lᵀ with unit
lower-triangular L. The [response kernel](../../../rapide/gpu/contact_schur.cuh)
forms the forward solutions Y = L⁻¹ B and f = L⁻¹ b. It can then form

```text
S = C − Yᵀ D⁻¹ Y
g = c − Yᵀ D⁻¹ f
```

without back-substituting each column. The contact solver uses S and
g as before. Once the scaled contact impulse z is known, one reverse
sweep gives the joint impulses L⁻ᵀ D⁻¹ (f − Y z). For contacts on up
to two individual hinges the existing compact basis B = E W still
applies. In that case Y uses E, the small products are multiplied by
W and Wᵀ, and recovery contracts with W z.

The forward pass records which five-row panels a column can reach.
Each product visits the intersection of those two sets, including
the common serial section. The free RHS may touch every panel. One
warp recovers the combined load, handling the last 20 or 25 pivots
with shuffles and then the independent branches. It reuses the same
8 KiB cache for the packed factor and the original physical matrix in
succession. The existing contact scratch holds the factor, f and Y.
The final physical check still uses the original joint and contact
equations.

The [selection logic](../../../rapide/gpu/contact_kernels.cu) requires
grouped SM120 batches (at least 4,096 worlds), an eligible sparse
joint system, a verified panel plan with one of the two serial
layouts, at most 1,024 packed joint coefficients and at most 32
allocated contact rows. The planner checks connectivity and storage
order. It never checks model names. Increasing the contact capacity
can switch a batch back to the original path even if few contacts
are active. The full response, wide contact and rank-deficiency
fallbacks retain their existing limits. No contact is dropped.

## Experiments

[Raw pilots](pilots.csv.gz) include one pair at 32,768 worlds and
two pairs in opposite orders at 4,096 for each candidate. Compare
rates within each experiment and size. Every run used one RTX PRO
6000 Blackwell Server Edition.

* `defer` evaluated the product over all joint rows and used the
  five-row panel code for the entire reverse sweep.
* `sparsegram` intersected reachable panels, used 128 threads for the
  product and distributed the final serial pivots across a warp.
* `paths` kept the original reverse solves but used the new thread
  count and forward path selection. This isolates those two changes
  together.
* `partial5` back-substituted just the last five rows in registers
  during the original forward solve. The small 4,096-world difference
  and the later 32,768-world result have different signs.
* `hard` checked the sparse prototype with longer runs, distinct H1
  starting heights and the default penalty. The final build isolates
  the new layout in separate kernel instantiations.

## Confirmation

The [paired trials](paired) used the previous `57e4c04` binary and
`286b8f7` on one device. The fixed-penalty order at each size was
old (`control`), new (`tuned`), new (`repeat`), old (`previous`).
Each executable ran three timed 50-step trials per case, with a ten-step
warmup and resets. Take the median rate of each group of three, average
the two rates for each build within each case, divide, then take the
geometric mean across the six ratios. The tuned penalty is 0.03,
the default is 1, and both use 1e-8 physical and impulse tolerances.

| Worlds | Old M steps/s | New M steps/s | Gain | Second allocation gain |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | 4.44 | 4.58 | 3.2% | 3.0% |
| 32,768 | 5.09 | 5.27 | 3.5% | 2.9% |

Both allocations improved all six cases at both sizes. The two old
runs at 32,768 worlds differed by 2.8% in aggregate. Small changes
in individual cases should be interpreted cautiously. In separate
[profiling replays](stages.csv) the summed elimination event durations fell by
15.1% and 15.4% at the two sizes. Recovery durations rose by 34.8%
and 25.1%. Those percentages compare each stage with its own baseline,
averaging both runs per build within each case and taking the geometric
mean of the six ratios. Work overlaps across streams. Full-step gains
use unprofiled wall time.

The [second allocation](reference/rtx-pro-6000) ran the old tuned,
new tuned, new default and all eight Steel v0.4.0 settings at each
size. The [previous protocol](../rtx-contacts/protocol.md) describes
the shared inputs, pinned Newton fork and timing boundaries. The
[original benchmark protocol](../contact-throughput/protocol.md)
defines the eight presets. Both engine rates at both sizes
come from this allocation. At each size the six cases are flat-plane
support and oblique landings with friction 0.6 on G1, ANYmal C and H1.
Each benchmark has one robot model per batch. Detection, integration,
solution and synchronization are inside the 1 ms physics step.
Rendering, controllers and full-body collision are outside this study.
Rapide uses a sphere–plane detector. Steel uses Newton collision detection.

The comparison selects the fastest passing Steel preset and then
the fastest compatible Rapide preset. Check every moving link in eight
sampled worlds after 50 ms. Require each engine's anchor gaps and
penetration to stay within 0.1 mm, and engine differences within
0.5 mm and 5 mrad. The tighter flag uses 0.05 mm for all distances
and 0.5 mrad. Default ratios include failures. Endpoint agreement
does not establish equal force histories.

## Regression checks

All [54 CUDA tests](paired/cuda.txt) and [23 local tests](ctest.txt)
passed. The new CUDA test compares 4,096 worlds of G1 and ANYmal C
with the same inputs in narrow and wide allocations. It checks pose,
velocity and convergence with no, partial and full foot contact.
The largest sampled difference from the previous build over the
50-step fixed-penalty comparisons was 7.02e-12 m or less in position
and 1.11e-11 rad or less in orientation. The changed order of operations
can change iteration counts.

The 4,096-world [extended trials](paired/extended.csv) and
[distinct heights](paired/heights.csv) use 200 steps with joint
Baumgarte 0.2. The largest joint gap was 0.0373 mm. H1 reached 1,689
of 2,000 iterations at the peak, with worst residual 9.99964e-9.
[G1 dense contacts](paired/manifold.csv) used 32 points every 64th
world with eight points elsewhere. The large allocation kept this
test on the full response path.

## Reproduction

```sh
uv run --locked --group viewer python .notes/validation/deferred-rtx/report.py
uv run --locked --group modal modal run -m tools.modal_homogeneous --study friction --gpu RTX-PRO-6000 --worlds 4096,32768
uv run --locked --group viewer python tools/compare_homogeneous.py --best build/homogeneous/friction
```

The first command regenerates the tables from the archived trials.
The other two rerun the two-engine sweep with the current sources.
For the fixed-penalty comparison, keep both Release executables
and invoke each with `poses.csv WORLDS tuned` in the order above,
saving the poses separately after every run.
