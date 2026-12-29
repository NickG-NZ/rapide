# CUDA articulated trees and projected Gauss–Seidel

2026-12-20, based on 5ba3798. The experiment is opt-in through
[`JointSolver::Articulated`](../docs/development.md#articulated-trees-with-contact).
It changes both the joint-only and contact step for a batch. Existing
`Auto`, sparse and mixed solves retain their selection and failure behavior.

See [GPU solver hypotheses and experiments](gpu-solver-hypotheses.md) for
the follow-up on loop closure, solver selection and matrix-free maximal
coordinates.

## Why the row limit depends on the solver

At this revision the maximal joint plan and report have space for 128
scalar rows. The full ADMM workspace and report have space for 224 total
rows. The one-lane-per-row part of ADMM also requires a block width no
larger than 1,024. Larger compile-time arrays alone would leave quadratic
storage for dense contact work and a block-width limit. Some other uses
of 1,024 in this code are cache sizes or world group sizes.

This experiment instead launches blocks of 64 independent world threads.
A world owns one record per body and two buffers of impulses indexed by
contact slot and world. Apart from the inputs and outputs, the main device
cost per world is 568 bytes per body for the ABA workspace, 48 bytes per
reserved point for two FP64 impulse triples and two small reports. The
topology is shared. Each impulse buffer grows on first use. Storage is
linear in the body count and contact capacity. The longest tree path and
the number of PGS sweeps still affect latency.

## Velocity solve

Use the maximal solver's FP64 prediction, including external loads,
gyroscopic torque and gravity. Factor at the uploaded poses. The problem
without contact is mass-weighted projection of these predicted velocities
onto the affine joint equations. This differs from integrating the CPU
ABA backend's generalized coordinates. The velocity constraints hold to
the requested tolerance before retraction. The timestep still has the
maximal method's pose drift.

For each dynamic child, write `v = X v_parent + c + S q` in world axes
at the COM. The offset in X comes from the two attachment arms. The
slider uses the translating-frame correction. For a hinge, S uses the
null direction of the two angular log rows. The bias c is a particular
solution for the Baumgarte targets. This works also for reversed joints
and off-manifold input. Fixed joints omit the scalar motion.

In the reverse pass let A be the subtree inertia and p its predicted
momentum. Define `U = A S`, `D = S' U`, `G = U / D`, `h = S' p / D`.
Elimination adds the following to the parent.

```
A_parent += X' (A - G U') X
p_parent += X' (I - G S') (p - A c)
```

A floating root solves its resulting six-dimensional system. During
recovery, `x = X v_parent + c` and `v = x + S (h - G' x)`.
For a test wrench f the local speed coefficient is `s = S' f`.
Add `s² / D` to the inverse effective mass and pass `X' (f - G s)`
to the parent. An applied impulse changes h by `s / D`. Wrenches from
both sides of a self-contact merge before evaluating their shared
ancestors. This keeps the cross term. Static roots absorb the wrench.

Within a sweep, contacts immediately see earlier impulse updates through
these independent speeds and root velocities. For loaded frictional points,
polarization of six directional mobilities gives a local 3×3 response.
Use a sticking update when the block is nonsingular and the result lies
inside the Coulomb cone. Otherwise update the unilateral normal then
project a tangent step onto the friction disk. A trace bound keeps both
tangent components on a common step size. After each sweep, recover all
body velocities and check the physical contact residuals. Before commit,
independently assemble and check the original joint rows. Exhaustion,
bad inputs or a failed integration invalidate the whole batch.

The reverse pass and each recovery are linear in bodies. Contact work per
sweep is proportional to the sum of endpoint path lengths. In a long
chain with many contacts this can be quadratic in the number of links.
Cold starts, repeated path walks, a large strided body workspace and
divergence between worlds are important costs to measure.

## Measurement protocol

```sh
uv run --locked --group modal modal run -m tools.modal_articulated
```

The [benchmark](../examples/gpu_articulated_benchmark.cpp) times one
synchronous 1 ms step in 4,096 identical worlds. It resets the initial
state and impulse history before each trial, outside the timed interval.
The median covers seven samples after two warmups. The timer includes
launch and status synchronization, excludes collision generation, uploads
and report downloads, and uses default tolerances of 1e-8. The comparison
is against `Auto` on the same input. The first foot sample and the full
set test different amounts of contact coupling. Iterations count ADMM
iterations or PGS sweeps and have different costs. These cold snapshots
do not predict warm trajectory speed or landing accuracy.

The 210-hinge chain is one floating tree loaded at the tip. The 345
independent vertical sliders test high contact count with no inter-point
coupling and no tangential motion. They represent a favorable capacity
test. Neither is a general benchmark for dense frictional stacking.

## L4 results

The [block PGS run](https://modal.com/apps/nick-3/main/ap-Bmghq4V176dczB0XVEtdA4)
used CUDA 12.8 targeting SM89 on an NVIDIA L4. See the
[raw timings](validation/aba-pgs-l4/block.csv),
[failed H1 residuals](validation/aba-pgs-l4/h1.txt) and
[CUDA tests](validation/aba-pgs-l4/cuda.txt).
These measurements used the same three CMake targets and validation commands
as the standalone runner above. The last column counts PGS sweeps.

| Case | Points | Auto ms | ABA/PGS ms | Sweeps |
| --- | ---: | ---: | ---: | ---: |
| ANYmal C | 0 | 0.982 | 1.009 | 0 |
| ANYmal C | 1 | 5.996 | 1.073 | 1 |
| ANYmal C | 4 | 7.219 | 4.399 | 14 |
| G1 | 0 | 1.801 | 1.862 | 0 |
| G1 | 1 | 6.633 | 4.742 | 21 |
| G1 | 8 | 8.313 | 111.823 | 150 |
| H1 | 0 | 1.441 | 1.532 | 0 |
| H1 | 1 | 3.970 | 1.620 | 1 |
| H1 | 8 | 23.414 | rolled back | 2,000 |
| 20 sliders | 20 | 45.331 | 1.687 | 1 |
| 345 sliders | 345 | over limit | 32.097 | 1 |
| 210 hinges | 1 | over limit | 21.975 | 1 |

The large slider case sustained 127,612 world-steps/s for 1,725 joint
rows plus 1,035 contact rows. The single chain reached 186,390 world-steps/s
with 1,050 joint rows and three contact rows. The scalar normal plus
projected tangent update in the [initial run](https://modal.com/apps/nick-3/main/ap-87fLqerjbg4k7GnCwyoXKA)
needed 239 and 265 sweeps on the one- and four-point ANYmal cases
([raw timings](validation/aba-pgs-l4/scalar.csv)). Introducing the local
sticking solve reduced those to one and 14. G1 with eight points went
from 261 sweeps to 150 and still took 13.5 times as long as Auto.

The CUDA suite passed all 59 cases including a mixed batch of 65 ANYmal
worlds checked against the maximal solver, the large slider batch and
rollback after bad input or PGS exhaustion. The host tests use the same
single-world code. They cover off-manifold velocities and poses against
a dense solve, self-contact, sliding, sticking, an analytical tip impulse
on 210 hinges, topology rejection, and 50 forced G1 steps against the CPU
maximal backend. The G1 test checks the velocity vector within 1e-8 and
each pose within 1e-10 at each step.

## Selection

Keep Auto on the existing path. Choose ABA/PGS explicitly for supported
oversized trees and test it for sparse contact or weakly coupled branches.
Retain the maximal path for loops and highly coupled foot contacts. Point
count alone is a poor selector. Twenty independent sliders converge in one
sweep while eight points sharing a humanoid base can exhaust the budget.
One slow world can delay or invalidate the entire batch.

Before enabling automatic selection, compare changing contact sets and
warm starts on the same trajectories. For in-limit forests, measure a
short PGS trial with a per-world retry through the existing ADMM path.
For oversized forests with small coupled manifolds, test ABA elimination
followed by the existing reduced ADMM on only the contact rows. For many
independent contacts, schedule independent components in parallel. These
are follow-up experiments. This implementation has no automatic retry.

## ANYmal follow-up

The [same-L4 Steel comparison](validation/anymal-steel-l4/measurement.md)
reproduced the single-point gain against cold Auto. Steel at 12 iterations
was 1.43× faster than ABA/PGS on that snapshot. Tuned ADMM was the fastest
Rapide solver on both four-foot trajectories. Steel at 12 iterations
passed the tight endpoint checks and ran 2.06× faster than tuned ADMM in
support and 2.31× faster on landing.

## Optimization follow-up

The [second L4 study](validation/aba-pgs-optimized-l4/measurement.md)
supersedes the cold-start performance and selection guidance above. It
keeps the solver opt-in and adds parallel chain factorization, a cached
contact solve for small robots, screened warm starts, and a simultaneous
sticking predictor. The unrestricted matrix-free path remains available.

For each contact, let W be the local three-by-three mobility and b = Wp − v
where v includes the bias and all current impulses. Sticking solves Wp = b.
On the sliding boundary use a nonnegative scalar s so the two tangential
velocities are −s times their respective impulses. Eliminate the normal
equation and solve the shifted two-dimensional Schur complement. After
multiplication by the determinant, the cone boundary equates the length
of an affine vector to a quadratic. The triangle inequality supplies
the initial upper bound. Up to eight Newton steps refine it. A singular
or poorly conditioned local system falls back to a projected tangent
step. All modes check the recovered velocities against the original
equations before committing.

For contact buffers with two to eight slots on small robots, each warp
forms the Jacobian in independent ABA speeds and its response. Their
product supplies the contact matrix for the whole step. Earlier updates
affect subsequent points immediately. Neither contact mobility nor body
poses are carried between steps. Only an impulse guess survives, and
only if it lowers the initial physical error on the new problem.

On a broad manifold, eight unsuccessful PGS sweeps trigger a reduced
ADMM trial of up to 200 iterations. The shifts alternate between 1e-5
and 0.01 in 25-iteration intervals. The first allows rapid changes in
the load distribution of nearly redundant points. The second restores
agreement between the unconstrained solution and the projected impulses.
These empirical shifts have been tested at the mass and length scales
of the robot fixtures. An unsuccessful trial restores the PGS iterate.
The combined count is bounded by the requested iteration limit.
