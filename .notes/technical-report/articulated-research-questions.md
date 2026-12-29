# Research questions for the articulated solver

29 December 2026 · Implementation baseline `e169e45` · [Precision follow-up](aba-precision.md)

**Prior literature review is outstanding.** These are candidate contributions
and testable explanations for the measurements. We have not established
novelty, priority or a general advantage over other formulations. Reading
a competitor's implementation or documentation does not settle those
questions. Keep claims of originality out of the manuscript until the
review is complete.

## Candidate contributions to investigate

### 1. One velocity problem with two elimination strategies

Rapide's maximal solver works with explicit joint rows. Its articulated
solver starts with the same predicted body velocities and parameterizes
the stabilized equations on a forest. For each hinge the allowed angular
direction comes from the null space of the two angular log rows. The
particular velocity accounts for the current constraint error. This
matters for reversed edges and poses with joint drift. A translating
slider frame also changes the effective moment arm. The tree solve
eliminates independent speeds, then checks recovered velocities against
the original rows before integrating body poses.

* **Question.** Under what assumptions does this construction reproduce the
  mass-weighted maximal projection for inconsistent input poses, contact
  and driven joints? Separate uniqueness of body velocities from possible
  nonuniqueness of contact impulses. Velocity agreement says little about
  accumulated position drift.
* **Evidence to collect.** Give the elimination derivation, state singular
  cases, and compare with a dense reference over randomized trees, reversed
  joints and deliberate frame error. See [geometry and recovery](../../rapide/gpu/articulated.hpp)
  and the [original formulation](../gpu-aba-pgs.md).

### 2. Implicit drives inside a scalar articulated pivot

For authored hinge rate `a s + b`, timestep `h`, rotor inertia `I` and
PD gains `kp, kd`, elimination adds `a² (I + h kd + h² kp)` to the pivot
and a matching momentum term. The parent receives the reaction. Every
contact response then uses the drive-modified pivot. This avoids allocating
a sixth joint row on the tree path.

* **Question.** Does incorporating the log-row projection, reversed frame
  and stabilization bias offer anything beyond existing implicit articulated
  drive methods? Implicit PD itself is an established technique.
* **Evidence to collect.** Extend the [explicit sixth-row comparison](../validation/aba-drives/protocol.md)
  across stiffness, armature and timestep. Current scope is unbounded
  position drives with zero target speed. Saturation requires separate work.

### 3. Change the CUDA work assignment across solver stages

Independent chains factor concurrently across branches and environments.
A warp assembles a small contact response in independent speeds. For two
to four reserved contact slots, the solver lays out the response across
worlds and uses one thread per world for serial nonlinear PGS updates.
Five to eight slots use a different warp path. Recovered body rows can
be checked in parallel. The larger matrix-free path walks ancestor chains.

* **Question.** At what branch depth, contact coupling and batch size does
  changing work assignment repay its scratch traffic and kernel launches?
* **Evidence to collect.** Disable one change at a time. Compare the
  [CUDA kernels](../../rapide/gpu/articulated.cu) at fixed precision,
  tolerance and matched states. The [L4 optimization study](../validation/aba-pgs-optimized-l4/measurement.md)
  showed a substantial combined improvement, with several changes together.

### 4. Choose contact work from measured residuals

The small-system path can reuse the contact response within a step,
screen a projected previous impulse against the current residual, try a
simultaneous sticking solve, and use local three-component Coulomb updates.
Broad, difficult manifolds can attempt reduced ADMM after stalled PGS.
Acceptance checks the reconstructed physical velocities.

* **Question.** Can observable coupling and recent convergence predict a
  better path than point count? Does the local sliding solve improve total
  time at matched residual and slip error?
* **Evidence to collect.** Measure predictor acceptance, warm-start rejection,
  sweeps, redistribution, tail latency and rollback across walking, sliding
  and landing. In the [driven H100 holds](../validation/driven-h100/protocol.md),
  G1 accepted 400 of 400 sticking predictions. H1 needed redistribution in
  297 of 400 observations at the same point count. These are short holds.

### 5. Use the freedom in the particular solution to limit roundoff

The FP32 experiment exposed a conditioning question. For a child velocity
`v = X v_parent + c + S q`, replacing `c` by `c − S α` and `q` by
`q + α` preserves the physical velocity and the hard joint rows. For an
authored drive rate `a q + b`, the new bias must also be `b − a α`.
The FP32 path removes the free angular component of a hinge's particular
velocity, or the free linear component of a slider's, before narrowing.
The whole twist shifts, including the velocity from the hinge's moment arm.

* **Question.** Can a choice of affine coordinates improve the accuracy
  of reduced-precision elimination at large joint displacements, small
  timesteps or strong stabilization? For the ANYmal stance, an angle of
  0.8 rad and stabilization of 0.2 at 1 ms can introduce 160 rad/s in an
  unconstrained direction. Adjacent FP32 values there differ by about
  1.53e-5 rad/s. A physically stationary knee should not require resolving
  that cancellation.
* **Evidence to collect.** See the [paired precision experiments](../validation/aba-precision/protocol.md).
  Sweep initial joint angle independently of tracking error and compare
  alternate parameterizations at fixed inputs. Include reversed joints,
  slider travel and off-manifold poses. This is a numerical implementation
  observation whose prior art remains unreviewed.

## Hardware attribution is open

In the [GPU-policy walk](device-control.md), sustained physics throughput
in millions of world-steps/s was 18.117 on H100 and 9.264 on RTX PRO 6000
for Rapide, versus 7.663 and 10.531 for Steel 8. The [contact-free FR3
holds](driven-rtx.md) also show a crossover. PGS alone cannot explain the
whole pattern. Rapide used FP64 dynamics, Steel FP32, and the engines
differ in factorization, collision and launch structure. No measurement
here assigns a causal fraction of the gap to precision.

The [precision follow-up](aba-precision.md) compares FP32 and FP64 in
the same Rapide code at matched tolerances on both devices. It records
the original FP64 reference, failed trials and the operations that change
precision. The RTX improvement is larger than the H100 improvement on the
walk. The change also affects scratch sizes and iteration counts. Profile
factorization, contact response, iteration, recovery, validation and
integration on identical states before attributing the gain to a particular
bottleneck.

## Literature review before submission

Search prior work on constrained and implicit articulated dynamics, maximal
and reduced-coordinate equivalence, GPU tree and branch scheduling, Delassus
operators, block friction solvers and hybrid contact methods. For each
candidate, record the closest derivation or implementation, its assumptions,
the actual difference, and a test that isolates the difference. Distinguish
an algorithmic contribution from an implementation choice and an empirical
finding. Loop closure by tree elimination plus residual constraints and
matrix-free maximal methods remain separate research directions.
