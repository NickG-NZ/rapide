# Rapide in the rigid-body simulation literature

*Prior work, evidence and publication scope*

*Technical report draft · 29 December 2026*

## What is worth publishing?

**Keep one technical report for now.** Rapide’s maximal solver enforces rigid joint equations at the velocity level. On 13 robot and linkage tasks, its geometric mean throughput exceeded Steel’s at all three tested batch sizes on H100. Steel led on RTX PRO 6000 and L4. The [paired scorecard](scorecard.csv) supports a hardware-specific result. It leaves open which part of the algorithm explains the difference.

The most promising second paper concerns **how to solve the same stabilized body-velocity equations on trees**. Rapide can eliminate joint impulses or parameterize the permitted velocities with the articulated-body algorithm (ABA). This gives a controlled way to study numerical conditioning, especially when a stationary bent joint loses precision. The controller benchmark motivates that question. It cannot answer it on its own.

## Where the evidence stands

| Proposed contribution | Close precedent | What to report |
| --- | --- | --- |
| Sparse GPU scheduling | [Steel](https://skild.ai/blogs/loops-of-steel), [Brüdigam et al.](https://arxiv.org/abs/2302.05979) | Pivot schedule and residuals on all rows |
| Contact reduction | [Baraff](https://www.cs.cmu.edu/~baraff/papers/sig96.pdf), [Kamino](https://arxiv.org/html/2603.16536v2) | Cost before and after joint elimination |
| Articulated dynamics | [Pinocchio](https://github.com/stack-of-tasks/pinocchio), [Steel](https://steel.skild.ai/concepts/stabilization/) | Body state and velocity checks on trees |
| Joint speed shift | [Null-space kinematics](https://www.diag.uniroma1.it/~labrob/pub/papers/SHOR08_Chp11.pdf) | FP32 failure, remedy and limits |

## Table of contents

- [1. Maximal joint systems](#1--what-the-maximal-solver-factors)
- [2. Elimination before friction](#2--joint-elimination-before-friction)
- [3. Pinocchio, Steel and ABA](#3--what-pinocchio-and-steel-imply-for-aba)
- [4. Contact, drives and scheduling](#4--contact-work-drives-and-gpu-scheduling)
- [5. The FP32 correction](#5--the-fp32-result-worth-investigating)
- [6. Benchmark interpretation](#6--what-the-comparisons-actually-measure)
- [7. Publication priorities](#7--what-to-put-in-the-paper)

## Scope and sources

This targeted review covers the [report](rapide.md) and implementation at `9950d39`. It follows citations and searches for maximal-coordinate elimination, loop constraints, Delassus operators, GPU tree scheduling, implicit drives, local Coulomb solves and null-space stabilization. It distinguishes papers from preprints, vendor descriptions and implementation evidence. Links lead to the specific sources or archived measurements. Current documentation can describe features absent from a benchmarked release.

The review assesses overlap. It cannot establish priority or exhaust unpublished implementations. All timings come from the existing archives.

# 1 | What the maximal solver factors

## Two sparse systems can describe the same robot

Let $v$ collect the body velocities, $M$ their inertia and $J$ the joint Jacobian. Rapide’s maximal solver works in **joint impulse space**. For hard joint rows the matrix is

$$
W = J M^{-1} J^\top .
$$

Rows can couple directly when two joints act on the same moving body. The pose changes the numbers. The joint graph fixes the possible couplings. A [symbolic plan](../../rapide/gpu/sparse_plan.hpp) records fill and schedules compatible pivots. Rapide groups up to four pivots whose destination rows are disjoint. A warp processes a world. Eligible hinge panels keep five successive pivots in registers.

**Steel is the closest scheduling precedent.** [Sections 4.1–4.2 of Skild’s account of Steel 0.4.0](https://skild.ai/blogs/loops-of-steel) describe parallel branch traversal, construction-time ordering and scheduling, and different kernels for small and large mechanisms. Its direct closure method factors a **generalized velocity** system

$$
K = \widetilde H + J_{\ell}^{\top} W_{\ell} J_{\ell}.
$$

Here $\widetilde H$ is the augmented tree inertia, $J_{\ell}$ maps generalized velocities to closure rates and $W_{\ell}$ weights those closures. The tree joints are already implicit in the coordinates. In Rapide, the hinge rows themselves enter the matrix. This difference changes the matrix dimension, fill and sources of rank deficiency. Both methods reuse topology. Neither can reuse arbitrary numerical factors across changing poses.

## What predates both implementations

[Baraff (1996)](https://www.cs.cmu.edu/~baraff/papers/sig96.pdf) used a sparse multiplier formulation for tree constraints with auxiliary rows for loops and inequalities. [Tomcin, Sibbing and Kobbelt (2014)](https://graphics.rwth-aachen.de/media/papers/cr_paper1263.pdf) studied hard articulation constraints alongside loops and iterative contact resolution. [Brüdigam et al.](https://arxiv.org/abs/2302.05979) developed graph-based maximal-coordinate solvers for variational integration. [Dojo](https://arxiv.org/abs/2203.00806) combines hard contact and friction with a nonlinear complementarity formulation. The integration and contact algorithms differ, but the graph and hard-joint ideas have clear precedents.

## What the timing study establishes

The [L4 ablation](../validation/branches-l4/parallel.csv) found 42–48% higher full-step throughput on four branched trees and 6.4% on a serial arm. Even the arm improved, so the measurement includes memory-layout effects. It cannot assign the full gain to parallel pivots.

**Decisive comparison.** Replay one ordering, factor layout, precision and right-hand side. Change only the number of simultaneous pivots. Report fill, wave depth, maximum destination conflicts and time for assembly, factorization and substitution. For the rank-53 inline-four, report residuals on all 65 rows and sensitivity to the pivot threshold.

# 2 | Joint elimination before friction

## Which variables remain in the iteration?

[Kamino](https://arxiv.org/html/2603.16536v2) is the closest GPU solver in formulation. Sections 2.2–2.3 describe maximal coordinates with loops, bilateral constraints, limits and frictional contact. Eliminating body velocities yields a problem in constraint reactions. The proximal alternating direction method of multipliers (ADMM) iterates on this combined system. The paper describes dense block Cholesky and a matrix-free iterative option. The [earlier loop study](https://arxiv.org/html/2504.19771v1) discusses singular mechanisms and coupled hard contact.

Rapide takes a second elimination step where the joint block permits it. Write $A$ for the joint block, $B$ for joint-to-contact coupling and $C$ for contact coupling. For independent joint rows,

$$
D_c = C - B^\top A^{-1} B,\qquad
g_c = c - B^\top A^{-1} b.
$$

The [implementation](../../rapide/gpu/contact_schur.cuh) factors $A$ once for the current step. This leaves twelve contact components for four feet. A rank-deficient joint block or insufficient workspace can return the problem to a coupled solve. A smaller iteration matrix saves work only when it pays for building the responses and recovering the joint impulses.

## The distinction from earlier methods

[Peiret et al. (2019)](https://profs.etsmtl.ca/sandrews/publication/substructuring/) apply Schur complements to contact between subsystems. [Steel’s closure documentation](https://steel.skild.ai/concepts/loop-closures/) also describes pre-elimination of certain bilateral rows, regularized and retained in the sweep. The algebra of eliminating bilateral rows therefore cannot support a priority claim. The open performance question is how much the extra elimination saves in a batched maximal solver with the same contact law and stopping rules.

[Carpentier, Montaut and Le Lidec (2024)](https://arxiv.org/html/2405.17020v1) derive proximal ADMM for compliant and rigid contact, including the nonlinear friction correction and penalty updates. Attribute these ideas explicitly. The correction for Coulomb slip, the proximal shift that cancels at convergence and physical drive compliance serve different purposes. Convergence claims must specify which problem and which residual they cover.

## Precision and fallback

[Carson and Higham](https://eprints.maths.manchester.ac.uk/2629/) give the numerical background for solving corrections at lower precision than residual evaluation. Their nonsingular-system analysis does not certify skipped pivots. Rapide’s [joint solver](rapide.pdf) evaluates the unscaled FP64 residual with the original Jacobian, including skipped rows. The [mixed contact extension](../validation/mixed-contact-rtx/protocol.md) solves for changes around the previous load while enforcing friction on absolute impulses. Keep this extension separate from the earlier H100 measurements.

**Decisive comparison.** On identical contact snapshots, time the full and condensed systems with identical tolerances. Record response assembly, refactorizations, recovery, failures and peak storage. Comparing with Kamino measures an entire implementation. The internally controlled experiment isolates elimination.

# 3 | What Pinocchio and Steel imply for ABA

## The same body-velocity problem on a tree

[Featherstone’s articulated-body algorithm](https://doi.org/10.1177/027836498300200102) and subsequent [parallel divide-and-conquer work](https://royfeatherstone.org/abstracts.html) established recursive and parallel articulated dynamics. His [analysis of branched inertia matrices](https://royfeatherstone.org/papers/sparse.pdf) explains why independent limbs expose work. [RedMax](https://people.engr.tamu.edu/sueda/projects/redmax/WWBHKS2019.pdf) combines reduced and maximal modeling and implicit forces. The broad idea of mixing coordinate descriptions has a long history.

Rapide stores body poses and velocities on both paths. Its [tree implementation](../../rapide/gpu/articulated.hpp) derives the hinge motion axis from the two angular log rows at the uploaded pose. It handles a reversed edge and the moving frame of a slider. This yields a useful testable statement even when a pose has drifted away from the ideal joint manifold.

**A check on the proposed equivalence.** Fix a pose and a contact impulse $p$. Let $H$ be a symmetric positive definite effective inertia, $f$ the predicted momentum including matching drive terms, $Jv=b$ the consistent hard joint rows and $G$ the foot Jacobian. The constrained step minimizes

$$
\tfrac12 v^\top H v - v^\top(f+G^\top p)
\quad\text{subject to}\quad Jv=b.
$$

If $Jc=b$ and the columns of $N$ form a basis for $\ker J$, substituting $v=c+Nu$ gives

$$
(N^\top H N)u=N^\top(f+G^\top p-Hc).
$$

The reduced Hessian is positive definite because $N$ has full column rank. Both eliminations therefore give the same unique velocity. The foot response is $G N (N^\top H N)^{-1} N^\top G^\top$. This argument fixes the impulse. It does not prove uniqueness of a frictional contact solution, equivalence with a saturated drive or equality over many integration steps. Nor does it prove that every code path builds the intended $c$ and $N$.

## Pinocchio is a close algorithmic reference

[Carpentier, Budhiraja and Mansard (RSS 2021)](https://roboticsproceedings.org/rss17/p017.html) exploit tree sparsity in a constrained KKT factorization. [Sathya and Carpentier](https://www.agimus-project.eu/media/attachments/2025/01/23/constrained-articulated-body-dynamics-algorithms.pdf) develop constrained articulated algorithms. [PV-OSIMr](https://www.ajaysathya.com/assets/pdf/PV_OSIMr_RAL_24.pdf) constructs the Delassus matrix, which maps contact impulses to velocity changes. The [2026 matrix-free study](https://www.ajaysathya.com/assets/pdf/26_matrix-free_delassus.pdf) applies it or its damped inverse without materializing the matrix. These are direct precedents for response construction and memory scaling. Their operator timings cannot stand in for a complete CUDA simulation step.

## Closed loops

Rapide’s current ABA path [rejects loops](../../test/test_articulated.cpp). Steel keeps a spanning tree and represents cuts as closures. [LCABA](https://www.ajaysathya.com/assets/pdf/LCABA.pdf) treats loop constraints recursively. A [December 2026 preprint](https://arxiv.org/abs/2612.40245) combines local embedding with LCABA. Use a local four-bar, a shared payload and a redundant cranktrain to compare these choices before proposing a hybrid. Keep the hybrid outside the current performance claim.

# 4 | Contact work, drives and GPU scheduling

## What does one sweep reuse?

[Steel’s general sweep](https://steel.skild.ai/concepts/matrix-free-sweep/) stores a row and its velocity response and updates the world velocity. Its documentation also describes specialized small dense kernels. [Steel’s launch article](https://skild.ai/blogs/steel) explains how heterogeneous workloads are dispatched. Avoid characterizing all Steel executions as matrix-free or claiming that caching alone differentiates Rapide.

Rapide’s [CUDA dispatch](../../rapide/gpu/articulated.cu) uses both contact capacity and mechanism size. For up to 32 bodies and 32 independent speeds it can assemble a contact matrix in a warp. With two to four reserved slots, the remaining serial sweep can run in one thread per world using a layout tiled across worlds. Five to eight slots use a warp path. The general path propagates along ancestors. Slot count is a capacity, so the same live contacts may take different paths.

[GRiD](https://arxiv.org/abs/2109.06976) already exploits parallelism within and across GPU dynamics computations. [Metamorphysics, Section IV-D](https://arxiv.org/html/2612.29337v1), a December 2026 preprint, describes ABA unit-impulse responses, soft projected Gauss–Seidel (PGS) and implicit drive augmentation. A result about switching work assignment needs a controlled comparison at fixed active contacts, reserved capacity, tolerances and state.

## A sliding contact has a particularly close precedent

[Hwangbo, Lee and Hutter (2018)](https://doi.org/10.1109/LRA.2018.2792536) solve contacts individually using bisection. [Daviet’s thesis, Section 4.1.2, Eq. (4.7)](https://gdaviet.fr/files/these-gdaviet-archivage.pdf), gives the Bonnefon–Daviet reduction. Sliding velocity is opposite to the tangential impulse. Eliminating the normal equation leaves a tangential Schur complement $T$ and a scalar $\alpha$,

$$
(T+\alpha I)p_t=y,\qquad \|p_t\|=\mu p_n,\qquad \alpha\geq 0.
$$

The [Rapide update](../../rapide/gpu/articulated.hpp) uses the same reduction. It keeps a norm equation whose square leads to a quartic. It starts Newton iteration from a triangle-inequality bound, limits it to eight attempts and falls back to a projected tangent update. Test conditioning, feasible roots, iterations and failure rates against bisection and a high-precision root enumeration. Do not claim a new contact law or guaranteed convergence.

## Drives and switching rules

[Yin and Yin (2020)](https://www.cs.sfu.ca/~kkyin/papers/fastSPD.pdf) give a linear-time stable PD algorithm. [Steel](https://steel.skild.ai/concepts/stabilization/) documents $h k_d+h^2 k_p$ on the mass diagonal and distinct effort-limit modes. [Drake](https://raw.githubusercontent.com/RobotLocomotion/drake/master/multibody/contact_solvers/sap/sap_pd_controller_constraint.h) implements a bounded PD constraint. In Rapide’s [unbounded tree pivot](../validation/aba-drives/protocol.md), an authored rate $a u+b$ adds $a^2 (I_r+h k_d+h^2 k_p)$ to the pivot, including rotor inertia $I_r$. The bias $b$ enters the load. The [bounded maximal servo](../controllers.md) instead holds saturated rows at the torque limit and reevaluates the active set.

[Warm starting](https://box2d.org/posts/2024/02/solver2d/) is established. In the [L4 four-foot snapshot](../validation/aba-pgs-optimized-l4/measurement.md), a sticking prediction took twelve conjugate gradient iterations and no PGS sweeps. With five to eight active points, Rapide can try reduced ADMM after eight unsuccessful sweeps. That branch cannot explain the four-foot result. Count predictor hits, rejected guesses, sweeps and redistribution attempts before attributing a walking speedup to PGS.

The [H100 driven holds](../validation/driven-h100/protocol.md) show why. Both humanoids had eight contact points. G1 accepted the sticking prediction in all 400 observations. H1 needed reduced ADMM in 297 of 400. Each observation represents one target pattern at one step. This is a case for measuring contact coupling and recent convergence alongside point count.

# 5 | The FP32 result worth investigating

## How a stationary joint can lose precision

In Rapide’s velocity parameterization, let $Xv_p$ transport the parent twist to the child, $c$ satisfy the biased joint rows, $S$ span the free motion and $u$ be its scalar speed. A bent hinge can be stationary while the chosen $c$ contains a large component parallel to $S$. A speed of the opposite sign cancels it in exact arithmetic.

For an aligned knee bent by 0.8 rad, stabilization 0.2 and a 1 ms step, the two cancelling terms can each reach 160 rad/s. The spacing between neighboring FP32 values there is about $1.53\times10^{-5}$ rad/s. This estimates resolution at that magnitude. It is neither the observed velocity error nor a bound on the final contact residual.

## The change and its limits

[Null-space kinematics](https://www.diag.uniroma1.it/~labrob/pub/papers/SHOR08_Chp11.pdf) explains the freedom to choose a particular solution. An [axis-alignment hinge formulation](https://www.danielchappuis.ch/download/ConstraintsDerivationRigidBody3D.pdf) constrains two rotations directly and can avoid introducing an angle about the free axis in the first place. A solver that stores a joint angle as a coordinate need never create this cancellation.

Rapide chooses $\alpha=S_\omega^\top c_\omega$ for a hinge with unit angular axis, or the corresponding linear projection for a slider. It [transforms the full twist](../../rapide/gpu/articulated.hpp) in FP64 before rounding,

$$
c'=c-S\alpha,\qquad u'=u+\alpha,\qquad
c'+Su'=c+Su.
$$

The hinge’s linear moment-arm term must move with the angular term. If the authored rate is $a u+b$, it becomes $a u'+(b-a\alpha)$. This is a choice of coordinates within the allowed velocities. It is not a minimum-energy projection of the six-dimensional twist.

**Assessment.** The identity is elementary. The sources reviewed here did not explicitly describe this full correction before narrowing precision in an off-manifold velocity ABA with projected drives. That is a reason to publish the failure and remedy, without asserting priority.

## Evidence and next test

In the [paired precision study](aba-precision.md), the unshifted FP32 hold failed at step 9 at $10^{-5}$. The shifted version completed 20 steps. Both 10,000-step GPU walks completed at $10^{-4}$ after the change. FP32 still rejected steps at $10^{-5}$ and $10^{-8}$ on both GPUs.

Sweep bend angle at zero tracking error. Vary timestep and stabilization independently. Compare the original bias, the full shift, direct construction from constrained rows and an FP64 reference. Include reversed edges, deliberate drift, translated sliders and off-center anchors. Measure reconstructed velocities, authored drive rates, maximum physical residual, rejected steps and post-integration drift. A gain over the original bias alone may describe a repair specific to that parameterization.

# 6 | What the comparisons actually measure

## Why MuJoCo Warp belongs in the paper

[Todorov, Erez and Tassa (2012)](https://homes.cs.washington.edu/~todorov/papers/TodorovIROS12.pdf) describe MuJoCo’s generalized-coordinate dynamics. Its [computation reference](https://mujoco.readthedocs.io/en/stable/computation/index.html) explains tree-sparse inertia, convex soft constraints and primal and dual solvers. [MuJoCo Warp 4.1.0](https://pypi.org/project/mujoco-warp/4.1.0/) is the GPU version used here. Its solver support differs from the CPU engine. The [walking adapter](../../examples/newton_contacts/walk_compare.py) uses Newton collision, explicit pairs and an elliptic friction cone. The primary 100/50 setting gives upper limits on solver and line-search iterations. It does not specify 100 PGS sweeps.

A soft contact can produce a larger overlap and a smaller impact peak while supporting the same time-averaged weight. [Le Lidec et al.](https://arxiv.org/abs/2304.06372) separate nonpenetration, complementarity and dissipation in contact evaluation. [Castro, Permenter and Han](https://arxiv.org/abs/2110.10107) provide a distinct convex compliant formulation. Separate agreement with a rigid law from agreement with measured forces.

## Three experiments, three conclusions

**Passive stepping.** The [117 pairs](scorecard.csv) compare the maximal solver with Steel 0.4.0 at 1 ms over reset 50-step trials. The H100 geometric means are 1.31×, 1.08× and 1.13× at 4,096, 16,384 and 32,768 worlds. Only five of thirteen cases favored Rapide at the middle size. Steel led on average on L4 and RTX PRO 6000. Neither MuJoCo Warp nor Kamino was timed in this grid.

**Feedback control.** [Isaac Gym](https://arxiv.org/abs/2108.10470) established GPU-resident simulation and policy execution. The [ANYmal C protocol](../validation/device-control/protocol.md) measures one policy, eight commands and 4,096 worlds. H100 FP64 ABA sustained 16.640 million world-steps/s including control, 2.25× Steel 8 and 2.89× MuJoCo Warp 100/50. On RTX the same comparison gave 0.88× and 0.97×. In a [different RTX allocation](contact-accuracy.md), FP32 at $10^{-4}$ gave 1.29× and 1.43× over steps 501–10,000. Including startup put MuJoCo Warp ahead. The [precision comparison](aba-precision.md) also changes scratch traffic and iteration thresholds. GPU arithmetic throughput alone cannot explain the crossover.

**Trajectory agreement.** In the [earlier L4 G1 fall](../accuracy-comparison.md) the harness retried eight steps at relaxed tolerances. At 3 s the median over eight worlds of the mean link-origin separation from Kamino was 2.93 mm. At a fixed $10^{-8}$ the run stopped at 0.26 s. Retain both outcomes. This comparison used an earlier maximal solver and provides no Kamino speed ratio.

## What Pinocchio verified

The [cross-check](../../tools/driven/check_pinocchio.py) constructs inertias and Jacobians in Pinocchio 3.8.0, adds the same drive terms, builds a dense response with NumPy and calls Pinocchio’s Coulomb PGS solver. The maximum net impulse difference **between these two references** was below $4.01\times10^{-12}$ N·s over [eight starts](../validation/contact-accuracy/pinocchio.csv). It is not a Rapide error bound. Both references use the same geometry and rigid law, and opposite foot errors can cancel.

# 7 | What to put in the paper

## Suggested text for related work

**Maximal coordinates.** [Baraff](https://www.cs.cmu.edu/~baraff/papers/sig96.pdf) separated tree constraints from auxiliary rows, and [Brüdigam et al.](https://arxiv.org/abs/2302.05979) exploited graph structure for maximal-coordinate variational dynamics. [Kamino](https://arxiv.org/html/2603.16536v2) applies proximal ADMM to coupled rigid constraints and contact on GPUs. We use a fixed joint graph to schedule the elimination of joint impulses across a batch. When the joint block permits elimination, we reuse its factors to build a smaller contact problem and recover the impulses. We evaluate the resulting body velocities against the original joint equations.

**Articulated dynamics.** Articulated recursions and sparse constrained dynamics offer alternative ways to apply inverse inertia and construct contact responses. [Steel](https://skild.ai/blogs/loops-of-steel) demonstrates GPU scheduling of branched traversals and sparse closure solves. [Sathya et al.](https://www.ajaysathya.com/assets/pdf/26_matrix-free_delassus.pdf) study matrix-free Delassus operations. In our tree implementation, we retain body poses as state and parameterize admissible velocities at the current pose. We evaluate how the choice of particular velocity affects single-precision solves and measure controller-inclusive throughput separately from passive dynamics.

## Experiments in priority order

**1. Isolate the main claim.** Compare a full joint-and-contact solve with bilateral elimination on the same inputs and hardware. Reuse the existing 13-case evidence for context. Select G1 stance and landing for coupled friction, a payload for closure and the cranktrain for rank deficiency. Label cases with no contact or no eligible elimination as controls. Record original-equation residuals and failures alongside time.

**2. Check controller generality.** Run a second driven robot under feedback, including both steady support and impact. Rotate solver order across fresh allocations. Report cold and sustained windows, per-allocation variability, collision and policy costs, completion, slip and impulse errors at multiple settings. Keep native contact defaults visible even if adding a separate rigidity-matched comparison.

**3. Test the tree argument.** Extend the [existing dense and driven-row checks](../../test/test_articulated.cpp) to random trees, reversed hinges and biased poses. Hold the contact impulse fixed first. Then release it and compare velocities, contact residuals and net impulse, allowing nonunique force distributions. Run the bend-angle test in Section 5 before committing to a separate ABA paper.

## Editorial decision

One report can explain both elimination strategies today. A second paper becomes more compelling if the tree formulation predicts failure boundaries across robots, and if the numerical correction or GPU schedule survives isolated comparisons. Until then, describe these as implementation and measurement results. Avoid claims of priority, equal physical accuracy, or a general advantage across GPUs.

*Evidence.* [Current report](rapide.md) · [Articulated research questions](articulated-research-questions.md) · [Publication checks](publication.md) · [Controlled contact study](contact-accuracy.md).
