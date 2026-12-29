# Rapide: Scaling GPU Physics Without Softening Joints

*Block-sparse joint elimination and articulated-body dynamics on GPUs*

**Nick Goodson**

*Technical report draft · 29 December 2026*

## Abstract

Maximal coordinates put every rigid body in the simulation state and treat all joints, including loop closures, as constraints. This simplifies the description of closed chains but requires a coupled solve at each timestep.

Rapide’s maximal-coordinate GPU solver schedules sparse elimination of joint impulses within a warp. It reuses the schedule across worlds and checks single-precision solutions against every original row in double precision, including redundant loop constraints. The solver handles torque limits and reuses eligible joint factors to reduce the contact problem. It solves this problem by the proximal alternating direction method of multipliers (ADMM), with a selective semismooth Newton correction for difficult impacts and sliding contacts. In a one-second test on the grounded G1 arms, a hinge curvature correction reduced peak angular drift 20-fold without a second impulse solve. A separate tree solver combines the articulated-body algorithm (ABA) with projected Gauss–Seidel contact iterations.

We compare the maximal solver with Steel 0.4.0 on 13 workloads spanning benchmark robots and two closed-chain mechanisms. On NVIDIA H100, Rapide’s geometric mean throughput relative to Steel was 1.31× at 4,096 worlds, 1.08× at 16,384 and 1.13× at 32,768. Steel led on average on RTX PRO 6000 and L4, where the ratio ranged from 0.59× to 0.94×.

In a separate ANYmal C walk with 4,096 worlds on H100, Rapide’s FP64 ABA solver sustained 2.25× the throughput of Steel and 2.89× that of MuJoCo Warp, including GPU policy evaluation. On RTX PRO 6000, both engines outpaced FP64 but trailed Rapide’s FP32 solve at a looser tolerance. We also compare the maximal solver’s trajectory during a Unitree G1 fall with those of Kamino, Steel and MuJoCo Warp.

![Joint coupling patterns for a serial arm, a quadruped, a bimanual grasp and an inline-four cranktrain](figures/structure.png)

*Figure 1. Each diagonal block represents one joint. Off-diagonal blocks couple joints sharing a moving body, adjacent in model order (teal) or farther apart (orange). Block widths reflect constraint counts.*

## Motivation

The joint graph fixes the sparsity pattern while the coefficients vary with pose. A serial arm couples adjacent joints, a quadruped couples limbs through its base, and a shared payload closes a kinematic chain between two arms.

Our hypothesis is that parallel elimination within a mechanism and reuse of its sparse schedule across worlds can deliver competitive GPU throughput without adding joint compliance.

## Table of contents

- [1. Parallel sparse elimination](#1--parallel-sparse-elimination)
- [2. Mixed-precision iterative refinement](#2--mixed-precision-iterative-refinement)
- [3. Joint elimination in frictional contact](#3--joint-elimination-in-frictional-contact)
- [4. ADMM and Newton correction](#4--coulomb-contact-with-admm-and-newton-correction)
- [5. Numerical accuracy and joint drift](#5--numerical-accuracy-and-joint-drift)
- [6. Benchmark results](#6--benchmark-results)
- [7. Ablation studies and discussion](#7--ablation-studies-and-discussion)
- [8. Articulated dynamics under feedback control](#8--articulated-dynamics-under-feedback-control)
- [A. Measurement protocol and evidence](#a--measurement-protocol-and-evidence)
- [B. Controlling roundoff in articulated joints](#b--controlling-roundoff-in-articulated-joints)
- [C. Rigid contact reference and limitations](#c--rigid-contact-reference-and-limitations)
- [D. Hinge curvature and drift](#d--hinge-curvature-and-drift)

---

# 1 | Parallel sparse elimination

A revolute joint contributes five constraint rows, three for pivot coincidence and two for axis alignment. For example, on a Unitree G1, 23 hinges yield 115 rows. Only 71 of the 529 possible joint blocks can be nonzero before factorization.

## The impulse equation

Let $J$ denote the constraint Jacobian, $M$ the block-diagonal mass matrix, $v^*$ the predicted twist vector and $u$ the stabilized velocity target. The constraint matrix $W$ and right-hand side $b$ define the system for the joint impulses $\lambda$ and the corrected twists $v^+$.

$$
\begin{aligned}
W &= J M^{-1} J^{T} \\
b &= u - J v^{*} \\
W \lambda &= b \\
v^{+} &= v^{*} + M^{-1} J^{T} \lambda
\end{aligned}
\tag{1}
$$

Rows couple directly only through a shared moving body. At setup, Rapide records these incidences and reserves storage for fill introduced by elimination. At each step it recomputes the geometry and reuses each angular response to inverse inertia across row pairs.

## Finding independent pivots

A minimum-degree ordering limits fill. Pivots can share an elimination wave only if their affected row sets are disjoint. This includes destination rows, since independent limbs can still update the same torso diagonal.

![Serial and parallel elimination depth by mechanism](figures/waves.png)

*Figure 2. Scalar pivots and elimination waves for the five tree models [1]. Each wave groups up to four independent pivots. The number of updates per wave varies with the graph.*

## Mapping the schedule to CUDA

One warp per world distributes each wave across 32 lanes and traverses the schedule in reverse for substitution. For eligible five-row hinge panels, the mixed solver keeps intermediate values in registers through five pivots. At junctions the solver resumes the general sparse schedule.

## Relation to earlier sparse solvers

[Tomcin, Sibbing and Kobbelt (2014)](https://graphics.rwth-aachen.de/media/papers/cr_paper1263.pdf) factor the same maximal-coordinate joint matrix with sparse Cholesky, using diagonal regularization for redundant constraints. [Steel’s direct closure solver](https://skild.ai/blogs/loops-of-steel) also precomputes a schedule, but its unknowns are generalized velocities. Tree joints are implicit in those coordinates.

Our contribution combines a warp schedule for the explicit joint rows with a check on the original equations. A small pivot can be skipped during factorization while its equation remains binding for acceptance. Section 2 describes this check. Section 7 measures how the benefit of the schedule varies with topology.

---

# 2 | Mixed-precision iterative refinement

A small residual for a rounded system need not imply a small residual for the original equations. We evaluate the unscaled residual from the original Jacobian and body inertias, avoiding a second full-precision matrix on eligible hinge batches [2].

## Joint-only systems

**Initial solve.** Rapide computes the geometry and right-hand side in double precision (FP64). A diagonal scaling $S$ normalizes positive diagonal entries of $W$ to unity in $S W S$. The mixed solver uses single precision (FP32) for factorization and substitution, and for matrix assembly on eligible hinge batches.

**Refinement.** One correction step reuses the FP32 factors to solve for $x$. Residual evaluation and accumulation of the impulse correction use FP64.

$$
\begin{aligned}
r &= b - J (M^{-1} J^{T} \lambda) \\
(S W S) x &\approx S r \\
\lambda &\leftarrow \lambda + S x
\end{aligned}
\tag{2}
$$

**Acceptance criterion.** After refinement, the maximum absolute FP64 residual must be at most 10⁻⁸ across all rows, including skipped pivots. The inline-four cranktrain, for example, has rank 53 but must satisfy all 65 equations.

![Batch latency against the number of rejected worlds](figures/retries.png)

*Figure 3. A controlled four-bar experiment on L4 [3]. Each group shows the time for one synchronized step of 4,096 worlds. Near-singular starts force a known number of retries. For one rejection, local recovery avoids almost all the cost of repeating the batch.*

## Selective FP64 recovery

The solver queues the indices of rejected worlds on the GPU and repeats only those solves in FP64. For systems assembled in FP32, the recovery kernel reconstructs the matrix from the retained FP64 geometry. Rapide commits the batch only after every world satisfies the acceptance criteria.

In the four-bar experiment, we varied the number of mechanisms initialized near a singular configuration [3]. With one rejection among 4,096 worlds, selective recovery reduced batch latency from 502 to 269 µs. Both policies incur similar costs when every world requires recovery.

---

# 3 | Joint elimination in frictional contact

An impulse at one foot changes the velocity of the other through the articulated body. Each contact must also satisfy a local friction law.

## Prior work and formulation

Kamino [11] simulates closed kinematic chains on GPUs in maximal coordinates. Tsounis et al. use proximal ADMM to solve jointly for bilateral constraints, limits and frictional contacts. We follow Kamino’s implementation in Newton [12] when setting the velocity bias for rigid constraints. Penetration is corrected gradually, while a positive gap permits approach up to the available separation over the timestep.

Rapide eliminates bilateral constraints before ADMM, preserving mechanical coupling in a smaller system. At three rows per contact, the reduced systems have 12 rows for ANYmal C and 24 for each Unitree humanoid [4].

## Reduction and impulse recovery

Let $A$ and $C$ denote the scaled joint and contact blocks, $B$ their coupling, and $b$ and $c$ the scaled right-hand sides. For full-rank $A$, one factorization yields the free response $y = A^{-1} b$ and contact responses $X = A^{-1} B$. The Schur complement and reduced right-hand side are

$$
\begin{aligned}
C' &= C - B^{T} X \\
c' &= c - B^{T} y
\end{aligned}
\tag{3}
$$

For scaled contact impulses $\lambda_c$, back substitution recovers the scaled joint impulses

$$
\lambda_{j} = y - X \lambda_{c}
\tag{4}
$$

For eligible sparse systems, Rapide forms both products in Eq. (3) from forward substitutions alone. A single reverse sweep then recovers the joint impulses under the combined load. If $A$ is rank deficient or the response exceeds available workspace, ADMM operates on the full system with unrestricted joint impulses.

**Mixed-precision extension.** Rounding a sustained support impulse at every step introduces fresh error even at rest. We evaluate the residual at the previous impulses in FP64, then use FP32 elimination to estimate the change in impulse. ADMM enforces friction on the total impulse in FP64. Recovery, physical checks and selective retries also use FP64. Only ANYmal C qualified on RTX PRO 6000 [9]. Table 4 uses the earlier FP64 baseline.

## Joint drives and effort limits

A position servo with stiffness $k_p$, damping $k_d$ and rotor inertia $I_r$ acts implicitly on a hinge. It contributes one compliant row along the hinge axis $J_d$, with impulse $\lambda_d$ over the timestep $h$

$$
\begin{aligned}
J_d v^{+} + \lambda_d / k &= \beta \\
k &= h (h k_p + k_d) + I_r \\
\beta &= (I_r \omega - h k_p e) / k
\end{aligned}
\tag{5}
$$

Here $e$ is the angle error and $\omega$ the hinge rate before the step. The row is an equality, so it joins the five rigid rows of its hinge and is eliminated with them. When every hinge is driven, each joint block has six rows and the elimination schedule keeps its structure.

Kamino bounds a servo's impulse inside ADMM, which keeps every joint row in the iteration [11]. Rapide instead treats a servo at its effort limit $\tau_{\max}$ as a constant torque. Each world stores, for each drive, whether the servo is free or held at either limit. A held servo keeps its row with the rotor alone as its stiffness

$$
J_d v^{+} + \lambda_d / I_r = \omega \pm h \tau_{\max} / I_r
\tag{6}
$$

The row layout and the elimination are unchanged. After each solve, Rapide evaluates the servo law at the new hinge rates. It holds a free servo that left its limit and releases a held servo that now asks for less. If the set changed in any world, the batch is solved again. A held set carries over to the next step. Worlds that have not settled after four further solves fall back to ADMM on the full system with the limits as bounds.

---

# 4 | Coulomb contact with ADMM and Newton correction

Following Carpentier et al. [13], we split the scaled impulse into a coupled dynamics iterate $x$ and a locally feasible iterate $z$. The scaled dual variable $d$ accumulates their discrepancy.

## Coupled solve and local projection

Each cone bounds the tangential impulse norm by the friction coefficient $\mu$ times the nonnegative normal impulse. With product cone $K$, penalty $\rho$ and proximal weight $\eta$, the iteration is

$$
\begin{aligned}
[C' + (\rho + \eta) I] x^{k+1} &= c' - \Gamma^{k} + \eta x^{k} + \rho (z^{k} - d^{k}) \\
z^{k+1} &= \Pi_{K} (x^{k+1} + d^{k}) \\
d^{k+1} &= d^{k} + x^{k+1} - z^{k+1}
\end{aligned}
\tag{7}
$$

The projection $\Pi_K$ acts independently at each point. To recover Coulomb sliding, the de Saxcé correction $\Gamma$ adds $\mu$ times the estimated tangential speed to the normal velocity. Its tangential components vanish.

The proximal term cancels at convergence and adds no compliance. Rapide reuses the shifted factors between penalty changes and Newton attempts. When the penalty changes, it rescales $d$ to preserve the unscaled multiplier.

**Warm start.** We predict sticking at previously loaded points and solve for their impulses using the current contact matrix. If a predicted normal impulse is tensile, we drop the most tensile point and solve again. If every point is in compression, we release the tangents that fall outside their cones. After eight attempts we revert to the previous impulses. A projection test on all points screens the estimate, including any newly loaded contacts.

For a screened prediction, set $x^0 = z^0$ and $\rho d^0 = c' - C' z^0 - \Gamma^0$. Equation (7) then gives $x^1 = z^0$. The first iteration requires only the projection, dual update and convergence tests. Rapide factors the shifted matrix only if another iteration is necessary.

## Acceptance and load transfer

Once consensus and dual residuals meet tolerance, we recover joint impulses via Eq. (4) with $\lambda_c = z$. We test the original equations, feasibility, complementarity and friction in physical units.

![Per-step peak iterations for H1 landings before and after the contact changes](figures/landing.png)

*Figure 4. Peak ADMM iterations across 4,096 H1 landings from distinct heights [4]. In the first 100 of 200 steps, the two runs share an initial spike but differ during load transfer after impact.*

During steps 15 through 70, fewer than 0.2% of baseline world-steps exceeded 200 iterations, yet 46 of 56 batches contained a world exceeding 1,000. Predicting sticking from prior loads and adjusting the penalty during stalls cut the number of batches exceeding 1,000 iterations from 53 to five over 200 steps. The maximum remained at 1,689.

## When the foot grazes the ground

At a shallow landing the foot moves rapidly along the ground while barely closing the gap. Points on the sole can exchange load for thousands of iterations, delaying the whole batch. On a grid of 32,768 H1 landing heights, seven worlds exceeded 2,000 iterations at penalty 0.03. Forcing FP64 also failed.

We use the ADMM impulse to predict which points separate, stick or slide. A semismooth Newton step corrects their impulses together. ADMM then verifies the candidate.

## A coupled Newton correction after joint elimination

Initialize $p$ with the projected impulse $z$. Write $g=C'p-c'$ for the scaled velocity residual before the de Saxcé correction and set $v=p-g/\sigma$ with $\sigma=0.01$. Subscripts $n$ and $t$ denote the normal and two tangential components of point $i$. Reclassify each point at every evaluation and seek a zero of

$$
F_i(p)=
\begin{cases}
p_i & v_n \leq 0 \quad\text{(separating)},\\
(g_n,p_t-\mu p_n v_t/\|v_t\|) & v_n>0,\ \|v_t\|>\max(0,\mu p_n) \quad\text{(sliding)},\\
(g_n,g_t) & \text{otherwise (sticking)}.
\end{cases}
\tag{7a}
$$

For sliding, the current normal impulse sets the friction disk radius, as in the Jean–Moreau formulation [16]. Differentiating $u=v_t/\|v_t\|$ gives $\partial u/\partial v_t=(I-uu^\top)/\|v_t\|$. The matrix $C'$ couples the points. The Jacobian $J_F$ is generally nonsymmetric. We solve $(J_F+\delta I)\Delta p=-F$ and update $p$ by $\Delta p$. The shift $\delta$ stabilizes the search direction for redundant rows. It never enters the contact law or acceptance tests.

**GPU execution.** For up to 32 reduced rows, [the CUDA routine](../../rapide/gpu/contact_kernels.cu) assigns one row to each warp lane. It reuses the ADMM factor storage for Gauss–Jordan elimination in FP64. Each shift gets up to 12 residual evaluations. A failed attempt leaves the ADMM iterates intact. If every component of $F$ falls below $10^{-11}$ in magnitude, we set $x=z=p$ and reconstruct $\rho d=-g-\Gamma(g)$ using the tangential speed in $g$. We rebuild the ADMM factor after an attempt and leave at least one iteration for verification.

## H1 landing stress test

At iteration 200, the warp checks whether every point has $c'_n>0$ and $\mu\|c'_t\|>10c'_n$. A previous reduced solve lasting at least 200 iterations also triggers the grazing schedule with warm starts enabled. The original correction in `768b866` ran at iteration 600 and every 100 thereafter while this schedule persisted, with $\delta=10^{-9}$.

In the [4,096-world pilot](../validation/transfer-rtx/grazing-summary.csv) at penalty 0.03, the control reproduced all seven over-budget impacts. The selected correction brought all seven within budget. The full grid below tests both initial penalties.

| Initial penalty | Correction | Steps | ADMM cap | Worlds over 2,000 | Peak ADMM iterations |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0.03 | Off | 24 | 10,000 | 7 | 4,738 |
| 0.03 | On | 200 | 2,000 | 0 | 1,501 |
| 1 | Off | 24 | 10,000 | 3 | 4,537 |
| 1 | On | 200 | 2,000 | 0 | 1,401 |

*Table 1. RTX PRO 6000, 32,768 distinct H1 heights. The [diagnostic replay](../validation/transfer-rtx/grazing-summary.csv) of revision d0a97e8 raised the cap to count stalls. The [verification runs](../validation/transfer-rtx/heights.csv) completed three mixed-precision trials per setting at $10^{-8}$ tolerances. Wall time includes Newton evaluations. ADMM iteration counts exclude them.*

This test measures completion. The [paired 50-step benchmarks](../validation/transfer-rtx/protocol.md) never reached the original trigger. Later [sliding support tests](../validation/long-rollout-rtx/protocol.md) motivated an attempt at iteration 25, before grazing classification, then every 100 from 200 outside the grazing regime. The current warp solver also tries shifts from $10^{-7}$ to $10^{-4}$, reserving the two largest for iteration 200 onward. A [block implementation](../controllers.md) handles up to 22 frictional contacts. Section 7 tests the current warp routine.

## Method references

[11] V. Tsounis et al. [Kamino: GPU-based Simulation of Rigid Multi-Body Physics with Kinematic Loops](https://arxiv.org/abs/2603.16536v2). arXiv:2603.16536v2, 2026.

[12] Newton contributors. Kamino [constraint recovery and velocity bias](https://github.com/newton-physics/newton/blob/4430544f8a334879c1e601f16d57ffceda64bc8b/newton/_src/solvers/kamino/_src/dynamics/dual.py) and [proximal ADMM implementation](https://github.com/newton-physics/newton/blob/31c3d9bbfee3068c5315f74d7f3b11084db5fd22/newton/_src/solvers/kamino/_src/solvers/padmm/solver.py). Source revisions 4430544 and 31c3d9b.

[13] J. Carpentier, Q. Le Lidec and L. Montaut. [From Compliant to Rigid Contact Simulation: a Unified and Efficient Approach](https://roboticsproceedings.org/rss20/p108.pdf). Robotics: Science and Systems, 2024, Algorithm 1.

[16] V. Acary, M. Brémond and O. Huber. [On solving frictional contact problems](https://imechanica.egr.uh.edu/sites/default/files/Acary_Bremond_Huber.pdf#page=17), Eqs. (58)–(61) and §5.2.

---

# 5 | Numerical accuracy and joint drift

A joint can satisfy its velocity equations at every step and still drift apart. We measure solver error, geometric drift and trajectory differences separately.

## Velocity residuals and CPU agreement

Across 37.27 million joint-only mixed-precision world-steps [2], the physical residual stayed below 4.51 × 10⁻¹² against a 10⁻⁸ limit. No world needed an FP64 retry. In a 250-step replay of four models, GPU states and impulses agreed with the FP64 CPU solver at every step, even when the hinges drifted apart.

## Curvature correction in one impulse solve

A hinge’s two anchors travel on different arcs. Their tangents can agree at the start of a step while the anchors separate by its end. [Bender and Schmitt](https://animation.rwth-aachen.de/media/papers/2006-VRIPHYS-FastDynamicSimulation.pdf) predict end-step joint error and iteratively correct impulses.

For joint-only grounded hinge trees, we change only the target in Eq. (1). With step $h$, pose error $\phi$ and stabilization factor $\beta$, we use

$$
u = -\frac{\beta}{h} \phi - \frac{h}{2} K
\tag{8}
$$

Using incoming world angular velocities, $K$ subtracts the anchor accelerations $\omega \times (\omega \times r)$ of A from B, with $r$ measured from each center of mass. The alignment rows on B map $\omega_B \times \omega_A$, the leading correction for composing the two rotations. This estimates second-order constraint motion while leaving the matrix unchanged [5].

| G1 arms update | β | First failed step | Peak angular error |
| --- | ---: | ---: | ---: |
| Standard | 0.2 | 138 | 5.028 mrad |
| Standard | 1.0 | 199 | 1.012 mrad |
| Curvature | 0.2 | 475 | 0.231 mrad |
| Curvature | 1.0 | None in 1,000 | 0.050 mrad |

*Table 2. Eight CPU starts, 1 ms steps. Limits are 0.1 mm and 0.1 mrad per constrained component. Curvature at β = 1 also passed on L4 and RTX PRO 6000. Floating systems, loops and contact steps retain the standard update.*

Appendix D isolates both effects at β = 1. The anchor term alone reduced peak translation from 35.0 to 0.99 µm, leaving angular drift near 1 mrad. Alignment alone reduced angular drift to 0.050 mrad but increased translation to 40.0 µm. Together they reduced translation 35.6-fold and angular drift 20.3-fold.

## Trajectory error relative to a fine-step reference

In a passive FR3 replay [6], Steel’s peak anchor gap was 0.52 µm over one second, versus 24.14 µm for Rapide mixed. Over the first 500 ms, Rapide had lower root-mean-square link-position error against a fine-step reference (0.89 versus 1.38 mm).

Over the full second, RMS position error increased to 42.68 mm for Rapide and 155.61 mm for Steel. Rapide’s angular closure error reached 0.342 mrad, exceeding the 0.1 mrad limit. The reversal in ranking between anchor separation and trajectory error illustrates why we report both metrics. The reference is a numerical solution of the same idealized model.

## Agreement across contact models

In an [earlier L4 study](../accuracy-comparison.md) we applied a 0.2 s push to a standing Unitree G1 and followed its fall for 3 s. At the final step, corresponding link origins in Rapide differed by 2.93 mm from Kamino, 3.37 mm from Steel and 91.85 mm from MuJoCo Warp with its default soft contacts. We averaged distances over links and took the [median over eight worlds](../validation/accuracy/pairs.csv). These distances measure agreement between engines. No trajectory serves as ground truth.

The maximal solver at revision `d256cfc` [stopped at 0.26 s](../validation/accuracy/completion.csv) with a fixed tolerance of $10^{-8}$. To obtain the full trajectory the test harness retried eight steps at looser tolerances, reaching $10^{-3}$. The 50-step benchmarks in Section 6 ran without this fallback.

---

# 6 | Benchmark results

**On H100, Rapide led Steel 0.4.0 on 13 of 13 workloads at 4,096 worlds, 5 of 13 at 16,384 and 9 of 13 at 32,768.** At these three batch sizes, the geometric mean throughput ratios across all 13 cases were 1.31×, 1.08× and 1.13× on H100, 0.94×, 0.70× and 0.68× on RTX PRO 6000, and 0.59×, 0.73× and 0.84× on L4.

The largest gains at 4,096 worlds on H100 were for two arms carrying a shared payload (1.80×) and the Unitree G1 in stance (1.60×).

## Joint-only stepping

On H100 at 4,096 worlds the bimanual payload reached 17.20 million world-steps/s versus 9.55 million for Steel. At 16,384 worlds the joint-only mean was near parity. At 32,768 worlds, Steel led on FR3 and the inline-four. All pairs met the tight 50-step limits [2, 7].

| GPU | Worlds | Rapide | Steel | Ratio | Rapide faster |
| --- | ---: | ---: | ---: | ---: | ---: |
| H100 | 4,096 | 19.36 | 15.27 | 1.27× | 7 of 7 |
| H100 | 16,384 | 26.19 | 26.47 | 0.99× | 1 of 7 |
| H100 | 32,768 | 27.63 | 24.09 | 1.15× | 5 of 7 |
| RTX PRO 6000 | 4,096 | 19.58 | 20.32 | 0.96× | 1 of 7 |
| RTX PRO 6000 | 16,384 | 24.53 | 34.92 | 0.70× | 0 of 7 |
| RTX PRO 6000 | 32,768 | 25.21 | 36.32 | 0.69× | 0 of 7 |
| L4 | 4,096 | 5.88 | 8.81 | 0.67× | 0 of 7 |
| L4 | 16,384 | 5.67 | 6.73 | 0.84× | 1 of 7 |
| L4 | 32,768 | 5.72 | 5.30 | 1.08× | 5 of 7 |

*Table 3. Geometric means in millions of synchronized world-steps per second. Ratios divide Rapide throughput by Steel throughput. The H100 run used an earlier build. The later FP32 hinge assembly runs only on L4 and RTX PRO 6000.*

## Foot support and landing

G1, H1 and ANYmal C each start in support or land obliquely. The timer includes collision detection. The contact comparisons use the standard endpoint limits [8]. At 32,768 worlds on H100, Steel led on both ANYmal C cases. Rapide led on all four humanoid cases.

| GPU | Worlds | Rapide | Steel | Ratio | Rapide faster |
| --- | ---: | ---: | ---: | ---: | ---: |
| H100 | 4,096 | 6.34 | 4.67 | 1.36× | 6 of 6 |
| H100 | 16,384 | 8.76 | 7.26 | 1.21× | 4 of 6 |
| H100 | 32,768 | 8.01 | 7.18 | 1.11× | 4 of 6 |
| RTX PRO 6000 | 4,096 | 5.89 | 6.53 | 0.90× | 2 of 6 |
| RTX PRO 6000 | 16,384 | 6.56 | 9.55 | 0.69× | 0 of 6 |
| RTX PRO 6000 | 32,768 | 6.98 | 10.52 | 0.66× | 0 of 6 |
| L4 | 4,096 | 1.13 | 2.21 | 0.51× | 0 of 6 |
| L4 | 16,384 | 1.26 | 2.01 | 0.62× | 0 of 6 |
| L4 | 32,768 | 1.14 | 1.81 | 0.63× | 0 of 6 |

*Table 4. Units and aggregation follow Table 3. Both tables use the fastest compatible presets measured under the specified checks. Only four of six H100 contact pairs at 4,096 worlds also met the tighter joint-suite limits. The RTX PRO 6000 rows at 4,096 and 32,768 worlds and all rows at 16,384 come from later builds [15].*

---

# 7 | Ablation studies and discussion

We hypothesize that independent branches permit more concurrent eliminations than a serial chain. We compare two FP64 builds at fixed settings on all seven joint-only models [1].

## Effect of mechanism topology

The four branched trees gained 42% to 48% in throughput. The serial FR3 gained 6%, consistent with its single pivot per wave. The two closed chains gained 16% to 18% despite their different rank profiles.

| L4 at 4,096 worlds | Rows | Rank | Solve time, ms | Throughput gain |
| --- | ---: | ---: | ---: | ---: |
| FR3 | 35 | 35 | 0.500 to 0.454 | +6.4% |
| ANYmal C | 60 | 60 | 1.032 to 0.588 | +43.6% |
| G1 arms | 70 | 70 | 1.132 to 0.629 | +45.0% |
| H1 | 95 | 95 | 1.571 to 0.876 | +42.4% |
| G1 | 115 | 115 | 2.118 to 1.148 | +48.1% |
| Bimanual payload | 76 | 76 | 1.128 to 0.768 | +17.8% |
| Inline-four | 65 | 53 | 1.066 to 0.755 | +16.1% |

*Table 5. Solve times come from a separate CUDA event replay. Gains use synchronized full steps. Changes in memory access also contributed to the observed gains, including on the serial arm.*

The bimanual payload illustrates the distinction between total speedup and the contribution of one optimization. Each wrist connects to the same 1 kg load through a spherical joint. Parallel elimination increased throughput by 17.8% in the paired L4 experiment. The 1.80× H100 result compares complete engines and includes differences in the treatment of loop closure.

## Walking under effort limits

ANYmal C tracks velocity commands under a learned policy that sets twelve joint targets at 50 Hz [14]. Its drives have gains of 150 N m/rad and 5 N m s/rad and 0.06 kg m² of rotor inertia. We compare the constant-torque treatment of Eq. (6) with the earlier fallback, which solved each saturated world by ADMM on the full 84-row system.

| ANYmal C, 5 s at 1 ms | Limit | Worlds at a limit | Full-system fallback | Held servos | Solves per step |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64 worlds | 40 N m | 53% | 0.003 | 0.187 | 1.22 |
| 4,096 worlds | 40 N m | 53% | stalled at 2.9 s | 3.53 | 1.23 |
| 4,096 worlds | 80 N m | 0% | 1.62 | 4.10 | 1.04 |

*Table 6. Throughput in millions of world-steps per second on RTX PRO 6000, including contact detection and excluding policy evaluation on the host. The share of worlds at a limit is sampled every 100 steps. Each batch holds eight distinct velocity commands.*

No world fell and no step was rejected with held servos. At 80 N m the base positions match the earlier run to six digits. At 40 N m the distance walked after 5 s differs by 0.1%. With half the worlds at a limit, throughput was 14% below the 80 N m run. The batches repeat eight commands, so worlds change their held sets on the same steps. Batches of distinct worlds may need more solves per step.

## Reuse across stages and worlds

On L4 and RTX PRO 6000, concurrent CUDA streams reuse temporary storage across groups of worlds. For example, at 32,768 worlds with eight contacts on the Unitree G1, grouping reduced RTX matrix and factor storage from 9.43 GiB to 1.18 GiB. H100 was faster using the full batch [8].

In the joint-only solver, assembly and residual evaluation share one Jacobian. Integration reuses the body velocity increments from the final FP64 residual evaluation, stored in the matrix buffer.

At 32,768 worlds these changes increased throughput by 11.0% on RTX PRO 6000 and 7.5% on L4 across four eligible mechanisms [2]. On RTX, fusing row and matrix assembly reduced assembly time but extended concurrent solves. The best fused variant in the second sweep reduced full-step throughput by 5.6%.

## Eliminating joints before contact iteration

We replayed support and two landing steps for H1, G1 and ANYmal C at 4,096 worlds. Each pair used the same poses, velocities and ordered contacts. We disabled warm starts and Newton correction, used FP64 and matched the residual balancing rule, initial penalty (0.03 or 1), tolerances ($10^{-8}$) and budget (2,000 iterations). Timing includes assembly, solution, recovery, checks and integration. Contact detection ran once outside the timer.

| Robot | Full rows | Reduced rows | H100 | RTX PRO 6000 |
| --- | ---: | ---: | ---: | ---: |
| ANYmal C | 72 | 12 | 47.6× | 33.0× |
| H1 | 119 | 24 | 69.2× | 58.3× |
| G1 | 139 | 24 | 127.9× | 116.6× |

*Table 6a. Full time divided by reduced time for [two paths in Rapide](../validation/contact-newton/protocol.md). We took the median of six synchronized trials per arm and the geometric mean over three steps, two penalties and two allocations per GPU. All 72 pairs passed.*

Elimination lets one warp factor the contact matrix in shared memory. The full path factors the coupled system in device memory. On one H100, a G1 support step at penalty 0.03 took 125.1 ms in the full path and 0.94 ms after elimination. Peak iterations fell from 105 to 25. The ratios reflect both the iteration count and the cost per iteration. They apply to this full-system implementation.

## When does Newton correction help?

We held the reduced matrix, right-hand side and initial impulse fixed across three methods. The Newton-only arm tried the local routine of Section 4 directly, with five shifts and up to twelve evaluations per shift. The hybrid first ran ADMM and invoked that routine selectively. All methods used the same physical checks. We allowed one ADMM pass with no restart from zero.

| Frozen batches | ADMM | Local Newton | Hybrid | H100 | RTX PRO 6000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary support and landing | 18/18 | 18/18 | 18/18 | 1.00× | 1.00× |
| H1 and G1 sliding | 5/8 | 4/8 | 8/8 | 9.64× | 10.02× |
| H1 height grid | 3/10 | 0/10 | 10/10 | 1.08× | 0.99× |

*Table 6b. Accepted batches per allocation at two initial penalties. Counts agreed on all four allocations. The last two columns give geometric mean ADMM time divided by hybrid time on mutually accepted pairs only. The sliding batches replicate one state across 4,096 worlds. Each grid batch contains 32,768 distinct heights.*

The warm start passed in one iteration on ordinary snapshots. The grid required more work. Across 20 grid batches per GPU, the hybrid made 59,892 shift attempts on H100 and 8,820 on RTX PRO 6000. The GPUs use different predictors on first contact. The slowest hybrid trial took 19.9 ms on H100 and 39.5 ms on RTX, above the respective ADMM maxima of 12.6 and 27.8 ms, which include refused batches.

**Live trajectories.** With live detection over 50 steps, the hybrid ran 2% faster than ADMM on H100 and within 1% on RTX PRO 6000. On the live height grid, only the hybrid completed 200 steps. Both alternatives refused the tenth step at both penalties.

**Different contact outcomes.** At grid step 13 and penalty 0.03, 19 worlds had a link velocity difference above 1 mm/s. In the [largest discrepancy](../validation/contact-newton/protocol.md#different-feet-stick), the solvers disagreed on which foot stuck. The velocity difference of 0.0693 m/s persisted at $10^{-10}$ in an isolated replay. On the full snapshot at that tighter tolerance, the hybrid rejected two worlds and ADMM four within 10,000 iterations. Residual checks alone cannot establish equivalent motion.

---

# 8 | Articulated dynamics under feedback control

The two solvers start from the same predicted body velocities. The maximal solver assembles joint rows and can close loops. For a tree, Rapide can instead express each child’s velocity in terms of its parent’s velocity and the independent speed of the joint. This choice changes the linear solve while keeping the same body poses and velocities as simulator state.

## From joint velocities to foot impulses

The [articulated-body algorithm](../../rapide/gpu/articulated.hpp) factors independent branches in parallel. For ANYmal C, six floating-base speeds and twelve hinge speeds determine the motion of thirteen bodies. The solver computes how an impulse at each foot changes the velocities at all four feet. It reuses this response during projected Gauss–Seidel sweeps, updating the normal and both tangential impulses at each foot together. Before integrating the poses it checks the recovered body velocities against the joint and contact equations.

## Walking with the same GPU policy

We ran 4,096 ANYmal C worlds for 10,000 steps at 1 ms on flat ground. Every 20 steps the same neural network computed twelve joint targets from each world’s own observations. All engines used the same eight velocity commands. Each followed its own trajectory. The timer includes collision detection, physics, observations, inference and target updates. Section 7’s effort-limit experiment times physics alone.

| GPU and Rapide solve | Rapide ABA | Steel | MuJoCo Warp | Relative to Steel | Relative to MuJoCo Warp |
| --- | ---: | ---: | ---: | ---: | ---: |
| H100, FP64 | 16.640 | 7.382 | 5.754 | 2.25× | 2.89× |
| RTX PRO 6000, FP64 | 8.958 | 10.185 | 9.275 | 0.88× | 0.97× |
| RTX PRO 6000, FP32 | 13.347 | 10.354 | 9.315 | 1.29× | 1.43× |

*Table 7. Sustained throughput in millions of world-steps per second over steps 501–10,000. Each row compares engines on one allocation. Steel used eight iterations. MuJoCo Warp used limits of 100 solver and 50 line-search iterations. Both ran through Newton. Rapide used a tolerance of $10^{-8}$ in the [FP64 runs](../validation/device-control/protocol.md) and $10^{-4}$ in the [FP32 run](../validation/contact-accuracy/protocol.md).*

The RTX results depend on precision and the timing window. On the FP32 allocation, an FP64 solve at the same $10^{-4}$ tolerance reached 9.279 million world-steps/s. Including the first 500 steps reduced the FP32 rate to 6.69 million, behind MuJoCo Warp at 8.55 million. A [run-order check](device-control.md) found large first-use costs on this GPU.

Appendix B explains how a change of joint velocity coordinates reduces FP32 roundoff. Appendix C describes the rigid-contact reference used in the [accuracy study](contact-accuracy.md). The solvers use different contact laws and stopping criteria, so the timing comparison does not establish equal accuracy.

## Conclusion

A fixed joint graph exposes parallel work within a mechanism and across replicated worlds. For grounded trees, correcting the curvature of hinge motion reduces drift while preserving the sparse schedule. FR3 still exceeded the one-second angular limit. For grazing contacts, selective Newton correction kept every H1 landing in the dense height grid within the ADMM budget. Its effect on sustained throughput under feedback remains open.

On H100 the maximal solver led Steel in geometric mean throughput at all three batch sizes, although it won only five of thirteen tasks at 16,384 worlds. The articulated solver led both baselines on the H100 walk. The walking results cover one robot and one policy. The two experiments use different workloads and timing windows, so they do not establish when to choose one Rapide solver over the other.

---

# A | Measurement protocol and evidence

## Timing and comparison

We use robot families from Steel’s benchmarks with Newton Assets models and custom workloads, including a bimanual payload and an inline-four cranktrain [10]. We time one mechanism per batch on the same GPU for each pair. After ten warmup steps, we reset before each of three 50-step trials at 1 ms. Throughput is 50 times the world count divided by median wall time, including per-step synchronization. Setup, transfers, profiling, rendering and control are excluded.

We select the fastest passing Steel preset, then the fastest compatible Rapide preset at 10⁻⁸ solver tolerances. The suite ratio is the geometric mean of 13 per-task throughput ratios from Tables 3 and 4, with equal weight for each task. The suites use separate builds and endpoint limits. Rapide uses a dedicated sphere-plane detector and Steel uses Newton collision detection.

| Endpoint criterion at 50 ms | Joint-only | Foot contact |
| --- | ---: | ---: |
| Anchor separation in each engine | 0.05 mm | 0.10 mm |
| Penetration in each engine | N/A | 0.10 mm |
| Inter-engine link displacement | 0.05 mm | 0.50 mm |
| Inter-engine orientation difference | 0.50 mrad | 5.00 mrad |

*Table A1. We compare every moving link in eight sampled worlds. Landing trials repeat eight heights. These limits apply to the benchmark tables. The longer replays in Section 5 measure errors throughout the trajectory.*

## Experiment records

Paths are relative to `.notes/validation/`. The paired studies use CUDA 12.8.1, Steel 0.4.0 and Warp 1.20.0.

[1] [**Parallel elimination.**](../validation/branches-l4/parallel.csv) Figure 1 uses `examples/models/robots.hpp` and its model files. The runs in `branches-l4/` compare `0939b08` and `630c203`.

[2] [**Jacobian reuse.**](../validation/hinge-jacobian/protocol.md) `hinge-jacobian/` compares `8dc3720` and `b6dd3e3`. See `tight.csv`, `speedup.csv` and `experiments.csv` for L4 and RTX PRO 6000 Blackwell.

[3] [**Recovery.**](../validation/per-world-l4/retry.csv) `per-world-l4/retry.csv` varies near-singular starts. Each plotted time averages four paired median times. See `joint-retry/retry.cpp` for the fixture.

[4] [**Contact.**](../validation/forward-paths-l4/steps.csv) `forward-paths-l4/baseline-steps.csv` and `steps.csv` give the H1 traces. The coupled equations and friction checks are specified in `docs/design.md` at repository root.

[5] [**Hinge geometry.**](../validation/hinge-projection/protocol.md) See `rollout.csv` and [the component study](../validation/hinge-projection/terms.csv) for CPU sweeps and `precision/` for 4,099-world GPU replays in `hinge-projection/`.

[6] [**Trajectory.**](../validation/fr3-accuracy/protocol.md) `fr3-accuracy/summary.csv` reports RMS over seven links, eight starts and all elapsed steps. The reference uses FP64 joint coordinates and fourth-order Runge-Kutta at 0.0625 ms.

[7] [**H100 joints.**](../validation/hinge-refinement/protocol.md) `hinge-refinement/tight.csv`, paired run of `1ae2d33`. Table 3 predates the curvature update. The longer rollouts in Section 5 were measured separately.

[8] [**Foot comparisons.**](../validation/contact-throughput/protocol.md) `contact-throughput/best.csv`, confirmation runs of `c85ec65`. The Steel presets cover the fastest passing settings from an earlier, broader sweep. See `contact-throughput/protocol.md`.

[9] [**Mixed contact elimination.**](../validation/mixed-contact-rtx/protocol.md) `mixed-contact-rtx/protocol.md` describes the incremental solve in `c0fcbdd` and eligibility on RTX PRO 6000.

[10] [**Workload selection.**](../validation/homogeneous-steel/protocol.md) `homogeneous-steel/protocol.md` distinguishes these matched trials from Skild’s published suites. Model provenance is in `examples/models/robots/SOURCES.md`.

[14] [**Effort limits.**](../validation/limits-clamp-rtx/walk-4096-40.csv) `limits-clamp-rtx/` holds the walks with held servos and `limits-rtx/` those with the full-system fallback at `59d480c`. The policy is `anymal_walking_policy_physx.onnx` from Newton Assets `aec0b5b`. See `.notes/controllers.md` at repository root.

[15] [**Later foot comparisons.**](../validation/foot-16k/protocol.md) `foot-16k/best.csv` gives all three GPUs at 16,384 worlds on `f4d39a1`. `transfer-rtx/final/best.csv` gives RTX PRO 6000 at 4,096 and 32,768 worlds on `920d108`. The [scorecard](scorecard.csv) lists every pair behind Tables 3 and 4.

---

# B | Controlling roundoff in articulated joints

The change below applies to the single-precision articulated solver in Section 8. The freedom to choose a particular velocity follows from [null-space kinematics](https://www.diag.uniroma1.it/~labrob/pub/papers/SHOR08_Chp11.pdf). We report the observed effect on roundoff. The [literature review](literature-review.pdf) discusses related parameterizations and the limits of this result.

## A stationary knee

A hinge can have a large angle with zero velocity and perfectly aligned pivots. Constructing a particular velocity from the full rotation error introduces a term along the free hinge axis. If the angle is 0.8 rad, the stabilization factor is 0.2 and the timestep is 1 ms, the magnitude is $0.2 \times 0.8 / 0.001 = 160$ rad/s. The free joint speed must cancel this term even at rest. Adjacent FP32 values at this magnitude differ by $2^{-16} \approx 1.53 \times 10^{-5}$ rad/s. Rounding before cancellation can therefore obscure a small physical velocity.

## Changing the origin of the free speed

Write the child twist as $v_c = X v_p + c + S u$, where $X$ transports the parent twist, $c$ is one solution of the stabilized joint equations, $S$ spans the permitted motion and $u$ is a scalar speed. For any scalar $\alpha$,

$$
c' = c - S\alpha, \qquad u' = u + \alpha, \qquad c' + S u' = c + S u .
$$

For a hinge we choose $\alpha = S_\omega^T c_\omega$ using the unit angular axis. For a slider we use the unit linear axis and the linear part of $c$. We subtract the entire six-dimensional twist $S\alpha$ in FP64 before casting to FP32. This also removes the associated linear velocity at the hinge moment arm.

An implicit drive must use the same coordinates. If its authored rate is $a u + b$, the transformed rate is $a u' + (b - a\alpha)$. Rapide evaluates the drive with the shifted bias. In exact arithmetic the allowed body velocities and the physical drive law are unchanged.

## Numerical check

In a 17-world ANYmal C hold with a 0.01 rad target offset and a $10^{-5}$ acceptance tolerance, the original FP32 solve rejected step 9. After the shift, all 20 steps passed. The largest final joint-angle difference from the FP64 reference at $10^{-8}$ was $1.19 \times 10^{-7}$ rad.

In separate 10,000-step controlled walks, the original FP32 implementation rejected a step on each GPU at $10^{-4}$. The shifted implementation completed on H100 and RTX PRO 6000 at that tolerance. Both still rejected steps at $10^{-5}$. The result depends on the trajectory and the precision of the rest of the solve. State integration and the independent acceptance checks remain in FP64.

*Evidence.* [Precision protocol, before and after traces](../validation/aba-precision/protocol.md) · [Articulated solver](../../rapide/gpu/articulated.hpp) at revision `f12789a` · [Contact accuracy follow-up](contact-accuracy.md).

---

# C | Rigid contact reference and limitations

The controller study compares solvers against a prescribed rigid-contact problem. We used a separate NumPy implementation to compute the reference and checked it with Pinocchio 3.8.0. This appendix concerns the articulated experiments. The maximal-coordinate benchmarks in Section 6 use the protocol in Appendix A.

## Eight one-step tests

Each test starts from the same ANYmal C stance with 12 joint angles at their drive targets, zero angular velocities and a prescribed translation. Six starts put the feet on the ground. A seventh closes a 0.5 mm gap and the eighth remains airborne. We use a 1 ms step, zero restitution and Coulomb coefficient $\mu=0.75$. The four sphere bottoms give 12 contact coordinates.

We form an 18-coordinate mass matrix $M$ from the linear and angular Jacobians of the 13 moving links and their mass properties. Implicit drives add $I_r+h k_d+h^2 k_p$ to each hinge diagonal. The rotor inertia is 0.06 and the proportional and derivative gains are 150 and 5. For these starts gravity changes only the free translation. With foot Jacobian $J$, free generalized velocity $u^*$ and impulse $p$, the contact velocity $w$ and updated speed $u^+$ satisfy

$$
MX=J^T,\qquad D=JX,\qquad w=Ju^*+b+Dp,\qquad u^+=u^*+Xp .
$$

The normal bias is the initial gap divided by $h$. At every iteration we form $p-\rho w$ for all feet together, with $\rho=0.8/\lambda_{\max}(D)$. We clamp each normal component to zero from below and project its tangent pair onto the disk of radius $\mu p_n$ using the updated normal impulse. We stop when the largest absolute component change divided by $\rho$ falls below $2\times10^{-13}$. We check complementarity, friction bounds, dissipation and momentum balance. Two initial guesses gave impulse components within $10^{-9}$ N·s.

## External numerical check

We rebuilt the same model in Pinocchio from the link and joint data. Pinocchio computed the mass matrix by the composite rigid body algorithm and evaluated the foot and body Jacobians. We applied the same implicit drive term and solved the resulting problem with Pinocchio's projected Gauss–Seidel contact solver. Across the eight starts the largest Euclidean difference between net impulse vectors was $4.01\times10^{-12}$ N·s or less. The largest difference in any link center-of-mass velocity component was below $2\times10^{-13}$ m/s.

## Interpretation

The study reports RMS vector error across eight net impulses and across 104 link velocities. We infer net impulse from total momentum change after removing gravity. Opposing errors at different feet can cancel. Both references share the asset data, contact locations, drive discretization and rigid friction law. Agreement checks the numerical solution on these inputs. It cannot establish uniqueness in general, fidelity to measured ground forces, or long-term stability. A compliant contact model can transfer the same impulse over several steps.

*Evidence.* [Prescribed starts and errors](../validation/contact-accuracy/one-step.csv) · [Pinocchio checks](../validation/contact-accuracy/pinocchio.csv) · [Method and reproduction](../validation/contact-accuracy/protocol.md).

---

# D | Hinge curvature and drift

## Predicting the displacement missed by a tangent

Consider a revolute joint between bodies A and B. Its five constrained components $\phi$ measure the difference between the two anchor positions and the first two components of the relative rotation vector in joint frame A. The third angular component is free. We approximate the end-step error near a compatible hinge by

$$
\phi_{\rm end} \simeq \phi + h Jv^+ + \tfrac12 h^2 K .
$$

Setting the predicted error to $(1-\beta)\phi$ gives Eq. (8). The linear term uses the solved velocities. We estimate the quadratic term from the incoming angular velocities so it is available before factorization. This preserves the matrix in Eq. (1) at a given state. The target, impulses and subsequent trajectory can change.

**Anchor motion.** Write $r_i$ for the world vector from body $i$’s center of mass to its anchor and $\omega_i$ for its world angular velocity. Holding $\omega_i$ fixed, differentiating $\dot r_i=\omega_i\times r_i$ gives the centripetal acceleration. Taking the difference gives the first three components

$$
K_{\rm anchor}=\omega_B\times(\omega_B\times r_B)-
                 \omega_A\times(\omega_A\times r_A).
$$

**Axis alignment.** Let $\widehat\omega x=\omega\times x$ and let $\vee$ invert the hat map. The two world rotations compose in the relative frame through the following product. Its logarithm has the expansion

$$
\log\!\left(\exp(-h\widehat\omega_A)\exp(h\widehat\omega_B)\right)^\vee
= h(\omega_B-\omega_A)+\tfrac12 h^2(\omega_B\times\omega_A)+O(h^3).
$$

The order of the cross product follows from inverting A’s rotation first. Let $T_B$ be the two existing angular rows acting on a world rotation of B. They transform the increment to frame A and apply the differential of the rotation logarithm. We use $K_{\rm align}=T_B(\omega_B\times\omega_A)$. This approximation omits higher derivatives of the log map and changes in angular velocity over the step. It does not establish second-order accuracy of the integrator.

## Removing each term separately

| Curvature terms | G1 gap, µm | G1 angle, mrad | FR3 gap, µm | FR3 angle, mrad |
| --- | ---: | ---: | ---: | ---: |
| Neither | 35.013 | 1.0117 | 254.29 | 4.3225 |
| Anchor only | 0.987 | 1.0132 | 19.86 | 4.3381 |
| Alignment only | 40.007 | 0.0498 | 241.11 | 0.3393 |
| Both | 0.984 | 0.0499 | 19.90 | 0.3415 |

*Table D1. Peak absolute constrained components for grounded G1 arms and FR3. Each FP64 CPU case uses eight starts, gravity, 1,000 steps at 1 ms, β = 1 and no pose projection. Gaps are individual components. Section 5 also reports Euclidean anchor separation.*

The alignment term alone met both G1 limits. Including anchor motion reduced the remaining translation error by a further factor of 41. On FR3 both terms together reduced each error by roughly 13 times, but angular drift still exceeded 0.1 mrad at step 647. Across all four settings on both robots, the largest velocity residual against the specified target was below $1.2\times10^{-12}$.

In a separate 250-step timing study on G1 arms at β = 0.2, curvature reduced throughput by 2.4–4.7% on L4 and RTX PRO 6000 relative to the standard update, which failed closure. Adding post-step projection cost 14.3–21.5% relative to the same baseline. The H100 results in Table 3 predate both updates.

*Evidence.* [CPU ablation](../validation/hinge-projection/terms.csv) · [GPU timings](../validation/hinge-projection/sustained.csv) · [Protocol and trajectory checks](../validation/hinge-projection/protocol.md).
