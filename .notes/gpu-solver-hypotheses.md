# GPU solver hypotheses and experiments

2026-12-21 · `codex/hybrid-aba-pgs` · implementation baseline `9fb3714`

[Driven hinge experiment and paired H100 plan](validation/aba-drives/protocol.md)
cover implicit PD targets, the six-row reference and the G1 joint limit.

**23 December update.** [Paired H100 results](validation/driven-h100/protocol.md)
at 4K, 16K and 32K favor ABA/PGS on driven FR3, ANYmal C and G1.
On H1 the faster Rapide path changes from ABA in passive stance to
maximal under drives. Across 400 driven observations per robot, H1
needed 297 reduced ADMM solves and G1 needed zero, both with eight
points. Track fallback frequency in the next solver selection experiment.

**Goal.** Beat Steel on most realistic robot workloads at comparable accuracy,
including large worlds and closed loops. Preserve the existing maximal solver
where it wins. The open question is which solver minimizes *whole-step time*
for each GPU, batch size, mechanism and contact pattern.

**Two directions to test.** For a mechanism that is mostly a tree, eliminate
the tree with ABA, solve a small loop closure system directly and give PGS
the remaining contacts. For a large, highly connected mechanism, keep the
bodies independent and apply the constraint operator through them. The
second approach trades matrix storage and assembly for repeated passes over
the bodies and constraints. Its viability depends on convergence.

## Where the measurements leave us

| Observation | Implication |
| --- | --- |
| [H100 joint-only comparisons](validation/hinge-refinement/tight.csv), 32,768 worlds. FP64 maximal throughput was 1.26× Steel on H1, 1.17× on G1 and 1.61× on the bimanual payload. On RTX PRO 6000 those ratios were 0.71×, 0.69× and 0.88× with mixed precision. | A tree can be a good fit for maximal coordinates. GPU and batch size matter even at identical topology. These runs compared maximal with Steel. ABA still needs the same sweep. |
| [Six foot-contact cases](validation/contact-throughput/summary.csv) on H100. Maximal won six of six at 4,096 worlds and four of six at 32,768 in the selected short runs. | Preserve this baseline when testing new contact paths. The two losses at the larger size were ANYmal support and landing. |
| [Closed-loop controls](validation/closed-loops/best.csv), 4,096 worlds. The maximal four-bar achieved 0.66× Steel on L4 and 2.08× on A100. The [inline-four at 32,768](validation/hinge-refinement/tight.csv) reached only 0.49× on RTX PRO 6000. | A loop alone is insufficient reason to select either formulation. The cranktrain is a useful target for structural elimination. |

### What the ABA branch already does

[Articulated body algorithm (ABA) and projected Gauss–Seidel (PGS)](gpu-aba-pgs.md)
are opt-in. ABA eliminates fixed, hinge and slider tree joints at the current
pose. The solver retains body poses and velocities, Baumgarte targets and
FP64 physical checks. It rejects loops and ball joints. Automatic selection
between maximal and articulated solvers remains open.

* For up to 32 bodies, 32 independent speeds and a contact buffer of 2–8
  slots, factor independent chains in parallel and cache contact responses
  for one step. Screen prior impulses against the current residual. Try
  simultaneous sticking where appropriate. Solve sliding normal and
  tangential impulses together in each PGS point update.
* With 5–8 active points on that path, eight unsuccessful PGS sweeps trigger
  up to 200 reduced ADMM iterations within the same budget. In the
  [200-step humanoid probe](validation/aba-pgs-optimized-l4/final-humanoid.csv)
  H1 needed up to 147 redistribution iterations on landing. G1 needed none.
  The [cold eight-point results](validation/aba-pgs-optimized-l4/final-articulated.csv)
  used 12 sticking predictor iterations and zero PGS sweeps on both robots.
* The general tree path propagates impulses along ancestor paths without
  forming a contact matrix. It handled 1,725 joint rows plus 1,035 contact
  rows on independent sliders. This establishes capacity. Coupled systems
  at that scale still need timing and convergence tests.

[Paired L4 results](validation/aba-pgs-optimized-l4/measurement.md) for
4,096 ANYmal C worlds, in milliseconds per synchronized batch step.

| Case | Tuned maximal ADMM | Optimized ABA hybrid | Steel 12 |
| --- | ---: | ---: | ---: |
| One contact, cold | 2.913 | 0.894 | 0.743 |
| Support, 50 steps | 2.335 | 1.321 | 1.145 |
| Landing, 50 steps | 2.354 | 1.265 | 1.022 |
| Support, 2,000 steps | unmeasured | 1.321 | 1.274 |
| Landing, 2,000 steps | unmeasured | 1.440 | 1.279 |

The [early one-point result](validation/anymal-steel-l4/measurement.md)
compared cold ABA with cold Auto. Its roughly 5.6× advantage over Auto
cannot be extrapolated to Steel or a walking robot. The optimized hybrid
beat tuned ADMM by 1.77× and 1.86× on the 50-step trajectories. The long
runs exposed stalls missed by snapshots. Both passive robots eventually
folded, with different contacts and poses. Both exceeded 0.1 mm final foot
penetration. The long timings measure throughput on diverging workloads.

## Earlier hypotheses to pursue

### 1. Choose the solver by measured cost

The maximal solver exposes parallel work across constraints. That may
outweigh ABA's smaller system on GPUs with strong FP64 throughput. ABA may
win as the number of tree joints grows relative to active contacts. Test
both on identical hardware before encoding either rule.

Compile the topology, branch schedule and candidate solvers once per model.
Cache the fastest passing choice by GPU, batch size and workload. Compare
against a fixed solver, including dispatch, scratch storage and retry cost.
Track changes in active contacts and convergence. Test compacting only
difficult worlds into a second solve while retaining whole-batch rollback.

### 2. Contact coupling predicts PGS cost better than point count alone

Weakly coupled contacts may favor matrix-free PGS. Persistent small sets
may pay back the cost of assembling the response once. Redundant foot
corners or grasp points may favor direct sticking or reduced ADMM earlier.
Compare PGS alone, sticking plus PGS, the current retry, and ABA followed
immediately by reduced ADMM. Hold point count fixed while changing shared
ancestors, friction, slip, impacts and contact turnover. Measure warm-start
rejection, sweeps, retries and tail latency. Test scheduling independent
components in parallel.

### 3. Keep ABA for the tree and solve loop closure directly

Choose a spanning forest at model compilation. Keep removed joints as
bilateral closure equations. Minimize independent closure rows and the
length and overlap of response paths. Use a rank-aware direct solve on
the remaining system. These counts follow from the [four-bar](../examples/models/four_bar.hpp)
and [robot fixtures](../examples/models/robots.hpp) at regular configurations.

| Mechanism | Original rows / rank | Cut | Closure rows / independent |
| --- | ---: | --- | ---: |
| Tilted four-bar | 20 / 17 | One hinge | 5 / 2 |
| Bimanual payload | 76 / 76 | One wrist ball joint, retain the other in the tree | 3 / 3 |
| Inline-four | 65 / 53 | Four wrist-pin hinges, retain grounded piston sliders | 20 / 8 |

The payload requires spherical-joint support in ABA. An alternative is to
keep the payload floating and enforce both wrist connections in six rows.
Rank can change near singular poses. Verify every original equation,
including dependent rows, and compare net body impulses where individual
multipliers are ambiguous.

Let `A` apply the tree's inverse mass through ABA, `L` be the closure
Jacobian, `v*` the predicted tree velocity, and `b` the closure bias.
For a consistent system the velocity correction and contact response are

```text
K        = L A Lᵀ
λ_loop   = −K† (L v* + b)
v_closed = v* + A Lᵀ λ_loop
A_closed = A − A Lᵀ K† L A
W_contact = J_contact A_closed J_contactᵀ
```

Apply these products through solves. Factor the small closure system once
per step. Using the projected response in PGS keeps subsequent contact
updates consistent with the closure velocity equations. Compare with a
coupled maximal solve under simultaneous loading and contact. Check pose
drift over time separately.

### 4. Eliminate independent loops locally

For the inline-four, hold shaft speed symbolic. In each cylinder solve
the two independent closure equations for rod and piston rates in terms
of shaft speed and bias. Accumulate each branch's effective inertia and
load onto the shaft, solve one scalar equation, then reconstruct in
parallel. Test automatic detection of branches sharing a small set of
coordinates. Compare with general direct closure and sparse maximal
factorization. Use a rank-aware alternative when the local solve is
ill-conditioned. Benchmark the extra scheduling and reconstruction work
against the time saved by eliminating each cylinder independently.

## New hypothesis — fully matrix-free maximal coordinates

**A body-based operator with a strong block preconditioner could scale to
large arbitrary mechanisms while keeping closed loops native.** There is
no full GPU benchmark of this design in the recorded experiments.

### What the earlier experiments tested

* [Joint PCG](gpu-pcg.md) used diagonal scaling and an assembled dense
  matrix. With shared assembly on the [L4 four-bar](performance.md#earlier-fp64-joint-results-on-2026-12-18),
  PCG took 1.369 ms versus 0.697 ms for direct elimination. This was a
  20-row joint-only problem.
* [Matrix-free residual experiments](validation/matrix-free/protocol.md)
  retained direct factorization. Writing an extra Jacobian copy cost
  roughly 11% whole-step throughput across the tested suite. Later
  [mixed refinement](validation/hinge-refinement/protocol.md) reused body
  responses for physical checks. Neither measured eliminating global
  matrix assembly and factorization throughout the solve.
* Matrix-free ABA/PGS already exists for forests. Its operator follows
  articulated paths. The proposed maximal operator uses independent
  body mass and inertia blocks even when joints form cycles.

### Capacity and implementation

At `9fb3714` the [joint report](../rapide/gpu/joints.hpp) holds 128 joint
rows and the [contact report](../rapide/gpu/contacts.hpp) holds 224 total
rows. The [small reduced solve](../rapide/gpu/contact_kernels.cu) targets
96 rows in shared memory. A one-thread-per-row mapping also encounters
CUDA's 1,024-thread block limit. With 115 joint rows, that mapping alone
could accommodate 303 three-row frictional points. The current 224-row
allocation allows 36. Count scalar rows and contact points separately.

1. Store variable-length rows, impulse reports, work vectors and body
   incidence lists. Precompute fixed connectivity. Update contact incidence
   as contacts change. Reuse geometry during each solve.
2. For a trial impulse `p`, gather `Jᵀp` per body, apply inverse mass and
   inverse inertia in the Jacobian’s coordinate frames, then project back to
   rows with `J`. This evaluates `Wp = J M⁻¹ Jᵀ p` without storing `W`.
   Measure the cost of gathers, reductions and synchronization. A dense
   FP64 matrix alone would cost 32 GiB at 1,024 rows and 4,096 worlds.
   Compare actual memory with the existing sparse implementation too.
3. Compare one block per world striding over rows with multiple blocks
   per world and synchronization between kernel stages. Use a tiled
   assembled solver as a control. One block may minimize coordination
   cost. Several blocks may improve utilization for large worlds. Both
   require decoupling row storage and indexing from the launch width.
4. Test diagonal scaling, block Jacobi per joint and 3×3 contact, then
   stronger branch or ABA preconditioning. Check redundant and nearly
   singular rows. Measure setup and application cost alongside iterations.
5. Start with bilateral solves. For Coulomb contact, test preconditioned
   CG on the shifted ADMM quadratic subproblem with controlled inner error.
   Keep cone projection, dual updates and original physical checks. Compare
   against projected sweeps updating body twists directly.

## Experiment order and decision criteria

1. Replicate the small-system baselines on L4, H100 and RTX PRO 6000 at
   4,096, 16,384 and 32,768 worlds where memory permits. Compare maximal,
   ABA and Steel on the same allocation. Separate cold solves, matched
   state/contact replays and end-to-end trajectories.
2. Prototype direct closure on the three fixtures. Independently test the
   maximal operator against explicit products and a small FP64 reference.
   Sweep through 128, 224, 300, 1,024 and 2,048 scalar rows. Include
   independent sliders, long chains, dense foot patches, grasps, nested
   loops and mixed loop/contact cases.
3. Run repeated 50-step checks, then controlled 2,000-step support,
   landing and locomotion trials. Extend passing cases to 10,000 steps.
   Match timestep, loads, collision cadence and synchronization. Include
   detection in end-to-end timing. Record failures and overflow explicitly.
4. Compare wall time, world-steps/s, p50/p95/p99, peak memory, stage times,
   iteration distributions and retry fractions. Keep Rapide's 1e-8 physical
   checks and rollback. Track rank, joint drift, penetration, slip, energy,
   net impulses and trajectory error throughout. Use the [paired accuracy
   protocol](validation/homogeneous-steel/protocol.md) for short comparisons.
   Report which presets passed before ranking throughput.

Keep a new path where it expands the set of solvable workloads or wins
repeated comparisons at matched accuracy. If iteration growth or memory
traffic consumes the assembly savings, retain sparse direct or tiled solves
for those cases. Preserve the current fast path as a regression control.
